//! VideoToolbox-backed encoder input. The renderer borrows the two writable
//! planes of an IOSurface; only compressed packets cross into CPU memory.
use super::*;
use crate::{
    ColorInfo, ColorMatrix, ColorPrimaries, ColorRange, TransferCharacteristic,
    platform::libav::export::{VideoFormat, VideoPlan},
};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_core_video::{
    CVPixelBufferGetPlaneCount, CVPixelBufferPool, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
    kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
    kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange,
};
use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice, MTLSharedEvent};
use objc2_video_toolbox::{
    VTSessionCopyProperty, kVTCompressionPropertyKey_Quality,
    kVTCompressionPropertyKey_UsingHardwareAcceleratedVideoEncoder,
    kVTEncodeFrameOptionKey_ForceKeyFrame,
    kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder,
};

fn unavailable(reason: &str) -> VideoError {
    VideoError::BackendUnavailable(format!("VideoToolbox export: {reason}"))
}

/// A single-use render target. After queue submission, encode a signal on
/// that same Metal queue with this surface's event and value. Keep a retain
/// on the pixel buffer in every texture imported into the renderer.
pub struct Surface {
    buffer: MacPixelBuffer,
    event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    owner: Arc<()>,
}

// SAFETY: MacPixelBuffer already owns a thread-safe Core Video reference.
// Metal shared events support signaling and waiting on different threads.
unsafe impl Send for Surface {}

impl Surface {
    pub fn buffer(&self) -> &CVPixelBuffer {
        self.buffer.as_cv_pixel_buffer()
    }
    pub fn event(&self) -> &ProtocolObject<dyn MTLSharedEvent> {
        &self.event
    }
    pub fn value(&self) -> u64 {
        1
    }
}

pub(crate) struct Writer {
    encoder: VideoToolboxEncoder,
    pool: CFRetained<CVPixelBufferPool>,
    format: u32,
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    owner: Arc<()>,
    submitted: u64,
    delivered: u64,
}

fn settings(plan: VideoPlan) -> Result<(EncoderSettings, u32)> {
    use VideoFormat::*;
    let (codec, profile, format) = match plan.format {
        H264 => (
            Codec::H264,
            Some("high"),
            kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
        ),
        HevcHlg | HevcPq { .. } => (
            Codec::Hevc,
            Some("main10"),
            kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
        ),
        ProRes(p @ (ProResProfile::Lt | ProResProfile::Standard | ProResProfile::Hq), false) => (
            Codec::ProRes(p),
            None,
            kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange,
        ),
        _ => {
            return Err(VideoError::UnsupportedCodec(format!(
                "hardware export {:?}",
                plan.format
            )));
        }
    };
    let mut s = EncoderSettings::new(codec, plan.width, plan.height, plan.base());
    s.profile = profile.map(str::to_owned);
    s.frame_rate = Some(plan.rate);
    s.max_keyframe_interval = Some(plan.gop());
    s.allow_frame_reordering = false;
    let hdr = matches!(plan.format, HevcHlg | HevcPq { .. });
    s.color = Some(ColorInfo {
        range: ColorRange::Limited,
        primaries: if hdr {
            ColorPrimaries::Bt2020
        } else {
            ColorPrimaries::Bt709
        },
        matrix: if hdr {
            ColorMatrix::Bt2020NonConstant
        } else {
            ColorMatrix::Bt709
        },
        transfer: match plan.format {
            HevcHlg => TransferCharacteristic::Hlg,
            HevcPq { .. } => TransferCharacteristic::Pq,
            _ => TransferCharacteristic::Bt709,
        },
        bits_per_channel: Some(if plan.format == H264 { 8 } else { 10 }),
    });
    Ok((s, format))
}

fn verify(encoder: &VideoToolboxEncoder) -> Result<()> {
    let get = |key: &CFString| -> Result<CFRetained<CFType>> {
        let mut ptr: *mut CFType = ptr::null_mut();
        // SAFETY: CopyProperty returns a retained value of the property type.
        unsafe {
            check_status(
                "VTSessionCopyProperty",
                VTSessionCopyProperty(&encoder.session, key, None, (&raw mut ptr).cast()),
            )?;
            Ok(CFRetained::from_raw(NonNull::new(ptr).ok_or_else(
                || unavailable("missing compression property"),
            )?))
        }
    };
    // SAFETY: these keys are immortal CFStrings exported by VideoToolbox.
    unsafe {
        if !get(kVTCompressionPropertyKey_UsingHardwareAcceleratedVideoEncoder)?
            .downcast::<CFBoolean>()
            .is_ok_and(|active| active.value())
        {
            return Err(unavailable("hardware encoder is inactive"));
        }
        let settings = &encoder.settings;
        if let Some(profile) = settings.profile.as_deref() {
            let expected = encoder_profile(&settings.codec, profile)?;
            let actual = get(kVTCompressionPropertyKey_ProfileLevel)?
                .downcast::<CFString>()
                .map_err(|_| unavailable("invalid profile"))?;
            let reorder = get(kVTCompressionPropertyKey_AllowFrameReordering)?
                .downcast::<CFBoolean>()
                .map_err(|_| unavailable("invalid frame reordering"))?;
            let interval = get(kVTCompressionPropertyKey_MaxKeyFrameInterval)?
                .downcast::<CFNumber>()
                .map_err(|_| unavailable("invalid keyframe interval"))?;
            if &*actual != expected
                || reorder.value()
                || interval.as_i32() != settings.max_keyframe_interval.map(|n| n as i32)
            {
                return Err(unavailable(
                    "encoder ignored profile, reordering or keyframe interval",
                ));
            }
        }
    }
    Ok(())
}

impl Writer {
    pub(crate) fn new(plan: VideoPlan) -> Result<Self> {
        if crate::platform::gpu_encoder_hidden() {
            return Err(unavailable("hardware encoder hidden"));
        }
        let (settings, format) = settings(plan)?;
        let attrs = gpu_planes_attributes(format)?;
        let device = MTLCreateSystemDefaultDevice()
            .ok_or_else(|| unavailable("Metal device unavailable"))?;
        let mut callback_state = Box::new(EncoderCallbackState {
            codec: settings.codec.clone(),
            time_base: settings.time_base,
            packets: Mutex::new(Vec::new()),
            configuration: Mutex::new(None),
            error: Mutex::new(None),
        });
        let mut raw = ptr::null_mut();
        // SAFETY: the boxed refcon outlives session invalidation. The create
        // call retains both dictionaries and transfers a +1 session reference.
        let session = unsafe {
            let spec = CFDictionary::from_slices(
                &[kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder],
                &[CFBoolean::new(true)],
            );
            check_status(
                "VTCompressionSessionCreate",
                VTCompressionSession::create(
                    None,
                    plan.width as i32,
                    plan.height as i32,
                    video_toolbox_codec(&settings.codec)?,
                    Some(spec.as_opaque()),
                    Some(attrs.as_opaque()),
                    None,
                    Some(compression_callback),
                    (&raw mut *callback_state).cast(),
                    NonNull::from(&mut raw),
                ),
            )?;
            CFRetained::from_raw(
                NonNull::new(raw).ok_or_else(|| unavailable("null compression session"))?,
            )
        };
        let encoder = VideoToolboxEncoder {
            settings,
            callback_state,
            session,
            finalized: false,
        };
        apply_encoder_settings(&encoder.session, &encoder.settings)?;
        // SAFETY: the session is live and no input has been submitted.
        let pool = unsafe {
            if encoder.settings.profile.is_some() {
                check_status(
                    "VTSessionSetProperty(Quality)",
                    VTSessionSetProperty(
                        &encoder.session,
                        kVTCompressionPropertyKey_Quality,
                        Some(&CFNumber::new_f32(plan.quality)),
                    ),
                )?;
            }
            check_status(
                "VTCompressionSessionPrepareToEncodeFrames",
                encoder.session.prepare_to_encode_frames(),
            )?;
            verify(&encoder)?;
            encoder
                .session
                .pixel_buffer_pool()
                .ok_or_else(|| unavailable("missing pixel buffer pool"))?
        };
        Ok(Self {
            encoder,
            pool,
            format,
            device,
            owner: Arc::new(()),
            submitted: 0,
            delivered: 0,
        })
    }

    pub(crate) fn lend(&self) -> Result<Surface> {
        let mut raw = ptr::null_mut();
        // SAFETY: the pool is retained by this writer. Create returns an
        // owned buffer which the GPU and VideoToolbox may retain independently.
        let buffer = unsafe {
            check_status(
                "CVPixelBufferPoolCreatePixelBuffer",
                CVPixelBufferPool::create_pixel_buffer(None, &self.pool, NonNull::from(&mut raw)),
            )?;
            CFRetained::from_raw(
                NonNull::new(raw).ok_or_else(|| unavailable("null pool allocation"))?,
            )
        };
        if CVPixelBufferGetPixelFormatType(&buffer) != self.format
            || CVPixelBufferGetPlaneCount(&buffer) != 2
            || CVPixelBufferGetWidth(&buffer) != self.encoder.settings.width as usize
            || CVPixelBufferGetHeight(&buffer) != self.encoder.settings.height as usize
        {
            return Err(unavailable("incorrect encoder surface layout"));
        }
        // Each loan has an independent timeline. A late signal on an
        // abandoned buffer must not make any other submission ready.
        let event = self
            .device
            .newSharedEvent()
            .ok_or_else(|| unavailable("Metal shared event unavailable"))?;
        Ok(Surface {
            buffer: MacPixelBuffer::new(buffer),
            event,
            owner: self.owner.clone(),
        })
    }

    /// Run on the encoding worker. Never wait on the render thread.
    pub(crate) async fn submit(&mut self, surface: Surface, n: u64) -> Result<()> {
        if self.encoder.finalized
            || n != self.submitted
            || !Arc::ptr_eq(&surface.owner, &self.owner)
        {
            return Err(VideoError::InvalidData(
                "foreign or out-of-order export surface".into(),
            ));
        }
        if !surface
            .event()
            .waitUntilSignaledValue_timeoutMS(surface.value(), 2_000)
        {
            return Err(unavailable(
                "Metal queue did not signal the frame within two seconds",
            ));
        }
        let settings = &self.encoder.settings;
        let pts =
            i64::try_from(n).map_err(|_| VideoError::InvalidData("frame index overflow".into()))?;
        let key = settings.profile.is_some()
            && settings
                .max_keyframe_interval
                .is_some_and(|gop| n.is_multiple_of(u64::from(gop)));
        // SAFETY: the buffer is now immutable, and VT retains it until its
        // asynchronous work finishes. The session owns the callback state.
        unsafe {
            let properties = key.then(|| {
                CFDictionary::from_slices(
                    &[kVTEncodeFrameOptionKey_ForceKeyFrame],
                    &[CFBoolean::new(true)],
                )
            });
            check_status(
                "VTCompressionSessionEncodeFrame",
                self.encoder.session.encode_frame(
                    surface.buffer(),
                    cm_time(MediaTime::new(pts, settings.time_base))?,
                    cm_time(MediaTime::new(1, settings.time_base))?,
                    properties.as_ref().map(|p| p.as_opaque()),
                    ptr::null_mut(),
                    ptr::null_mut(),
                ),
            )?;
        }
        self.submitted += 1;
        Ok(())
    }

    pub(crate) async fn finish(&mut self) -> Result<()> {
        self.encoder.finish()?;
        let pending = self.encoder.callback_state.packets.lock().unwrap().len() as u64;
        if self.delivered + pending != self.submitted {
            return Err(unavailable("unexpected number of compressed frames"));
        }
        Ok(())
    }

    pub(crate) fn packets(&mut self) -> Result<Vec<ffmpeg_next::Packet>> {
        let state = &self.encoder.callback_state;
        if let Some(status) = *state.error.lock().unwrap() {
            return Err(VideoError::platform("VTCompressionOutputCallback", status));
        }
        // The compression callback pushes a packet just before recording
        // the sample description. Do not expose packet zero in that gap.
        if self.delivered == 0
            && self.encoder.settings.profile.is_some()
            && state.configuration.lock().unwrap().is_none()
        {
            if self.encoder.finalized {
                return Err(unavailable("missing codec configuration"));
            }
            return Ok(Vec::new());
        }
        let ready = std::mem::take(&mut *state.packets.lock().unwrap());
        let mut output = Vec::with_capacity(ready.len());
        for packet in ready {
            let pts = self.delivered as i64;
            if packet.data.is_empty()
                || packet.pts.map(|t| t.value) != Some(pts)
                || self.delivered >= self.submitted
            {
                return Err(unavailable("unexpected output timestamp or empty packet"));
            }
            let mut native = ffmpeg_next::Packet::copy(&packet.data);
            native.set_pts(Some(pts));
            native.set_dts(Some(pts));
            native.set_duration(1);
            if packet.is_sync {
                native.set_flags(ffmpeg_next::packet::Flags::KEY);
            }
            output.push(native);
            self.delivered += 1;
        }
        Ok(output)
    }

    pub(crate) fn configuration(&self) -> Result<Vec<u8>> {
        if matches!(self.encoder.settings.codec, Codec::ProRes(_)) {
            return Ok(Vec::new());
        }
        self.encoder
            .callback_state
            .configuration
            .lock()
            .unwrap()
            .as_ref()
            .filter(|header| !header.is_empty())
            .cloned()
            .ok_or_else(|| unavailable("missing avcC or hvcC"))
    }
    /// Exercise an isolated session with known codes before opening a file.
    /// No rendered buffer is mapped on the CPU.
    pub(crate) async fn trial(&mut self, pattern: &[u8]) -> Result<()> {
        let surface = self.lend()?;
        let prores = matches!(self.encoder.settings.codec, Codec::ProRes(_));
        let bytes = if self.format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange {
            1
        } else {
            2
        };
        write_test_planes(surface.buffer(), bytes, pattern, prores)?;
        surface.event().setSignaledValue(surface.value());
        self.submit(surface, 0).await
    }
}

fn write_test_planes(
    buffer: &CVPixelBuffer,
    bytes: usize,
    mut pattern: &[u8],
    blank: bool,
) -> Result<()> {
    use objc2_core_video::{
        CVPixelBufferGetBaseAddressOfPlane, CVPixelBufferGetBytesPerRowOfPlane,
        CVPixelBufferGetHeightOfPlane, CVPixelBufferGetWidthOfPlane, CVPixelBufferLockBaseAddress,
        CVPixelBufferLockFlags, CVPixelBufferUnlockBaseAddress,
    };
    struct Unlock<'a>(&'a CVPixelBuffer);
    impl Drop for Unlock<'_> {
        fn drop(&mut self) {
            // SAFETY: paired with the successful lock below.
            unsafe {
                CVPixelBufferUnlockBaseAddress(self.0, CVPixelBufferLockFlags::empty());
            }
        }
    }
    // SAFETY: only the trial frame enters this function, before any GPU use.
    check_status("CVPixelBufferLockBaseAddress", unsafe {
        CVPixelBufferLockBaseAddress(buffer, CVPixelBufferLockFlags::empty())
    })?;
    let _unlock = Unlock(buffer);
    for plane in 0..2 {
        let width = CVPixelBufferGetWidthOfPlane(buffer, plane) * (1 + plane) * bytes;
        let rows = CVPixelBufferGetHeightOfPlane(buffer, plane);
        let stride = CVPixelBufferGetBytesPerRowOfPlane(buffer, plane);
        let base = CVPixelBufferGetBaseAddressOfPlane(buffer, plane).cast::<u8>();
        if stride < width || base.is_null() {
            return Err(unavailable("invalid test frame layout"));
        }
        for row in 0..rows {
            // SAFETY: each of these locked rows contains at least width bytes.
            let dst = unsafe { std::slice::from_raw_parts_mut(base.add(row * stride), width) };
            if blank {
                dst.fill(0);
            } else {
                let (data, tail) = pattern
                    .split_at_checked(width)
                    .ok_or_else(|| unavailable("truncated encoder pattern"))?;
                dst.copy_from_slice(data);
                pattern = tail;
            }
        }
    }
    if !pattern.is_empty() {
        return Err(unavailable("extra data in encoder pattern"));
    }
    Ok(())
}
