//! Hand a scaled IOSurface directly to libavcodec's VideoToolbox encoder.
//! FFmpeg retains the CVPixelBuffer from data[3] for asynchronous encoding.
use std::{
    ffi::c_void,
    ptr::{self, NonNull},
};

use super::{Input, Pipeline, ProxyCodec, ProxyPlan};
use crate::{
    ColorRange, DecodeAcceleration, DecodeOptions, DecodeOutput, DecodeSession, FrameBuffer,
    MacPixelBuffer, MediaInfo, Result, StreamInfo, VideoError, platform::macos,
};
use ffmpeg_next::{ffi, format::Pixel, frame::Video};
use objc2_core_foundation::CFRetained;
use objc2_core_video::{
    CVPixelBuffer, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
    kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
    kCVPixelFormatType_420YpCbCr10BiPlanarFullRange,
    kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
    kCVPixelFormatType_422YpCbCr10BiPlanarFullRange,
    kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange,
};

pub(super) fn open(
    input: Input,
    info: &MediaInfo,
    stream: &StreamInfo,
    plan: ProxyPlan,
) -> Result<super::Source> {
    if stream.field_order.is_interlaced()
        || plan.acceleration == DecodeAcceleration::Software
        || plan.codec == ProxyCodec::H264
    {
        return Ok(super::Source::Software(input));
    }
    let reopen = input.reopener();
    let packets =
        super::super::PacketReader::from_input(input.reopen()?, info.clone(), stream.index)?;
    let options = DecodeOptions {
        output: DecodeOutput::GpuPlanes,
        ..Default::default()
    };
    match macos::VideoToolboxDecoder::from_packets(packets, stream.index, options) {
        Ok(decoder) => Ok(super::Source::Native(Box::new(decoder))),
        Err(error) if software_can_try(&error) => Ok(super::Source::Software(reopen()?)),
        Err(error) => Err(error),
    }
}

/// A proxy exists precisely so a clip the device cannot decode can be
/// prepared from its original by a software decoder once. Any refusal of the
/// native session leaves that decoder to judge the data: an unsupported
/// codec, a missing backend, and also parameter sets or a format description
/// that CoreMedia rejects. Only a failure of the input itself ends the pass,
/// because a second reader would meet the same bytes.
fn software_can_try(error: &VideoError) -> bool {
    !matches!(
        error,
        VideoError::Io(_) | VideoError::Demux(_) | VideoError::Libav { .. }
    )
}

impl Pipeline<'_> {
    pub(super) async fn native_frames(
        &mut self,
        mut decoder: macos::VideoToolboxDecoder,
        progress: &mut dyn FnMut(Option<i64>) -> Result<()>,
    ) -> Result<()> {
        let (width, height) = self.extent;
        while let Some(frame) = decoder.decode_next().await? {
            let FrameBuffer::MacOS(buffer) = frame.buffer else {
                return Err(VideoError::InvalidData(
                    "expected VideoToolbox proxy planes".into(),
                ));
            };
            let pts = frame.pts.rescale(self.time_base).value;
            let duration = frame
                .duration
                .map_or(0, |time| time.rescale(self.time_base).value);
            let full = frame.color.range == ColorRange::Full;
            let format = match (self.format, full) {
                (Pixel::NV12, false) => kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                (Pixel::NV12, true) => kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                (Pixel::P010LE, false) => kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
                (Pixel::P010LE, true) => kCVPixelFormatType_420YpCbCr10BiPlanarFullRange,
                (Pixel::P210LE, false) => kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange,
                (Pixel::P210LE, true) => kCVPixelFormatType_422YpCbCr10BiPlanarFullRange,
                _ => {
                    return Err(VideoError::InvalidData(
                        "invalid VideoToolbox proxy layout".into(),
                    ));
                }
            };
            let reduced =
                macos::transfer_scaled(buffer.as_cv_pixel_buffer(), width, height, format)?;
            if let Some(thumbs) = &mut self.thumbs
                && let Some(seconds) = thumbs.due(pts, self.time_base)
            {
                let (w, h) = super::reduced_thumb_extent((width, height), thumbs.extent);
                let small = MacPixelBuffer::new(reduced.clone())
                    .scaled_planes(w, h)
                    .await?;
                thumbs.emit(seconds, small.to_rgb24(thumbs.color)?)?;
            }
            self.send(native_frame(reduced, width, height)?, pts, duration)?;
            progress(Some(pts))?;
        }
        Ok(())
    }
}

fn native_frame(buffer: CFRetained<CVPixelBuffer>, width: u32, height: u32) -> Result<Video> {
    unsafe extern "C" fn release(_: *mut c_void, data: *mut u8) {
        // SAFETY: this is the +1 retain transferred to the AVBuffer below.
        drop(unsafe { CFRetained::from_raw(NonNull::new_unchecked(data.cast::<CVPixelBuffer>())) });
    }
    let mut frame = Video::empty();
    let raw = CFRetained::into_raw(buffer).as_ptr().cast::<u8>();
    // SAFETY: VideoToolbox uses data[3] as an opaque CVPixelBufferRef. buf[0]
    // owns the retain and follows any copies of the AVFrame to their last use.
    unsafe {
        let owner = ffi::av_buffer_create(
            raw,
            0,
            Some(release),
            ptr::null_mut(),
            ffi::AV_BUFFER_FLAG_READONLY,
        );
        if owner.is_null() {
            release(ptr::null_mut(), raw);
            return Err(VideoError::BackendUnavailable(
                "unable to retain proxy surface".into(),
            ));
        }
        let target = &mut *frame.as_mut_ptr();
        target.format = ffi::AVPixelFormat::AV_PIX_FMT_VIDEOTOOLBOX as i32;
        target.width = width as i32;
        target.height = height as i32;
        target.data[3] = raw;
        target.buf[0] = owner;
    }
    Ok(frame)
}

#[cfg(test)]
mod tests {
    use super::software_can_try;
    use crate::VideoError;

    #[test]
    fn a_refused_native_session_leaves_the_proxy_to_software() {
        for refusal in [
            VideoError::UnsupportedCodec("codec".into()),
            VideoError::BackendUnavailable("no hardware decoder".into()),
            VideoError::InvalidData("no parameter sets outside the stream".into()),
            VideoError::Platform {
                operation: "CMVideoFormatDescriptionCreateFromH264ParameterSets",
                status: -12712,
            },
        ] {
            assert!(software_can_try(&refusal), "{refusal}");
        }
    }

    #[test]
    fn a_failed_input_ends_the_proxy() {
        for failure in [
            VideoError::Io(std::io::Error::other("revoked")),
            VideoError::Demux("truncated".into()),
            VideoError::Libav {
                code: -5,
                call: "av_read_frame",
                message: "Input/output error".into(),
            },
        ] {
            assert!(!software_can_try(&failure), "{failure}");
        }
    }
}
