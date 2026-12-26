//! Media Foundation hardware video encoding from system memory or D3D11
//! NV12/P010 textures. Open, feed, drain and drop on one dedicated export worker.
//! MF's asynchronous MFTs signal demand and completion through an event queue.

mod api;
mod packet;
mod plan;
mod scale;
pub(crate) use scale::{PlaneScaler, thumbnail};
mod vui;

pub(crate) use vui::{stamp_avc_header, stamp_proxy_header};

use crate::platform::windows::gpu::{Device, DeviceBound};
use crate::{DecoderConfiguration, EncodedPacket, EncoderSettings, MediaTime, VideoError};
use api::Runtime;
use packet::{Output, Sample, Stamp};
use plan::Plan;
use std::{
    mem::ManuallyDrop,
    sync::Arc,
    time::{Duration, Instant},
};
use windows::{
    Win32::{
        Foundation::E_NOTIMPL,
        Graphics::{Direct3D11::ID3D11Texture2D, Dxgi::IDXGIDevice},
        Media::MediaFoundation::*,
        System::Variant::VARIANT,
    },
    core::{GUID, Interface},
};

type MfResult<T> = std::result::Result<T, Box<dyn std::error::Error>>;
use MfResult as Result;

fn unavailable(e: Box<dyn std::error::Error>) -> VideoError {
    VideoError::BackendUnavailable(format!("Media Foundation: {e}"))
}

/// An asynchronous hardware transform. COM is initialized on this worker
/// and balanced by the api field, after releasing all MF objects. All of them
/// are leaked if the D3D11 device was abandoned: releasing the transform or
/// shutting down MF would call into the hung driver.
pub struct Encoder {
    session: DeviceBound<Session>,
    manager: DeviceBound<Option<IMFDXGIDeviceManager>>,
    api: DeviceBound<Runtime>,
    device: Option<Arc<Device>>,
}

impl Encoder {
    /// None lets Windows enumerate hardware encoders on the default adapter.
    pub async fn open(
        adapter: Option<[u8; 8]>,
        settings: EncoderSettings,
        quality: u32,
    ) -> crate::Result<Self> {
        Self::start(adapter, settings, quality, None, None)
    }

    /// Use the decoder's own protected D3D11 device. Never silently accept
    /// another adapter or CPU buffers for this session.
    pub(crate) fn open_surface(
        adapter: crate::AdapterLuid,
        device: &Arc<Device>,
        settings: EncoderSettings,
        quality: u32,
        tags: Option<[i32; 4]>,
    ) -> crate::Result<Self> {
        Self::start(Some(adapter.0), settings, quality, Some(device), tags)
    }

    fn start(
        adapter: Option<[u8; 8]>,
        settings: EncoderSettings,
        quality: u32,
        device: Option<&Arc<Device>>,
        tags: Option<[i32; 4]>,
    ) -> crate::Result<Self> {
        if crate::platform::gpu_encoder_hidden() {
            return Err(VideoError::BackendUnavailable(
                "hardware encoder hidden".into(),
            ));
        }
        let plan =
            Plan::new(settings, quality).map_err(|e| VideoError::InvalidData(e.to_string()))?;
        let device = device.cloned();
        let api = DeviceBound::new(Runtime::new().map_err(unavailable)?, device.clone());
        let manager = device
            .as_ref()
            .map(|dev| -> Result<_> {
                // SAFETY: the manager retains this protected D3D device.
                unsafe {
                    let id = dev
                        .dev
                        .cast::<IDXGIDevice>()?
                        .GetAdapter()?
                        .GetDesc()?
                        .AdapterLuid;
                    let luid = ((u64::from(id.HighPart as u32) << 32) | u64::from(id.LowPart))
                        .to_le_bytes();
                    if Some(luid) != adapter {
                        return Err("D3D manager LUID mismatch".into());
                    }
                    let (manager, token) = api.manager()?;
                    manager.ResetDevice(&dev.dev, token)?;
                    Ok(manager)
                }
            })
            .transpose()
            .map_err(unavailable)?;
        let manager = DeviceBound::new(manager, device.clone());
        let candidates = api
            .candidates(adapter, plan.output())
            .map_err(unavailable)?;
        let mut errors = Vec::new();
        for activation in candidates {
            let name = string(&activation, &MFT_FRIENDLY_NAME_Attribute).unwrap_or_default();
            match Session::start(
                &api,
                activation,
                adapter,
                plan,
                manager.as_ref(),
                tags,
                &device,
            ) {
                Ok(session) => {
                    return Ok(Self {
                        session: DeviceBound::new(session, device.clone()),
                        manager,
                        api,
                        device,
                    });
                }
                Err(e) => errors.push(format!("{name}: {e}")),
            }
        }
        Err(VideoError::BackendUnavailable(format!(
            "no compatible hardware MFT {errors:?}"
        )))
    }

    pub fn family(&self) -> &'static str {
        self.session.family
    }

    /// Available after the first compressed access unit. Parameter sets are
    /// Annex B, matching the packet framing expected by the libav muxer.
    pub fn configuration(&self) -> Option<&DecoderConfiguration> {
        self.session.output.configuration.as_ref()
    }

    /// One tight luma plane followed by one interleaved UV plane. P010
    /// carries ten high bits in each little-endian sixteen-bit word.
    pub async fn submit_cpu(
        &mut self,
        pixels: &[u8],
        pts: MediaTime,
        duration: Option<MediaTime>,
    ) -> crate::Result<()> {
        if self.manager.is_some() || pixels.len() != self.session.plan.size {
            return Err(VideoError::InvalidData(
                "closed encoder or wrong NV12/P010 length".into(),
            ));
        }
        let sample = self.api.packed(pixels).map_err(unavailable)?;
        self.submit(&sample, pts, duration).await
    }

    /// The sample retains its own reference until the MFT consumes it.
    pub(crate) async fn submit_surface(
        &mut self,
        texture: &ID3D11Texture2D,
        pts: MediaTime,
        duration: Option<MediaTime>,
    ) -> crate::Result<()> {
        if self.manager.is_none() || !self.session.plan.accepts(texture) {
            return Err(VideoError::InvalidData("wrong D3D11 input surface".into()));
        }
        let sample = self.api.input(texture).map_err(unavailable)?;
        // The sample also keeps the texture alive if it has to be leaked.
        let sample = DeviceBound::new(sample, self.device.clone());
        self.submit(&sample, pts, duration).await
    }

    async fn submit(
        &mut self,
        sample: &IMFSample,
        pts: MediaTime,
        duration: Option<MediaTime>,
    ) -> crate::Result<()> {
        let s = &mut *self.session;
        if s.closed {
            return Err(VideoError::InvalidData("closed encoder".into()));
        }
        let time = pts.rescale(packet::CLOCK).value;
        let span = duration.map_or(s.plan.duration, |v| v.rescale(packet::CLOCK).value);
        if span <= 0 || s.last_time.is_some_and(|last| time <= last) {
            return Err(VideoError::InvalidData(
                "non-increasing input time or invalid frame duration".into(),
            ));
        }
        s.closed = true;
        s.events(&self.api, false).await.map_err(unavailable)?;
        // SAFETY: the sample owns the complete buffer. On ProcessInput
        // success the transform retains the reference until consumed.
        unsafe {
            sample
                .SetSampleTime(time)
                .and_then(|_| sample.SetSampleDuration(span))
                .and_then(|_| s.transform.ProcessInput(s.input_id, sample, 0))
                .map_err(|e| unavailable(e.into()))?;
        }
        s.last_time = Some(time);
        s.output.pending.push_back(Stamp { pts, duration });
        s.closed = false;
        Ok(())
    }

    pub fn packets(&mut self) -> Vec<EncodedPacket> {
        std::mem::take(&mut self.session.output.packets)
    }

    /// Drain delayed packets. Retrieve the tail with packets() as usual.
    pub async fn finish(&mut self) -> crate::Result<()> {
        let s = &mut *self.session;
        if std::mem::replace(&mut s.closed, true) {
            return Err(VideoError::InvalidData("encoder already closed".into()));
        }
        // SAFETY: no other caller can submit between EOS and drain.
        unsafe {
            s.transform
                .ProcessMessage(MFT_MESSAGE_NOTIFY_END_OF_STREAM, s.input_id as usize)
                .and_then(|_| s.transform.ProcessMessage(MFT_MESSAGE_COMMAND_DRAIN, 0))
                .map_err(|e| unavailable(e.into()))?;
        }
        s.events(&self.api, true).await.map_err(unavailable)?;
        if !s.output.pending.is_empty() {
            return Err(VideoError::InvalidData(format!(
                "MFT dropped {} frames",
                s.output.pending.len()
            )));
        }
        s.verify().map_err(unavailable)?;
        // SAFETY: all output has been pulled.
        unsafe {
            s.transform
                .ProcessMessage(MFT_MESSAGE_NOTIFY_END_STREAMING, 0)
        }
        .map_err(|e| unavailable(e.into()))?;
        Ok(())
    }
}

struct Activation(IMFActivate);

impl Drop for Activation {
    fn drop(&mut self) {
        // SAFETY: this owner shuts down the activated object once, including
        // when a parameter check fails during setup.
        if let Err(e) = unsafe { self.0.ShutdownObject() } {
            log::warn!("MFT ShutdownObject: {e}");
        }
    }
}

struct Session {
    _activation: DeviceBound<Activation>,
    transform: IMFTransform,
    queue: IMFMediaEventGenerator,
    input_id: u32,
    output_id: u32,
    settings: Vec<(&'static str, GUID, u32)>,
    plan: Plan,
    family: &'static str,
    output: Output,
    tags: Option<[i32; 4]>,
    last_time: Option<i64>,
    closed: bool,
}

impl Session {
    fn start(
        api: &Runtime,
        activation: IMFActivate,
        adapter: Option<[u8; 8]>,
        plan: Plan,
        manager: Option<&IMFDXGIDeviceManager>,
        tags: Option<[i32; 4]>,
        device: &Option<Arc<Device>>,
    ) -> Result<Self> {
        let vendor = string(&activation, &MFT_ENUM_HARDWARE_VENDOR_ID_Attribute)
            .unwrap_or_default()
            .to_lowercase();
        let family = if vendor.contains("ven_10de") {
            "mf-nvidia"
        } else if vendor.contains("ven_8086") {
            "mf-intel"
        } else if vendor.contains("ven_1002") {
            "mf-amd"
        } else {
            "mf-hardware"
        };
        // SAFETY: we own the activation and resulting transform. The runtime
        // remains loaded until all interfaces are released.
        unsafe {
            let mut reported = [0u8; 8];
            if let Some(luid) = adapter
                && activation
                    .GetBlob(&MFT_ENUM_ADAPTER_LUID, &mut reported, None)
                    .is_ok()
                && reported != luid
            {
                return Err("MFT adapter LUID mismatch".into());
            }
            let object: windows::core::IUnknown = activation.ActivateObject()?;
            // It holds the transform until ShutdownObject, so leaking it also
            // covers a failure below.
            let activation = DeviceBound::new(Activation(activation), device.clone());
            let t: IMFTransform = object.cast()?;
            t.GetAttributes()?
                .SetUINT32(&MF_TRANSFORM_ASYNC_UNLOCK, 1)?;
            if let Some(manager) = manager {
                if t.GetAttributes()?.GetUINT32(&MF_SA_D3D11_AWARE)? == 0 {
                    return Err("MFT cannot accept D3D11 textures".into());
                }
                t.ProcessMessage(MFT_MESSAGE_SET_D3D_MANAGER, manager.as_raw() as usize)?;
            }
            let (mut ins, mut outs) = (0, 0);
            t.GetStreamCount(&mut ins, &mut outs)?;
            if (ins, outs) != (1, 1) {
                return Err("expected one input and output".into());
            }
            let (mut inputs, mut outputs) = ([0], [0]);
            if let Err(e) = t.GetStreamIDs(&mut inputs, &mut outputs)
                && e.code() != E_NOTIMPL
            {
                return Err(e.into());
            }
            let (input, output) = (inputs[0], outputs[0]);
            let codec: ICodecAPI = t.cast()?;
            let mut settings = vec![
                (
                    "rate_control",
                    CODECAPI_AVEncCommonRateControlMode,
                    eAVEncCommonRateControlMode_Quality.0 as u32,
                ),
                ("quality", CODECAPI_AVEncCommonQuality, plan.quality),
                ("gop", CODECAPI_AVEncMPVGOPSize, plan.gop),
            ];
            // Some hardware has no B-picture control. Never ignore a rejected
            // setter. Verify every picture type and the packet order separately.
            match codec.IsSupported(&CODECAPI_AVEncMPVDefaultBPictureCount) {
                Ok(()) => settings.push(("b_frames", CODECAPI_AVEncMPVDefaultBPictureCount, 0)),
                Err(e) => {
                    log::debug!("B count not exposed: {e:?}; verifying bitstream and timestamps")
                }
            }
            for &(name, key, value) in &settings {
                codec
                    .SetValue(&key, &VARIANT::from(value))
                    .map_err(|e| format!("SetValue {name}={value}: {e:?}"))?;
            }
            let out = plan.media_type(api, true)?;
            let src = plan.media_type(api, false)?;
            t.SetOutputType(output, &out, 0)
                .map_err(|e| format!("SetOutputType: {e:?}"))?;
            t.SetInputType(input, &src, 0)
                .map_err(|e| format!("SetInputType: {e:?}"))?;
            plan.verify(&t.GetOutputCurrentType(output)?, true)?;
            plan.verify(&t.GetInputCurrentType(input)?, false)?;

            let queue = t.cast()?;
            let session = Self {
                _activation: activation,
                transform: t,
                queue,
                input_id: input,
                output_id: output,
                plan,
                settings,
                family,
                output: Output::default(),
                tags,
                last_time: None,
                closed: false,
            };
            session.verify()?;
            session
                .transform
                .ProcessMessage(MFT_MESSAGE_NOTIFY_BEGIN_STREAMING, 0)?;
            session
                .transform
                .ProcessMessage(MFT_MESSAGE_NOTIFY_START_OF_STREAM, 0)?;
            Ok(session)
        }
    }

    fn verify(&self) -> Result<()> {
        // SAFETY: the negotiated transform remains live during each readback.
        unsafe {
            self.plan
                .verify(&self.transform.GetOutputCurrentType(self.output_id)?, true)?;
            self.plan
                .verify(&self.transform.GetInputCurrentType(self.input_id)?, false)?;
            let codec: ICodecAPI = self.transform.cast()?;
            for &(name, key, value) in &self.settings {
                let v = codec
                    .GetValue(&key)
                    .map_err(|e| format!("GetValue {name}: {e:?}"))?;
                let actual = u32::try_from(&v)?;
                if actual != value {
                    return Err(format!("{name} expected {value}, got {actual}").into());
                }
            }
        }
        Ok(())
    }

    async fn events(&mut self, api: &Runtime, drain: bool) -> Result<()> {
        let mut last = Instant::now();
        loop {
            if last.elapsed() >= Duration::from_secs(10) {
                return Err(format!(
                    "MFT stalled with {} pending frames",
                    self.output.pending.len()
                )
                .into());
            }
            // SAFETY: the queue belongs to this live MFT and this worker is
            // its only event consumer. No blocking COM receive is issued.
            unsafe {
                let event = match self.queue.GetEvent(MF_EVENT_FLAG_NO_WAIT) {
                    Err(e) if e.code() == MF_E_NO_EVENTS_AVAILABLE => {
                        std::thread::sleep(Duration::from_millis(1));
                        continue;
                    }
                    result => result?,
                };
                event.GetStatus()?.ok()?;
                let ty = MF_EVENT_TYPE(event.GetType()? as i32);
                if ty == METransformNeedInput && !drain {
                    return Ok(());
                } else if ty == METransformHaveOutput {
                    if let Some(mut sample) = self.take(api, &self.transform, self.output_id)? {
                        let mut header = Vec::new();
                        if self.output.configuration.is_none() {
                            let ty = self.transform.GetOutputCurrentType(self.output_id)?;
                            self.plan.verify(&ty, true)?;
                            if let Ok(len) = ty.GetBlobSize(&MF_MT_MPEG_SEQUENCE_HEADER) {
                                header.resize(len as usize, 0);
                                ty.GetBlob(&MF_MT_MPEG_SEQUENCE_HEADER, &mut header, None)?;
                            }
                        }
                        // Update repeated parameter sets as well as the
                        // header used by the muxer. The container alone
                        // cannot convey missing VUI to elementary readers.
                        if packet::has_sps(self.plan.h264, &sample.data) {
                            sample.data = self.stamp(&sample.data)?;
                        } else if packet::has_sps(self.plan.h264, &header) {
                            header = self.stamp(&header)?;
                        }
                        self.output
                            .push(self.plan.h264, self.plan.gop, &header, sample)?;
                        last = Instant::now();
                    }
                } else if ty == METransformDrainComplete {
                    if !drain {
                        return Err("unexpected early MFT drain".into());
                    }
                    return Ok(());
                } else if ty == MEError {
                    return Err("MFT reported MEError".into());
                }
            }
        }
    }

    fn stamp(&self, bytes: &[u8]) -> Result<Vec<u8>> {
        match self.tags {
            Some(tags) => vui::stamp_sps(bytes, self.plan.h264, tags),
            None => self.plan.vui.stamp(bytes),
        }
    }

    fn take(&self, api: &Runtime, t: &IMFTransform, output: u32) -> Result<Option<Sample>> {
        // SAFETY: MFT_OUTPUT_DATA_BUFFER stores two ManuallyDrop COM references.
        // Reclaim both on all results, including stream change and errors.
        unsafe {
            let info = t.GetOutputStreamInfo(output)?;
            let provide = (MFT_OUTPUT_STREAM_PROVIDES_SAMPLES.0
                | MFT_OUTPUT_STREAM_CAN_PROVIDE_SAMPLES.0) as u32;
            let sample = if info.dwFlags & provide == 0 {
                Some(api.output(info.cbSize.max(1))?)
            } else {
                None
            };
            let mut buf = MFT_OUTPUT_DATA_BUFFER {
                dwStreamID: output,
                pSample: ManuallyDrop::new(sample),
                ..Default::default()
            };
            let result = t.ProcessOutput(0, std::slice::from_mut(&mut buf), &mut 0);
            let sample = ManuallyDrop::take(&mut buf.pSample);
            drop(ManuallyDrop::take(&mut buf.pEvents));
            match result {
                Err(e) if e.code() == MF_E_TRANSFORM_NEED_MORE_INPUT => return Ok(None),
                Err(e) if e.code() == MF_E_TRANSFORM_STREAM_CHANGE => {
                    let ty = t.GetOutputAvailableType(output, 0)?;
                    self.plan.verify(&ty, true)?;
                    t.SetOutputType(output, &ty, 0)?;
                    return Ok(None);
                }
                Err(e) => return Err(format!("ProcessOutput: {e:?}").into()),
                Ok(()) => (),
            }
            let sample = sample.ok_or("empty MFT output")?;
            let time = sample.GetSampleTime()?;
            let clean = sample
                .GetUINT32(&MFSampleExtension_CleanPoint)
                .ok()
                .map(|n| n != 0);
            let bytes = sample.ConvertToContiguousBuffer()?;
            let (mut ptr, mut len) = (std::ptr::null_mut(), 0);
            bytes.Lock(&mut ptr, None, Some(&mut len))?;
            if ptr.is_null() || len == 0 {
                bytes.Unlock()?;
                return Err("empty packet".into());
            }
            let data = std::slice::from_raw_parts(ptr, len as usize).to_vec();
            bytes.Unlock()?;
            Ok(Some(Sample { data, time, clean }))
        }
    }
}

fn string(attrs: &IMFAttributes, key: &GUID) -> Result<String> {
    unsafe {
        let len = attrs.GetStringLength(key)? as usize;
        let mut name = vec![0u16; len + 1];
        attrs.GetString(key, &mut name, None)?;
        Ok(String::from_utf16_lossy(&name[..len]))
    }
}
