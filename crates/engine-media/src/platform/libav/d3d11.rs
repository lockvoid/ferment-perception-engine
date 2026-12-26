//! Hardware-only Windows video sessions. Keep the checked demuxer across
//! decoder replacement and publish only pictures whose copy fence completed.
use std::{fmt, mem::ManuallyDrop, sync::Arc};

use async_trait::async_trait;
use ffmpeg_next::{self as ff, ffi as av};

use super::{check_av, input::Input, policy, probe};
use crate::platform::windows::gpu::{Copier, Device, Pool};
use crate::{
    AdapterLuid, ColorInfo, D3d11Picture, DecodeSession, FrameBuffer, MediaTime, Result, TimeBase,
    VideoError, VideoFrame,
};

pub(super) fn open(
    input: Input,
    index: u32,
    adapter: AdapterLuid,
) -> Result<Box<dyn DecodeSession>> {
    Session::start(input, index as usize, adapter)
        .map(|session| Box::new(session) as Box<dyn DecodeSession>)
        .map_err(|error| match error {
            VideoError::UnsupportedCodec(_) | VideoError::BackendUnavailable(_) => error,
            _ => VideoError::BackendUnavailable(format!("Cannot start D3D11VA: {error}")),
        })
}

fn unavailable(error: impl fmt::Display) -> VideoError {
    VideoError::BackendUnavailable(format!("D3D11VA: {error}"))
}

fn codec_error(call: &'static str, error: ff::Error) -> VideoError {
    check_av(call, error.into()).unwrap_err()
}

// Field order matters. avcodec_free_context can still call into the pool
// through opaque, so the Box must outlive the entire codec context.
struct Codec {
    video: ff::decoder::Video,
    pool: Box<Pool>,
}

impl Codec {
    fn new(stream: &ff::Stream<'_>, device: Arc<Device>, full: bool) -> Result<Self> {
        let codec = policy::decoder(stream, true)?;
        let mut pool = Pool::new(device.clone());
        pool.full = full;
        let mut ctx = ff::codec::context::Context::new_with_codec(codec);
        ctx.set_parameters(stream.parameters())
            .map_err(|e| codec_error("avcodec_parameters_to_context", e))?;
        // SAFETY: ctx has not been opened, the device installs its own
        // reference, and the single-threaded codec borrows the stable Box.
        unsafe {
            device.attach(&mut *ctx.as_mut_ptr())?;
            (*ctx.as_mut_ptr()).opaque = (&raw mut *pool).cast();
        }
        let video = ctx
            .decoder()
            .open_as(codec)
            .and_then(|opened| opened.video())
            .map_err(|e| codec_error("avcodec_open2", e))?;
        Ok(Self { video, pool })
    }
}

struct Session {
    codec: ManuallyDrop<Codec>,
    input: Input,
    index: usize,
    device: Arc<Device>,
    copy: ManuallyDrop<Copier>,
    color: ColorInfo,
    time_base: TimeBase,
    pending: Option<VideoFrame>,
    // A precise seek may discard the entire first GOP. Count pictures
    // accepted by the codec separately from those copied for the caller.
    target: Option<i64>,
    resume: Option<i64>,
    first: bool,
    seen_key: bool,
    draining: bool,
    failures: u8,
}

impl Drop for Session {
    fn drop(&mut self) {
        // A timed-out driver may still own its lock. Releasing any of its
        // interfaces (including AVBufferRef) could block the replacement.
        if !self.device.abandoned() {
            // SAFETY: these fields are only dropped here, once, after all
            // calls using the session have returned.
            unsafe {
                ManuallyDrop::drop(&mut self.codec);
                ManuallyDrop::drop(&mut self.copy);
            }
        }
    }
}

impl fmt::Debug for Session {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("D3D11VA")
            .field("stream", &self.index)
            .field("slices", &self.codec.pool.count())
            .finish_non_exhaustive()
    }
}

impl Session {
    fn start(input: Input, index: usize, adapter: AdapterLuid) -> Result<Self> {
        use av::AVFieldOrder::{AV_FIELD_PROGRESSIVE, AV_FIELD_UNKNOWN};
        let stream = input
            .stream(index)
            .ok_or_else(|| unavailable("missing video stream"))?;
        let parameters = stream.parameters();
        // SAFETY: parameters are owned by the borrowed stream.
        let raw = unsafe { &*parameters.as_ptr() };
        // SAFETY: a four-byte field of the same parameters. The file sets it,
        // and the bindings' enum does not name every value.
        let field_order = unsafe {
            (&raw const (*parameters.as_ptr()).field_order)
                .cast::<i32>()
                .read()
        };
        let name = match parameters.id() {
            ff::codec::Id::H264 => "h264",
            ff::codec::Id::HEVC => "hevc",
            ff::codec::Id::VP9 => "vp9",
            ff::codec::Id::AV1 => "av1",
            _ => {
                return Err(VideoError::UnsupportedCodec(probe::codec_name(
                    raw.codec_id,
                )));
            }
        };
        if crate::platform::gpu_decoder_hidden(name) {
            return Err(unavailable(format!("disabled hardware decoder {name}")));
        }
        // AVI stores only decode times. H.264 and HEVC cannot be presented by
        // them: the last pictures come out with no time at all, and a seek
        // cannot tell which sync point gives the picture it was asked for.
        if input.format().name() == "avi" && matches!(name, "h264" | "hevc") {
            return Err(unavailable(
                "AVI gives H.264 and HEVC no presentation times",
            ));
        }
        if raw.width.min(raw.height) < 144
            || policy::has_webm_alpha(&stream)
            || (field_order != AV_FIELD_UNKNOWN as i32
                && field_order != AV_FIELD_PROGRESSIVE as i32)
        {
            return Err(VideoError::UnsupportedCodec(format!(
                "D3D11VA requires progressive opaque {name} at least 144 pixels on each side"
            )));
        }
        let time_base = TimeBase::new(
            i64::from(stream.time_base().numerator()),
            i64::from(stream.time_base().denominator()),
        )?;
        let color = probe::color_info(raw);
        let device = Device::new(adapter)?;
        let codec = Codec::new(&stream, device.clone(), false)?;
        let copy = Copier::new(device.clone())?;
        let mut session = Self {
            codec: ManuallyDrop::new(codec),
            input,
            index,
            device,
            copy: ManuallyDrop::new(copy),
            color,
            time_base,
            pending: None,
            target: None,
            resume: None,
            first: true,
            seen_key: false,
            draining: false,
            failures: 0,
        };
        let picture = session
            .next()?
            .ok_or_else(|| unavailable("no visible picture"))?;
        session.pending = Some(picture);
        Ok(session)
    }

    fn reset(&mut self, time: MediaTime, precise: bool) -> Result<()> {
        self.pending = None;
        self.device.check()?;
        let at = time.rescale(self.time_base);
        self.input.seek_video(self.index, at)?;
        self.codec.video.flush();
        self.target = precise.then(|| time.first_tick_at_or_after(self.time_base).value);
        self.resume = self.target.or(Some(at.value));
        self.first = true;
        self.seen_key = false;
        self.draining = false;
        self.failures = 0;
        self.input.check()
    }

    fn failure(&mut self, error: VideoError) -> Result<()> {
        self.device.check()?;
        if self.first
            && matches!(
                error,
                VideoError::Libav {
                    code: av::AVERROR_INVALIDDATA,
                    call: "avcodec_send_packet",
                    ..
                }
            )
        {
            return Ok(());
        }
        let pool = &self.codec.pool;
        if !pool.full && (1..20).contains(&pool.count()) {
            let stream = self
                .input
                .stream(self.index)
                .ok_or_else(|| unavailable("missing stream"))?;
            eprintln!("D3D11VA: retry with the full decoder pool after {error}");
            *self.codec = Codec::new(&stream, self.device.clone(), true)?;
            let at = self.resume.unwrap_or_else(|| {
                let start = stream.start_time();
                if start == av::AV_NOPTS_VALUE {
                    0
                } else {
                    start
                }
            });
            let precise = self.target.is_some() || !self.first;
            return self.reset(MediaTime::new(at, self.time_base), precise);
        }
        self.failures += 1;
        if self.first || self.failures >= 3 {
            Err(error)
        } else {
            Ok(())
        }
    }

    fn next(&mut self) -> Result<Option<VideoFrame>> {
        loop {
            self.input.check()?;
            let mut frame = ff::frame::Video::empty();
            match self.codec.video.receive_frame(&mut frame) {
                Ok(()) => {
                    self.device.check()?;
                    // SAFETY: receive_frame initialized this live frame. No
                    // CPU access to the hardware surface is needed here.
                    let raw = unsafe { &*frame.as_ptr() };
                    if raw.flags & av::AV_FRAME_FLAG_DISCARD != 0 {
                        continue;
                    }
                    if frame.is_interlaced() {
                        return Err(VideoError::UnsupportedCodec(
                            "D3D11 planes require progressive pictures".into(),
                        ));
                    }
                    if raw.decode_error_flags != 0 || raw.flags & av::AV_FRAME_FLAG_CORRUPT != 0 {
                        self.failure(unavailable("corrupt decoder output"))?;
                        continue;
                    }
                    self.first = false;
                    self.failures = 0;
                    let pts = frame.pts().or_else(|| frame.timestamp()).unwrap_or(0);
                    if self.target.is_some_and(|target| pts < target) {
                        continue;
                    }
                    let duration =
                        (raw.duration > 0).then(|| MediaTime::new(raw.duration, self.time_base));
                    let picture = D3d11Picture(self.copy.copy(frame)?);
                    self.input.check()?;
                    self.resume = Some(pts.saturating_add(1));
                    // Only a seek imposes a cutoff. Native PTS can repeat.
                    self.target = None;
                    let mut color = self.color;
                    color.bits_per_channel = Some(picture.bit_depth());
                    return Ok(Some(VideoFrame {
                        width: picture.width(),
                        height: picture.height(),
                        pts: MediaTime::new(pts, self.time_base),
                        duration,
                        color,
                        buffer: FrameBuffer::D3d11(picture),
                    }));
                }
                Err(ff::Error::Eof) if self.first => {
                    self.failure(unavailable("no picture before EOF"))?;
                    continue;
                }
                Err(ff::Error::Eof) => return Ok(None),
                Err(ff::Error::Other { errno: av::EAGAIN }) => {}
                Err(error) => {
                    self.failure(codec_error("avcodec_receive_frame", error))?;
                    continue;
                }
            }
            if self.draining {
                return Err(unavailable("decoder stalled during drain"));
            }
            if let Some(packet) = self.input.read_packet(self.index)? {
                if self.first && packet.is_key() {
                    if self.seen_key {
                        self.failure(unavailable("no picture before the next keyframe"))?;
                        continue;
                    }
                    self.seen_key = true;
                }
                if let Err(error) = self.codec.video.send_packet(&packet) {
                    self.failure(codec_error("avcodec_send_packet", error))?;
                }
            } else {
                if let Err(error) = self.codec.video.send_eof() {
                    self.failure(codec_error("avcodec_send_packet(drain)", error))?;
                    continue;
                }
                self.draining = true;
            }
        }
    }
}

#[async_trait(?Send)]
impl DecodeSession for Session {
    fn gpu_bytes(&self) -> u64 {
        self.codec.pool.bytes() + self.copy.bytes()
    }
    async fn seek_sync(&mut self, target: MediaTime) -> Result<()> {
        self.reset(target, false)
    }
    async fn seek(&mut self, target: MediaTime) -> Result<()> {
        self.reset(target, true)
    }
    async fn decode_next(&mut self) -> Result<Option<VideoFrame>> {
        self.input.check()?;
        self.device.check()?;
        if let Some(first) = self.pending.take() {
            return Ok(Some(first));
        }
        self.next()
    }
}
