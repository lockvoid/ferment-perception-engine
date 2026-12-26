//! Editing proxies keep the original timestamps, colour tags and orientation.
//! Only all-intra packets are published. The encoder is selected by name.

#[cfg(windows)]
mod d3d;
mod hap;
#[cfg(target_os = "macos")]
mod native;
mod plan;
mod validation;

use ffmpeg_next::{Dictionary, ffi, format::Pixel};
pub use plan::{ProxyCodec, ProxyPlan};
use std::{collections::VecDeque, path::Path};
use validation::Validator;

use super::{check_av, init, input::Input, probe};
use crate::{
    Codec, ColorInfo, CpuFrame, CpuPixelFormat, DecodeAcceleration, EncodedPacket, MediaInput,
    MediaTime, MuxFormat, MuxSettings, Muxer, ProResProfile, Result, TimeBase, VideoError,
    VideoMuxTrack,
};

enum Source {
    Software(Input),
    Pixels(Box<dyn crate::DecodeSession>),
    #[cfg(target_os = "macos")]
    Native(Box<crate::platform::macos::VideoToolboxDecoder>),
}

/// What [`write_proxy`] made.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProxyReport {
    pub width: u32,
    pub height: u32,
    pub pictures: u64,
    pub encoder: &'static str,
    /// Every packet was verified before it was muxed.
    pub all_keyframes: bool,
}

/// Thumbnails taken from a proxy's own decode, as Cuts on iOS takes them:
/// every `interval` seconds of the stream (from its first picture), the
/// proxy's picture fitted into `edge` pixels, as SDR RGB — an HDR source
/// through the engine's chain — and not yet turned by the display matrix.
/// `take` answers whether to go on.
pub struct ProxyThumbs<'a> {
    pub interval: f64,
    pub edge: u32,
    pub take: &'a mut dyn FnMut(ProxyThumb) -> bool,
}

/// One thumbnail of [`ProxyThumbs`]: its time in the stream and its pixels.
pub struct ProxyThumb {
    pub seconds: f64,
    /// `Rgb24`.
    pub image: CpuFrame,
}

/// A thumbnail's extent: `extent` fitted into `edge` pixels, the aspect kept.
pub fn thumb_extent(extent: (u32, u32), edge: u32) -> (u32, u32) {
    let (width, height) = extent;
    let scale = (f64::from(edge) / f64::from(width.max(height).max(1))).min(1.);
    let side = |side: u32| ((f64::from(side) * scale).round() as u32).max(1);
    (side(width), side(height))
}

#[cfg(any(windows, target_os = "macos", test))]
pub(crate) fn reduced_thumb_extent(source: (u32, u32), fitted: (u32, u32)) -> (u32, u32) {
    // NV12/P010 surfaces round to even dimensions. A one-pixel
    // reduction could still allocate a full-size staging surface.
    let limit = source.0.max(source.1).saturating_sub(2);
    thumb_extent(source, fitted.0.max(fitted.1).min(limit))
}

/// The proxy extent: the short edge at most `short_edge` and never larger
/// than the source's, both sides even, the aspect kept.
pub fn proxy_extent(width: u32, height: u32, short_edge: u32) -> (u32, u32) {
    let short = width.min(height);
    let scale = f64::from(short_edge.min(short)) / f64::from(short.max(1));
    let even = |side: u32| ((f64::from(side) * scale / 2.).round() as u32 * 2).max(2);
    (even(width), even(height))
}

/// Write an all-keyframe MOV. Returning false from progress cancels the pass.
/// Use a fresh path; a failed pass removes its own partial file.
pub async fn write_proxy(
    source: Box<dyn MediaInput>,
    stream_index: u32,
    output: &Path,
    plan: ProxyPlan,
    progress: &mut dyn FnMut(f64) -> bool,
) -> Result<ProxyReport> {
    write_proxy_with_thumbs(source, stream_index, output, plan, None, progress).await
}

/// Like [write_proxy], with thumbnails taken from the same decode pass.
pub async fn write_proxy_with_thumbs(
    source: Box<dyn MediaInput>,
    stream_index: u32,
    output: &Path,
    plan: ProxyPlan,
    thumbs: Option<ProxyThumbs<'_>>,
    progress: &mut dyn FnMut(f64) -> bool,
) -> Result<ProxyReport> {
    prepare(source, stream_index, output, plan, None, thumbs, progress).await
}

/// Explicit D3D11 adapter for HEVC proxies. The encoder and decoder share
/// the same protected device. Other recipes retain their original path.
#[cfg(windows)]
pub async fn write_proxy_on_adapter(
    source: Box<dyn MediaInput>,
    stream_index: u32,
    output: &Path,
    plan: ProxyPlan,
    adapter: crate::AdapterLuid,
    thumbs: Option<ProxyThumbs<'_>>,
    progress: &mut dyn FnMut(f64) -> bool,
) -> Result<ProxyReport> {
    prepare(
        source,
        stream_index,
        output,
        plan,
        Some(adapter),
        thumbs,
        progress,
    )
    .await
}

async fn prepare(
    source: Box<dyn MediaInput>,
    stream_index: u32,
    output: &Path,
    plan: ProxyPlan,
    adapter: Option<crate::AdapterLuid>,
    thumbs: Option<ProxyThumbs<'_>>,
    progress: &mut dyn FnMut(f64) -> bool,
) -> Result<ProxyReport> {
    if plan.short_edge < 2 {
        return Err(VideoError::InvalidData(
            "proxy short edge must be at least two".into(),
        ));
    }
    // The editor passes an empty tempfile. Never delete an existing path on
    // a failed probe, or follow a symlink supplied as the destination.
    let created = match std::fs::symlink_metadata(output) {
        Ok(meta) if meta.is_file() && meta.len() == 0 => false,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            std::fs::File::create_new(output)
                .map_err(|e| VideoError::InvalidData(format!("proxy output: {e}")))?;
            true
        }
        _ => {
            return Err(VideoError::InvalidData(
                "proxy needs a new or empty file".into(),
            ));
        }
    };
    let result = write(
        source,
        stream_index,
        output,
        plan,
        adapter,
        thumbs,
        progress,
    )
    .await;
    if result.is_err() {
        if created {
            let _ = std::fs::remove_file(output);
        } else {
            let _ = std::fs::OpenOptions::new()
                .write(true)
                .truncate(true)
                .open(output);
        }
    }
    result
}

async fn write(
    source: Box<dyn MediaInput>,
    stream_index: u32,
    output: &Path,
    plan: ProxyPlan,
    _adapter: Option<crate::AdapterLuid>,
    thumbs: Option<ProxyThumbs<'_>>,
    progress: &mut dyn FnMut(f64) -> bool,
) -> Result<ProxyReport> {
    init()?;
    let mut input = Input::stream(source)?;
    let info = probe::describe(&mut input)?;
    input.check()?;
    let stream = info
        .stream(stream_index)
        .filter(|stream| stream.kind == crate::MediaKind::Video)
        .ok_or_else(|| VideoError::InvalidData(format!("no video stream {stream_index}")))?
        .clone();
    if !plan.codec.is_hap() && (stream.has_alpha || stream.is_rgb) {
        return Err(VideoError::UnsupportedCodec(
            "RGB or transparent sources require a Hap proxy".into(),
        ));
    }
    let input = input.reopen()?;
    let (source_width, source_height) = stream
        .width
        .zip(stream.height)
        .ok_or_else(|| VideoError::InvalidData("a proxy source has no extent".into()))?;
    let (width, height) = plan
        .codec
        .extent(source_width, source_height, plan.short_edge);
    let output_color = if plan.codec.is_hap() {
        ColorInfo::default()
    } else {
        stream.color
    };
    let time_base = stream.time_base;
    let start = stream
        .start_time
        .map_or(0, |time| time.rescale(time_base).value);
    let length = stream
        .duration
        .map(|duration| duration.rescale(time_base).value)
        .filter(|ticks| *ticks > 0);

    let colors = parameters_color(&input, stream_index)?;
    let deep = stream.color.bits_per_channel.unwrap_or(8) > 8;
    #[cfg(windows)]
    if plan.codec == ProxyCodec::Hevc {
        let adapter = _adapter.ok_or_else(|| {
            VideoError::BackendUnavailable("HEVC proxy needs the rendering adapter LUID".into())
        })?;
        return d3d::write(input, &stream, output, plan, adapter, thumbs, progress).await;
    }
    let (encoder_name, options) = plan.codec.encoder(deep)?;
    let codec = ffmpeg_next::encoder::find_by_name(encoder_name)
        .ok_or_else(|| VideoError::BackendUnavailable(format!("missing {encoder_name}")))?;
    let format = plan.codec.format(deep);
    let source = if plan.codec.is_hap() {
        hap::open(input, &stream, plan.codec, (width, height))?
    } else {
        #[cfg(target_os = "macos")]
        let source = native::open(input, &info, &stream, plan)?;
        #[cfg(not(target_os = "macos"))]
        let source = Source::Software(input);
        source
    };
    let encoder_format = match &source {
        #[cfg(target_os = "macos")]
        Source::Native(_) => Pixel::VIDEOTOOLBOX,
        Source::Software(_) | Source::Pixels(_) => format,
    };
    let mut encoder = ffmpeg_next::codec::context::Context::new_with_codec(codec)
        .encoder()
        .video()
        .map_err(|error| VideoError::BackendUnavailable(format!("{encoder_name}: {error}")))?;
    encoder.set_width(width);
    encoder.set_height(height);
    encoder.set_format(encoder_format);
    encoder.set_gop(1);
    encoder.set_max_b_frames(0);
    encoder.set_time_base(ffmpeg_next::Rational::new(
        time_base.numerator as i32,
        time_base.denominator as i32,
    ));
    if let Some((numerator, denominator)) = stream.frame_rate {
        encoder.set_frame_rate(Some(ffmpeg_next::Rational::new(
            numerator as i32,
            denominator as i32,
        )));
    }
    // SAFETY: the encoder context is ours and unopened; these are fields.
    // The colour is the source's: a proxy is the same picture, smaller.
    unsafe {
        let raw = encoder.as_mut_ptr();
        (*raw).sw_pix_fmt = ffi::AVPixelFormat::from(format);
        if !plan.codec.is_hap() {
            (*raw).color_range = colors.0;
            (&raw mut (*raw).color_primaries)
                .cast::<u32>()
                .write(colors.1);
            (&raw mut (*raw).color_trc).cast::<u32>().write(colors.2);
            (&raw mut (*raw).colorspace).cast::<u32>().write(colors.3);
        }
        (*raw).flags |= ffi::AV_CODEC_FLAG_GLOBAL_HEADER as i32;
        (*raw).thread_count = 0;
    }
    let encoder = encoder
        .open_with(options)
        .map_err(|error| VideoError::BackendUnavailable(format!("{encoder_name}: {error}")))?;

    // h264_mf can lose individual colour tags even when the MOV muxer
    // receives them. Repair its global SPS and every repeated SPS.
    #[cfg(windows)]
    let (encoder, proxy_tags) = {
        let mut encoder = encoder;
        let tags = (encoder_name == "h264_mf").then_some([
            match colors.0 {
                ffi::AVColorRange::AVCOL_RANGE_JPEG => 1,
                ffi::AVColorRange::AVCOL_RANGE_MPEG => 0,
                _ => -1,
            },
            colors.1 as i32,
            colors.2 as i32,
            colors.3 as i32,
        ]);
        if let (Some(tags), Some(header)) = (tags, encoder.extradata()) {
            let stamped = crate::platform::windows::mf::stamp_proxy_header(header, tags)?;
            encoder.set_extradata(Some(stamped));
        }
        (encoder, tags)
    };
    let configuration = plan::configuration(&encoder, plan.codec)?;
    let validator = Validator::new(&configuration, deep)?;
    let mut session = super::LibavMuxer.open(
        output,
        MuxSettings {
            format: MuxFormat::Mov,
            fast_start: false,
            movie_timescale: None,
        },
    )?;
    let track = session.add_video_track(VideoMuxTrack {
        display_matrix: stream.display_matrix,
        configuration,
        width,
        height,
        time_base,
        color: output_color,
        // From the packets: a probed stream duration can end at the last
        // picture's start, and an edit list that short drops that picture.
        duration: None,
    })?;

    let nominal = stream
        .frame_rate
        .filter(|(numerator, denominator)| *numerator > 0 && *denominator > 0)
        .map_or(0, |(numerator, denominator)| {
            MediaTime::new(
                i64::from(denominator),
                TimeBase::new_unchecked(1, numerator.into()),
            )
            .rescale(time_base)
            .value
        });
    let mut pipeline = Pipeline {
        encoder,
        encoder_name,
        #[cfg(windows)]
        proxy_tags,
        session,
        track,
        time_base,
        format,
        extent: (width, height),
        scaler: Scaler::new()?,
        pending: VecDeque::new(),
        validator,
        hap: hap::Check::new(plan.codec, (width, height)),
        nominal,
        thumbs: thumbs.map(|thumbs| Thumbs {
            extent: thumb_extent((width, height), thumbs.edge),
            interval: thumbs.interval.max(1e-3),
            take: thumbs.take,
            next: 0.,
            start,
            color: output_color,
            scaler: None,
        }),
    };
    let mut count = 0u64;
    let mut advanced = |at: Option<i64>| {
        count += 1;
        let done = at.zip(length).map_or(0., |(at, length)| {
            ((at - start) as f64 / length as f64).clamp(0., 1.)
        });
        if progress(done) {
            Ok(())
        } else {
            Err(VideoError::InvalidData("proxy cancelled".into()))
        }
    };
    match source {
        Source::Pixels(decoder) => pipeline.pixels(decoder, &mut advanced).await?,
        #[cfg(target_os = "macos")]
        Source::Native(decoder) => pipeline.native_frames(*decoder, &mut advanced).await?,
        Source::Software(input) => {
            software_frames(input, stream_index, time_base, async |decoded| {
                pipeline.encode(decoded)?;
                advanced(decoded.timestamp().or(decoded.pts()))
            })
            .await?
        }
    }
    pipeline
        .encoder
        .send_eof()
        .map_err(|error| VideoError::Demux(format!("{encoder_name}: {error}")))?;
    pipeline.write()?;
    if count == 0 || !pipeline.pending.is_empty() {
        return Err(VideoError::InvalidData(
            "proxy encoder returned an incomplete stream".into(),
        ));
    }
    pipeline.session.finalize()?;
    Ok(ProxyReport {
        width,
        height,
        pictures: count,
        encoder: encoder_name,
        all_keyframes: true,
    })
}

/// Decoded pictures in, checked all-intra packets and thumbnails out.
struct Pipeline<'a> {
    encoder: ffmpeg_next::encoder::video::Encoder,
    encoder_name: &'static str,
    #[cfg(windows)]
    proxy_tags: Option<[i32; 4]>,
    session: Box<dyn crate::MuxSession>,
    track: crate::MuxTrackId,
    time_base: crate::TimeBase,
    format: Pixel,
    extent: (u32, u32),
    scaler: Scaler,
    /// Source timing in presentation order. Hardware encoders can lose the last duration.
    pending: VecDeque<(i64, i64)>,
    validator: Validator,
    hap: Option<hap::Check>,
    /// One frame at the stream's nominal rate, for a picture without a duration.
    nominal: i64,
    thumbs: Option<Thumbs<'a>>,
}

/// The thumbnail side of a pipeline: the next due time, and its own scaler.
struct Thumbs<'a> {
    extent: (u32, u32),
    interval: f64,
    take: &'a mut dyn FnMut(ProxyThumb) -> bool,
    next: f64,
    /// The stream's first time, in its time base.
    start: i64,
    color: ColorInfo,
    scaler: Option<ffmpeg_next::software::scaling::Context>,
}

impl Thumbs<'_> {
    fn due(&self, pts: i64, time_base: TimeBase) -> Option<f64> {
        let seconds = ((pts - self.start) as f64 * time_base.numerator as f64
            / time_base.denominator as f64)
            .max(0.);
        (seconds + 1e-6 >= self.next).then_some(seconds)
    }
    fn emit(&mut self, seconds: f64, image: CpuFrame) -> Result<()> {
        if !(self.take)(ProxyThumb { seconds, image }) {
            return Err(VideoError::InvalidData("proxy cancelled".into()));
        }
        self.next = ((seconds / self.interval).floor() + 1.) * self.interval;
        Ok(())
    }
}

/// `frame` (YUV) fitted into `extent` as SDR RGB24: an HDR source scaled as
/// 16-bit 4:4:4 samples and taken through the engine's chain, an SDR one by
/// its own matrix and range.
pub(crate) fn thumbnail(
    scaler: &mut Option<ffmpeg_next::software::scaling::Context>,
    frame: &ffmpeg_next::frame::Video,
    (width, height): (u32, u32),
    color: ColorInfo,
) -> Result<CpuFrame> {
    use ffmpeg_next::software::scaling::{Context, Flags};
    let hdr = crate::hdr::is_hdr(color.transfer);
    let target = if hdr {
        Pixel::YUV444P16LE
    } else {
        Pixel::RGB24
    };
    let scaler = match scaler {
        Some(scaler) => {
            scaler.cached(
                frame.format(),
                frame.width(),
                frame.height(),
                target,
                width,
                height,
                Flags::BILINEAR,
            );
            scaler
        }
        None => scaler.insert(
            Context::get(
                frame.format(),
                frame.width(),
                frame.height(),
                target,
                width,
                height,
                Flags::BILINEAR,
            )
            .map_err(|error| VideoError::Demux(format!("swscale thumbnail: {error}")))?,
        ),
    };
    if !hdr {
        super::decode::rgb_conversion(scaler, color)?;
    }
    let mut scaled = ffmpeg_next::frame::Video::empty();
    scaler
        .run(frame, &mut scaled)
        .map_err(|error| VideoError::Demux(format!("sws_scale thumbnail: {error}")))?;
    if hdr {
        return crate::hdr::to_sdr(
            &super::decode::picture(&scaled)?,
            color,
            CpuPixelFormat::Rgb24,
        );
    }
    let stride = scaled.stride(0);
    let rows = height as usize;
    let data = scaled.data(0);
    if data.len() < stride.saturating_mul(rows) {
        return Err(VideoError::InvalidData(
            "swscale produced a short thumbnail".into(),
        ));
    }
    CpuFrame::new(
        width,
        height,
        stride,
        CpuPixelFormat::Rgb24,
        &data[..stride * rows],
    )
}

async fn software_frames(
    mut input: Input,
    stream_index: u32,
    time_base: TimeBase,
    mut emit: impl AsyncFnMut(&ffmpeg_next::frame::Video) -> Result<()>,
) -> Result<()> {
    let source_stream = input
        .stream(stream_index as usize)
        .ok_or_else(|| VideoError::InvalidData(format!("no stream {stream_index}")))?;
    let codec = super::policy::decoder(&source_stream, false)?;
    let parameters = source_stream.parameters();
    let mut decoder = ffmpeg_next::codec::context::Context::from_parameters(parameters)
        .and_then(|mut context| {
            context.set_threading(ffmpeg_next::threading::Config {
                kind: ffmpeg_next::threading::Type::Frame,
                count: 0,
            });
            context.decoder().open_as(codec)?.video()
        })
        .map_err(|error| VideoError::UnsupportedCodec(format!("proxy decoder: {error}")))?;
    let mut deinterlacer = super::deinterlace::Deinterlacer::default();
    let mut finished = false;
    while !finished {
        if let Some(packet) = input.read_packet(stream_index as usize)? {
            decoder
                .send_packet(&packet)
                .map_err(|error| VideoError::Demux(format!("proxy decode: {error}")))?;
        } else {
            decoder
                .send_eof()
                .map_err(|error| VideoError::Demux(format!("proxy decode: {error}")))?;
            finished = true;
        }
        loop {
            let mut frame = ffmpeg_next::frame::Video::empty();
            let input = match decoder.receive_frame(&mut frame) {
                Ok(()) => Some(frame),
                Err(ffmpeg_next::Error::Eof) => None,
                Err(ffmpeg_next::Error::Other { errno }) if errno == ffmpeg_next::error::EAGAIN => {
                    break;
                }
                Err(error) => return Err(VideoError::Demux(format!("proxy decode: {error}"))),
            };
            let end = input.is_none();
            let Some(decoded) = deinterlacer.push(input, time_base)? else {
                if end {
                    break;
                }
                continue;
            };
            emit(&decoded).await?;
        }
    }
    Ok(())
}

impl Pipeline<'_> {
    fn encode(&mut self, frame: &ffmpeg_next::frame::Video) -> Result<()> {
        let scaled = self.scaler.scale(frame, self.extent, self.format)?;
        let pts = frame
            .timestamp()
            .or(frame.pts())
            .ok_or_else(|| VideoError::InvalidData("proxy picture missing timestamp".into()))?;
        if let Some(thumbs) = &mut self.thumbs
            && let Some(seconds) = thumbs.due(pts, self.time_base)
        {
            let image = thumbnail(&mut thumbs.scaler, &scaled, thumbs.extent, thumbs.color)?;
            thumbs.emit(seconds, image)?;
        }
        // SAFETY: input frame lives through this call.
        self.send(scaled, pts, unsafe { (*frame.as_ptr()).duration })
    }

    fn send(
        &mut self,
        mut frame: ffmpeg_next::frame::Video,
        pts: i64,
        duration: i64,
    ) -> Result<()> {
        let duration = if duration > 0 { duration } else { self.nominal };
        frame.set_pts(Some(pts));
        frame.set_kind(ffmpeg_next::picture::Type::I);
        self.pending.push_back((pts, duration));
        self.encoder
            .send_frame(&frame)
            .map_err(|error| VideoError::Demux(format!("{}: {error}", self.encoder_name)))?;
        self.write()
    }

    fn write(&mut self) -> Result<()> {
        loop {
            let mut packet = ffmpeg_next::Packet::empty();
            match self.encoder.receive_packet(&mut packet) {
                Ok(()) => {}
                Err(ffmpeg_next::Error::Eof) => return Ok(()),
                Err(ffmpeg_next::Error::Other { errno }) if errno == ffmpeg_next::error::EAGAIN => {
                    return Ok(());
                }
                Err(error) => {
                    return Err(VideoError::Demux(format!("{}: {error}", self.encoder_name)));
                }
            }
            let (pts, duration) = self.pending.pop_front().ok_or_else(|| {
                VideoError::InvalidData("proxy encoder emitted an extra packet".into())
            })?;
            if packet.pts() != Some(pts) || packet.dts().is_some_and(|ts| ts != pts) {
                return Err(VideoError::InvalidData(format!(
                    "proxy encoder reordered picture {pts}: {:?}/{:?}",
                    packet.pts(),
                    packet.dts()
                )));
            }
            let data = packet.data().unwrap_or_default();
            #[cfg(windows)]
            let stamped;
            #[cfg(windows)]
            let data = if let Some(tags) = self.proxy_tags {
                stamped = crate::platform::windows::mf::stamp_proxy_header(data, tags)?;
                stamped.as_slice()
            } else {
                data
            };
            if let Some(check) = &mut self.hap {
                check.packet(data, packet.is_key())?;
            } else {
                self.validator.packet(data, packet.is_key())?;
            }
            let at = Some(MediaTime::new(pts, self.time_base));
            self.session.write_packet(
                self.track,
                EncodedPacket {
                    stream_index: 0,
                    pts: at,
                    dts: at,
                    duration: (duration > 0).then(|| MediaTime::new(duration, self.time_base)),
                    is_sync: true,
                    data: data.to_vec(),
                    packetization: self.validator.packetization,
                },
            )?;
        }
    }
}

/// libswscale's frame API on every core: a 4K-to-1080p bicubic pass ran on
/// the encoding thread and held the whole pipeline back.
struct Scaler(*mut ffi::SwsContext);

// SAFETY: the context is used by one pipeline at a time and never shared.
unsafe impl Send for Scaler {}

impl Scaler {
    fn scale(
        &mut self,
        frame: &ffmpeg_next::frame::Video,
        (width, height): (u32, u32),
        format: Pixel,
    ) -> Result<ffmpeg_next::frame::Video> {
        let mut scaled = ffmpeg_next::frame::Video::empty();
        // SAFETY: both frames are live; the empty one gets its buffers from
        // the scaler. Same colour on both sides: swscale rescales YUV only.
        unsafe {
            let (source, target) = (frame.as_ptr(), scaled.as_mut_ptr());
            (*target).width = width as i32;
            (*target).height = height as i32;
            (*target).format = ffi::AVPixelFormat::from(format) as i32;
            copy_color(source, target);
            check_av(
                "sws_scale_frame",
                ffi::sws_scale_frame(self.0, target, source),
            )?;
        }
        Ok(scaled)
    }

    fn new() -> Result<Self> {
        // SAFETY: a fresh context; the fields are documented public options.
        unsafe {
            let context = ffi::sws_alloc_context();
            if context.is_null() {
                return Err(VideoError::BackendUnavailable(
                    "could not allocate a scaler".into(),
                ));
            }
            (*context).threads = 0;
            (*context).flags = ffi::SwsFlags::SWS_BICUBIC as u32;
            Ok(Self(context))
        }
    }
}

impl Drop for Scaler {
    fn drop(&mut self) {
        // SAFETY: this type owns the context; freeing nulls the pointer.
        unsafe { ffi::sws_free_context(&mut self.0) };
    }
}

/// Copy the colour fields of a picture as the integers libav stored. They
/// come from the bitstream, and loading a code the bindings' enums do not
/// name is undefined behaviour.
///
/// # Safety
///
/// Both frames are live.
unsafe fn copy_color(source: *const ffi::AVFrame, target: *mut ffi::AVFrame) {
    macro_rules! copy {
        ($($field:ident),+) => {
            // SAFETY: the caller's promise; a C enum is four bytes wide.
            unsafe {
                $((&raw mut (*target).$field)
                    .cast::<i32>()
                    .write((&raw const (*source).$field).cast::<i32>().read());)+
            }
        };
    }
    copy!(
        color_range,
        colorspace,
        color_primaries,
        color_trc,
        chroma_location
    );
}

/// The stream's colour as libav writes it: range, primaries, transfer, matrix.
/// The last three stay integers because a file can hold codes the bindings'
/// enums do not name. A range without a name is unspecified.
fn parameters_color(
    input: &Input,
    stream_index: u32,
) -> Result<(ffi::AVColorRange, u32, u32, u32)> {
    use ffi::AVColorRange::{AVCOL_RANGE_JPEG, AVCOL_RANGE_MPEG, AVCOL_RANGE_UNSPECIFIED};
    let stream = input
        .stream(stream_index as usize)
        .ok_or_else(|| VideoError::InvalidData(format!("no stream {stream_index}")))?;
    // SAFETY: `codecpar` lives as long as the open input, and its C enums are
    // four bytes wide.
    let (range, primaries, transfer, matrix) = unsafe {
        let raw = (*stream.as_ptr()).codecpar;
        (
            (&raw const (*raw).color_range).cast::<u32>().read(),
            (&raw const (*raw).color_primaries).cast::<u32>().read(),
            (&raw const (*raw).color_trc).cast::<u32>().read(),
            (&raw const (*raw).color_space).cast::<u32>().read(),
        )
    };
    let range = [AVCOL_RANGE_MPEG, AVCOL_RANGE_JPEG]
        .into_iter()
        .find(|&known| known as u32 == range)
        .unwrap_or(AVCOL_RANGE_UNSPECIFIED);
    Ok((range, primaries, transfer, matrix))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colour_codes_without_a_name_are_copied_as_integers() {
        let mut source = ffmpeg_next::frame::Video::empty();
        let mut target = ffmpeg_next::frame::Video::empty();
        // SAFETY: four-byte fields of two live frames.
        unsafe {
            let from = source.as_mut_ptr();
            (&raw mut (*from).color_range).cast::<i32>().write(196);
            (&raw mut (*from).colorspace).cast::<i32>().write(197);
            (&raw mut (*from).color_primaries).cast::<i32>().write(198);
            (&raw mut (*from).color_trc).cast::<i32>().write(199);
            (&raw mut (*from).chroma_location).cast::<i32>().write(200);
            let to = target.as_mut_ptr();
            copy_color(from, to);
            assert_eq!((&raw const (*to).color_range).cast::<i32>().read(), 196);
            assert_eq!((&raw const (*to).colorspace).cast::<i32>().read(), 197);
            assert_eq!((&raw const (*to).color_primaries).cast::<i32>().read(), 198);
            assert_eq!((&raw const (*to).color_trc).cast::<i32>().read(), 199);
            assert_eq!((&raw const (*to).chroma_location).cast::<i32>().read(), 200);
        }
    }

    #[test]
    fn a_stream_keeps_colour_codes_without_a_name() {
        init().unwrap();
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/generated/h264-gop4.mp4");
        let input = Input::path(&path).unwrap();
        for (code, range) in [
            (1, ffi::AVColorRange::AVCOL_RANGE_MPEG),
            (2, ffi::AVColorRange::AVCOL_RANGE_JPEG),
            (200, ffi::AVColorRange::AVCOL_RANGE_UNSPECIFIED),
        ] {
            // SAFETY: four-byte fields of the open input's own parameters.
            unsafe {
                let raw = (*input.stream(0).unwrap().as_ptr()).codecpar;
                (&raw mut (*raw).color_range).cast::<u32>().write(code);
                (&raw mut (*raw).color_primaries).cast::<u32>().write(code);
                (&raw mut (*raw).color_trc).cast::<u32>().write(code);
                (&raw mut (*raw).color_space).cast::<u32>().write(code);
            }
            assert_eq!(
                parameters_color(&input, 0).unwrap(),
                (range, code, code, code)
            );
        }
    }

    #[test]
    fn a_gpu_thumbnail_never_requires_a_full_size_readback() {
        assert_eq!(reduced_thumb_extent((144, 144), (144, 144)), (142, 142));
        assert_eq!(reduced_thumb_extent((160, 192), (160, 192)), (158, 190));
        assert_eq!(reduced_thumb_extent((3840, 2160), (192, 108)), (192, 108));
    }

    #[test]
    fn the_short_edge_is_capped_never_raised_and_both_sides_stay_even() {
        assert_eq!(proxy_extent(3840, 2160, 1080), (1920, 1080));
        assert_eq!(proxy_extent(2160, 3840, 1080), (1080, 1920));
        assert_eq!(proxy_extent(1280, 720, 1080), (1280, 720));
        assert_eq!(proxy_extent(1921, 1081, 1080), (1920, 1080));
        assert_eq!(proxy_extent(4096, 1716, 1080), (2578, 1080));
    }
}
