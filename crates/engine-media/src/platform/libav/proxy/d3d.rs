//! Windows HEVC intra proxies. Never download a decoded GPU frame.
//! Per-sample timestamps and durations remain in the original stream clock.
use super::{
    Input, ProxyPlan, ProxyReport, ProxyThumbs, Scaler, Thumbs, Validator, parameters_color,
    software_frames, thumb_extent, thumbnail,
};
use crate::{
    AdapterLuid, Codec, ColorInfo, DecodeAcceleration, DecodeOptions, DecodeOutput,
    EncoderSettings, FrameBuffer, MediaTime, MuxFormat, MuxSession, MuxSettings, MuxTrackId, Muxer,
    Result, StreamInfo, TimeBase, VideoError, VideoMuxTrack,
    platform::{
        libav::{LibavMuxer, LibavVideoIo},
        windows::{gpu::Device, mf},
    },
};
use ffmpeg_next::{ffi::AVColorRange, format::Pixel, frame::Video};
use std::{path::Path, sync::Arc};
use windows::Win32::Graphics::{Direct3D11::*, Dxgi::Common::*};

enum Decoder {
    Hardware(Box<dyn crate::DecodeSession>),
    Software(Input),
}

pub(super) async fn write(
    input: Input,
    stream: &StreamInfo,
    output: &Path,
    plan: ProxyPlan,
    adapter: AdapterLuid,
    thumbs: Option<ProxyThumbs<'_>>,
    progress: &mut dyn FnMut(f64) -> bool,
) -> Result<ProxyReport> {
    let extent = plan.codec.extent(
        stream.width.unwrap_or(0),
        stream.height.unwrap_or(0),
        plan.short_edge,
    );
    if extent.0.min(extent.1) < 144 {
        return Err(VideoError::UnsupportedCodec(
            "HEVC proxy needs YUV video of at least 144 pixels per side".into(),
        ));
    }
    let colors = parameters_color(&input, stream.index)?;
    let tags = [
        match colors.0 {
            AVColorRange::AVCOL_RANGE_JPEG => 1,
            AVColorRange::AVCOL_RANGE_MPEG => 0,
            _ => -1,
        },
        colors.1 as i32,
        colors.2 as i32,
        colors.3 as i32,
    ];
    let color = plan.codec.output_color(stream.color);
    let deep = color.bits_per_channel == Some(10);
    let clock = stream.time_base;
    let fps = stream
        .frame_rate
        .filter(|(n, d)| *n > 0 && *d > 0)
        .unwrap_or((30, 1));
    let nominal =
        MediaTime::new(i64::from(fps.1), TimeBase::new_unchecked(1, fps.0.into())).rescale(clock);
    let start = stream.start_time.map_or(0, |p| p.rescale(clock).value);
    let length = stream
        .duration
        .map(|d| d.rescale(clock).value)
        .filter(|&d| d > 0);
    let mut settings = EncoderSettings::new(Codec::Hevc, extent.0, extent.1, clock);
    settings.color = Some(color);
    settings.frame_rate = Some(fps);
    settings.allow_frame_reordering = false;
    settings.max_keyframe_interval = Some(1);
    let dev = Device::new(adapter)?;
    let encoder = mf::Encoder::open_surface(adapter, &dev, settings, 80, Some(tags))?;
    let mut pass = Pass {
        stream,
        extent,
        encoder,
        color,
        session: LibavMuxer.open(
            output,
            MuxSettings {
                format: MuxFormat::Mov,
                fast_start: false,
                movie_timescale: None,
            },
        )?,
        track: None,
        count: 0,
    };
    let mut thumbs = thumbs.map(|t| Thumbs {
        extent: thumb_extent(extent, t.edge),
        interval: t.interval.max(1e-3),
        take: t.take,
        next: 0.,
        start,
        color,
        scaler: None,
    });
    let mut advance = |pts: i64| {
        let done = length.map_or(0., |d| {
            (pts.saturating_sub(start) as f64 / d as f64).clamp(0., 1.)
        });
        if progress(done) {
            Ok(())
        } else {
            Err(VideoError::InvalidData("proxy cancelled".into()))
        }
    };
    let decoder = if plan.acceleration == DecodeAcceleration::Software
        || stream.field_order.is_interlaced()
    {
        Decoder::Software(input)
    } else {
        let reopen = input.reopener();
        match LibavVideoIo::open_input(
            input,
            stream.index,
            DecodeOptions {
                output: DecodeOutput::GpuPlanes,
                adapter: Some(adapter),
                ..Default::default()
            },
        ) {
            Ok(decoder) => Decoder::Hardware(decoder),
            Err(error @ (VideoError::UnsupportedCodec(_) | VideoError::BackendUnavailable(_))) => {
                // A lost device is not an unsupported source.
                dev.check()?;
                log::info!("Software decode for HEVC proxy: {error}");
                Decoder::Software(reopen()?)
            }
            Err(e) => return Err(e),
        }
    };
    match decoder {
        Decoder::Hardware(mut decoder) => {
            while let Some(frame) = decoder.decode_next().await? {
                let FrameBuffer::D3d11(picture) = frame.buffer else {
                    return Err(VideoError::InvalidData(
                        "D3D11 proxy lost hardware decoder".into(),
                    ));
                };
                let source_wide = picture.bit_depth() > 8;
                // Never mask precision lost in the decoder by promoting
                // an unexpected NV12 surface back to P010.
                let lost_depth =
                    !source_wide && stream.color.bits_per_channel.is_some_and(|b| b > 8);
                if !Arc::ptr_eq(&dev, &picture.0.dev) || lost_depth || (source_wide && !deep) {
                    return Err(VideoError::BackendUnavailable(
                        "proxy device or depth changed".into(),
                    ));
                }
                let pts = frame.pts.rescale(clock);
                let duration = frame
                    .duration
                    .map(|d| d.rescale(clock))
                    .filter(|d| d.value > 0)
                    .unwrap_or(nominal);
                if let Some(t) = &mut thumbs
                    && let Some(at) = t.due(pts.value, clock)
                {
                    let size =
                        super::reduced_thumb_extent((picture.width(), picture.height()), t.extent);
                    t.emit(at, mf::thumbnail(&picture, size, frame.color)?)?;
                }
                let promote = (deep && !source_wide).then_some(color.range);
                let surface = dev.scaler()?.pack(&picture, extent, promote)?;
                drop(picture);
                pass.push(surface, pts, duration).await?;
                advance(pts.value)?;
            }
        }
        Decoder::Software(input) => {
            // Decode an unsupported source exactly once (including bwdif),
            // then give the hardware encoder its own packed input texture.
            let mut scaler = Scaler::new()?;
            software_frames(input, stream.index, clock, async |frame| {
                let pts = frame.timestamp().or(frame.pts()).ok_or_else(|| {
                    VideoError::InvalidData("proxy picture missing timestamp".into())
                })?;
                // SAFETY: borrowed, live, decoded picture.
                let ticks = unsafe { (*frame.as_ptr()).duration };
                let duration = if ticks > 0 {
                    MediaTime::new(ticks, clock)
                } else {
                    nominal
                };
                let scaled = scaler.scale(frame, extent, plan.codec.format(deep))?;
                if let Some(t) = &mut thumbs
                    && let Some(at) = t.due(pts, clock)
                {
                    let image = thumbnail(&mut t.scaler, &scaled, t.extent, t.color)?;
                    t.emit(at, image)?;
                }
                let surface = upload(&dev, &scaled)?;
                pass.push(surface, MediaTime::new(pts, clock), duration)
                    .await?;
                advance(pts)
            })
            .await?;
        }
    }
    pass.encoder.finish().await?;
    pass.write()?;
    if pass.count == 0 {
        return Err(VideoError::InvalidData("empty HEVC proxy".into()));
    }
    pass.session.finalize()?;
    Ok(ProxyReport {
        width: extent.0,
        height: extent.1,
        pictures: pass.count,
        encoder: pass.encoder.family(),
        all_keyframes: true,
    })
}

struct Pass<'a> {
    stream: &'a StreamInfo,
    extent: (u32, u32),
    encoder: mf::Encoder,
    color: ColorInfo,
    session: Box<dyn MuxSession>,
    track: Option<(MuxTrackId, Validator)>,
    count: u64,
}

impl Pass<'_> {
    async fn push(
        &mut self,
        surface: ID3D11Texture2D,
        pts: MediaTime,
        duration: MediaTime,
    ) -> Result<()> {
        self.encoder
            .submit_surface(&surface, pts, Some(duration))
            .await?;
        self.write()
    }
    fn write(&mut self) -> Result<()> {
        for packet in self.encoder.packets() {
            let (track, validator) = match &self.track {
                Some(existing) => existing,
                None => {
                    let configuration = self
                        .encoder
                        .configuration()
                        .ok_or_else(|| VideoError::InvalidData("missing HEVC proxy header".into()))?
                        .clone();
                    let validator =
                        Validator::new(&configuration, self.color.bits_per_channel == Some(10))?;
                    let track = self.session.add_video_track(VideoMuxTrack {
                        display_matrix: self.stream.display_matrix,
                        configuration,
                        width: self.extent.0,
                        height: self.extent.1,
                        time_base: self.stream.time_base,
                        color: self.color,
                        duration: None,
                    })?;
                    self.track.insert((track, validator))
                }
            };
            validator.packet(&packet.data, packet.is_sync)?;
            self.session.write_packet(*track, packet)?;
            self.count += 1;
        }
        Ok(())
    }
}

fn upload(dev: &Device, frame: &Video) -> Result<ID3D11Texture2D> {
    dev.check()?;
    let wide = frame.format() == Pixel::P010LE;
    let pitch = frame.width() as usize * if wide { 2 } else { 1 };
    let mut pixels = Vec::with_capacity(pitch * frame.height() as usize * 3 / 2);
    if frame.planes() != 2 || (0..2).any(|i| frame.stride(i) < pitch) {
        return Err(VideoError::InvalidData(
            "invalid packed proxy planes".into(),
        ));
    }
    for plane in 0..2 {
        for row in frame
            .data(plane)
            .chunks_exact(frame.stride(plane))
            .take(frame.plane_height(plane) as usize)
        {
            pixels.extend_from_slice(&row[..pitch]);
        }
    }
    if pixels.len() != pitch * frame.height() as usize * 3 / 2 {
        return Err(VideoError::InvalidData("short proxy planes".into()));
    }
    let data = D3D11_SUBRESOURCE_DATA {
        pSysMem: pixels.as_ptr().cast(),
        SysMemPitch: pitch as u32,
        SysMemSlicePitch: pixels.len() as u32,
    };
    let mut texture = None;
    // SAFETY: CreateTexture2D copies both initialized planes before return.
    unsafe {
        dev.dev.CreateTexture2D(
            &D3D11_TEXTURE2D_DESC {
                Width: frame.width(),
                Height: frame.height(),
                MipLevels: 1,
                ArraySize: 1,
                Format: if wide {
                    DXGI_FORMAT_P010
                } else {
                    DXGI_FORMAT_NV12
                },
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                BindFlags: (D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET).0 as u32,
                ..Default::default()
            },
            Some(&data),
            Some(&mut texture),
        )?;
    }
    texture.ok_or_else(|| VideoError::BackendUnavailable("no proxy upload surface".into()))
}
