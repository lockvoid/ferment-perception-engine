//! Hap editing proxies have the same straight, SDR RGB pixels as the
//! ordinary CPU preview. Validate the compressed textures before muxing.
use super::super::{LibavVideoIo, blocks::hap::Reader};
use super::{Input, Pipeline, ProxyCodec, Source};
use crate::{
    Codec, DecodeAcceleration, DecodeOptions, DecodeOutput, DecodeSession, FrameBuffer, HapFormat,
    Result, StreamInfo, VideoError, blocks::Pool,
};
use ffmpeg_next::{format::Pixel, frame::Video};

pub(super) fn open(
    input: Input,
    stream: &StreamInfo,
    codec: ProxyCodec,
    extent: (u32, u32),
) -> Result<Source> {
    if matches!(stream.codec, Codec::Hap(_))
        || stream.color.bits_per_channel == Some(32)
        || ((stream.has_alpha || stream.is_rgb) && crate::hdr::is_hdr(stream.color.transfer))
    {
        return Err(VideoError::UnsupportedCodec(
            "no Hap proxy for this source".into(),
        ));
    }
    if (codec == ProxyCodec::HapAlpha) != stream.has_alpha {
        return Err(VideoError::InvalidData(
            "proxy alpha does not match source".into(),
        ));
    }
    let options = DecodeOptions {
        output_size: Some(extent),
        acceleration: DecodeAcceleration::Software,
        output: DecodeOutput::CpuBgra8,
        adapter: None,
    };
    Ok(Source::Pixels(LibavVideoIo::open_input(
        input,
        stream.index,
        options,
    )?))
}

impl Pipeline<'_> {
    pub(super) async fn pixels(
        &mut self,
        mut decoder: Box<dyn DecodeSession>,
        progress: &mut dyn FnMut(Option<i64>) -> Result<()>,
    ) -> Result<()> {
        while let Some(frame) = decoder.decode_next().await? {
            let pts = frame.pts.rescale(self.time_base).value;
            let duration = frame
                .duration
                .map_or(0, |time| time.rescale(self.time_base).value);
            let FrameBuffer::Cpu(cpu) = frame.buffer else {
                return Err(VideoError::InvalidData("expected BGRA proxy source".into()));
            };
            if (cpu.width, cpu.height) != self.extent || cpu.format != crate::CpuPixelFormat::Bgra8
            {
                return Err(VideoError::InvalidData(
                    "invalid proxy source geometry".into(),
                ));
            }
            if let Some(thumbs) = &mut self.thumbs
                && let Some(seconds) = thumbs.due(pts, self.time_base)
            {
                thumbs.emit(
                    seconds,
                    cpu.scaled_to(thumbs.extent.0, thumbs.extent.1)?.to_rgb24(),
                )?;
            }
            let mut video = Video::new(Pixel::RGBA, cpu.width, cpu.height);
            let row = cpu.width as usize * 4;
            if video.planes() == 0 || video.stride(0) < row {
                return Err(VideoError::BackendUnavailable(
                    "Hap encoder input allocation failed".into(),
                ));
            }
            let stride = video.stride(0);
            for (source, target) in cpu
                .data
                .chunks(cpu.stride)
                .zip(video.data_mut(0).chunks_mut(stride))
            {
                for ([b, g, r, a], out) in source[..row]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(target[..row].as_chunks_mut::<4>().0)
                {
                    *out = [*r, *g, *b, *a];
                }
            }
            self.send(video, pts, duration)?;
            progress(Some(pts))?;
        }
        Ok(())
    }
}

pub(super) struct Check {
    format: HapFormat,
    extent: (u32, u32),
    reader: Reader,
    pool: Pool,
}
impl Check {
    pub fn new(codec: ProxyCodec, extent: (u32, u32)) -> Option<Self> {
        let Codec::Hap(format) = codec.video_codec() else {
            return None;
        };
        Some(Self {
            format,
            extent,
            reader: Reader::default(),
            pool: Pool::default(),
        })
    }
    pub fn packet(&mut self, bytes: &[u8], key: bool) -> Result<()> {
        if !key {
            return Err(VideoError::InvalidData("non-sync Hap sample".into()));
        }
        let parsed = self.reader.parse(self.format, self.extent, bytes)?;
        let slot = self.pool.take(&parsed.layout)?;
        parsed.unpack(slot.prepare(&parsed.layout)?)
    }
}
