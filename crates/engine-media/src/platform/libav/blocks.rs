//! Each selected sample is one picture. Hold the demux packet while
//! decompressing so a compressed UHD frame never needs an extra copy.
mod dxv;
pub(super) mod hap;
use super::{input::Input, probe};
use crate::{
    BlockBuffers, BlockFrame, Codec, ColorInfo, DecodeOptions, DecodeOutput, DecodeSession,
    DxvFormat, FrameBuffer, HapFormat, MediaTime, Result, TimeBase, TransferCharacteristic,
    VideoError, VideoFrame,
    blocks::{Layout, Plane, Pool},
};
use async_trait::async_trait;
use std::time::Instant;

pub(super) struct BlockDecoder {
    input: Input,
    index: usize,
    format: Format,
    color: ColorInfo,
    extent: (u32, u32),
    time_base: TimeBase,
    pool: Pool,
    reader: hap::Reader,
    layout: Layout,
    first: Option<VideoFrame>,
    target: Option<i64>,
    options: DecodeOptions,
}
#[derive(Clone, Copy, Debug)]
enum Format {
    Hap(HapFormat),
    Dxv(DxvFormat),
}

impl std::fmt::Debug for BlockDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BlockDecoder")
            .field("format", &self.format)
            .field("extent", &self.extent)
            .finish_non_exhaustive()
    }
}

impl BlockDecoder {
    pub(super) fn open(
        mut input: Input,
        index: u32,
        options: DecodeOptions,
    ) -> Result<Box<dyn DecodeSession>> {
        let info = probe::describe(&mut input)?;
        input.check()?;
        let stream = info
            .stream(index)
            .ok_or_else(|| VideoError::InvalidData("missing texture stream".into()))?;
        let mut color = stream.color;
        let format = match (&stream.codec, stream.dxv) {
            (Codec::Hap(hap), _) => {
                if *hap == HapFormat::Hdr && color.transfer == TransferCharacteristic::Unspecified {
                    color.transfer = TransferCharacteristic::Linear;
                }
                if !matches!(
                    options.output,
                    DecodeOutput::Blocks | DecodeOutput::Native | DecodeOutput::CpuBgra8
                ) {
                    return Err(VideoError::UnsupportedCodec(
                        "Hap supports compressed blocks or CPU RGB".into(),
                    ));
                }
                Format::Hap(*hap)
            }
            (_, Some(dxv)) => Format::Dxv(dxv),
            _ => {
                return Err(VideoError::UnsupportedCodec(format!(
                    "no block layout for {:?}",
                    stream.codec
                )));
            }
        };
        let extent = stream
            .width
            .zip(stream.height)
            .filter(|&(w, h)| (1..=16384).contains(&w) && (1..=16384).contains(&h))
            .ok_or_else(|| VideoError::InvalidData("invalid block picture dimensions".into()))?;
        let mut session = Self {
            input: input.reopen()?,
            index: index as usize,
            format,
            color,
            extent,
            time_base: stream.time_base,
            pool: Pool::default(),
            reader: hap::Reader::default(),
            layout: [Plane::absent(); 2],
            first: None,
            target: None,
            options,
        };
        session.first = Some(
            session
                .next(None)?
                .ok_or_else(|| VideoError::InvalidData("no visible compressed picture".into()))?,
        );
        Ok(Box::new(session))
    }

    fn next(&mut self, external: Option<&mut BlockBuffers>) -> Result<Option<VideoFrame>> {
        // read_packet validates the source on fresh reads. The first
        // frame was already decoded by open and needs the same guarantee.
        if self.first.is_some() {
            self.input.check()?;
        }
        let frame = self.read_frame(external)?;
        self.input.check()?;
        Ok(frame)
    }

    fn read_frame(&mut self, external: Option<&mut BlockBuffers>) -> Result<Option<VideoFrame>> {
        if let Some(first) = self.first.as_ref() {
            if let Some(buffers) = external {
                let FrameBuffer::Blocks(blocks) = &first.buffer else {
                    return Err(VideoError::InvalidData("expected block output".into()));
                };
                for (dst, plane) in buffers
                    .prepare(&self.layout)?
                    .into_iter()
                    .zip(blocks.buffers.iter())
                {
                    dst.copy_from_slice(plane.bytes());
                }
                let mut frame = first.clone();
                frame.buffer = FrameBuffer::Blocks(BlockFrame {
                    buffers: BlockFrame::storage(buffers),
                    ..blocks.clone()
                });
                self.first = None;
                return Ok(Some(frame));
            }
            return Ok(self.first.take());
        }
        let at = Instant::now();
        let (packet, pts) = loop {
            let Some(packet) = self.input.read_packet(self.index)? else {
                return Ok(None);
            };
            if super::packets::discarded(&packet) {
                continue;
            }
            let pts = packet
                .pts()
                .ok_or_else(|| VideoError::InvalidData("missing texture timestamp".into()))?;
            if self.target.is_none_or(|t| pts >= t) {
                break (packet, pts);
            }
        };
        self.target = None;
        let read_time = at.elapsed();
        let start = Instant::now();
        let bytes = packet
            .data()
            .ok_or_else(|| VideoError::InvalidData("empty texture packet".into()))?;
        let (storage, dxv, layout) = match self.format {
            Format::Hap(format) => {
                let parsed = self.reader.parse(format, self.extent, bytes)?;
                let slot = match external {
                    Some(slot) => slot,
                    None => self.pool.take(&parsed.layout)?,
                };
                parsed.unpack(slot.prepare(&parsed.layout)?)?;
                (BlockFrame::storage(slot), None, parsed.layout)
            }
            Format::Dxv(format) => {
                let layout = dxv::layout(format, self.extent);
                let slot = match external {
                    Some(slot) => slot,
                    None => self.pool.take(&layout)?,
                };
                dxv::read(bytes, format, self.extent, slot.prepare(&layout)?)?;
                (BlockFrame::storage(slot), Some(format), layout)
            }
        };
        self.layout = layout;
        let (width, height) = self.extent;
        let blocks = BlockFrame {
            width,
            height,
            dxv,
            color: self.color,
            buffers: storage,
            read_time,
            unpack_time: start.elapsed(),
        };
        let (width, height) = self.options.output_size.unwrap_or(self.extent);
        let buffer = if self.options.output == DecodeOutput::Blocks {
            FrameBuffer::Blocks(blocks)
        } else {
            FrameBuffer::Cpu(blocks.to_bgra8(width, height)?)
        };
        Ok(Some(VideoFrame {
            width,
            height,
            pts: MediaTime::new(pts, self.time_base),
            duration: (packet.duration() > 0)
                .then(|| MediaTime::new(packet.duration(), self.time_base)),
            color: self.color,
            buffer,
        }))
    }
}

#[async_trait(?Send)]
impl DecodeSession for BlockDecoder {
    async fn seek_sync(&mut self, target: MediaTime) -> Result<()> {
        self.first = None;
        self.target = None;
        self.input
            .seek_video(self.index, target.rescale(self.time_base))
    }
    async fn seek(&mut self, target: MediaTime) -> Result<()> {
        self.seek_sync(target).await?;
        self.target = Some(target.first_tick_at_or_after(self.time_base).value);
        Ok(())
    }
    async fn decode_next(&mut self) -> Result<Option<VideoFrame>> {
        self.next(None)
    }
    async fn decode_next_into(&mut self, buffers: &mut BlockBuffers) -> Result<Option<VideoFrame>> {
        if self.options.output != DecodeOutput::Blocks || !buffers.available() {
            return Err(VideoError::InvalidData(
                "expected writable block buffers".into(),
            ));
        }
        // Open already validated one picture. Reject an incompatible
        // destination before consuming a packet or clearing the seek target.
        buffers.check_lengths(&self.layout)?;
        self.next(Some(buffers))
    }
}
