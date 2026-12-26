//! Block-compressed pictures in ordinary, readable memory.
//! The display owns the upload and chooses how to align each row.
use crate::{ColorInfo, DxvFormat, Result, VideoError};
use std::{sync::Arc, time::Duration};

mod pixels;

/// Each format stores a 4×4 tile in one block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockFormat {
    Bc1,
    Bc3,
    Bc3YCoCg,
    Bc4,
    Bc5,
    Bc7,
    Bc6hUnsigned,
    Bc6hSigned,
}

impl BlockFormat {
    pub fn bytes_per_block(self) -> u32 {
        match self {
            Self::Bc1 | Self::Bc4 => 8,
            _ => 16,
        }
    }
}

/// A single, tightly packed texture. Width and height are in texels,
/// including the padding needed for partial edge blocks.
#[derive(Debug)]
pub struct BlockPlane {
    pub format: BlockFormat,
    pub width: u32,
    pub height: u32,
    data: Vec<u8>,
}

impl BlockPlane {
    pub fn bytes(&self) -> &[u8] {
        &self.data
    }
    pub fn row_bytes(&self) -> u32 {
        self.width / 4 * self.format.bytes_per_block()
    }
    fn empty(data: Vec<u8>) -> Self {
        Self {
            format: BlockFormat::Bc1,
            width: 0,
            height: 0,
            data,
        }
    }
}

/// Reusable storage for [crate::DecodeSession::decode_next_into]. Only the
/// last outstanding frame (including clones) can release the borrow.
#[derive(Debug)]
pub struct BlockBuffers(Arc<[BlockPlane; 2]>);
impl BlockBuffers {
    /// Supply exact packed lengths. Use an empty vector for an absent plane.
    pub fn new(primary: Vec<u8>, secondary: Vec<u8>) -> Self {
        Self(Arc::new([
            BlockPlane::empty(primary),
            BlockPlane::empty(secondary),
        ]))
    }
    pub fn available(&self) -> bool {
        Arc::strong_count(&self.0) == 1
    }
    pub(crate) fn check_lengths(&self, layout: &Layout) -> Result<()> {
        if self
            .0
            .iter()
            .zip(layout)
            .any(|(p, spec)| p.data.len() != spec.length())
        {
            return Err(VideoError::InvalidData("wrong block buffer length".into()));
        }
        Ok(())
    }

    pub(crate) fn prepare(&mut self, layout: &Layout) -> Result<[&mut [u8]; 2]> {
        self.check_lengths(layout)?;
        let planes = Arc::get_mut(&mut self.0)
            .ok_or_else(|| VideoError::InvalidData("block buffers are in use".into()))?;
        for (plane, spec) in planes.iter_mut().zip(layout) {
            plane.format = spec.format;
            plane.width = spec.width;
            plane.height = spec.height;
        }
        let [a, b] = planes;
        Ok([a.data.as_mut_slice(), b.data.as_mut_slice()])
    }
}

/// A compressed picture, cropped to its visible extent. The stream's
/// transfer tags remain available even for a floating-point BC6H picture.
#[derive(Debug, Clone)]
pub struct BlockFrame {
    pub width: u32,
    pub height: u32,
    pub color: ColorInfo,
    pub dxv: Option<DxvFormat>,
    pub read_time: Duration,
    pub unpack_time: Duration,
    pub(crate) buffers: Arc<[BlockPlane; 2]>,
}

impl BlockFrame {
    pub fn planes(&self) -> &[BlockPlane] {
        if self.buffers[1].data.is_empty() {
            &self.buffers[..1]
        } else {
            &self.buffers[..]
        }
    }
    pub(crate) fn storage(buffers: &BlockBuffers) -> Arc<[BlockPlane; 2]> {
        buffers.0.clone()
    }
}

/// Dimension arithmetic stays bounded for a 16K texture and for a 32-bit host.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Plane {
    pub format: BlockFormat,
    pub width: u32,
    pub height: u32,
}
pub(crate) type Layout = [Plane; 2];

impl Plane {
    pub fn new(format: BlockFormat, width: u32, height: u32) -> Self {
        Self {
            format,
            width: width.next_multiple_of(4),
            height: height.next_multiple_of(4),
        }
    }
    pub fn absent() -> Self {
        Self::new(BlockFormat::Bc1, 0, 0)
    }
    pub fn length(self) -> usize {
        (self.width / 4 * (self.height / 4) * self.format.bytes_per_block()) as usize
    }
}

#[derive(Debug, Default)]
pub(crate) struct Pool(Vec<BlockBuffers>);
impl Pool {
    pub fn take(&mut self, layout: &Layout) -> Result<&mut BlockBuffers> {
        if let Some(index) = self.0.iter().position(BlockBuffers::available) {
            return Ok(&mut self.0[index]);
        }
        // Keep only slots for the visible head and its lookahead. A frame
        // still in use keeps its own allocation alive if the pool evicts it.
        if self.0.len() >= 9 {
            self.0.remove(0);
        }
        fn allocate(bytes: usize) -> Result<Vec<u8>> {
            let mut data = Vec::new();
            data.try_reserve_exact(bytes)
                .map_err(|_| VideoError::InvalidData("block allocation too large".into()))?;
            data.resize(bytes, 0);
            Ok(data)
        }
        self.0.push(BlockBuffers::new(
            allocate(layout[0].length())?,
            allocate(layout[1].length())?,
        ));
        Ok(self.0.last_mut().unwrap())
    }
}
