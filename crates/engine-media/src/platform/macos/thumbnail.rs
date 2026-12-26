//! Transfer the original signal, then pack only the thumbnail's visible rows.
use crate::{
    MacPixelBuffer, Result, VideoError, YcbcrFrame,
    hdr::{Picture, Plane},
};
use objc2_core_video::{
    CVPixelBuffer, CVPixelBufferGetBaseAddressOfPlane, CVPixelBufferGetBytesPerRowOfPlane,
    CVPixelBufferGetHeight, CVPixelBufferGetHeightOfPlane, CVPixelBufferGetPixelFormatType,
    CVPixelBufferGetPlaneCount, CVPixelBufferGetWidth, CVPixelBufferGetWidthOfPlane,
    CVPixelBufferLockBaseAddress, CVPixelBufferLockFlags, CVPixelBufferUnlockBaseAddress,
};

struct ReadLock<'a>(&'a CVPixelBuffer);

impl Drop for ReadLock<'_> {
    fn drop(&mut self) {
        // SAFETY: the only constructor follows a successful read lock.
        unsafe { CVPixelBufferUnlockBaseAddress(self.0, CVPixelBufferLockFlags::ReadOnly) };
    }
}

impl ReadLock<'_> {
    fn plane(
        &self,
        index: usize,
        step: usize,
        shift: u32,
        subsampling: (u32, u32),
    ) -> Result<Plane<'_>> {
        let stride = CVPixelBufferGetBytesPerRowOfPlane(self.0, index);
        let height = CVPixelBufferGetHeightOfPlane(self.0, index);
        let width = CVPixelBufferGetWidthOfPlane(self.0, index);
        let base = CVPixelBufferGetBaseAddressOfPlane(self.0, index).cast::<u8>();
        let length = stride
            .checked_mul(height)
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| VideoError::InvalidData("thumbnail plane size overflow".into()))?;
        if base.is_null() || length == 0 || stride < width.saturating_mul(step) {
            return Err(VideoError::InvalidData("invalid thumbnail plane".into()));
        }
        // SAFETY: the locked pixel buffer exposes height rows of stride bytes
        // in each plane. The returned view borrows the lock.
        let data = unsafe { std::slice::from_raw_parts(base, length) };
        Ok(Plane {
            data,
            stride,
            step,
            offset: 0,
            shift,
            subsampling,
        })
    }
}

/// Bit depth and vertical chroma shift of the bi-planar layouts whose planes
/// a thumbnail reads. A buffer in any other layout, such as a compressed or
/// 4:4:4 one, also has two planes and takes the BGRA transfer.
pub(crate) fn plane_layout(format: u32) -> Option<(u32, u32)> {
    match &format.to_be_bytes() {
        b"420v" | b"420f" => Some((8, 1)),
        b"x420" | b"xf20" => Some((10, 1)),
        b"422v" | b"422f" => Some((8, 0)),
        b"x422" | b"xf22" => Some((10, 0)),
        _ => None,
    }
}

impl MacPixelBuffer {
    /// Downsample a GPU picture as Y'CbCr. Only the resulting planes are
    /// mapped. Pass the source frame's ColorInfo to YcbcrFrame::to_rgb24.
    pub async fn scaled_planes(&self, width: u32, height: u32) -> Result<YcbcrFrame> {
        self.thumbnail_planes(width, height)
    }

    pub(crate) fn thumbnail_planes(&self, width: u32, height: u32) -> Result<YcbcrFrame> {
        let source = self.as_cv_pixel_buffer();
        let extent = (
            CVPixelBufferGetWidth(source),
            CVPixelBufferGetHeight(source),
        );
        if width == 0
            || height == 0
            || width as usize > extent.0
            || height as usize > extent.1
            || (width as usize, height as usize) == extent
        {
            return Err(VideoError::InvalidData("invalid thumbnail extent".into()));
        }
        let format = CVPixelBufferGetPixelFormatType(source);
        let (depth, vertical) = plane_layout(format).ok_or_else(|| {
            VideoError::UnsupportedCodec("thumbnail needs GPU Y'CbCr planes".into())
        })?;
        let reduced = super::transfer_scaled(source, width, height, format)?;
        if CVPixelBufferGetPlaneCount(&reduced) != 2 {
            return Err(VideoError::InvalidData(
                "expected two thumbnail planes".into(),
            ));
        }
        // SAFETY: transfer completed and the destination remains retained
        // until the guard has released its read lock.
        super::check_status("CVPixelBufferLockBaseAddress", unsafe {
            CVPixelBufferLockBaseAddress(&reduced, CVPixelBufferLockFlags::ReadOnly)
        })?;
        let locked = ReadLock(&reduced);
        let (bytes, shift) = if depth == 8 { (1, 0) } else { (2, 6) };
        let y = locked.plane(0, bytes, shift, (0, 0))?;
        let cb = locked.plane(1, 2 * bytes, shift, (1, vertical))?;
        let cr = Plane {
            offset: bytes,
            ..cb
        };
        YcbcrFrame::pack(&Picture {
            width,
            height,
            depth,
            planes: [y, cb, cr],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::plane_layout;

    #[test]
    fn only_plain_two_plane_layouts_take_the_plane_thumbnail() {
        for (code, layout) in [
            (b"420v", (8, 1)),
            (b"420f", (8, 1)),
            (b"x420", (10, 1)),
            (b"xf20", (10, 1)),
            (b"422v", (8, 0)),
            (b"422f", (8, 0)),
            (b"x422", (10, 0)),
            (b"xf22", (10, 0)),
        ] {
            assert_eq!(plane_layout(u32::from_be_bytes(*code)), Some(layout));
        }
        // Two planes as well: 4:4:4, VideoToolbox's compressed layouts, BGRA.
        for code in [b"444v", b"x444", b"&8v0", b"&xv0", b"BGRA"] {
            assert_eq!(plane_layout(u32::from_be_bytes(*code)), None);
        }
    }
}
