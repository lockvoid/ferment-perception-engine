//! DXV high quality stores full-range YCgCo (H.273 matrix 8). DXV normal
//! quality already arrives from libavcodec as straight RGBA.
use ffmpeg_next::{format::Pixel, frame::Video};

use crate::{Result, VideoError};

pub(super) fn convert(frame: &Video) -> Result<Video> {
    let alpha = match frame.format() {
        Pixel::YUV420P => false,
        Pixel::YUVA420P => true,
        other => return Err(VideoError::UnsupportedCodec(format!("dxv: {other:?}"))),
    };
    let w = frame.width() as usize;
    let h = frame.height() as usize;
    let invalid = || VideoError::InvalidData("dxv: short YCgCo plane".into());
    let row = |plane, y: usize, width| {
        let start = y.checked_mul(frame.stride(plane)).ok_or_else(invalid)?;
        frame
            .data(plane)
            .get(start..)
            .and_then(|bytes| bytes.get(..width))
            .ok_or_else(invalid)
    };
    let mut result = Video::new(Pixel::BGRA, frame.width(), frame.height());
    if result.planes() == 0 || result.stride(0) < w * 4 {
        return Err(VideoError::BackendUnavailable(
            "dxv: could not allocate RGB picture".into(),
        ));
    }
    let stride = result.stride(0);
    for (y, dst) in result
        .data_mut(0)
        .chunks_exact_mut(stride)
        .take(h)
        .enumerate()
    {
        let luma = row(0, y, w)?;
        let cg = row(1, y / 2, w.div_ceil(2))?;
        let co = row(2, y / 2, w.div_ceil(2))?;
        let alpha = alpha.then(|| row(3, y, w)).transpose()?;
        for (x, pixel) in dst[..w * 4].as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let l = i32::from(luma[x]);
            let g = i32::from(cg[x / 2]) - 128;
            let o = i32::from(co[x / 2]) - 128;
            let a = alpha.map_or(255, |plane| plane[x]);
            // The file carries no association flag. Follow Resolume's
            // default and undo premultiplication on YG10 only.
            let straight = |v: i32| match i32::from(a) {
                0 => 0,
                a => ((v * 255 + a / 2) / a).clamp(0, 255) as u8,
            };
            pixel.copy_from_slice(&[straight(l - g - o), straight(l + g), straight(l - g + o), a]);
        }
    }
    Ok(result)
}
