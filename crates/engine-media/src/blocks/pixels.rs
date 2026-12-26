//! Software fallback for thumbnails and devices without BC textures.
//! Work in 4×4 tiles and skip tiles outside a thumbnail's sample locations.
use super::{BlockFormat::*, BlockFrame, BlockPlane};
use crate::{CpuFrame, CpuPixelFormat, Result, TransferCharacteristic, VideoError};
use rayon::prelude::*;

impl BlockPlane {
    fn block(&self, x: u32, y: u32) -> &[u8] {
        let step = self.format.bytes_per_block();
        let first = (y * self.row_bytes() + x * step) as usize;
        &self.data[first..first + step as usize]
    }
}

impl BlockFrame {
    /// Convert a compressed texture in ordinary memory to straight BGRA8.
    pub fn to_bgra8(&self, width: u32, height: u32) -> Result<CpuFrame> {
        let first = &self.buffers[0];
        if self.width == 0
            || self.width > first.width
            || self.height == 0
            || self.height > first.height
            || !(1..=16384).contains(&width)
            || !(1..=16384).contains(&height)
        {
            return Err(VideoError::InvalidData(
                "invalid compressed image extent".into(),
            ));
        }
        let stride = width as usize * 4;
        let mut pixels = vec![0u8; stride * height as usize];
        let sample = |i: u32, input: u32, output: u32| ((2 * i + 1) * input) / (2 * output);
        pixels
            .par_chunks_mut(stride * 4)
            .enumerate()
            .for_each(|(band, rows)| {
                let mut tile = [[0u8; 4]; 16];
                let mut last = None;
                for (x, column) in (0..width).enumerate() {
                    let sx = sample(column, self.width, width);
                    for (y, row) in rows.chunks_exact_mut(stride).enumerate() {
                        let sy = sample((4 * band + y) as u32, self.height, height);
                        let block = (sx / 4, sy / 4);
                        if last != Some(block) {
                            tile = self.tile(block.0, block.1);
                            last = Some(block);
                        }
                        row[x * 4..x * 4 + 4]
                            .copy_from_slice(&tile[((sy % 4) * 4 + sx % 4) as usize]);
                    }
                }
            });
        CpuFrame::new(width, height, stride, CpuPixelFormat::Bgra8, pixels)
    }

    fn tile(&self, x: u32, y: u32) -> [[u8; 4]; 16] {
        let [plane, extra] = self.buffers.as_ref();
        let source = plane.block(x, y);
        let mut pixels = [[0u8; 4]; 16];
        let raw = pixels.as_flattened_mut();
        match plane.format {
            Bc1 => bcdec_rs::bc1(source, raw, 16),
            Bc3 if self.dxv.is_some() => return dxv_rgba(source),
            Bc3 | Bc3YCoCg => bcdec_rs::bc3(source, raw, 16),
            Bc7 => bcdec_rs::bc7(source, raw, 16),
            Bc6hUnsigned | Bc6hSigned => {
                let mut hdr = [0f32; 48];
                bcdec_rs::bc6h_float(source, &mut hdr, 12, plane.format == Bc6hSigned);
                for (out, signal) in pixels.iter_mut().zip(hdr.as_chunks::<3>().0) {
                    let [r, g, b] = signal.map(|s| {
                        let code = if self.color.transfer == TransferCharacteristic::Linear {
                            if s <= 0.0031308 {
                                12.92 * s
                            } else {
                                1.055 * s.powf(1. / 2.4) - 0.055
                            }
                        } else {
                            s
                        };
                        (code * 255.).round() as u8
                    });
                    *out = [b, g, r, 255];
                }
                return pixels;
            }
            Bc4 | Bc5 => {
                let y_data = bc4_floor(source);
                if extra.data.is_empty() {
                    return y_data.map(|v| [v, v, v, 255]);
                }
                let alpha = if plane.format == Bc5 {
                    bc4_floor(&source[8..])
                } else {
                    [255u8; 16]
                };
                let chroma = extra.block(x / 2, y / 2);
                let co_data = bc4_floor(chroma);
                let cg_data = bc4_floor(&chroma[8..]);
                for i in 0..16 {
                    let sample =
                        (2 * (y % 2) as usize + i / 8) * 4 + 2 * (x % 2) as usize + i % 4 / 2;
                    let co = i32::from(co_data[sample]) - 128;
                    let cg = i32::from(cg_data[sample]) - 128;
                    let l = i32::from(y_data[i]);
                    let a = alpha[i];
                    let [b, g, r] =
                        [l - cg - co, l + cg, l - cg + co].map(|code| straight(code, a));
                    pixels[i] = [b, g, r, a];
                }
                return pixels;
            }
        }
        let mut alpha = [255u8; 16];
        if !extra.data.is_empty() {
            bcdec_rs::bc4(extra.block(x, y), &mut alpha, 4, false);
        }
        for (pixel, opacity) in pixels.iter_mut().zip(alpha) {
            let [r, g, b, a] = *pixel;
            *pixel = match plane.format {
                Bc1 => [b, g, r, 255],
                Bc3YCoCg => {
                    let scale = f32::from(b) / 8. + 1.;
                    let co = (f32::from(r) - 128.) / scale;
                    let cg = (f32::from(g) - 128.) / scale;
                    let y = f32::from(a);
                    [
                        (y - co - cg).round() as u8,
                        (y + cg).round() as u8,
                        (y + co - cg).round() as u8,
                        opacity,
                    ]
                }
                _ => [b, g, r, a],
            };
        }
        pixels
    }
}

fn straight(value: i32, alpha: u8) -> u8 {
    match i32::from(alpha) {
        0 => 0,
        a => ((value * 255 + a / 2) / a).clamp(0, 255) as u8,
    }
}

// DXV stores associated RGB. A one-code difference *before* undoing that
// association can change a component by 255 at alpha 1. Match the software
// path's floor interpolation for BC4 and RGB565, even on low-opacity rows.
fn bc4_floor(block: &[u8]) -> [u8; 16] {
    let a = u16::from(block[0]);
    let b = u16::from(block[1]);
    let steps = if a > b { 7 } else { 5 };
    let mut palette = [block[0], block[1], 0, 0, 0, 0, 0, 255];
    for t in 1..steps {
        palette[t as usize + 1] = (((steps - t) * a + t * b) / steps) as u8;
    }
    let bits = u64::from_le_bytes(block[..8].try_into().unwrap()) >> 16;
    std::array::from_fn(|i| palette[(bits >> (3 * i)) as usize & 7])
}

fn dxv_rgba(block: &[u8]) -> [[u8; 4]; 16] {
    let alpha = bc4_floor(block);
    let rgb565 = |i| {
        let code = u16::from_le_bytes([block[i], block[i + 1]]);
        [(code & 31, 31), ((code >> 5) & 63, 63), (code >> 11, 31)]
            .map(|(v, n)| (v * 255 + n / 2) / n)
    };
    let a = rgb565(8);
    let b = rgb565(10);
    let bits = u32::from_le_bytes(block[12..16].try_into().unwrap());
    std::array::from_fn(|i| {
        let weight = [0, 3, 1, 2][(bits >> (2 * i)) as usize & 3];
        let opacity = u16::from(alpha[i]);
        let [blue, green, red] = [0, 1, 2].map(|c| {
            let code = ((3 - weight) * a[c] + weight * b[c]) / 3;
            (code * 255).checked_div(opacity).unwrap_or(code).min(255) as u8
        });
        [blue, green, red, alpha[i]]
    })
}
