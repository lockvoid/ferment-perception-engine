//! Safe reader for the Vidvox Hap section and chunk tables.
//! https://github.com/Vidvox/hap/blob/master/documentation/HapVideoDRAFT.md
#![forbid(unsafe_code)]
use crate::{
    BlockFormat, HapFormat, Result, VideoError,
    blocks::{Layout, Plane},
};
use snap::raw::{Decoder, decompress_len};

fn invalid() -> VideoError {
    VideoError::InvalidData("invalid Hap section, texture, or compressed length".into())
}

fn section<'a>(input: &mut &'a [u8]) -> Result<(u8, &'a [u8])> {
    let [a, b, c, kind] = input
        .split_off(..4)
        .ok_or_else(invalid)?
        .try_into()
        .unwrap();
    let mut size = u32::from_le_bytes([a, b, c, 0]);
    if size == 0 {
        size = u32::from_le_bytes(
            input
                .split_off(..4)
                .ok_or_else(invalid)?
                .try_into()
                .unwrap(),
        );
    }
    let data = input.split_off(..size as usize).ok_or_else(invalid)?;
    Ok((kind, data))
}

fn texture(kind: u8) -> Result<BlockFormat> {
    use BlockFormat::*;
    Ok(match kind & 15 {
        11 => Bc1,
        14 => Bc3,
        15 => Bc3YCoCg,
        12 => Bc7,
        1 => Bc4,
        2 => Bc6hUnsigned,
        3 => Bc6hSigned,
        _ => return Err(invalid()),
    })
}

#[derive(Debug, Default)]
pub(in crate::platform::libav) struct Reader {
    primary: Chunks,
    secondary: Chunks,
}

#[derive(Debug, Default)]
struct Chunks(Vec<Chunk>);
#[derive(Debug)]
struct Chunk {
    start: usize,
    size: usize,
    snappy: bool,
    output: usize,
}

pub(in crate::platform::libav) struct Parsed<'a> {
    pub layout: Layout,
    data: [&'a [u8]; 2],
    chunks: [&'a [Chunk]; 2],
}

impl Reader {
    /// Prove both decoded lengths before the caller touches the buffer pool.
    pub fn parse<'a>(
        &'a mut self,
        format: HapFormat,
        (w, h): (u32, u32),
        mut packet: &'a [u8],
    ) -> Result<Parsed<'a>> {
        use BlockFormat::*;
        let (kind, data) = section(&mut packet)?;
        if !packet.is_empty() {
            return Err(invalid());
        }
        let ((kind, data), second) = if kind == 0x0d {
            let mut parts = data;
            let first = section(&mut parts)?;
            let second = if parts.is_empty() {
                None
            } else {
                Some(section(&mut parts)?)
            };
            if !parts.is_empty() {
                return Err(invalid());
            }
            (first, second)
        } else {
            ((kind, data), None)
        };
        let first = texture(kind)?;
        if !matches!(
            (format, first),
            (HapFormat::Hap, Bc1)
                | (HapFormat::Alpha, Bc3)
                | (HapFormat::Q | HapFormat::QAlpha, Bc3YCoCg)
                | (HapFormat::R, Bc7)
                | (HapFormat::AlphaOnly, Bc4)
                | (HapFormat::Hdr, Bc6hUnsigned | Bc6hSigned)
        ) {
            return Err(invalid());
        }
        let primary = Plane::new(first, w, h);
        let data = self.primary.inspect(kind >> 4, data, primary.length())?;
        let (alpha, alpha_data) = match (format, second) {
            (HapFormat::QAlpha, Some((kind, bytes))) if texture(kind)? == Bc4 => {
                let alpha = Plane::new(Bc4, w, h);
                (
                    alpha,
                    self.secondary.inspect(kind >> 4, bytes, alpha.length())?,
                )
            }
            (HapFormat::QAlpha, _) | (_, Some(_)) => return Err(invalid()),
            _ => (Plane::absent(), &[][..]),
        };
        Ok(Parsed {
            layout: [primary, alpha],
            data: [data, alpha_data],
            chunks: [&self.primary.0, &self.secondary.0],
        })
    }
}

impl Parsed<'_> {
    pub fn unpack(&self, [a, b]: [&mut [u8]; 2]) -> Result<()> {
        expand(self.data[0], self.chunks[0], a)?;
        if !b.is_empty() {
            expand(self.data[1], self.chunks[1], b)?;
        }
        Ok(())
    }
}

impl Chunks {
    fn inspect<'a>(
        &mut self,
        method: u8,
        mut bytes: &'a [u8],
        expected: usize,
    ) -> Result<&'a [u8]> {
        self.0.clear();
        let (mut methods, mut sizes, mut offsets) = (None, None, None);
        if method == 12 {
            let (kind, mut instructions) = section(&mut bytes)?;
            if kind != 1 {
                return Err(invalid());
            }
            while !instructions.is_empty() {
                let (kind, values) = section(&mut instructions)?;
                let slot = match kind {
                    2 => &mut methods,
                    3 => &mut sizes,
                    4 => &mut offsets,
                    _ => continue,
                };
                if slot.replace(values).is_some() {
                    return Err(invalid());
                }
            }
        }
        let single = [method];
        let single_size = (bytes.len() as u32).to_le_bytes();
        let (methods, sizes) = if method == 12 {
            (methods.ok_or_else(invalid)?, sizes.ok_or_else(invalid)?)
        } else {
            (&single[..], &single_size[..])
        };
        if methods.is_empty()
            || methods.len() > 65536
            || sizes.len() != 4 * methods.len()
            || offsets.is_some_and(|table| table.len() != sizes.len())
        {
            return Err(invalid());
        }
        let mut end = 0usize;
        let mut total = 0usize;
        for (index, &method) in methods.iter().enumerate() {
            let field = |table: &[u8]| {
                u32::from_le_bytes(table[index * 4..index * 4 + 4].try_into().unwrap()) as usize
            };
            let size = field(sizes);
            let start = offsets.map_or(end, field);
            end = start.checked_add(size).ok_or_else(invalid)?;
            let payload = bytes.get(start..end).ok_or_else(invalid)?;
            let output = match method {
                10 => size,
                11 => decompress_len(payload).map_err(|_| invalid())?,
                _ => return Err(invalid()),
            };
            total = total.checked_add(output).ok_or_else(invalid)?;
            if output == 0 || total > expected {
                return Err(invalid());
            }
            self.0.push(Chunk {
                start,
                size,
                snappy: method == 11,
                output,
            });
        }
        if total != expected || (offsets.is_none() && end != bytes.len()) {
            return Err(invalid());
        }
        Ok(bytes)
    }
}

fn expand(data: &[u8], chunks: &[Chunk], target: &mut [u8]) -> Result<()> {
    if let [chunk] = chunks {
        let input = &data[chunk.start..chunk.start + chunk.size];
        if chunk.snappy {
            let written = Decoder::new()
                .decompress(input, target)
                .map_err(|_| invalid())?;
            if written != target.len() {
                return Err(invalid());
            }
        } else {
            target.copy_from_slice(input);
        }
        return Ok(());
    }
    let (left, right) = chunks.split_at(chunks.len() / 2);
    let (a, b) = target.split_at_mut(left.iter().map(|chunk| chunk.output).sum());
    let (one, two) = rayon::join(|| expand(data, left, a), || expand(data, right, b));
    one.and(two)
}

#[cfg(test)]
mod tests;
