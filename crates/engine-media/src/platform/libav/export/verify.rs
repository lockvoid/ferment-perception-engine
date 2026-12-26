//! Fail before creating an output if the negotiated encoder silently drops
//! the input, returns a different format or cannot encode real pixel values.
use super::{ExportError, Result, VideoFormat, VideoPlan, ff};
use ff::codec::profile::{H264, HEVC, Profile};

// Distinct chroma codes make a swapped U/V plane visible to the probe.
const CB: u8 = 100;
const CR: u8 = 156;

pub(super) fn pattern(plan: VideoPlan) -> Vec<u8> {
    let pixels = (plan.width as usize) * (plan.height as usize);
    let deep = plan.format != VideoFormat::H264;
    let mut data = Vec::with_capacity(pixels * if deep { 3 } else { 2 });
    for i in 0..pixels + pixels / 2 {
        let code = if i >= pixels {
            if i.is_multiple_of(2) { CB } else { CR }
        } else if i % (plan.width as usize) < plan.width as usize / 2 {
            48
        } else {
            208
        };
        if deep {
            data.push(0);
        }
        data.push(code);
    }
    data
}

pub(super) fn decode(plan: VideoPlan, header: Option<&[u8]>, packet: &ff::Packet) -> Result<()> {
    let avc = plan.format == VideoFormat::H264;
    let name = if avc { "h264" } else { "hevc" };
    let codec =
        ff::decoder::find_by_name(name).ok_or_else(|| ExportError::Unavailable(name.into()))?;
    let mut ctx = ff::codec::Context::new_with_codec(codec);
    ctx.set_extradata(header);
    ctx.set_threading(ff::codec::threading::Config::count(1));
    let mut decoder = ctx.decoder().video()?;
    decoder.send_packet(packet)?;
    decoder.send_eof()?;
    let mut frame = ff::frame::Video::empty();
    decoder.receive_frame(&mut frame)?;
    let expected = if avc {
        (Profile::H264(H264::High), ff::format::Pixel::YUV420P)
    } else {
        (Profile::HEVC(HEVC::Main10), ff::format::Pixel::YUV420P10LE)
    };
    if (frame.width(), frame.height()) != (plan.width, plan.height)
        || (decoder.profile(), frame.format()) != expected
    {
        return Err(ExportError::Packet(
            "wrong picture size, profile or depth in test packet",
        ));
    }
    check_samples(&frame, avc)
}

fn check_samples(frame: &ff::frame::Video, avc: bool) -> Result<()> {
    for (x, luma) in [(frame.width() / 4, 48), (frame.width() * 3 / 4, 208)] {
        for (plane, want) in [luma, CB, CR].into_iter().enumerate() {
            let scale = if plane == 0 { 1 } else { 2 };
            let row = (frame.height() / 2 / scale) as usize * frame.stride(plane);
            let col = (x / scale) as usize;
            let data = frame.data(plane);
            let code = if avc {
                u16::from(data[row + col])
            } else {
                let start = row + 2 * col;
                u16::from_le_bytes([data[start], data[start + 1]]) >> 2
            };
            if code.abs_diff(u16::from(want)) > 12 {
                return Err(ExportError::Packet(
                    "test packet did not reproduce the submitted planes",
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trial_can_distinguish_reversed_chroma_planes() {
        for format in [VideoFormat::H264, VideoFormat::HevcHlg] {
            let plan = VideoPlan {
                width: 256,
                height: 144,
                format,
                rate: (30, 1),
                quality: 0.7,
            };
            let data = pattern(plan);
            let bytes = if format == VideoFormat::H264 { 1 } else { 2 };
            let uv = &data[256 * 144 * bytes..];
            assert_ne!(&uv[..bytes], &uv[bytes..2 * bytes]);
            let pixel = if bytes == 1 {
                ff::format::Pixel::YUV420P
            } else {
                ff::format::Pixel::YUV420P10LE
            };
            let mut decoded = ff::frame::Video::new(pixel, 256, 144);
            for reversed in [false, true] {
                for (plane, width) in [(0, 256), (1, 128), (2, 128)] {
                    let stride = decoded.stride(plane);
                    let source = if reversed && plane != 0 {
                        3 - plane
                    } else {
                        plane
                    };
                    for row in decoded.data_mut(plane).chunks_mut(stride) {
                        for (x, sample) in row.chunks_exact_mut(bytes).take(width).enumerate() {
                            let code = if plane == 0 {
                                data[x * bytes + bytes - 1]
                            } else {
                                uv[source * bytes - 1]
                            };
                            if bytes == 1 {
                                sample[0] = code;
                            } else {
                                sample.copy_from_slice(&(u16::from(code) << 2).to_le_bytes());
                            }
                        }
                    }
                }
                assert_eq!(check_samples(&decoded, bytes == 1).is_err(), reversed);
            }
        }
    }
}
