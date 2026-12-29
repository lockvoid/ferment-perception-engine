//! Signal the range and H.273 tags of the actual encoder input in an
//! Annex B parameter set. The metadata filter never decodes a frame.
use ffmpeg_next::{Packet, codec::packet::traits::Mut, ffi};
use std::ffi::CString;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

struct Filter(*mut ffi::AVBSFContext);

impl Drop for Filter {
    fn drop(&mut self) {
        // SAFETY: sole owner of the allocated bitstream filter.
        unsafe { ffi::av_bsf_free(&mut self.0) };
    }
}

fn check(status: i32) -> Result<()> {
    if status < 0 {
        Err(format!("VUI metadata: {}", ffmpeg_next::Error::from(status)).into())
    } else {
        Ok(())
    }
}

pub(crate) fn stamp_sps(
    data: &[u8],
    h264: bool,
    [full, primaries, trc, matrix]: [i32; 4],
) -> Result<Vec<u8>> {
    let codec = if h264 { "h264" } else { "hevc" };
    let params = CString::new(format!(
        "{codec}_metadata=video_full_range_flag={full}:colour_primaries={primaries}:transfer_characteristics={trc}:matrix_coefficients={matrix}"
    ))?;
    let mut filter = Filter(std::ptr::null_mut());
    if data.len() > i32::MAX as usize {
        return Err("oversized VUI packet".into());
    }
    let mut packet = Packet::copy(data);
    // SAFETY: parse_str provides an owned context with allocated par_in.
    // On success send_packet moves the input bytes into the filter and
    // resets packet, making it available for receive_packet.
    unsafe {
        check(ffi::av_bsf_list_parse_str(params.as_ptr(), &mut filter.0))?;
        let ctx = &mut *filter.0;
        (*ctx.par_in).codec_type = ffi::AVMediaType::AVMEDIA_TYPE_VIDEO;
        (*ctx.par_in).codec_id = if h264 {
            ffi::AVCodecID::AV_CODEC_ID_H264
        } else {
            ffi::AVCodecID::AV_CODEC_ID_HEVC
        };
        ctx.time_base_in = ffi::AVRational {
            num: 1,
            den: 10_000_000,
        };
        check(ffi::av_bsf_init(ctx))?;
        check(ffi::av_bsf_send_packet(ctx, packet.as_mut_ptr()))?;
        check(ffi::av_bsf_receive_packet(ctx, packet.as_mut_ptr()))?;
    }
    Ok(packet.data().ok_or("empty VUI filter output")?.to_vec())
}
