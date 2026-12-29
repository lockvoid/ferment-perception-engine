//! Only these formats and decoders are part of the media API. The FFmpeg
//! installation also contains tools with a broader set of components.
use std::{ffi::CStr, sync::OnceLock};

use ffmpeg_next::{
    Codec, Stream,
    ffi::{AVCodecID, AVCodecID::*, av_dict_get},
    media::Type,
};

use crate::{Result, VideoError};

pub(super) const FORMATS: &str = concat!(
    "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,nut,mp3,wav,flac,ogg,aac,aiff,",
    "mxf,mpegts,mpeg,dv,flv,gif,apng,caf,webp_anim,webp_pipe"
);

#[derive(Clone, Copy, PartialEq)]
enum Variant {
    Default,
    Alpha,
    Hardware,
}

use Variant::{Alpha, Default, Hardware};

const DECODERS: &[(AVCodecID, Variant, &str)] = &[
    (AV_CODEC_ID_H264, Default, "h264"),
    (AV_CODEC_ID_HEVC, Default, "hevc"),
    (AV_CODEC_ID_PRORES, Default, "prores"),
    (AV_CODEC_ID_FFV1, Default, "ffv1"),
    (AV_CODEC_ID_RAWVIDEO, Default, "rawvideo"),
    (AV_CODEC_ID_VP8, Default, "vp8"),
    (AV_CODEC_ID_VP8, Alpha, "libvpx"),
    (AV_CODEC_ID_VP9, Default, "vp9"),
    (AV_CODEC_ID_VP9, Alpha, "libvpx-vp9"),
    (AV_CODEC_ID_AV1, Default, "libdav1d"),
    (AV_CODEC_ID_AV1, Hardware, "av1"),
    (AV_CODEC_ID_MJPEG, Default, "mjpeg"),
    (AV_CODEC_ID_DNXHD, Default, "dnxhd"),
    (AV_CODEC_ID_CFHD, Default, "cfhd"),
    (AV_CODEC_ID_NOTCHLC, Default, "notchlc"),
    (AV_CODEC_ID_WEBP_ANIM, Default, "webp_anim"),
    (AV_CODEC_ID_WEBP, Default, "webp"),
    (AV_CODEC_ID_DXV, Default, "dxv"),
    (AV_CODEC_ID_QTRLE, Default, "qtrle"),
    (AV_CODEC_ID_PNG, Default, "png"),
    (AV_CODEC_ID_GIF, Default, "gif"),
    (AV_CODEC_ID_APNG, Default, "apng"),
    (AV_CODEC_ID_MPEG1VIDEO, Default, "mpeg1video"),
    (AV_CODEC_ID_MPEG2VIDEO, Default, "mpeg2video"),
    (AV_CODEC_ID_MPEG4, Default, "mpeg4"),
    (AV_CODEC_ID_DVVIDEO, Default, "dvvideo"),
    (AV_CODEC_ID_THEORA, Default, "theora"),
    (AV_CODEC_ID_V210, Default, "v210"),
    (AV_CODEC_ID_R210, Default, "r210"),
    (AV_CODEC_ID_AAC, Default, "aac"),
    (AV_CODEC_ID_MP3, Default, "mp3"),
    (AV_CODEC_ID_FLAC, Default, "flac"),
    (AV_CODEC_ID_VORBIS, Default, "vorbis"),
    (AV_CODEC_ID_OPUS, Default, "opus"),
    (AV_CODEC_ID_ALAC, Default, "alac"),
    (AV_CODEC_ID_PCM_S16LE, Default, "pcm_s16le"),
    (AV_CODEC_ID_PCM_S16BE, Default, "pcm_s16be"),
    (AV_CODEC_ID_PCM_S24LE, Default, "pcm_s24le"),
    (AV_CODEC_ID_PCM_S24BE, Default, "pcm_s24be"),
    (AV_CODEC_ID_PCM_S32LE, Default, "pcm_s32le"),
    (AV_CODEC_ID_PCM_S32BE, Default, "pcm_s32be"),
    (AV_CODEC_ID_PCM_F32LE, Default, "pcm_f32le"),
    (AV_CODEC_ID_PCM_F32BE, Default, "pcm_f32be"),
    (AV_CODEC_ID_PCM_U8, Default, "pcm_u8"),
    (AV_CODEC_ID_PCM_S8, Default, "pcm_s8"),
    (AV_CODEC_ID_PCM_ALAW, Default, "pcm_alaw"),
    (AV_CODEC_ID_PCM_MULAW, Default, "pcm_mulaw"),
    (
        AV_CODEC_ID_AC3,
        Default,
        if cfg!(target_os = "macos") {
            "ac3_at"
        } else {
            "ac3"
        },
    ),
    (
        AV_CODEC_ID_EAC3,
        Default,
        if cfg!(target_os = "macos") {
            "eac3_at"
        } else {
            "eac3"
        },
    ),
    (AV_CODEC_ID_MP2, Default, "mp2"),
    (AV_CODEC_ID_PCM_F64LE, Default, "pcm_f64le"),
    (AV_CODEC_ID_PCM_F64BE, Default, "pcm_f64be"),
    (AV_CODEC_ID_PCM_BLURAY, Default, "pcm_bluray"),
    (AV_CODEC_ID_PCM_DVD, Default, "pcm_dvd"),
    (AV_CODEC_ID_S302M, Default, "s302m"),
];

pub(super) fn whitelist() -> &'static str {
    static NAMES: OnceLock<String> = OnceLock::new();
    NAMES.get_or_init(|| {
        DECODERS
            .iter()
            .map(|&(_, _, name)| name)
            .collect::<Vec<_>>()
            .join(",")
    })
}

/// WebM keeps transparency in a second bitstream and marks the track with
/// this tag. The demuxer stores the file's bytes, which need not be UTF-8, so
/// compare bytes and never make a `str` of them.
pub(super) fn has_webm_alpha(stream: &Stream<'_>) -> bool {
    // SAFETY: the open context owns the stream and its dictionary; a null
    // dictionary is an empty one, and an entry's value is NUL-terminated.
    unsafe {
        let entry = av_dict_get(
            (*stream.as_ptr()).metadata,
            c"alpha_mode".as_ptr(),
            std::ptr::null(),
            0,
        );
        !entry.is_null() && CStr::from_ptr((*entry).value).to_bytes() == b"1"
    }
}

pub(super) fn decoder(stream: &Stream<'_>, hardware: bool) -> Result<Codec> {
    let parameters = stream.parameters();
    // SAFETY: the parameters belong to this live stream.
    let raw = unsafe { &*parameters.as_ptr() };
    let variant = match raw.codec_id {
        AV_CODEC_ID_AV1 if hardware => Hardware,
        AV_CODEC_ID_VP8 | AV_CODEC_ID_VP9 if has_webm_alpha(stream) => Alpha,
        _ => Default,
    };
    DECODERS
        .iter()
        .find(|&&(id, kind, _)| (id, kind) == (raw.codec_id, variant))
        .and_then(|&(_, _, name)| ffmpeg_next::decoder::find_by_name(name))
        .ok_or_else(|| {
            let tag = raw.codec_tag.to_le_bytes();
            let name = if raw.codec_id == AV_CODEC_ID_NONE {
                if raw.codec_tag != 0 && tag.iter().all(u8::is_ascii_graphic) {
                    String::from_utf8_lossy(&tag).into_owned()
                } else {
                    format!("unknown codec (tag 0x{:08x})", raw.codec_tag)
                }
            } else {
                super::probe::codec_name(raw.codec_id)
            };
            VideoError::UnsupportedCodec(name)
        })
}

/// Return source indices of unsupported audio alternatives. A movie may
/// carry both stereo and spatial sound, in either order. Never silently
/// drop the entire soundtrack.
pub(super) fn check(input: &ffmpeg_next::format::context::Input) -> Result<Vec<usize>> {
    let mut skipped = Vec::new();
    let mut first_unsupported = None;
    let mut has_audio = false;
    for stream in input.streams() {
        if stream
            .disposition()
            .contains(ffmpeg_next::format::stream::Disposition::ATTACHED_PIC)
        {
            continue;
        }
        match stream.parameters().medium() {
            Type::Audio => match decoder(&stream, false) {
                Ok(_) => has_audio = true,
                Err(VideoError::UnsupportedCodec(name)) => {
                    first_unsupported.get_or_insert(name);
                    skipped.push(stream.index());
                }
                Err(error) => return Err(error),
            },
            Type::Video => {
                let parameters = stream.parameters();
                // SAFETY: the parameters belong to this live stream.
                let tag = unsafe { (*parameters.as_ptr()).codec_tag.to_le_bytes() };
                if crate::HapFormat::from_tag(tag).is_some() {
                    continue;
                }
                if tag == *b"DXD4" {
                    return Err(VideoError::UnsupportedCodec("DXD4".into()));
                }
                let codec = decoder(&stream, false)?;
                if codec.id() == ffmpeg_next::codec::Id::PNG
                    && !input.format().name().split(',').any(|n| n == "mov")
                {
                    return Err(VideoError::UnsupportedCodec("png".into()));
                }
            }
            _ => {}
        }
    }
    if !has_audio && let Some(name) = first_unsupported {
        return Err(VideoError::UnsupportedAudioCodec(name));
    }
    Ok(skipped)
}

#[cfg(all(test, any(target_os = "macos", target_os = "windows")))]
mod tests {
    use super::*;

    #[test]
    fn an_alpha_tag_is_compared_as_bytes() {
        super::super::init().unwrap();
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/import/vp9.webm");
        let input = super::super::input::Input::path(&path).unwrap();
        let stream = input.stream(0).unwrap();
        for (value, name) in [
            (c"0", "vp9"),
            (c"\xff1", "vp9"),
            (c"1\xff", "vp9"),
            (c"1", "libvpx-vp9"),
        ] {
            // SAFETY: the open input owns this dictionary; av_dict_set copies.
            let set = unsafe {
                ffmpeg_next::ffi::av_dict_set(
                    &raw mut (*stream.as_ptr().cast_mut()).metadata,
                    c"alpha_mode".as_ptr(),
                    value.as_ptr(),
                    0,
                )
            };
            assert!(set >= 0);
            assert_eq!(has_webm_alpha(&stream), value == c"1", "{value:?}");
            assert_eq!(decoder(&stream, false).unwrap().name(), name, "{value:?}");
        }
    }

    #[test]
    fn hardware_av1_does_not_select_dav1d() {
        super::super::init().unwrap();
        let path = std::env::var_os("FERMENT_GATE_CLIPS")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gpu")
            })
            .join("av1-10.mp4");
        let input = super::super::input::Input::path(&path).unwrap();
        let stream = input.stream(0).unwrap();
        assert_eq!(decoder(&stream, true).unwrap().name(), "av1");
        assert_eq!(decoder(&stream, false).unwrap().name(), "libdav1d");
    }

    #[test]
    fn every_desktop_choice_is_unique_and_names_its_decoder() {
        super::super::init().unwrap();
        for (index, &(id, variant, name)) in DECODERS.iter().enumerate() {
            assert!(
                !DECODERS[..index]
                    .iter()
                    .any(|&(earlier, kind, _)| (earlier, kind) == (id, variant))
            );
            let codec = ffmpeg_next::decoder::find_by_name(name).expect(name);
            // SAFETY: the registry holds a static decoder descriptor.
            assert_eq!(unsafe { (*codec.as_ptr()).id }, id, "{name}");
        }
    }
}
