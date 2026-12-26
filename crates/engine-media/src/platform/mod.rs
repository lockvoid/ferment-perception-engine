//! Codec backends.
//!
//! `libav` is the backend: it opens and writes every container, and decodes
//! and encodes everything the platform does not do better itself. `macos`
//! holds the two things it does — the VideoToolbox decompression and
//! compression sessions, which pipeline where libavcodec's hwaccel waits for
//! every frame (amendment A1). `android` is the same shape over the NDK media
//! APIs: MediaCodec decodes and encodes on the phone's own silicon,
//! MediaExtractor feeds it and MediaMuxer writes containers. Both read their
//! stream description from libavformat, which stays the one probe.
pub mod libav;

#[cfg(target_os = "macos")]
pub mod macos;

// The Windows counterpart to the native VideoToolbox decoder and encoder.
#[cfg(target_os = "windows")]
pub mod windows;

#[cfg(target_os = "android")]
pub mod android;

// The metadata seam is compiled on hosts so its timing/ownership laws run
// without an Android codec. Production use remains Android-only.
#[cfg(any(target_os = "android", test))]
mod codec_timing;

#[cfg(any(target_os = "android", test))]
mod android_hdr;

#[cfg(target_os = "android")]
pub mod android_codec_selection;

#[cfg(any(target_os = "android", test))]
mod android_decode_fallback;

struct QaOverrides {
    #[cfg(any(windows, target_os = "macos"))]
    decoder: Option<String>,
    encoder: bool,
}

fn qa() -> &'static QaOverrides {
    static VALUES: std::sync::OnceLock<QaOverrides> = std::sync::OnceLock::new();
    VALUES.get_or_init(|| QaOverrides {
        #[cfg(any(windows, target_os = "macos"))]
        decoder: std::env::var("FERMENT_QA_HIDE_GPU_DECODER").ok(),
        encoder: std::env::var("FERMENT_QA_HIDE_GPU_ENCODER").as_deref() == Ok("1"),
    })
}

#[cfg(any(windows, target_os = "macos"))]
pub(crate) fn gpu_decoder_hidden(name: &str) -> bool {
    qa().decoder.as_deref() == Some(name)
}

pub(crate) fn gpu_encoder_hidden() -> bool {
    qa().encoder
}
