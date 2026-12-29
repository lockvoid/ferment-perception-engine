use super::{
    Codec, ColorInfo, DecodeAcceleration, Dictionary, Pixel, ProResProfile, Result, VideoError,
};

/// The requested encoding route. HEVC uses a hardware encoder; H.264 is
/// reserved for the system's software encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProxyCodec {
    ProRes,
    Hevc,
    H264,
    HapAlpha,
    HapQ,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProxyPlan {
    pub short_edge: u32,
    pub codec: ProxyCodec,
    /// Force software for a machine that failed its hardware decode check.
    pub acceleration: DecodeAcceleration,
}

impl ProxyPlan {
    /// Prefer ProRes Proxy on Apple chips with the corresponding decoder.
    /// Without a rendering adapter, Windows keeps its software recipe.
    /// Use `preferred_on_adapter` with `write_proxy_on_adapter` for HEVC.
    pub fn preferred(short_edge: u32) -> Self {
        #[cfg(target_os = "macos")]
        let prores = {
            // SAFETY: the system query accepts the CoreMedia codec tag.
            !crate::platform::gpu_decoder_hidden("prores")
                && unsafe {
                    objc2_video_toolbox::VTIsHardwareDecodeSupported(
                        objc2_core_media::kCMVideoCodecType_AppleProRes422Proxy,
                    )
                }
        };
        #[cfg(not(target_os = "macos"))]
        let prores = false;
        let codec = if cfg!(windows) || crate::platform::gpu_encoder_hidden() {
            ProxyCodec::H264
        } else if prores {
            ProxyCodec::ProRes
        } else {
            ProxyCodec::Hevc
        };
        Self {
            short_edge,
            codec,
            acceleration: DecodeAcceleration::Automatic,
        }
    }

    /// Request Windows HEVC intra on the rendering adapter. A refused
    /// encoder is reported to the caller before any proxy is published.
    /// The caller may retry H.264 if the source's depth permits it.
    #[cfg(windows)]
    pub fn preferred_on_adapter(short_edge: u32) -> Self {
        Self {
            short_edge,
            codec: if crate::platform::gpu_encoder_hidden() {
                ProxyCodec::H264
            } else {
                ProxyCodec::Hevc
            },
            acceleration: DecodeAcceleration::Automatic,
        }
    }
}

impl ProxyCodec {
    // The source describes decoder planes. Choose the encoder layout and
    // track depth together, including for HDR with missing depth metadata.
    pub(super) fn output_color(self, source: ColorInfo) -> ColorInfo {
        let bits = match self {
            Self::HapAlpha | Self::HapQ => return ColorInfo::default(),
            Self::ProRes => 10,
            Self::Hevc
                if crate::hdr::is_hdr(source.transfer)
                    || source.bits_per_channel.is_some_and(|n| n > 8) =>
            {
                10
            }
            Self::Hevc | Self::H264 => 8,
        };
        ColorInfo {
            bits_per_channel: Some(bits),
            ..source
        }
    }

    pub(super) fn is_hap(self) -> bool {
        matches!(self, Self::HapAlpha | Self::HapQ)
    }

    /// Use complete 4×4 tiles and stretch to the full extent. In particular
    /// a 127×71 source needs neither a padded border nor a larger proxy.
    pub fn extent(self, width: u32, height: u32, short_edge: u32) -> (u32, u32) {
        if !self.is_hap() {
            return super::proxy_extent(width, height, short_edge);
        }
        let short = width.min(height).max(1);
        let side = |n| {
            ((u64::from(n) * u64::from(short.min(short_edge)) / u64::from(short)) as u32 / 4 * 4)
                .max(4)
        };
        (side(width), side(height))
    }
    pub(super) fn video_codec(self) -> Codec {
        match self {
            Self::ProRes => Codec::ProRes(ProResProfile::Proxy),
            Self::Hevc => Codec::Hevc,
            Self::H264 => Codec::H264,
            Self::HapAlpha => Codec::Hap(crate::HapFormat::Alpha),
            Self::HapQ => Codec::Hap(crate::HapFormat::Q),
        }
    }
    pub(super) fn format(self, deep: bool) -> Pixel {
        match self {
            Self::ProRes => Pixel::P210LE,
            Self::Hevc if deep => Pixel::P010LE,
            Self::Hevc | Self::H264 => Pixel::NV12,
            Self::HapAlpha | Self::HapQ => Pixel::RGBA,
        }
    }

    pub(super) fn encoder(self, _deep: bool) -> Result<(&'static str, Dictionary<'static>)> {
        if self.is_hap() {
            let mut options = Dictionary::new();
            options.set(
                "format",
                if self == Self::HapQ {
                    "hap_q"
                } else {
                    "hap_alpha"
                },
            );
            options.set("compressor", "snappy");
            options.set("chunks", "4");
            return Ok(("hap", options));
        }
        if self != Self::H264 && crate::platform::gpu_encoder_hidden() {
            return Err(VideoError::BackendUnavailable(
                "GPU encoder hidden for QA".into(),
            ));
        }
        let mut options = Dictionary::new();
        let name = match self {
            #[cfg(target_os = "macos")]
            Self::ProRes => {
                options.set("profile", "proxy");
                "prores_videotoolbox"
            }
            #[cfg(target_os = "macos")]
            Self::Hevc => {
                options.set("profile", if _deep { "main10" } else { "main" });
                "hevc_videotoolbox"
            }
            #[cfg(target_os = "macos")]
            Self::H264 => {
                options.set("allow_sw", "1");
                options.set("require_sw", "1");
                "h264_videotoolbox"
            }
            #[cfg(windows)]
            Self::H264 => {
                options.set("hw_encoding", "0");
                options.set("rate_control", "quality");
                options.set("quality", "80");
                "h264_mf"
            }
            #[cfg(target_os = "macos")]
            Self::HapQ | Self::HapAlpha => unreachable!(),
            #[cfg(not(target_os = "macos"))]
            _ => {
                let _ = &mut options;
                return Err(VideoError::BackendUnavailable(format!(
                    "no {self:?} proxy encoder on this platform"
                )));
            }
        };
        Ok((name, options))
    }
}

pub(super) fn configuration(
    encoder: &ffmpeg_next::encoder::video::Encoder,
    codec: ProxyCodec,
) -> Result<crate::DecoderConfiguration> {
    // SAFETY: encoder owns its read-only global header; copy it before the
    // first submission. FFmpeg uses either Annex B or configuration records.
    let header = unsafe {
        let raw = &*encoder.as_ptr();
        if raw.extradata_size > 0 && !raw.extradata.is_null() {
            std::slice::from_raw_parts(raw.extradata, raw.extradata_size as usize).to_vec()
        } else {
            Vec::new()
        }
    };
    // FFmpeg 9.1 builds VideoToolbox's global SPS from a video-range
    // pool sample even when the actual CVPixelBuffers are full range.
    // Correct only that flag, once, before muxing (FFmpeg 900292f).
    #[cfg(target_os = "macos")]
    let header = if codec == ProxyCodec::Hevc
        && encoder.format() == Pixel::VIDEOTOOLBOX
        && encoder.color_range() == ffmpeg_next::color::Range::JPEG
    {
        super::super::vui::stamp_sps(&header, false, [1, -1, -1, -1])
            .map_err(|e| VideoError::InvalidData(format!("HEVC proxy header: {e}")))?
    } else {
        header
    };
    crate::DecoderConfiguration::from_codec_private(codec.video_codec(), header)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ColorRange, TransferCharacteristic::*};

    #[test]
    fn proxy_output_depth_follows_transfer_and_codec_without_retagging() {
        for transfer in [Hlg, Pq, Bt709] {
            for bits_per_channel in [None, Some(8), Some(10), Some(12)] {
                for range in [ColorRange::Full, ColorRange::Limited] {
                    let source = ColorInfo {
                        transfer,
                        bits_per_channel,
                        range,
                        ..Default::default()
                    };
                    let main10 = transfer != Bt709 || bits_per_channel.unwrap_or(8) > 8;
                    for (codec, bits) in [
                        (ProxyCodec::Hevc, if main10 { 10 } else { 8 }),
                        (ProxyCodec::H264, 8),
                        (ProxyCodec::ProRes, 10),
                    ] {
                        assert_eq!(
                            codec.output_color(source),
                            ColorInfo {
                                bits_per_channel: Some(bits),
                                ..source
                            }
                        );
                    }
                }
            }
        }
    }
}
