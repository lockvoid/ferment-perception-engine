//! VideoToolbox input descriptions and GPU output negotiation.
use std::ptr::{self, NonNull};
use std::sync::Once;

use ffmpeg_next::ffi;
use objc2_core_foundation::{CFBoolean, CFData, CFDictionary, CFRetained, CFString, CFType};
use objc2_core_media::{
    kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms, kCMVideoCodecType_VP9,
};
use objc2_core_video::{
    kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
    kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
    kCVPixelFormatType_420YpCbCr10BiPlanarFullRange,
    kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
    kCVPixelFormatType_422YpCbCr8BiPlanarFullRange,
    kCVPixelFormatType_422YpCbCr8BiPlanarVideoRange,
    kCVPixelFormatType_422YpCbCr10BiPlanarFullRange,
    kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange,
};
use objc2_video_toolbox::{
    VTDecompressionSession, VTIsHardwareDecodeSupported,
    VTRegisterSupplementalVideoDecoderIfAvailable, VTSessionCopyProperty,
    kVTDecompressionPropertyKey_UsingHardwareAcceleratedVideoDecoder,
};

use crate::{Codec, ColorRange, ProResProfile, Result, StreamInfo, VideoError};

/// Set this before submitting packets, including after a seek. Unlike
/// pixel-buffer output dimensions, this asks the decoder to do less work.
/// A rejected hint leaves the same hardware session at its native extent.
pub(super) fn request_reduced_resolution(session: &VTDecompressionSession, size: (u32, u32)) {
    use objc2_core_foundation::CFNumber;
    use objc2_video_toolbox::{
        VTSessionSetProperty, kVTDecompressionPropertyKey_ReducedResolutionDecode,
        kVTDecompressionResolutionKey_Height, kVTDecompressionResolutionKey_Width,
    };
    let width = CFNumber::new_i64(i64::from(size.0));
    let height = CFNumber::new_i64(i64::from(size.1));
    // SAFETY: the session is live, the keys are immutable framework
    // constants and the dictionary and its values outlive the call.
    unsafe {
        let request = CFDictionary::<CFString, CFNumber>::from_slices(
            &[
                kVTDecompressionResolutionKey_Width,
                kVTDecompressionResolutionKey_Height,
            ],
            &[width.as_ref(), height.as_ref()],
        );
        let _ = VTSessionSetProperty(
            session,
            kVTDecompressionPropertyKey_ReducedResolutionDecode,
            Some(request.as_ref()),
        );
    }
}

pub(super) fn check_hardware(codec: &Codec) -> Result<()> {
    let name = match codec {
        Codec::H264 => "h264",
        Codec::Hevc => "hevc",
        Codec::ProRes(_) => "prores",
        Codec::Vp9 => "vp9",
        Codec::Av1 => "av1",
        _ => return Err(VideoError::UnsupportedCodec(format!("{codec:?}"))),
    };
    if crate::platform::gpu_decoder_hidden(name) {
        return Err(VideoError::BackendUnavailable(format!(
            "hardware {name} decoder hidden for QA"
        )));
    }
    if *codec == Codec::Vp9 {
        static REGISTER: Once = Once::new();
        // SAFETY: registration is process-wide and takes a CoreMedia codec type.
        REGISTER.call_once(|| unsafe {
            VTRegisterSupplementalVideoDecoderIfAvailable(kCMVideoCodecType_VP9)
        });
    }
    let tag = super::video_toolbox_codec(codec)?;
    // SAFETY: the queried fourcc is a CoreMedia codec type.
    if !unsafe { VTIsHardwareDecodeSupported(tag) } {
        return Err(VideoError::BackendUnavailable(format!(
            "VideoToolbox has no hardware {name} decoder"
        )));
    }
    Ok(())
}

/// Verify every new session, including those made on seek. An unsupported
/// property is not proof of hardware decode.
pub(super) fn verify_hardware(session: &VTDecompressionSession) -> Result<()> {
    let mut raw: *mut CFType = ptr::null_mut();
    // SAFETY: the retained session and static key are live. Copy returns an
    // owned CF object in the supplied out-pointer on success.
    let status = unsafe {
        VTSessionCopyProperty(
            session,
            kVTDecompressionPropertyKey_UsingHardwareAcceleratedVideoDecoder,
            None,
            (&raw mut raw).cast(),
        )
    };
    let value = NonNull::new(raw).map(|pointer| {
        // SAFETY: take the Copy retain exactly once.
        unsafe { CFRetained::from_raw(pointer) }
    });
    if status != 0
        || !value
            .and_then(|v| v.downcast::<CFBoolean>().ok())
            .is_some_and(|v| v.value())
    {
        return Err(VideoError::BackendUnavailable(format!(
            "VideoToolbox did not confirm hardware decode (UsingHardwareAcceleratedVideoDecoder, status {status})"
        )));
    }
    Ok(())
}

pub(super) fn extensions(
    stream: &StreamInfo,
    parameters: &ffi::AVCodecParameters,
) -> Result<Option<CFRetained<CFDictionary<CFString, CFType>>>> {
    let (key, data) = match stream.codec {
        Codec::Av1 => {
            let config = &stream.decoder_configuration.description;
            if config.len() < 4 || config[0] != 0x81 {
                return Err(VideoError::UnsupportedCodec(
                    "missing AV1 configuration record".into(),
                ));
            }
            ("av1C", CFData::from_bytes(config))
        }
        Codec::Vp9 => ("vpcC", CFData::from_bytes(&vpcc(stream, parameters)?)),
        _ => return Ok(None),
    };
    let name = CFString::from_str(key);
    let atoms = CFDictionary::<CFString, CFData>::from_slices(&[name.as_ref()], &[data.as_ref()]);
    // SAFETY: CoreMedia's atom dictionary key is immutable and initialized.
    let extension = unsafe { kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms };
    Ok(Some(CFDictionary::from_slices(
        &[extension],
        &[atoms.as_ref() as &CFType],
    )))
}

/// The MP4 demuxer exposes the VP codec configuration as fields, not extradata.
/// Build the version-1 VPCodecConfigurationRecord, including its FullBox header.
fn vpcc(stream: &StreamInfo, p: &ffi::AVCodecParameters) -> Result<[u8; 12]> {
    let bits = stream
        .color
        .bits_per_channel
        .ok_or_else(|| VideoError::UnsupportedCodec("unknown VP9 bit depth".into()))?;
    let profile = match (p.profile, bits) {
        (0, 8) => 0,
        (2, 10) => 2,
        _ => {
            return Err(VideoError::UnsupportedCodec(format!(
                "VP9 profile {}, {bits} bits",
                p.profile
            )));
        }
    };
    // Profiles 0 and 2 carry 4:2:0. Siting 0 is vertical, 1 is co-located.
    let siting = u8::from(p.chroma_location != ffi::AVChromaLocation::AVCHROMA_LOC_LEFT);
    let full = u8::from(stream.color.range == ColorRange::Full);
    Ok([
        1,
        0,
        0,
        0,
        profile,
        u8::try_from(p.level).unwrap_or(0),
        bits << 4 | siting << 1 | full,
        p.color_primaries as u8,
        p.color_trc as u8,
        p.color_space as u8,
        0,
        0,
    ])
}

/// Preserve chroma, range and bit depth. A format the renderer cannot import
/// is a capability refusal rather than a request for a 4:2:0 conversion.
pub(super) fn planes_format(stream: &StreamInfo, p: &ffi::AVCodecParameters) -> Result<u32> {
    use ffi::AVPixelFormat::*;
    if matches!(
        stream.codec,
        Codec::ProRes(ProResProfile::P4444 | ProResProfile::P4444Xq)
    ) {
        return Err(VideoError::BackendUnavailable(
            "ProRes 4444 keeps its alpha on the CPU path".into(),
        ));
    }
    let layout = match p.format {
        f if f == AV_PIX_FMT_YUV420P as i32 || f == AV_PIX_FMT_YUVJ420P as i32 => (420, 8),
        f if f == AV_PIX_FMT_YUV420P10LE as i32 => (420, 10),
        f if f == AV_PIX_FMT_YUV422P as i32 || f == AV_PIX_FMT_YUVJ422P as i32 => (422, 8),
        f if f == AV_PIX_FMT_YUV422P10LE as i32 => (422, 10),
        _ => {
            return Err(VideoError::BackendUnavailable(format!(
                "VideoToolbox has no matching GPU planes for pixel format {}",
                p.format
            )));
        }
    };
    Ok(match (layout, stream.color.range == ColorRange::Full) {
        ((420, 8), false) => kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
        ((420, 8), true) => kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
        ((420, 10), false) => kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
        ((420, 10), true) => kCVPixelFormatType_420YpCbCr10BiPlanarFullRange,
        ((422, 8), false) => kCVPixelFormatType_422YpCbCr8BiPlanarVideoRange,
        ((422, 8), true) => kCVPixelFormatType_422YpCbCr8BiPlanarFullRange,
        ((422, 10), false) => kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange,
        ((422, 10), true) => kCVPixelFormatType_422YpCbCr10BiPlanarFullRange,
        _ => unreachable!(),
    })
}
