use super::{MfResult as Result, api::Runtime};
use crate::{Codec, EncoderSettings, TransferCharacteristic};
use windows::{Win32::Media::MediaFoundation::*, core::GUID};

#[derive(Clone, Copy)]
pub(super) struct Plan {
    width: u32,
    height: u32,
    fps: (u32, u32),
    bits: u8,
    bitrate: u32,
    hdr: bool,
    hlg: bool,
    full_range: bool,
    pub h264: bool,
    pub vui: super::vui::Vui,
    pub gop: u32,
    pub quality: u32,
    pub size: usize,
    pub duration: i64,
}

impl Plan {
    pub fn new(input: EncoderSettings, quality: u32) -> Result<Self> {
        let (width, height) = (input.width, input.height);
        if width == 0 || height == 0 || !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            return Err("4:2:0 requires nonzero even dimensions".into());
        }
        if quality > 100 || input.allow_frame_reordering {
            return Err("expected quality 0..=100 and no reordering".into());
        }
        let h264 = match input.codec {
            Codec::H264 => true,
            Codec::Hevc => false,
            _ => return Err("expected H.264 or HEVC".into()),
        };
        let color = input.color.unwrap_or_default();
        let hlg = color.transfer == TransferCharacteristic::Hlg;
        let hdr = hlg || color.transfer == TransferCharacteristic::Pq;
        if h264 && hdr {
            return Err("HDR requires HEVC Main10".into());
        }
        let bits = color.bits_per_channel.unwrap_or(if hdr { 10 } else { 8 });
        if !matches!(bits, 8 | 10) || h264 && bits != 8 || hdr && bits != 10 {
            return Err("unsupported depth for codec or transfer".into());
        }
        let fps = input.frame_rate.ok_or("missing nominal frame rate")?;
        if fps.0 == 0 || fps.1 == 0 {
            return Err("zero frame rate".into());
        }
        let duration = (10_000_000 * i64::from(fps.1) + i64::from(fps.0) / 2) / i64::from(fps.0);
        let two_seconds = (2 * u64::from(fps.0) + u64::from(fps.1) / 2) / u64::from(fps.1);
        let gop = input
            .max_keyframe_interval
            .unwrap_or(u32::try_from(two_seconds.max(1))?);
        let bitrate = u32::try_from(input.bit_rate.unwrap_or(12_000_000))?;
        if duration <= 0 || gop == 0 || bitrate == 0 {
            return Err("invalid rate or GOP".into());
        }
        let pixels = width.checked_mul(height).ok_or("image too large")?;
        let size = (pixels / 2)
            .checked_mul(if bits == 10 { 6 } else { 3 })
            .ok_or("image too large")? as usize;
        Ok(Self {
            width,
            height,
            fps,
            bits,
            bitrate,
            hdr,
            hlg,
            full_range: color.range == crate::ColorRange::Full,
            h264,
            vui: super::vui::Vui {
                h264,
                transfer: color.transfer,
            },
            gop,
            quality,
            size,
            duration,
        })
    }
}

fn pair(a: u32, b: u32) -> u64 {
    (u64::from(a) << 32) | u64::from(b)
}

impl Plan {
    pub(super) fn output(self) -> GUID {
        if self.h264 {
            MFVideoFormat_H264
        } else {
            MFVideoFormat_HEVC
        }
    }
    fn input(self) -> GUID {
        if self.bits == 10 {
            MFVideoFormat_P010
        } else {
            MFVideoFormat_NV12
        }
    }
    pub(super) fn accepts(
        self,
        texture: &windows::Win32::Graphics::Direct3D11::ID3D11Texture2D,
    ) -> bool {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_NV12, DXGI_FORMAT_P010};
        let mut desc = Default::default();
        // SAFETY: the texture is borrowed throughout this description query.
        unsafe {
            texture.GetDesc(&mut desc);
        }
        desc.Width == self.width
            && desc.Height == self.height
            && desc.ArraySize == 1
            && desc.Format
                == if self.bits == 10 {
                    DXGI_FORMAT_P010
                } else {
                    DXGI_FORMAT_NV12
                }
    }
    fn profile(self) -> u32 {
        if self.h264 {
            eAVEncH264VProfile_High.0 as u32
        } else if self.bits == 10 {
            eAVEncH265VProfile_Main_420_10.0 as u32
        } else {
            eAVEncH265VProfile_Main_420_8.0 as u32
        }
    }
    fn tags(self) -> [(GUID, u32); 4] {
        let deep = self.hdr;
        [
            (
                MF_MT_VIDEO_PRIMARIES,
                if deep {
                    MFVideoPrimaries_BT2020.0
                } else {
                    MFVideoPrimaries_BT709.0
                } as u32,
            ),
            (
                MF_MT_TRANSFER_FUNCTION,
                if self.hlg {
                    MFVideoTransFunc_HLG.0
                } else if deep {
                    MFVideoTransFunc_2084.0
                } else {
                    MFVideoTransFunc_709.0
                } as u32,
            ),
            (
                MF_MT_YUV_MATRIX,
                if deep {
                    MFVideoTransferMatrix_BT2020_10.0
                } else {
                    MFVideoTransferMatrix_BT709.0
                } as u32,
            ),
            (
                MF_MT_VIDEO_NOMINAL_RANGE,
                if self.full_range {
                    MFNominalRange_0_255.0
                } else {
                    MFNominalRange_16_235.0
                } as u32,
            ),
        ]
    }
    pub(super) fn media_type(self, api: &Runtime, output: bool) -> Result<IMFMediaType> {
        unsafe {
            let ty = api.media_type()?;
            ty.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video)?;
            ty.SetGUID(
                &MF_MT_SUBTYPE,
                &if output { self.output() } else { self.input() },
            )?;
            ty.SetUINT64(&MF_MT_FRAME_SIZE, pair(self.width, self.height))?;
            ty.SetUINT64(&MF_MT_FRAME_RATE, pair(self.fps.0, self.fps.1))?;
            ty.SetUINT64(&MF_MT_PIXEL_ASPECT_RATIO, pair(1, 1))?;
            ty.SetUINT32(&MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive.0 as u32)?;
            for (key, value) in self.tags() {
                ty.SetUINT32(&key, value)?;
            }
            if output {
                ty.SetUINT32(&MF_MT_MPEG2_PROFILE, self.profile())?;
                ty.SetUINT32(&MF_MT_AVG_BITRATE, self.bitrate)?;
            } else {
                ty.SetUINT32(&MF_MT_ALL_SAMPLES_INDEPENDENT, 1)?;
                ty.SetUINT32(
                    &MF_MT_DEFAULT_STRIDE,
                    self.width * if self.bits == 10 { 2 } else { 1 },
                )?;
            }
            Ok(ty)
        }
    }
    pub(super) fn verify(self, ty: &IMFMediaType, output: bool) -> Result<()> {
        unsafe {
            if ty.GetGUID(&MF_MT_MAJOR_TYPE)? != MFMediaType_Video
                || ty.GetGUID(&MF_MT_SUBTYPE)?
                    != (if output { self.output() } else { self.input() })
                || ty.GetUINT64(&MF_MT_FRAME_SIZE)? != pair(self.width, self.height)
                || ty.GetUINT64(&MF_MT_FRAME_RATE)? != pair(self.fps.0, self.fps.1)
                || ty.GetUINT64(&MF_MT_PIXEL_ASPECT_RATIO)? != pair(1, 1)
                || ty.GetUINT32(&MF_MT_INTERLACE_MODE)? != MFVideoInterlace_Progressive.0 as u32
            {
                return Err(format!("changed negotiated media type output={output}").into());
            }
            if output
                && (ty.GetUINT32(&MF_MT_MPEG2_PROFILE)? != self.profile()
                    || ty.GetUINT32(&MF_MT_AVG_BITRATE)? != self.bitrate)
            {
                return Err("profile or bitrate mismatch".into());
            }
            for (key, value) in self.tags() {
                if ty.GetUINT32(&key)? != value {
                    return Err(format!("changed tag {key:?}").into());
                }
            }
        }
        Ok(())
    }
}
