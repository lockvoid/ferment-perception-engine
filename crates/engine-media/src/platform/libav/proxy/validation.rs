//! Trust a proxy only after checking each access unit. Some encoders mark
//! clean points even when there is no random-access picture in the sample.
use crate::{Codec, DecoderConfiguration, Packetization, Result, VideoError};

pub(super) struct Validator {
    codec: Codec,
    hevc_profile: u8,
    pub(super) packetization: Packetization,
}

impl Validator {
    pub(super) fn new(configuration: &DecoderConfiguration, deep: bool) -> Result<Self> {
        let check = Self {
            codec: configuration.codec.clone(),
            hevc_profile: if deep { 2 } else { 1 },
            packetization: configuration.packetization,
        };
        if check.codec == Codec::Hevc {
            let mut found = false;
            match check.packetization {
                Packetization::LengthPrefixed { .. } => {
                    check.profile(configuration.description.get(1).copied())?;
                    for set in &configuration.parameter_sets {
                        if set.kind == 33 {
                            check.profile(set.bytes.get(3).copied())?;
                            found = true;
                        }
                    }
                }
                Packetization::AnnexB => {
                    let data = crate::mux::annex_b_to_length_prefixed(&configuration.description)?;
                    for unit in super::super::mux::nal_units(&data, 4)? {
                        if unit[0] >> 1 & 63 == 33 {
                            check.profile(unit.get(3).copied())?;
                            found = true;
                        }
                    }
                }
                _ => {}
            }
            if !found {
                return Err(VideoError::InvalidData(
                    "proxy has no HEVC sequence header".into(),
                ));
            }
        }
        Ok(check)
    }

    fn profile(&self, byte: Option<u8>) -> Result<()> {
        let profile = byte.map(|value| value & 31);
        if profile != Some(self.hevc_profile) {
            // The first SPS may arrive after several submissions. A wrong
            // profile still rules out this encoder, even at that point.
            return Err(VideoError::UnsupportedCodec(format!(
                "HEVC proxy requires general_profile_idc {}, got {profile:?}",
                self.hevc_profile
            )));
        }
        Ok(())
    }

    pub(super) fn packet(&self, data: &[u8], key: bool) -> Result<()> {
        if !key || data.is_empty() {
            return Err(VideoError::InvalidData(
                "proxy packet is not a key frame".into(),
            ));
        }
        if matches!(self.codec, Codec::ProRes(_)) {
            return Ok(());
        }
        let converted;
        let units = match self.packetization {
            Packetization::LengthPrefixed { nal_length_size } => {
                super::super::mux::nal_units(data, nal_length_size)?
            }
            Packetization::AnnexB => {
                converted = crate::mux::annex_b_to_length_prefixed(data)?;
                super::super::mux::nal_units(&converted, 4)?
            }
            _ => {
                return Err(VideoError::InvalidData(
                    "unknown proxy packet layout".into(),
                ));
            }
        };
        let mut random_access = false;
        for unit in units {
            let kind = if self.codec == Codec::Hevc {
                unit[0] >> 1 & 63
            } else {
                unit[0] & 31
            };
            match (&self.codec, kind) {
                (Codec::Hevc, 33) => self.profile(unit.get(3).copied())?,
                (Codec::H264, 5) | (Codec::Hevc, 16..=21) => random_access = true,
                (Codec::H264, 1..=4) | (Codec::Hevc, 0..=15 | 22..=31) => {
                    return Err(VideoError::InvalidData(
                        "proxy contains an inter picture".into(),
                    ));
                }
                _ => {}
            }
        }
        if !random_access {
            return Err(VideoError::InvalidData(
                "proxy has no random-access picture".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hevc_rejects_range_extensions_even_when_marked_as_sync() {
        let description = |profile| {
            DecoderConfiguration::from_codec_private(
                Codec::Hevc,
                vec![0, 0, 0, 1, 66, 1, 1, profile, 127],
            )
            .unwrap()
        };
        assert!(Validator::new(&description(4), true).is_err());
        assert!(matches!(
            Validator::new(&description(1), true),
            Err(VideoError::UnsupportedCodec(_))
        ));
        let check = Validator::new(&description(2), true).unwrap();
        assert!(matches!(
            check.packet(&[0, 0, 1, 66, 1, 1, 4, 0, 0, 1, 38, 1], true),
            Err(VideoError::UnsupportedCodec(_))
        ));
        assert!(check.packet(&[0, 0, 1, 2, 1], true).is_err());
        assert!(check.packet(&[0, 0, 1, 40, 1], false).is_err());
        check.packet(&[0, 0, 1, 40, 1], true).unwrap();
    }

    #[test]
    fn avc_requires_an_idr_in_each_access_unit() {
        let config = DecoderConfiguration::from_codec_private(Codec::H264, vec![]).unwrap();
        let check = Validator::new(&config, false).unwrap();
        assert!(check.packet(&[0, 0, 1, 65, 1], true).is_err());
        assert!(check.packet(&[0, 0, 1, 103, 1], true).is_err());
        check.packet(&[0, 0, 0, 1, 101, 1], true).unwrap();
    }
}
