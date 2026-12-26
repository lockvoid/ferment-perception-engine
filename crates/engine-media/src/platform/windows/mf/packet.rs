//! Match compressed access units to submitted frames before they reach
//! the muxer. A false sync flag must never turn a delta frame into a proxy key.
use super::MfResult as Result;
use crate::{Codec, DecoderConfiguration, EncodedPacket, MediaTime, Packetization, TimeBase};
use std::collections::VecDeque;

pub(super) const CLOCK: TimeBase = TimeBase::new_unchecked(1, 10_000_000);

pub(super) struct Stamp {
    pub pts: MediaTime,
    pub duration: Option<MediaTime>,
}

pub(super) struct Sample {
    pub data: Vec<u8>,
    pub time: i64,
    pub clean: Option<bool>,
}

#[derive(Default)]
pub(super) struct Output {
    pub pending: VecDeque<Stamp>,
    pub packets: Vec<EncodedPacket>,
    pub configuration: Option<DecoderConfiguration>,
    pub count: u64,
}

impl Output {
    pub fn push(&mut self, h264: bool, gop: u32, header: &[u8], sample: Sample) -> Result<()> {
        let stamp = self
            .pending
            .pop_front()
            .ok_or("extra Media Foundation packet")?;
        if sample.time != stamp.pts.rescale(CLOCK).value {
            return Err(format!("reordered Media Foundation packet {}", self.count).into());
        }
        let units = nals(&sample.data);
        let sync = key(h264, &units)?;
        if !sync && (self.count.is_multiple_of(u64::from(gop)) || sample.clean == Some(true)) {
            return Err(format!("expected a key picture at packet {}", self.count).into());
        }
        if let Some(config) = &self.configuration {
            // A muxer writing avc1/hvc1 cannot replace the stream's sample
            // description mid-file. An encoder may repeat just one set.
            for unit in units {
                let ty = kind(h264, unit);
                if parameter_types(h264).contains(&ty) && !nals(&config.description).contains(&unit)
                {
                    return Err(
                        format!("changed parameter set {ty} at packet {}", self.count).into(),
                    );
                }
            }
        } else {
            let codec = if h264 { Codec::H264 } else { Codec::Hevc };
            self.configuration = Some(configuration(codec, header, units)?);
        }
        self.packets.push(EncodedPacket {
            stream_index: 0,
            pts: Some(stamp.pts),
            dts: Some(stamp.pts),
            duration: stamp.duration,
            is_sync: sync,
            data: sample.data,
            packetization: Packetization::AnnexB,
        });
        self.count += 1;
        Ok(())
    }
}

// Annex B permits either a three- or four-byte start code and trailing zeros.
fn nals(data: &[u8]) -> Vec<&[u8]> {
    let mut units = Vec::new();
    let mut start = 0;
    let mut zeros = 0;
    for (i, &b) in data.iter().enumerate() {
        if b == 1 && zeros >= 2 {
            if start != 0 && i - zeros > start {
                units.push(&data[start..i - zeros]);
            }
            start = i + 1;
        }
        zeros = if b == 0 { zeros + 1 } else { 0 };
    }
    if start != 0 && data.len() - zeros > start {
        units.push(&data[start..data.len() - zeros]);
    }
    units
}

fn kind(h264: bool, unit: &[u8]) -> u8 {
    if h264 {
        unit[0] & 31
    } else {
        unit[0] >> 1 & 63
    }
}

pub(super) fn has_sps(h264: bool, data: &[u8]) -> bool {
    nals(data)
        .iter()
        .any(|u| kind(h264, u) == if h264 { 7 } else { 33 })
}

fn key(h264: bool, units: &[&[u8]]) -> Result<bool> {
    for unit in units {
        let ty = kind(h264, unit);
        if h264 && (1..=5).contains(&ty) {
            return Ok(ty == 5);
        }
        if !h264 && ty <= 31 {
            return Ok((16..=21).contains(&ty));
        }
    }
    Err("packet contains no VCL NAL".into())
}

fn parameter_types(h264: bool) -> &'static [u8] {
    if h264 { &[7, 8] } else { &[32, 33, 34] }
}

fn configuration<'a>(
    codec: Codec,
    header: &'a [u8],
    mut units: Vec<&'a [u8]>,
) -> Result<DecoderConfiguration> {
    let h264 = codec == Codec::H264;
    let mut data = Vec::new();
    units.extend(nals(header));
    for ty in parameter_types(h264) {
        let unit = units
            .iter()
            .find(|u| kind(h264, u) == *ty)
            .ok_or_else(|| format!("missing parameter set {ty}"))?;
        data.extend_from_slice(&[0, 0, 0, 1]);
        data.extend_from_slice(unit);
    }
    Ok(DecoderConfiguration::from_codec_private(codec, data)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(time: i64, data: &[u8]) -> Sample {
        Sample {
            data: data.to_vec(),
            time,
            clean: None,
        }
    }

    fn stamp(pts: i64, span: i64) -> Stamp {
        Stamp {
            pts: MediaTime::new(pts, TimeBase::MILLISECONDS),
            duration: Some(MediaTime::new(span, TimeBase::MILLISECONDS)),
        }
    }

    #[test]
    fn avc_uses_the_media_type_header_and_original_vfr_times() {
        let header = [0, 0, 1, 0x67, 100, 0, 0, 1, 0x68, 1];
        let mut output = Output::default();
        output.pending.extend([stamp(5, 80), stamp(85, 40)]);
        output
            .push(true, 50, &header, sample(50_000, &[0, 0, 1, 0x65, 1]))
            .unwrap();
        output
            .push(true, 50, &[], sample(850_000, &[0, 0, 0, 1, 0x41, 1]))
            .unwrap();
        let config = output.configuration.unwrap();
        assert_eq!(config.codec, Codec::H264);
        assert_eq!(config.packetization, Packetization::AnnexB);
        assert_eq!(
            config.description,
            [0, 0, 0, 1, 0x67, 100, 0, 0, 0, 1, 0x68, 1]
        );
        assert_eq!(output.packets[0].duration, stamp(5, 80).duration);
        assert_eq!(output.packets[1].pts, Some(stamp(85, 40).pts));
        assert!(output.packets[0].is_sync && !output.packets[1].is_sync);
        assert!(output.pending.is_empty());
    }

    #[test]
    fn hevc_uses_the_in_band_parameter_sets_and_rejects_dropped_gop_keys() {
        let mut output = Output::default();
        output.pending.extend([stamp(0, 40), stamp(40, 40)]);
        let key = [
            0, 0, 1, 64, 1, 0, 0, 1, 66, 1, 0, 0, 1, 68, 1, 0, 0, 1, 38, 1,
        ];
        output.push(false, 1, &[], sample(0, &key)).unwrap();
        assert_eq!(output.configuration.as_ref().unwrap().codec, Codec::Hevc);
        assert!(
            output
                .push(false, 1, &[], sample(400_000, &[0, 0, 1, 2, 1]))
                .is_err()
        );
    }

    #[test]
    fn rejects_replaced_parameter_sets_after_the_muxer_header() {
        for (avc, types) in [(true, &[0x67, 0x68][..]), (false, &[64, 66, 68][..])] {
            let mut header = Vec::new();
            for ty in types {
                header.extend_from_slice(&[0, 0, 0, 1, *ty, 1]);
            }
            let key = [0, 0, 1, if avc { 0x65 } else { 38 }, 1];
            for ty in types {
                let mut output = Output::default();
                output
                    .pending
                    .extend([stamp(0, 40), stamp(40, 40), stamp(80, 40)]);
                output.push(avc, 1, &header, sample(0, &key)).unwrap();
                let mut repeated = [0, 0, 1, *ty, 1].to_vec();
                repeated.extend_from_slice(&key);
                output
                    .push(avc, 1, &[], sample(400_000, &repeated))
                    .unwrap();
                repeated[4] = 2;
                let error = output
                    .push(avc, 1, &[], sample(800_000, &repeated))
                    .unwrap_err();
                assert!(error.to_string().contains("parameter set"));
                assert_eq!(output.packets.len(), 2);
            }
        }
    }

    #[test]
    fn disallows_reordering_missing_parameter_sets_and_malformed_samples() {
        let mut output = Output::default();
        output
            .pending
            .extend([stamp(0, 40), stamp(40, 40), stamp(80, 40)]);
        assert!(
            output
                .push(true, 50, &[], sample(400_000, &[0, 0, 1, 0x65]))
                .is_err()
        );
        assert!(
            output
                .push(true, 50, &[], sample(400_000, &[0, 0, 1, 0x65]))
                .is_err()
        );
        assert!(
            output
                .push(true, 50, &[], sample(800_000, &[0, 0, 1, 0, 0, 0]))
                .is_err()
        );
        assert!(output.packets.is_empty());
    }
}
