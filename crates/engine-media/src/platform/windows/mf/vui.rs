//! Some hardware MFTs return the negotiated color attributes unchanged but
//! omit VUI color tags from SPS units. Stamp the negotiated values on SPS
//! units and keep all other packets byte-for-byte.
use super::MfResult as Result;
use crate::TransferCharacteristic;
pub(super) use crate::platform::libav::vui::stamp_sps;

#[derive(Clone, Copy)]
pub(super) struct Vui {
    pub h264: bool,
    pub transfer: TransferCharacteristic,
}

/// Use the same limited-range BT.709 signalling for software h264_mf.
/// Both MF_MT_MPEG_SEQUENCE_HEADER and repeated headers use Annex B.
pub(crate) fn stamp_avc_header(bytes: &[u8]) -> crate::Result<Vec<u8>> {
    stamp_proxy_header(bytes, [0, 1, 1, 1])
}

/// A proxy retains source signalling, including partially unspecified tags.
/// These are the H.264 full-range flag and the three H.273 identifiers.
pub(crate) fn stamp_proxy_header(bytes: &[u8], tags: [i32; 4]) -> crate::Result<Vec<u8>> {
    if !super::packet::has_sps(true, bytes) {
        return Ok(bytes.to_vec());
    }
    stamp_sps(bytes, true, tags)
        .map_err(|e| crate::VideoError::InvalidData(format!("h264_mf header: {e}")))
}

impl Vui {
    /// Rewrite an Annex B parameter-set header or an access unit with SPS.
    /// The filter operates on encoded bytes and never opens a decoder.
    pub(super) fn stamp(self, data: &[u8]) -> Result<Vec<u8>> {
        let (primaries, trc, matrix) = match self.transfer {
            TransferCharacteristic::Pq => (9, 16, 9),
            TransferCharacteristic::Hlg => (9, 18, 9),
            _ => (1, 1, 1),
        };
        stamp_sps(data, self.h264, [0, primaries, trc, matrix])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Synthetic 1920x1080 color bars, 25 fps. The SPS units have
    // unspecified primaries / transfer / matrix (2 / 2 / 2).
    #[test]
    fn adds_missing_color_signalling_to_annex_b_sps() {
        let avc = b"\0\0\0\x01\x67\x64\0\x28\xac\xb4\x03\xc0\x11\x3f\x2c\xd4\x08\x08\x09\0\0\x03\0\x01\0\0\x03\0\x32\x0f\x18\x32\xa0\0\0\0\x01\x68\xef\x0f\xcb";
        let hevc = b"\0\0\0\x01\x40\x01\x0c\x01\xff\xff\x02\x20\0\0\x03\0\x90\0\0\x03\0\0\x03\0\x78\xba\x02\x40\0\0\0\x01\x42\x01\x01\x02\x20\0\0\x03\0\x90\0\0\x03\0\0\x03\0\x78\xa0\x03\xc0\x80\x10\xe4\xd9\x6e\xa4\x93\x2b\x9a\x81\x01\x01\x02\0\0\x03\0\x02\0\0\x03\0\x32\x10\0\0\0\x01\x44\x01\xc1\x72\xb4\x62\x40";
        for (transfer, input, expected) in [
            (
                TransferCharacteristic::Bt709,
                avc.as_slice(),
                [0xd4, 0x04, 0x04, 0x05],
            ),
            (
                TransferCharacteristic::Pq,
                hevc.as_slice(),
                [0x84, 0x88, 0x04, 0x82],
            ),
            (
                TransferCharacteristic::Hlg,
                hevc.as_slice(),
                [0x84, 0x89, 0x04, 0x82],
            ),
        ] {
            let filter = Vui {
                h264: transfer == TransferCharacteristic::Bt709,
                transfer,
            };
            let tagged = filter.stamp(input).unwrap();
            assert!(tagged.windows(4).any(|w| w == expected));
            assert_eq!(filter.stamp(&tagged).unwrap(), tagged);
            if filter.h264 {
                assert_eq!(stamp_avc_header(input).unwrap(), tagged);
                assert_eq!(stamp_avc_header(&tagged).unwrap(), tagged);
                let partial = stamp_proxy_header(input, [0, 2, 2, 1]).unwrap();
                assert!(partial.windows(4).any(|w| w == [0xd4, 0x08, 0x08, 0x05]));
                let hlg = stamp_proxy_header(input, [0, 9, 18, 9]).unwrap();
                assert!(hlg.windows(4).any(|w| w == [0xd4, 0x24, 0x48, 0x25]));
                let picture = b"\0\0\x01\x41\x9a";
                assert_eq!(stamp_avc_header(picture).unwrap(), picture);
            }
        }
    }
}
