use super::{HapFormat::*, *};
use crate::{BlockBuffers, BlockFrame};
use std::time::Duration;
fn section(kind: u8, data: &[u8], wide: bool) -> Vec<u8> {
    let size = (data.len() as u32).to_le_bytes();
    let mut packet = if wide {
        vec![0, 0, 0, kind]
    } else {
        vec![size[0], size[1], size[2], kind]
    };
    if wide {
        packet.extend_from_slice(&size);
    }
    packet.extend_from_slice(data);
    packet
}
fn table(payload: &[u8], method: u8, size: u32, offsets: Option<[u32; 2]>) -> Vec<u8> {
    let mut instructions = section(2, &[method, method], false);
    instructions.extend(section(3, &size.to_le_bytes().repeat(2), true));
    if let Some(offsets) = offsets {
        instructions.extend(section(4, &offsets.map(u32::to_le_bytes).concat(), false));
    }
    let mut data = section(1, &instructions, true);
    data.extend(payload);
    section(0xcb, &data, true)
}

#[test]
fn mixed_header_sizes_and_explicit_offsets_are_respected() {
    let mut reader = Reader::default();
    for (offsets, expected) in [(None, (4, 7)), (Some([8, 0]), (7, 4))] {
        let data = table(&[[4u8; 8], [7; 8]].concat(), 10, 8, offsets);
        let frame = reader.parse(Hap, (8, 4), &data).unwrap();
        let mut result = [0u8; 16];
        frame.unpack([&mut result, &mut []]).unwrap();
        assert_eq!(
            result,
            [[expected.0; 8], [expected.1; 8]].concat().as_slice()
        );
    }
}

#[test]
fn damaged_packets_are_errors_before_allocation() {
    let valid = table(&[17; 16], 10, 8, None);
    let mut reader = Reader::default();
    for count in 0..valid.len() {
        assert!(reader.parse(Hap, (8, 4), &valid[..count]).is_err());
    }
    let wrong = snap::raw::Encoder::new().compress_vec(&[33; 15]).unwrap();
    for packet in [
        vec![0xff, 0xff, 0xff, 0xab, 0],
        section(0xab, &[1; 17], false),
        section(0xae, &[1; 16], false),
        section(0xbb, &wrong, true),
        section(0xab, &[5; 15], false),
        table(&[7; 16], 10, 8, Some([0, 9])),
        table(&[7; 16], 10, u32::MAX, None),
        table(&[7; 16], 13, 8, None),
        table(&[7; 16], 10, 8, Some([0, u32::MAX])),
        table(&[7; 16], 11, 8, None),
    ] {
        assert!(reader.parse(Hap, (8, 4), &packet).is_err());
    }
    let incomplete = section(
        0x0d,
        &[
            section(0xaf, &[1; 32], false),
            section(0xa1, &[1; 8], false),
        ]
        .concat(),
        true,
    );
    assert!(reader.parse(QAlpha, (8, 4), &incomplete).is_err());
    let bad_snappy = section(0xbb, &[16, 0, 0], false);
    let frame = reader.parse(Hap, (8, 4), &bad_snappy).unwrap();
    assert!(frame.unpack([&mut [0; 16], &mut []]).is_err());
}

// One colour per block. BC7 mode 6 and BC6H mode 11 carry two identical
// endpoints. All interpolation selectors, including the anchor, are zero.
fn tile(kind: u8, index: u8) -> Vec<u8> {
    let c = 40 + index * 20;
    let n = u128::from(c);
    match kind {
        1 => vec![c, 0, 0, 0, 0, 0, 0, 0],
        2 | 3 => {
            let rgb = (n + 290) | ((n + 200) << 10) | ((n + 120) << 20);
            (3 | (rgb << 5) | (rgb << 35)).to_le_bytes().to_vec()
        }
        12 => {
            let mut bits = 64u128;
            for (channel, value) in [n, 220 - n, n + 32, 254].into_iter().enumerate() {
                bits |= ((value >> 1) * 129) << (7 + 14 * channel);
            }
            bits.to_le_bytes().to_vec()
        }
        15 => {
            let mut tile = vec![0u8; 16];
            tile[0] = c;
            tile[8..10].copy_from_slice(&0x8400u16.to_le_bytes());
            tile
        }
        _ => unreachable!(),
    }
}

#[test]
fn partial_edge_tiles_survive_each_layout_and_outer_header_size() {
    let mut reader = Reader::default();
    for (hap, kind) in [(QAlpha, 15), (AlphaOnly, 1), (R, 12), (Hdr, 2), (Hdr, 3)] {
        let mosaic = |kind| (0..6).flat_map(|i| tile(kind, i)).collect::<Vec<_>>();
        let primary = mosaic(kind);
        let alpha = if hap == QAlpha { mosaic(1) } else { Vec::new() };
        for wide in [true, false] {
            let mut packet = section(0xa0 | kind, &primary, wide);
            if hap == QAlpha {
                packet.extend(section(0xa1, &alpha, !wide));
            }
            if hap == QAlpha || wide {
                packet = section(0x0d, &packet, wide);
            }
            let parsed = reader.parse(hap, (9, 7), &packet).unwrap();
            let mut out = BlockBuffers::new(vec![0; primary.len()], vec![0; alpha.len()]);
            parsed.unpack(out.prepare(&parsed.layout).unwrap()).unwrap();
            let picture = BlockFrame {
                buffers: BlockFrame::storage(&out),
                width: 9,
                height: 7,
                color: Default::default(),
                dxv: None,
                read_time: Duration::ZERO,
                unpack_time: Duration::ZERO,
            };
            assert_eq!(picture.planes()[0].bytes(), primary);
            if hap == QAlpha {
                assert_eq!(picture.planes()[1].bytes(), alpha);
            }
            let rgba = picture.to_bgra8(9, 7).unwrap().packed_rgba8().unwrap();
            for y in 0..7 {
                for x in 0..9 {
                    let rgba = &rgba[(y * 9 + x) * 4..][..4];
                    let c = 40 + ((y / 4) * 3 + x / 4) as u8 * 20;
                    match hap {
                        AlphaOnly => assert_eq!(rgba, [c, c, c, 255]),
                        QAlpha => assert_eq!(rgba[3], c),
                        R => assert_eq!(rgba, [c, 220 - c, c + 32, 254]),
                        Hdr => assert_eq!(rgba[3], 255),
                        _ => unreachable!(),
                    }
                }
            }
            assert!(!out.available());
            drop(picture);
            assert!(out.available());
        }
    }
}
