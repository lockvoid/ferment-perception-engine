#[test]
fn sdr_uses_limited_black_and_white_at_eight_and_ten_bits() {
    use ferment_engine_media::{
        ColorInfo, ColorMatrix, ColorRange, TransferCharacteristic, YcbcrFrame,
    };
    for depth in [8, 10] {
        let levels = |a: u8, b: u8| -> Vec<u8> {
            (0..256)
                .flat_map(|i| {
                    let value = if i % 16 < 8 { a } else { b };
                    if depth == 8 {
                        vec![value]
                    } else {
                        (u16::from(value) << 2).to_le_bytes().to_vec()
                    }
                })
                .collect()
        };
        let frame = YcbcrFrame {
            width: 16,
            height: 16,
            depth,
            subsampling: [1, 1],
            luma: levels(16, 235).into(),
            chroma: levels(128, 128).into(),
        };
        let rgb = frame
            .to_rgb24(ColorInfo {
                range: ColorRange::Limited,
                matrix: ColorMatrix::Bt709,
                transfer: TransferCharacteristic::Bt709,
                bits_per_channel: Some(depth as u8),
                ..Default::default()
            })
            .unwrap();
        for y in 0..16 {
            let row = &rgb.data[y * rgb.stride..][..16 * 3];
            assert!(row[..24].iter().all(|&v| v <= 2));
            assert!(row[24..].iter().all(|&v| v >= 252));
        }
    }
}
