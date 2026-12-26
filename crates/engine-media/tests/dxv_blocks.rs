//! Compressed DXV samples and the normal software path must agree.
//! The software decoder receives the original packet via libavcodec.
use ferment_engine_media::{
    BlockFormat, DecodeAcceleration, DecodeOptions, DecodeOutput, DxvFormat, FrameBuffer, VideoIo,
    platform::libav::{LibavVideoIo, probe},
};
use futures_executor::block_on;
use std::path::{Path, PathBuf};

fn check(path: &Path, format: DxvFormat) -> [u8; 4] {
    let info = probe(path).unwrap();
    let stream = info.video_streams().next().unwrap();
    assert_eq!(stream.dxv, Some(format));
    assert!(stream.is_rgb && stream.all_keyframes);
    assert_eq!(stream.has_alpha, format.has_alpha());
    let open = |output| {
        block_on(LibavVideoIo.open_decoder_with(
            path,
            stream.index,
            DecodeOptions {
                output,
                acceleration: DecodeAcceleration::Software,
                ..Default::default()
            },
        ))
        .unwrap()
    };
    let mut direct = open(DecodeOutput::Blocks);
    let mut software = open(DecodeOutput::CpuBgra8);
    let mut maximum = [0u8; 4];
    let mut count = 0;
    let mut first = None;
    let mut bars = 0;
    let mut alpha = 0;
    while let Some(frame) = block_on(direct.decode_next()).unwrap() {
        let reference = block_on(software.decode_next()).unwrap().unwrap();
        assert_eq!(frame.pts, reference.pts);
        let FrameBuffer::Blocks(ref blocks) = frame.buffer else {
            panic!()
        };
        assert_eq!(blocks.dxv, Some(format));
        let (w, h) = (frame.width, frame.height);
        let (first_format, has_chroma) = match format {
            DxvFormat::Dxt1 => (BlockFormat::Bc1, false),
            DxvFormat::Dxt5 => (BlockFormat::Bc3, false),
            DxvFormat::Ycg6 => (BlockFormat::Bc4, true),
            DxvFormat::Yg10 => (BlockFormat::Bc5, true),
        };
        assert_eq!(blocks.planes()[0].format, first_format);
        assert_eq!(blocks.planes().len(), 1 + usize::from(has_chroma));
        if has_chroma {
            let plane = &blocks.planes()[1];
            assert_eq!(plane.format, BlockFormat::Bc5);
            assert_eq!(plane.width, w.div_ceil(2).next_multiple_of(4));
            assert_eq!(plane.height, h.div_ceil(2).next_multiple_of(4));
        }
        let FrameBuffer::Cpu(cpu) = reference.buffer else {
            panic!()
        };
        let actual = blocks.to_bgra8(w, h).unwrap();
        if count == 0 {
            first = Some((frame.pts, actual.clone()));
            if (w, h) == (1280, 720) {
                for (bar, color) in [
                    0xbfbfbfu32,
                    0xbfbf00,
                    0x00bfbf,
                    0x00bf00,
                    0xbf00bf,
                    0xbf0000,
                    0x0000bf,
                    0x101010,
                ]
                .into_iter()
                .enumerate()
                {
                    let offset = 360 * actual.stride + (bar * 80 + 40) * 4;
                    for i in 0..3 {
                        bars = bars.max(actual.data[offset + i].abs_diff((color >> (8 * i)) as u8));
                    }
                }
                if format.has_alpha() {
                    for y in 0..720 {
                        alpha = alpha.max(
                            actual.data[y * actual.stride + 960 * 4 + 3]
                                .abs_diff(((y * 255 + 359) / 719) as u8),
                        );
                    }
                }
            }
        }
        for (row, expected) in actual
            .data
            .chunks_exact(actual.stride)
            .zip(cpu.data.chunks_exact(cpu.stride))
        {
            for (i, (&a, &b)) in row.iter().zip(expected).enumerate() {
                maximum[i % 4] = maximum[i % 4].max(a.abs_diff(b));
            }
        }
        count += 1;
    }
    assert!(block_on(software.decode_next()).unwrap().is_none());
    let (pts, expected) = first.unwrap();
    block_on(direct.seek(pts)).unwrap();
    let after = block_on(direct.decode_next()).unwrap().unwrap();
    let FrameBuffer::Blocks(blocks) = after.buffer else {
        panic!()
    };
    assert_eq!(
        blocks.to_bgra8(after.width, after.height).unwrap().data,
        expected.data
    );
    println!(
        "{} {format:?} frames={count} BGRA_max={maximum:?} bars={bars} alpha={alpha}",
        path.file_name().unwrap().to_string_lossy()
    );
    assert!(bars <= 4 && alpha <= 2);
    maximum
}

#[test]
fn four_layouts_keep_their_swatches_and_visible_extents() {
    let root = std::env::var_os("FERMENT_TEST_FIXTURES")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures"))
        .join("import");
    let mut maximum = 0;
    for (name, kind) in [
        ("dxv.mov", DxvFormat::Dxt1),
        ("dxv-normal-alpha.mov", DxvFormat::Dxt5),
        ("dxv-normal-alpha-straight.mov", DxvFormat::Dxt5),
        ("dxv-hq.mov", DxvFormat::Ycg6),
        ("dxv-hq-alpha.mov", DxvFormat::Yg10),
        ("dxv-hq-alpha-straight.mov", DxvFormat::Yg10),
    ] {
        let errors = check(&root.join(name), kind);
        maximum = maximum.max(*errors.iter().max().unwrap());
    }
    assert!(maximum <= 2);
}

#[test]
#[ignore = "FERMENT_VIDEO_SAMPLES must point to the separately supplied samples"]
fn external_dxv_samples() {
    use sha2::{Digest, Sha256};
    let root = PathBuf::from(std::env::var_os("FERMENT_VIDEO_SAMPLES").unwrap());
    let fixtures = include_str!("fixtures/samples.toml")
        .parse::<toml::Table>()
        .unwrap();
    let mut count = 0;
    for item in fixtures["sample"].as_array().unwrap() {
        let name = item["name"].as_str().unwrap();
        if !name.starts_with("dxv/") {
            continue;
        }
        let path = root.join(name);
        let digest = Sha256::digest(std::fs::read(&path).unwrap());
        assert_eq!(format!("{digest:x}"), item["sha256"].as_str().unwrap());
        let tag = item["expected"]
            .as_str()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap();
        let errors = check(
            &path,
            DxvFormat::from_tag(tag.as_bytes().try_into().unwrap()).unwrap(),
        );
        assert!(errors.into_iter().all(|e| e <= 2));
        count += 1;
    }
    assert_eq!(count, 3);
}
