//! Exercise the MOV demuxer through the public entry point. The HAP decoder
//! from libavcodec is deliberately absent from the engine's allowed codecs.
use ferment_engine_media::{
    BlockBuffers, BlockFormat, Codec, DecodeOptions, DecodeOutput, FrameBuffer, HapFormat, VideoIo,
    platform::libav::{LibavVideoIo, probe},
};
use futures_executor::block_on;
use std::path::PathBuf;

fn fixture(name: &str) -> PathBuf {
    std::env::var_os("FERMENT_TEST_FIXTURES")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures"))
        .join("hap")
        .join(name)
}

#[test]
fn all_intra_packets_support_exact_seeks_and_caller_storage() {
    for (name, hap, layout) in [
        ("hap", HapFormat::Hap, BlockFormat::Bc1),
        ("hap_alpha", HapFormat::Alpha, BlockFormat::Bc3),
        ("hap_q", HapFormat::Q, BlockFormat::Bc3YCoCg),
    ] {
        for packing in ["none-1", "snappy-1", "snappy-4"] {
            let path = fixture(&format!("{name}-{packing}.mov"));
            let info = probe(&path).unwrap();
            let stream = info.video_streams().next().unwrap();
            assert_eq!(stream.codec, Codec::Hap(hap));
            assert!(stream.all_keyframes && stream.is_rgb);
            assert_eq!(stream.has_alpha, hap == HapFormat::Alpha);
            let options = DecodeOptions {
                output: DecodeOutput::Blocks,
                ..Default::default()
            };
            let mut decoder = block_on(LibavVideoIo.open_decoder_with(&path, 0, options)).unwrap();
            let mut originals = Vec::new();
            for _ in 0..3 {
                let frame = block_on(decoder.decode_next()).unwrap().unwrap();
                let FrameBuffer::Blocks(ref blocks) = frame.buffer else {
                    panic!()
                };
                assert_eq!(blocks.planes().len(), 1);
                assert_eq!(blocks.planes()[0].format, layout);
                assert_eq!(blocks.planes()[0].width, 256);
                assert_eq!(blocks.planes()[0].height, 256);
                assert_eq!(
                    blocks.planes()[0].row_bytes() as usize * 64,
                    blocks.planes()[0].bytes().len()
                );
                originals.push((
                    frame.pts,
                    blocks.planes()[0].bytes().to_vec(),
                    frame.to_cpu_rgb().unwrap(),
                ));
            }
            assert_eq!(decoder.gpu_bytes(), 0);
            assert!(block_on(decoder.decode_next()).unwrap().is_none());
            let mut memory = vec![0u8; originals[0].1.len()];
            let pointer = memory.as_mut_ptr();
            let mut buffers = BlockBuffers::new(memory, Vec::new());
            for index in [2, 0, 1] {
                let (pts, expected, rgb) = &originals[index];
                block_on(decoder.seek(*pts)).unwrap();
                let frame = block_on(decoder.decode_next_into(&mut buffers))
                    .unwrap()
                    .unwrap();
                assert_eq!(frame.pts, *pts);
                let FrameBuffer::Blocks(ref blocks) = frame.buffer else {
                    panic!()
                };
                assert_eq!(blocks.planes()[0].bytes(), expected);
                assert_eq!(blocks.planes()[0].bytes().as_ptr(), pointer);
                assert_eq!(frame.to_cpu_rgb().unwrap().data, rgb.data);
            }
            let mut thumb = block_on(LibavVideoIo.open_decoder_with(
                &path,
                0,
                DecodeOptions::software_scaled((61, 43)),
            ))
            .unwrap();
            let f = block_on(thumb.decode_next()).unwrap().unwrap();
            assert_eq!((f.width, f.height), (61, 43));
            let FrameBuffer::Cpu(cpu) = f.buffer else {
                panic!()
            };
            assert!(cpu.data.iter().any(|&n| n > 0));
        }
    }
}

fn check_bars(frame: &ferment_engine_media::BlockFrame, over_white: bool) {
    let pixels = frame.to_bgra8(1280, 720).unwrap().packed_rgba8().unwrap();
    let mut color_error = 0;
    let mut alpha_error = 0;
    for (bar, color) in [
        0xbfbfbf, 0xbfbf00, 0x00bfbf, 0x00bf00, 0xbf00bf, 0xbf0000, 0x0000bf, 0x101010,
    ]
    .into_iter()
    .enumerate()
    {
        let off = (360 * 1280 + bar * 80 + 40) * 4;
        for (index, shift) in [16, 8, 0].into_iter().enumerate() {
            let multiplier = if over_white { 4 } else { 1 };
            let expected = (((color >> shift) & 255) * multiplier).min(255) as u8;
            color_error = color_error.max(pixels[off + index].abs_diff(expected));
        }
        assert_eq!(pixels[off + 3], 255);
    }
    if !matches!(
        frame.planes()[0].format,
        BlockFormat::Bc6hUnsigned | BlockFormat::Bc6hSigned
    ) {
        for y in 0..720 {
            let alpha = pixels[(y * 1280 + 960) * 4 + 3];
            alpha_error = alpha_error.max(alpha.abs_diff(((y * 255 + 359) / 719) as u8));
        }
    }
    println!("bars error {color_error} alpha {alpha_error}");
    assert!(color_error <= 4 && alpha_error <= 2);
}

fn exercise(path: &std::path::Path, expected: &str, reference: Option<&std::path::Path>) {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    println!("checking {}", path.file_name().unwrap().to_string_lossy());
    let info = probe(path).unwrap();
    let stream = info.video_streams().next().unwrap();
    let Codec::Hap(hap) = stream.codec else {
        panic!("{stream:?}")
    };
    assert!(stream.all_keyframes && stream.is_rgb);
    assert_eq!(stream.has_alpha, hap.has_alpha());
    let options = DecodeOptions {
        output: DecodeOutput::Blocks,
        ..Default::default()
    };
    let mut decoder =
        block_on(LibavVideoIo.open_decoder_with(path, stream.index, options)).unwrap();
    let mut frames = Vec::new();
    let mut maximum = 0;
    let mut process = reference.map(|file| {
        std::process::Command::new(std::env::var_os("FERMENT_FFMPEG").unwrap())
            .args(["-nostdin", "-v", "error", "-i"])
            .arg(file)
            .args([
                "-map",
                "0:v:0",
                "-frames:v",
                "3",
                "-pix_fmt",
                "bgra",
                "-f",
                "rawvideo",
                "-",
            ])
            .stdout(std::process::Stdio::piped())
            .spawn()
            .unwrap()
    });
    while let Some(frame) = block_on(decoder.decode_next()).unwrap() {
        let FrameBuffer::Blocks(blocks) = frame.buffer else {
            panic!()
        };
        let (w, h) = (frame.width, frame.height);
        if frames.is_empty() {
            let planes = blocks
                .planes()
                .iter()
                .map(|plane| {
                    assert_eq!(plane.width, w.next_multiple_of(4));
                    assert_eq!(plane.height, h.next_multiple_of(4));
                    format!("{:?}", plane.format)
                })
                .collect::<Vec<_>>()
                .join("+");
            let tag = std::str::from_utf8(&stream.codec_tag).unwrap();
            assert!(
                expected.starts_with(&format!("{tag} {planes} {w}x{h} ")),
                "{expected} {planes}"
            );
            if (w, h) == (1280, 720) {
                check_bars(&blocks, path.file_name().unwrap() == "hap-hdr-x4.mov");
            }
        }
        if frames.len() < 3
            && let Some(process) = &mut process
        {
            let pixels = blocks.to_bgra8(w, h).unwrap();
            let mut data = vec![0u8; pixels.data.len()];
            process
                .stdout
                .as_mut()
                .unwrap()
                .read_exact(&mut data)
                .unwrap();
            maximum = maximum.max(
                pixels
                    .data
                    .iter()
                    .zip(data)
                    .map(|(&a, b)| a.abs_diff(b))
                    .max()
                    .unwrap(),
            );
        }
        let mut hash = Sha256::new();
        for plane in blocks.planes() {
            hash.update(plane.bytes());
        }
        frames.push((frame.pts, hash.finalize()));
    }
    let count = frames.len();
    assert!(count > 0);
    assert_eq!(
        count,
        expected
            .split_whitespace()
            .last()
            .unwrap()
            .parse::<usize>()
            .unwrap()
    );
    for &(pts, ref hash) in frames.iter().rev() {
        block_on(decoder.seek(pts)).unwrap();
        let frame = block_on(decoder.decode_next()).unwrap().unwrap();
        assert_eq!(frame.pts, pts);
        let FrameBuffer::Blocks(blocks) = frame.buffer else {
            panic!()
        };
        let mut actual = Sha256::new();
        for plane in blocks.planes() {
            actual.update(plane.bytes());
        }
        assert_eq!(&actual.finalize(), hash);
    }
    println!(
        "format {hap:?} frames {count} seeks {count}, reference={} max={maximum}",
        process.is_some()
    );
    if let Some(mut process) = process {
        assert!(process.wait().unwrap().success());
        assert!(
            maximum
                <= if matches!(hap, HapFormat::Q | HapFormat::QAlpha) {
                    4
                } else {
                    2
                }
        );
    }
}

#[test]
fn hap_r_is_recognized_even_without_an_ffmpeg_codec_id() {
    exercise(
        &fixture("hap-r-vidvox-4-chunks.mov"),
        "Hap7 Bc7 1280x720 2",
        None,
    );
}

#[test]
#[ignore = "set FERMENT_VIDEO_SAMPLES to the separately supplied samples directory"]
fn external_hap_samples() {
    use sha2::{Digest, Sha256};
    let root =
        PathBuf::from(std::env::var_os("FERMENT_VIDEO_SAMPLES").expect("FERMENT_VIDEO_SAMPLES"));
    let fixtures = include_str!("fixtures/samples.toml")
        .parse::<toml::Table>()
        .unwrap();
    let mut count = 0;
    for item in fixtures["sample"].as_array().unwrap() {
        let name = item["name"].as_str().unwrap();
        if !name.starts_with("hap/") {
            continue;
        }
        let path = root.join(name);
        let digest = Sha256::digest(std::fs::read(&path).unwrap());
        assert_eq!(format!("{digest:x}"), item["sha256"].as_str().unwrap());
        let expected = item["expected"].as_str().unwrap();
        let reference = if std::env::var_os("FERMENT_FFMPEG").is_none()
            || expected.starts_with("HapH")
            || expected.starts_with("Hap7")
        {
            None
        } else if name.contains("touchdesigner") || name == "hap/hap-q-alpha.mov" {
            Some(
                PathBuf::from(
                    std::env::var_os("FERMENT_HAP_SHORT_HEADERS")
                        .expect("short section header references"),
                )
                .join(path.file_name().unwrap()),
            )
        } else {
            Some(path.clone())
        };
        exercise(&path, expected, reference.as_deref());
        count += 1;
    }
    assert_eq!(count, 16);
}

#[test]
#[ignore = "set FERMENT_FFMPEG to the matching FFmpeg CLI"]
fn synthetic_hap_matches_the_reference_decoder() {
    for (name, description) in [
        ("hap", "Hap1 Bc1"),
        ("hap_alpha", "Hap5 Bc3"),
        ("hap_q", "HapY Bc3YCoCg"),
    ] {
        for packing in ["none-1", "snappy-1", "snappy-4"] {
            let path = fixture(&format!("{name}-{packing}.mov"));
            exercise(&path, &format!("{description} 256x256 3"), Some(&path));
        }
    }
}

#[test]
fn invalid_storage_preserves_the_next_texture() {
    let options = DecodeOptions {
        output: DecodeOutput::Blocks,
        ..Default::default()
    };
    let path = fixture("hap-snappy-1.mov");
    let mut decoder = block_on(LibavVideoIo.open_decoder_with(&path, 0, options)).unwrap();
    let first = block_on(decoder.decode_next()).unwrap().unwrap();
    let second = block_on(decoder.decode_next()).unwrap().unwrap();
    let FrameBuffer::Blocks(blocks) = &first.buffer else {
        panic!()
    };
    let mut good = BlockBuffers::new(vec![0; blocks.planes()[0].bytes().len()], vec![]);
    let mut bad = BlockBuffers::new(vec![], vec![]);
    block_on(decoder.seek(first.pts)).unwrap();
    let held = block_on(decoder.decode_next_into(&mut good))
        .unwrap()
        .unwrap();
    assert_eq!(held.pts, first.pts);
    assert!(block_on(decoder.decode_next_into(&mut good)).is_err());
    assert!(block_on(decoder.decode_next_into(&mut bad)).is_err());
    drop(held);
    let retry = block_on(decoder.decode_next_into(&mut good))
        .unwrap()
        .unwrap();
    assert_eq!(retry.pts, second.pts);
    block_on(decoder.seek(second.pts)).unwrap();
    assert!(block_on(decoder.decode_next_into(&mut bad)).is_err());
    assert_eq!(
        block_on(decoder.decode_next()).unwrap().unwrap().pts,
        second.pts
    );
}

#[test]
fn exact_texture_seek_does_not_round_back_to_the_last_picture() {
    let options = DecodeOptions {
        output: DecodeOutput::Blocks,
        ..Default::default()
    };
    let path = fixture("hap-snappy-1.mov");
    let mut decoder = block_on(LibavVideoIo.open_decoder_with(&path, 0, options)).unwrap();
    let seek =
        ferment_engine_media::MediaTime::new(1, ferment_engine_media::TimeBase::MICROSECONDS);
    block_on(decoder.seek(seek)).unwrap();
    assert!(
        block_on(decoder.decode_next())
            .unwrap()
            .unwrap()
            .pts
            .seconds()
            >= seek.seconds()
    );
    block_on(decoder.seek_sync(seek)).unwrap();
    assert_eq!(
        block_on(decoder.decode_next()).unwrap().unwrap().pts.value,
        0
    );
}
