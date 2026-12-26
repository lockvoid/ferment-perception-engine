//! VideoToolbox must shrink native planes before the CPU sees any samples.
#![cfg(target_os = "macos")]

use ferment_engine_media::{
    DecodeOptions, DecodeOutput, FrameBuffer, VideoFrame, VideoIo, platform::libav::LibavVideoIo,
};
use futures_executor::block_on;
use std::path::PathBuf;

fn first(name: &str) -> VideoFrame {
    let root = std::env::var_os("FERMENT_GATE_CLIPS")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gpu"));
    let mut decoder = block_on(LibavVideoIo.open_decoder_with(
        &root.join(name),
        0,
        DecodeOptions {
            output: DecodeOutput::GpuPlanes,
            ..Default::default()
        },
    ))
    .unwrap();
    block_on(decoder.decode_next()).unwrap().unwrap()
}

#[test]
fn scaled_hlg_keeps_the_native_signal() {
    let frame = first("hlg.mp4");
    let FrameBuffer::MacOS(pixel) = frame.buffer else {
        panic!("expected GPU planes")
    };
    let reduced = block_on(pixel.scaled_planes(64, 32)).unwrap();
    assert_eq!((reduced.width, reduced.height, reduced.depth), (64, 32, 10));
    assert_eq!(reduced.chroma_size(), [32, 16]);
    let luma = reduced.luma.as_chunks::<2>().0;
    for y in 0..32 {
        for (x, code) in [(8, 64), (24, 397), (40, 721), (56, 940)] {
            let sample = u16::from_le_bytes(luma[y * 64 + x]);
            assert!(sample.abs_diff(code) <= 1, "{x},{y}: {sample} != {code}");
        }
    }
    assert!(
        reduced
            .chroma
            .as_chunks::<2>()
            .0
            .iter()
            .all(|v| u16::from_le_bytes(*v) == 512)
    );
    let rgb = reduced.to_rgb24(frame.color).unwrap();
    assert!(rgb.data[3 * 8] < rgb.data[3 * 24] && rgb.data[3 * 24] < rgb.data[3 * 40]);
}

#[test]
fn sdr_uses_the_original_matrix_and_range() {
    let frame = first("ref16.mp4");
    let FrameBuffer::MacOS(pixel) = frame.buffer else {
        panic!("expected GPU planes")
    };
    assert!(block_on(pixel.scaled_planes(257, 256)).is_err());
    assert!(block_on(pixel.scaled_planes(0, 16)).is_err());
    let reduced = block_on(pixel.scaled_planes(96, 54)).unwrap();
    assert_eq!((reduced.width, reduced.height, reduced.depth), (96, 54, 8));
    assert_eq!(reduced.chroma_size(), [48, 27]);
    let rgb = reduced.to_rgb24(frame.color).unwrap();
    assert_eq!((rgb.width, rgb.height), (96, 54));
    assert!(rgb.data.iter().any(|&byte| byte > 220));
    assert!(rgb.data.iter().any(|&byte| byte < 30));
}

#[test]
fn scaled_422_preserves_vertical_chroma_resolution() {
    // SAFETY: the query takes a CoreMedia codec tag.
    if !unsafe {
        objc2_video_toolbox::VTIsHardwareDecodeSupported(
            objc2_core_media::kCMVideoCodecType_AppleProRes422Proxy,
        )
    } {
        return;
    }
    let frame = first("proxy.mov");
    let FrameBuffer::MacOS(pixel) = frame.buffer else {
        panic!("expected GPU planes")
    };
    let reduced = block_on(pixel.scaled_planes(128, 72)).unwrap();
    assert_eq!(reduced.chroma_size(), [64, 72]);
    assert_eq!(reduced.depth, 10);
    assert!(reduced.chroma.as_chunks::<4>().0.iter().all(|v| {
        u16::from_le_bytes([v[0], v[1]]).abs_diff(400) <= 2
            && u16::from_le_bytes([v[2], v[3]]).abs_diff(512) <= 2
    }));
}

#[test]
fn hdr_thumbnail_uses_the_planes_color_conversion() {
    let frame = first("hlg.mp4");
    let FrameBuffer::MacOS(ref pixel) = frame.buffer else {
        panic!()
    };
    let expected = block_on(pixel.scaled_planes(64, 32))
        .unwrap()
        .to_rgb24(frame.color)
        .unwrap();
    assert!(frame.scaled_cpu_rgb(64, 32).unwrap().data == expected.data);
}

#[test]
fn thumbnail_cannot_download_the_entire_surface() {
    let frame = first("ref16.mp4");
    let FrameBuffer::MacOS(ref pixel) = frame.buffer else {
        panic!()
    };
    assert!(block_on(pixel.scaled_planes(frame.width, frame.height)).is_err());
}

#[test]
fn rgb_thumbnail_rejects_a_full_size_gpu_copy() {
    let frame = first("hlg.mp4");
    assert!(frame.scaled_cpu_rgb(frame.width, frame.height).is_err());
}

#[test]
fn a_large_strip_cell_resizes_only_the_reduced_picture() {
    let frame = first("hlg.mp4");
    let (w, h) = (frame.width, frame.height);
    let edge = w.max(h) - 2;
    let reduced = ferment_engine_media::platform::libav::thumb_extent((w, h), edge);
    let rgb = frame.scaled_cpu_rgb(reduced.0, reduced.1).unwrap();
    for (width, height) in [(w, h), (w + 2, h + 2)] {
        let cell = frame.thumbnail_rgb(width, height).unwrap();
        assert_eq!((cell.width, cell.height), (width, height));
        assert!(cell.data == rgb.scaled_to(width, height).unwrap().data);
    }
    assert!(frame.thumbnail_rgb(0, h).is_err());
}
