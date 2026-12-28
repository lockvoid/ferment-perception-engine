//! Direct3D 11 hardware output. Open the shared planes on a second device
//! to test the same handles and ownership a renderer would receive.
#![cfg(windows)]

use std::path::PathBuf;

use ferment_engine_media::platform::libav::LibavVideoIo;
use ferment_engine_media::{
    DecodeAcceleration, DecodeOptions, DecodeOutput, DecodeSession, FrameBuffer, Result,
    VideoError, VideoFrame, VideoIo, YcbcrFrame,
};
use futures_executor::block_on;
#[path = "windows_planes/adapter.rs"]
mod adapter;
#[path = "windows_planes/reader.rs"]
mod reader;
use reader::Reader;

fn open(name: &str, options: DecodeOptions) -> Result<Box<dyn DecodeSession>> {
    let file = std::env::var_os("FERMENT_GATE_CLIPS")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gpu"))
        .join(name);
    block_on(LibavVideoIo.open_decoder_with(&file, 0, options))
}

#[test]
fn windows_planes_require_an_adapter() {
    let options = DecodeOptions {
        output: DecodeOutput::GpuPlanes,
        ..Default::default()
    };
    let error = open("ref16.mp4", options).unwrap_err();
    assert!(
        matches!(&error, VideoError::InvalidData(reason) if !reason.is_empty()),
        "{error}"
    );
}

fn software(name: &str) -> Box<dyn DecodeSession> {
    open(
        name,
        DecodeOptions {
            output: DecodeOutput::CpuPlanes,
            acceleration: DecodeAcceleration::Software,
            ..Default::default()
        },
    )
    .unwrap()
}

fn hardware(reader: &Reader, name: &str) -> Result<Box<dyn DecodeSession>> {
    open(
        name,
        DecodeOptions {
            adapter: Some(reader.adapter),
            output: DecodeOutput::GpuPlanes,
            ..Default::default()
        },
    )
}

fn next(decoder: &mut dyn DecodeSession) -> VideoFrame {
    block_on(decoder.decode_next())
        .unwrap()
        .expect("missing frame")
}

fn codes(frame: &VideoFrame) -> &YcbcrFrame {
    let FrameBuffer::Ycbcr(planes) = &frame.buffer else {
        panic!("software decoder did not return raw codes");
    };
    planes
}

fn compare(reader: &Reader, got: &VideoFrame, expected: &VideoFrame) {
    assert_eq!(got.pts, expected.pts);
    assert_eq!(got.color, expected.color);
    assert_eq!((got.width, got.height), (expected.width, expected.height));
    let reference = codes(expected);
    assert_eq!(reference.subsampling, [1, 1]);
    let FrameBuffer::D3d11(picture) = &got.buffer else {
        panic!("GpuPlanes returned something other than a D3D11 picture");
    };
    assert_eq!((picture.width(), picture.height()), (got.width, got.height));
    assert_eq!(picture.bit_depth() as u32, reference.depth);
    assert_eq!(picture.shift(), if reference.depth == 10 { 6 } else { 0 });
    let [y, uv] = picture.handles();
    for (handle, extent, chroma, cpu) in [
        (y, [got.width, got.height], false, &reference.luma),
        (uv, reference.chroma_size(), true, &reference.chroma),
    ] {
        let gpu = reader.plane(handle, extent, reference.depth, chroma);
        assert_eq!(gpu.len(), cpu.len());
        let mismatch = if reference.depth == 10 {
            gpu.as_chunks::<2>()
                .0
                .iter()
                .zip(cpu.as_chunks::<2>().0)
                .position(|(actual, reference)| {
                    u16::from_le_bytes(*actual) != u16::from_le_bytes(*reference) << 6
                })
        } else {
            gpu.iter().zip(cpu.iter()).position(|(a, b)| a != b)
        };
        assert_eq!(
            mismatch, None,
            "first differing code at {:?}, chroma={chroma}",
            got.pts
        );
    }
}

#[test]
#[ignore = "requires FERMENT_GATE_ADAPTER and an interactive D3D11 session"]
fn windows_planes_preview_hint_preserves_native_codes_and_seek() {
    let reader = Reader::new();
    for (name, count) in [("ref16.mp4", 24), ("hevc-8.mp4", 12), ("hlg.mp4", 3)] {
        let mut cpu = software(name);
        let frames: Vec<_> = (0..count).map(|_| next(&mut *cpu)).collect();
        let mut gpu = open(
            name,
            DecodeOptions {
                adapter: Some(reader.adapter),
                output: DecodeOutput::GpuPlanes,
                output_size: Some((128, 128)),
                ..Default::default()
            },
        )
        .unwrap();
        for index in [count - 1, 0, 1] {
            let expected = &frames[index];
            block_on(gpu.seek(expected.pts)).unwrap();
            let frame = next(&mut *gpu);
            // A minimum size hint may still yield full-size D3D11 planes.
            // Check both shared textures, colour metadata, extent and PTS.
            compare(&reader, &frame, expected);
        }
    }
}

fn exercise(reader: &Reader, name: &str, count: usize) {
    println!("{name}");
    let mut gpu = hardware(reader, name).unwrap();
    let mut cpu = software(name);
    let mut frames = Vec::with_capacity(count);
    assert!(
        gpu.gpu_bytes() > 0,
        "no surface allocated before open returned"
    );
    for _ in 0..count {
        let expected = next(&mut *cpu);
        let frame = next(&mut *gpu);
        compare(reader, &frame, &expected);
        frames.push(expected);
    }
    assert!(block_on(cpu.decode_next()).unwrap().is_none());
    assert!(block_on(gpu.decode_next()).unwrap().is_none());
    assert!(block_on(gpu.decode_next()).unwrap().is_none());
    for index in [count - 1, 1, count / 2, 0] {
        block_on(gpu.seek(frames[index].pts)).unwrap();
        compare(reader, &next(&mut *gpu), &frames[index]);
    }
    println!("{name} {count} frames, four seeks and drain verified");
}

#[test]
#[ignore = "requires FERMENT_GATE_ADAPTER and an interactive D3D11 session"]
fn windows_planes_first_frames_open_gop_edit_list_and_seeks() {
    let reader = Reader::new();
    for (name, count) in [
        ("ref16.mp4", 24),
        ("edit.mp4", 17),
        ("hevc-8.mp4", 12),
        ("vp9-8.mp4", 24),
        ("vp9-10.mp4", 24),
    ] {
        exercise(&reader, name, count);
    }
}

#[test]
#[ignore = "requires FERMENT_GATE_ADAPTER and an interactive D3D11 session"]
fn windows_planes_hevc_seek_discards_pending_output() {
    let reader = Reader::new();
    // Reordered HEVC pictures in both NV12 and P010.
    for (name, count) in [("hevc-8.mp4", 12), ("hlg.mp4", 3)] {
        let mut gpu = hardware(&reader, name).unwrap();
        let mut cpu = software(name);
        let frames: Vec<_> = (0..count).map(|_| next(&mut *cpu)).collect();
        for end in 1..=count {
            block_on(gpu.seek_sync(frames[0].pts)).unwrap();
            for expected in &frames[..end] {
                compare(&reader, &next(&mut *gpu), expected);
            }
        }
    }
}

#[test]
#[ignore = "requires FERMENT_GATE_ADAPTER and an interactive D3D11 session"]
fn windows_planes_known_p010_codes() {
    let reader = Reader::new();
    let mut gpu = hardware(&reader, "hlg.mp4").unwrap();
    let mut cpu = software("hlg.mp4");
    for _ in 0..3 {
        let reference = next(&mut *cpu);
        let planes = codes(&reference);
        assert_eq!(planes.depth, 10);
        for (i, code) in planes.luma.as_chunks::<2>().0.iter().enumerate() {
            assert_eq!(u16::from_le_bytes(*code), [64, 397, 721, 940][i % 256 / 64]);
        }
        assert!(
            planes
                .chroma
                .as_chunks::<2>()
                .0
                .iter()
                .all(|v| u16::from_le_bytes(*v) == 512)
        );
        compare(&reader, &next(&mut *gpu), &reference);
    }
}

#[test]
#[ignore = "requires FERMENT_GATE_ADAPTER and an interactive D3D11 session"]
fn windows_planes_seek_before_first_read_releases_the_buffered_picture() {
    let reader = Reader::new();
    let mut cpu = software("vp9-8.mp4");
    let frames: Vec<_> = (0..24).map(|_| next(&mut *cpu)).collect();
    for sync in [false, true] {
        let mut gpu = hardware(&reader, "vp9-8.mp4").unwrap();
        if sync {
            block_on(gpu.seek_sync(frames[20].pts)).unwrap();
            compare(&reader, &next(&mut *gpu), &frames[16]);
        } else {
            block_on(gpu.seek(frames[20].pts)).unwrap();
            compare(&reader, &next(&mut *gpu), &frames[20]);
        }
    }
}

#[test]
#[ignore = "requires FERMENT_GATE_ADAPTER and an interactive D3D11 session"]
fn windows_planes_held_pictures_outlive_the_codec_and_its_surface_pool() {
    let reader = Reader::new();
    let mut gpu = hardware(&reader, "ref16.mp4").unwrap();
    let frames: Vec<_> = (0..24).map(|_| next(&mut *gpu)).collect();
    let bytes = gpu.gpu_bytes();
    assert!(
        bytes > 24 * 256 * 256 * 3 / 2,
        "missing decoder pool or pairs: {bytes}"
    );
    block_on(gpu.seek(frames[8].pts)).unwrap();
    drop(next(&mut *gpu));
    drop(gpu);
    // Keep every handle alive through its picture, including across threads.
    std::thread::spawn(move || {
        let reader = Reader::new();
        let mut cpu = software("ref16.mp4");
        for frame in frames {
            compare(&reader, &frame, &next(&mut *cpu));
        }
    })
    .join()
    .unwrap();
}

#[test]
#[ignore = "requires FERMENT_GATE_ADAPTER and an interactive D3D11 session"]
fn windows_planes_reset_preserves_leases_and_rejects_stale_timeouts() {
    use ferment_engine_media::platform::windows::{
        abandon_d3d11, d3d11_generation, purge_d3d11, reset_d3d11,
    };
    // Reset affects a process-wide registry. Keep other tests' devices live.
    if std::env::var_os("FERMENT_TEST_DEVICE_RESET").is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .env("FERMENT_TEST_DEVICE_RESET", "1")
            .args([
                "--ignored",
                "--exact",
                "windows_planes_reset_preserves_leases_and_rejects_stale_timeouts",
            ])
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    let reader = Reader::new();
    let mut first = hardware(&reader, "ref16.mp4").unwrap();
    let old_generation = d3d11_generation();
    let picture = next(&mut *first);
    drop(next(&mut *first));
    drop(first);
    assert!(purge_d3d11() > 0);
    assert_eq!(purge_d3d11(), 0);
    reset_d3d11();
    let mut second = hardware(&reader, "ref16.mp4").unwrap();
    let replacement = d3d11_generation();
    assert!(replacement > old_generation);
    assert!(!abandon_d3d11(old_generation));
    assert_eq!(d3d11_generation(), replacement);
    let reference = next(&mut *software("ref16.mp4"));
    compare(&reader, &picture, &reference);
    compare(&reader, &next(&mut *second), &reference);
}

fn refused_at_open(reader: &Reader, name: &str) {
    match hardware(reader, name).unwrap_err() {
        VideoError::BackendUnavailable(reason) | VideoError::UnsupportedCodec(reason) => {
            assert!(!reason.is_empty());
            println!("{name} refused: {reason}");
        }
        error => panic!("{name}: unexpected error {error}"),
    }
}

#[test]
#[ignore = "requires FERMENT_GATE_ADAPTER and an interactive D3D11 session"]
fn windows_planes_refuse_unsupported_or_corrupt_streams_at_open() {
    let reader = Reader::new();
    for name in ["hevc-422.mp4", "h264-422.mp4", "broken.mp4"] {
        refused_at_open(&reader, name);
    }
    // A rejected stream must not poison the shared adapter.
    let mut gpu = hardware(&reader, "ref16.mp4").unwrap();
    compare(
        &reader,
        &next(&mut *gpu),
        &next(&mut *software("ref16.mp4")),
    );
}

#[test]
#[ignore = "requires FERMENT_GATE_ADAPTER and an interactive D3D11 session"]
fn windows_planes_av1_uses_hardware_or_requires_explicit_software() {
    let reader = Reader::new();
    for name in ["av1-8.mp4", "av1-10.mp4"] {
        let mut cpu = software(name);
        match hardware(&reader, name) {
            Ok(mut gpu) => {
                for _ in 0..3 {
                    compare(&reader, &next(&mut *gpu), &next(&mut *cpu));
                }
            }
            Err(VideoError::BackendUnavailable(reason) | VideoError::UnsupportedCodec(reason)) => {
                assert!(!reason.is_empty());
                println!("{name}: {reason}");
                for _ in 0..3 {
                    let frame = next(&mut *cpu);
                    assert_eq!(
                        codes(&frame).depth,
                        if name == "av1-8.mp4" { 8 } else { 10 }
                    );
                }
            }
            Err(error) => panic!("{name}: unexpected error {error}"),
        }
    }
}

#[test]
#[ignore = "requires FERMENT_GATE_ADAPTER and an interactive D3D11 session"]
fn windows_planes_seek_after_a_fractional_tick() {
    let reader = Reader::new();
    let mut gpu = hardware(&reader, "ref16.mp4").unwrap();
    let seek =
        ferment_engine_media::MediaTime::new(1, ferment_engine_media::TimeBase::MICROSECONDS);
    block_on(gpu.seek(seek)).unwrap();
    assert!(next(&mut *gpu).pts.seconds() >= seek.seconds());
}

#[test]
#[ignore = "requires FERMENT_GATE_ADAPTER and an interactive D3D11 session"]
fn windows_planes_strip_cell_can_be_larger_than_the_source() {
    let reader = Reader::new();
    let mut gpu = hardware(&reader, "ref16.mp4").unwrap();
    let frame = next(&mut *gpu);
    let (w, h) = (frame.width, frame.height);
    assert!(frame.scaled_cpu_rgb(w, h).is_err());
    for (width, height) in [(w, h), (w + 2, h + 2)] {
        let cell = frame.thumbnail_rgb(width, height).unwrap();
        assert_eq!((cell.width, cell.height), (width, height));
        assert_eq!(cell.data.len(), (width * height * 3) as usize);
    }
}
