//! Real VideoToolbox output, including every code at the right and bottom edges.
#![cfg(target_os = "macos")]

use ferment_engine_media::platform::libav::LibavVideoIo;
use ferment_engine_media::{
    DecodeAcceleration, DecodeOptions, DecodeOutput, DecodeSession, FrameBuffer, Result,
    VideoError, VideoFrame, VideoIo, YcbcrFrame,
};
use futures_executor::block_on;
use objc2_core_video::{
    CVPixelBufferGetBaseAddressOfPlane, CVPixelBufferGetBytesPerRowOfPlane,
    CVPixelBufferGetHeightOfPlane, CVPixelBufferGetPixelFormatType, CVPixelBufferGetPlaneCount,
    CVPixelBufferGetWidthOfPlane, CVPixelBufferLockBaseAddress, CVPixelBufferLockFlags,
    CVPixelBufferUnlockBaseAddress,
};
use std::path::PathBuf;

fn open(name: &str, output: DecodeOutput) -> Result<Box<dyn DecodeSession>> {
    let file = std::env::var_os("FERMENT_GATE_CLIPS")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gpu"))
        .join(name);
    let acceleration = if output == DecodeOutput::CpuPlanes {
        DecodeAcceleration::Software
    } else {
        DecodeAcceleration::Automatic
    };
    block_on(LibavVideoIo.open_decoder_with(
        &file,
        0,
        DecodeOptions {
            output,
            acceleration,
            ..Default::default()
        },
    ))
}

fn assert_codes(frame: &VideoFrame, reference: &YcbcrFrame, format: [u8; 4]) {
    let FrameBuffer::MacOS(pixel) = &frame.buffer else {
        panic!("expected GPU planes")
    };
    let buffer = pixel.as_cv_pixel_buffer();
    assert_eq!(
        CVPixelBufferGetPixelFormatType(buffer).to_be_bytes(),
        format
    );
    assert_eq!(CVPixelBufferGetPlaneCount(buffer), 2);
    let [cw, ch] = reference.chroma_size();
    let bytes = reference.bytes_per_code();
    let flags = CVPixelBufferLockFlags::ReadOnly;
    // SAFETY: frame owns the buffer. Copy only visible rows under its read lock.
    unsafe {
        assert_eq!(CVPixelBufferLockBaseAddress(buffer, flags), 0);
        for (i, width, height, expected) in [
            (0, reference.width, reference.height, &reference.luma),
            (1, cw, ch, &reference.chroma),
        ] {
            assert_eq!(CVPixelBufferGetWidthOfPlane(buffer, i), width as usize);
            assert_eq!(CVPixelBufferGetHeightOfPlane(buffer, i), height as usize);
            let base = CVPixelBufferGetBaseAddressOfPlane(buffer, i).cast::<u8>();
            let stride = CVPixelBufferGetBytesPerRowOfPlane(buffer, i);
            let row = width as usize * bytes * (i + 1);
            assert!(!base.is_null() && stride >= row);
            for (y, expected) in expected.chunks_exact(row).enumerate() {
                let actual = std::slice::from_raw_parts(base.add(y * stride), row);
                if bytes == 1 {
                    assert!(actual == expected, "8-bit plane {i}, row {y}");
                } else {
                    let words = |code: &[u8; 2]| u16::from_le_bytes(*code);
                    let expected = expected.as_chunks::<2>().0.iter().map(words);
                    let actual = actual.as_chunks::<2>().0.iter().map(|v| words(v) >> 6);
                    assert!(actual.eq(expected), "10-bit plane {i}, row {y}");
                }
            }
        }
        assert_eq!(CVPixelBufferUnlockBaseAddress(buffer, flags), 0);
    }
}

fn compare(name: &str, format: [u8; 4], gpu: &mut dyn DecodeSession) {
    let mut cpu = open(name, DecodeOutput::CpuPlanes).unwrap();
    let mut expected = Vec::new();
    while let Some(software) = block_on(cpu.decode_next()).unwrap() {
        let FrameBuffer::Ycbcr(reference) = software.buffer else {
            panic!("expected CPU planes")
        };
        let frame = block_on(gpu.decode_next()).unwrap().expect("missing frame");
        assert_eq!(frame.pts.seconds(), software.pts.seconds(), "{name}");
        assert_codes(&frame, &reference, format);
        expected.push((software.pts, reference));
    }
    println!("{name}: {} software and hardware pictures", expected.len());
    assert!(expected.len() >= 3, "{name}");
    assert!(block_on(gpu.decode_next()).unwrap().is_none());
    for i in [expected.len() - 1, 1, 8, 3] {
        let (pts, reference) = &expected[i];
        block_on(gpu.seek(*pts)).unwrap();
        let frame = block_on(gpu.decode_next()).unwrap().unwrap();
        assert_eq!(frame.pts.seconds(), pts.seconds(), "{name} after jump");
        assert_codes(&frame, reference, format);
    }
}

#[test]
fn vp9_planes() {
    for (name, tag) in [("vp9-8.mp4", *b"420v"), ("vp9-10.mp4", *b"x420")] {
        let gpu = open(name, DecodeOutput::GpuPlanes);
        // The engine has registered the supplemental VP9 decoder by now.
        // SAFETY: the query takes a CoreMedia codec tag.
        let supported = unsafe {
            objc2_video_toolbox::VTIsHardwareDecodeSupported(
                objc2_core_media::kCMVideoCodecType_VP9,
            )
        };
        if supported && std::env::var("FERMENT_QA_HIDE_GPU_DECODER").as_deref() != Ok("vp9") {
            compare(name, tag, &mut *gpu.unwrap());
        } else {
            assert!(matches!(gpu, Err(VideoError::BackendUnavailable(_))));
            let mut cpu = open(name, DecodeOutput::CpuPlanes).unwrap();
            let frame = block_on(cpu.decode_next()).unwrap().unwrap();
            assert!(matches!(frame.buffer, FrameBuffer::Ycbcr(_)));
        }
    }
}

#[test]
fn hidden_vp9_refuses_gpu_planes_but_keeps_software_available() {
    // QA overrides are cached once per process. Isolate this check from
    // parallel tests without mutating this process's environment.
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .env("FERMENT_QA_HIDE_GPU_DECODER", "vp9")
        .args(["--exact", "vp9_planes"])
        .status()
        .unwrap();
    assert!(status.success());
}

#[test]
fn av1_planes() {
    // Only run the positive AV1 path when the machine advertises AV1 decode.
    // SAFETY: the argument is the CoreMedia AV1 fourcc.
    let supported = unsafe {
        objc2_video_toolbox::VTIsHardwareDecodeSupported(objc2_core_media::kCMVideoCodecType_AV1)
    };
    for (name, tag) in [("av1-8.mp4", *b"420v"), ("av1-10.mp4", *b"x420")] {
        let gpu = open(name, DecodeOutput::GpuPlanes);
        if supported {
            compare(name, tag, &mut *gpu.unwrap());
        } else {
            assert!(matches!(gpu, Err(VideoError::BackendUnavailable(_))));
        }
    }
}

#[test]
fn open_gop_and_edit_list() {
    for name in ["ref16.mp4", "edit.mp4"] {
        compare(
            name,
            *b"420v",
            &mut *open(name, DecodeOutput::GpuPlanes).unwrap(),
        );
    }
}

#[test]
fn four_two_two_is_preserved_or_rejected() {
    for name in ["hevc-422.mp4", "h264-422.mp4"] {
        match open(name, DecodeOutput::GpuPlanes) {
            Ok(mut decoder) => compare(name, *b"x422", &mut *decoder),
            Err(error @ (VideoError::BackendUnavailable(_) | VideoError::UnsupportedCodec(_))) => {
                println!("{name}: refused at open: {error}");
            }
            Err(error) => panic!("{name}: {error}"),
        }
    }
}

#[test]
fn malformed_packets_do_not_create_a_picture() {
    if let Ok(mut decoder) = open("broken.mp4", DecodeOutput::GpuPlanes) {
        assert!(
            block_on(decoder.decode_next()).is_err(),
            "expected a decode error"
        );
    }
}

#[test]
fn leased_frames_survive_reuse_and_seek() {
    let mut gpu = open("ref16.mp4", DecodeOutput::GpuPlanes).unwrap();
    let frames: Vec<_> = (0..24)
        .map(|_| block_on(gpu.decode_next()).unwrap().unwrap())
        .collect();
    assert!(gpu.gpu_bytes() >= 24 * 256 * 256 * 3 / 2);
    block_on(gpu.seek(frames[8].pts)).unwrap();
    drop(block_on(gpu.decode_next()).unwrap().unwrap());
    let mut cpu = open("ref16.mp4", DecodeOutput::CpuPlanes).unwrap();
    for frame in &frames {
        let expected = block_on(cpu.decode_next()).unwrap().unwrap();
        let FrameBuffer::Ycbcr(planes) = expected.buffer else {
            panic!("missing CPU frame")
        };
        assert_codes(frame, &planes, *b"420v");
    }
    drop(frames);
    block_on(gpu.seek(ferment_engine_media::MediaTime::ZERO)).unwrap();
    assert_eq!(gpu.gpu_bytes(), 0);
}

#[test]
fn tiny_input_never_falls_back_to_cpu_under_gpu_planes() {
    let file =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/generated/h264-gop4.mp4");
    let options = DecodeOptions {
        output: DecodeOutput::GpuPlanes,
        ..Default::default()
    };
    match block_on(LibavVideoIo.open_decoder_with(&file, 0, options)) {
        Ok(mut gpu) => {
            let frame = block_on(gpu.decode_next()).unwrap().unwrap();
            assert!(matches!(frame.buffer, FrameBuffer::MacOS(_)));
        }
        Err(VideoError::BackendUnavailable(reason)) => assert!(!reason.is_empty()),
        Err(error) => panic!("expected hardware output or a named refusal: {error}"),
    }
}

#[test]
fn explicit_output_is_preserved_by_both_mac_entry_points() {
    use ferment_engine_media::platform::macos::{VideoToolboxDecoder, VideoToolboxVideoIo};
    let file = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gpu/ref16.mp4");
    for output in [
        DecodeOutput::CpuPlanes,
        DecodeOutput::Blocks,
        DecodeOutput::CpuRgba32Float,
    ] {
        let options = DecodeOptions {
            output,
            ..Default::default()
        };
        let decoder = block_on(VideoToolboxVideoIo.open_decoder_with(&file, 0, options));
        if output == DecodeOutput::CpuPlanes {
            let frame = block_on(decoder.unwrap().decode_next()).unwrap().unwrap();
            assert!(matches!(frame.buffer, FrameBuffer::Ycbcr(_)));
        } else {
            assert!(decoder.is_err());
        }
        assert!(VideoToolboxDecoder::open_with(&file, 0, options).is_err());
    }
}

#[test]
fn annex_b_transport_streams_keep_hardware_planes() {
    for name in ["ref16", "hevc-8"] {
        let mut gpu = open(&format!("{name}.ts"), DecodeOutput::GpuPlanes).unwrap();
        let mut cpu = open(&format!("{name}.mp4"), DecodeOutput::CpuPlanes).unwrap();
        let mut count = 0;
        while let Some(frame) = block_on(cpu.decode_next()).unwrap() {
            let FrameBuffer::Ycbcr(reference) = frame.buffer else {
                panic!()
            };
            let picture = block_on(gpu.decode_next()).unwrap().unwrap();
            assert_codes(&picture, &reference, *b"420v");
            count += 1;
        }
        assert!(count >= 3);
        assert!(block_on(gpu.decode_next()).unwrap().is_none());
    }
}

#[test]
fn mac_seek_never_returns_a_picture_before_a_fractional_tick() {
    for output in [DecodeOutput::GpuPlanes, DecodeOutput::CpuPlanes] {
        let mut decoder = open("ref16.mp4", output).unwrap();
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
    }
}

#[test]
fn direct_hardware_decode_rejects_interlaced_streams() {
    use ferment_engine_media::platform::macos::VideoToolboxDecoder;
    let file = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/import/avchd.mts");
    let options = DecodeOptions {
        output: DecodeOutput::GpuPlanes,
        ..Default::default()
    };
    assert!(matches!(
        VideoToolboxDecoder::open_with(&file, 0, options),
        Err(VideoError::BackendUnavailable(_))
    ));
}

#[test]
fn preview_planes_allow_a_resolution_hint_across_a_seek() {
    for (name, side) in [
        ("proxy.mov", 128),
        ("proxy.mov", 129),
        ("proxy.mov", 67),
        ("hlg.mp4", 128),
        ("ref16.mp4", 128),
    ] {
        let file = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/gpu")
            .join(name);
        check_preview_planes(&file, (256, 256), (side, side));
    }
}

#[test]
#[ignore = "FERMENT_GATE_CLIPS with 3840x2160, 10-bit HLG prores-4k.mov and hevc-4k.mov"]
fn uhd_preview_surfaces_match_the_frame_across_a_seek() {
    let root = PathBuf::from(std::env::var_os("FERMENT_GATE_CLIPS").unwrap());
    for name in ["prores-4k.mov", "hevc-4k.mov"] {
        for minimum in [(1920, 1080), (960, 540), (544, 306), (272, 153)] {
            check_preview_planes(&root.join(name), (3840, 2160), minimum);
        }
    }
}

fn check_preview_planes(file: &std::path::Path, source: (u32, u32), minimum: (u32, u32)) {
    let mut decoder = block_on(LibavVideoIo.open_decoder_with(
        file,
        0,
        DecodeOptions {
            output: DecodeOutput::GpuPlanes,
            output_size: Some(minimum),
            ..Default::default()
        },
    ))
    .unwrap();
    let first = block_on(decoder.decode_next()).unwrap().unwrap();
    block_on(decoder.seek(first.pts)).unwrap();
    let again = block_on(decoder.decode_next()).unwrap().unwrap();
    let extent = (first.width, first.height);
    eprintln!(
        "{:?} requested {minimum:?}, delivered {extent:?}",
        file.file_name().unwrap()
    );
    assert_eq!(first.pts, again.pts);
    assert_eq!(extent, (again.width, again.height));
    assert_eq!(first.color, again.color);
    assert!((minimum.0..=source.0).contains(&first.width));
    assert!((minimum.1..=source.1).contains(&first.height));
    assert_eq!(first.width * source.1, first.height * source.0);
    for picture in [first, again] {
        let FrameBuffer::MacOS(pixel) = &picture.buffer else {
            panic!("a resolution hint must not select a CPU decoder")
        };
        let buffer = pixel.as_cv_pixel_buffer();
        assert_eq!(CVPixelBufferGetWidthOfPlane(buffer, 0), extent.0 as usize);
        assert_eq!(CVPixelBufferGetHeightOfPlane(buffer, 0), extent.1 as usize);
    }
}
