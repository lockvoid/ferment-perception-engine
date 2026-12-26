use ferment_engine_media::*;
use futures_executor::block_on;

#[test]
#[cfg(not(windows))]
fn no_hardware_frame_download() {
    fn check(dir: &std::path::Path) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let file = entry.unwrap().path();
            if file.is_dir() {
                check(&file);
            } else if file.extension().is_some_and(|ext| ext == "rs") {
                assert!(
                    !std::fs::read_to_string(&file)
                        .unwrap()
                        .contains("av_hwframe_transfer_data"),
                    "{}",
                    file.display()
                );
            }
        }
    }
    check(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src")
            .as_path(),
    );
}

#[test]
fn sdr_planes_are_available_without_hardware() {
    let path = std::env::var_os("FERMENT_GATE_CLIPS")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gpu")
        })
        .join("ref16.mp4");
    block_on(async {
        let mut decoder = platform::libav::LibavVideoIo
            .open_decoder_with(
                &path,
                0,
                DecodeOptions {
                    output: DecodeOutput::CpuPlanes,
                    acceleration: DecodeAcceleration::Software,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        let frame = decoder.decode_next().await.unwrap().unwrap();
        assert!(matches!(frame.buffer, FrameBuffer::Ycbcr(_)));
    });
}

#[test]
fn software_pictures_preserve_codes_and_seek() {
    let root = std::env::var_os("FERMENT_GATE_CLIPS")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gpu")
        });
    for file in [
        "ref16.mp4",
        "edit.mp4",
        "vp9-8.mp4",
        "vp9-10.mp4",
        "av1-8.mp4",
        "av1-10.mp4",
        "hevc-422.mp4",
        "h264-422.mp4",
    ] {
        block_on(async {
            let mut decoder = platform::libav::LibavVideoIo
                .open_decoder_with(
                    &root.join(file),
                    0,
                    DecodeOptions {
                        output: DecodeOutput::CpuPlanes,
                        acceleration: DecodeAcceleration::Software,
                        ..Default::default()
                    },
                )
                .await
                .unwrap();
            let mut frames = Vec::new();
            while let Some(frame) = decoder.decode_next().await.unwrap() {
                let FrameBuffer::Ycbcr(planes) = frame.buffer else {
                    panic!("unexpected buffer in {file}")
                };
                frames.push((frame.pts, planes));
            }
            assert!(frames.len() >= 3);
            assert_eq!(decoder.gpu_bytes(), 0);
            assert!(decoder.decode_next().await.unwrap().is_none());
            for &(pts, ref codes) in frames.iter().rev().step_by(3) {
                decoder.seek(pts).await.unwrap();
                let frame = decoder.decode_next().await.unwrap().unwrap();
                assert_eq!(frame.pts, pts, "{file}");
                let FrameBuffer::Ycbcr(planes) = frame.buffer else {
                    panic!()
                };
                assert!(
                    planes.luma == codes.luma && planes.chroma == codes.chroma,
                    "{file} {pts:?}"
                );
            }
            println!("{file} {} CPU pictures and seeks verified", frames.len());
        });
    }
}

#[test]
fn software_seek_after_zero_skips_the_first_picture() {
    let path = std::env::var_os("FERMENT_GATE_CLIPS")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gpu")
        })
        .join("ref16.mp4");
    block_on(async {
        let options = DecodeOptions {
            output: DecodeOutput::CpuPlanes,
            ..Default::default()
        };
        let mut decoder = platform::libav::LibavVideoIo
            .open_decoder_with(&path, 0, options)
            .await
            .unwrap();
        let target = MediaTime::new(1, TimeBase::MICROSECONDS);
        decoder.seek(target).await.unwrap();
        assert!(decoder.decode_next().await.unwrap().unwrap().pts.seconds() >= target.seconds());
    });
}
