//! Presentation times of streams whose container stores only decode times,
//! thumbnails of native pictures and the levels of a full-range clip's
//! proxy. The clips are synthetic; tests/fixtures/review/README.md has the
//! recipes.

use std::path::{Path, PathBuf};

use ferment_engine_media::platform::libav::LibavVideoIo;
use ferment_engine_media::{
    DecodeAcceleration, DecodeOptions, DecodeOutput, MediaTime, TimeBase, VideoFrame, VideoIo,
};
use futures_executor::block_on;

/// `FERMENT_TEST_FIXTURES` names the fixtures folder on a machine that has
/// no checkout.
fn fixture(name: &str) -> PathBuf {
    std::env::var_os("FERMENT_TEST_FIXTURES")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures"))
        .join("review")
        .join(name)
}

fn software() -> DecodeOptions {
    DecodeOptions {
        output: DecodeOutput::CpuBgra8,
        acceleration: DecodeAcceleration::Software,
        ..Default::default()
    }
}

/// The same bitstream decodes to the same bytes, whatever carries it.
fn signature(picture: &VideoFrame) -> u64 {
    let pixels = picture.to_cpu_rgb().unwrap();
    pixels
        .data
        .iter()
        .fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
            (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
        })
}

fn millis(picture: &VideoFrame) -> i64 {
    (picture.pts.seconds() * 1000.).round() as i64
}

/// Every picture of a clip: its time in milliseconds and its signature.
fn pictures(name: &str) -> Vec<(i64, u64)> {
    let mut decoder =
        block_on(LibavVideoIo.open_decoder_with(&fixture(name), 0, software())).unwrap();
    let mut pictures = Vec::new();
    while let Some(picture) = block_on(decoder.decode_next()).unwrap() {
        pictures.push((millis(&picture), signature(&picture)));
    }
    pictures
}

/// AVI stores decode times only. The pictures must still come out in their
/// presentation order, one frame apart, and a seek to any picture's time must
/// land on that picture. Each clip has three groups of pictures: a seek to
/// the pictures shown just before a key picture finds a sync point that
/// cannot give them, and has to start one group earlier.
fn presented_like_the_mp4(avi: &str, mp4: &str) {
    let (in_avi, in_mp4) = (pictures(avi), pictures(mp4));
    assert_eq!(in_avi.len(), 50);
    assert_eq!(
        in_avi.iter().map(|picture| picture.1).collect::<Vec<_>>(),
        in_mp4.iter().map(|picture| picture.1).collect::<Vec<_>>(),
        "the pictures of {avi} are not in presentation order"
    );
    for pair in in_avi.windows(2) {
        assert_eq!(pair[1].0 - pair[0].0, 40, "{in_avi:?}");
    }

    let mut decoder =
        block_on(LibavVideoIo.open_decoder_with(&fixture(avi), 0, software())).unwrap();
    for (index, expected) in in_avi.iter().enumerate().rev() {
        block_on(decoder.seek(MediaTime::new(expected.0, TimeBase::MILLISECONDS))).unwrap();
        let landed = block_on(decoder.decode_next())
            .unwrap()
            .expect("a picture at the seek target");
        assert_eq!(
            (millis(&landed), signature(&landed)),
            *expected,
            "a seek to picture {index} of {avi}"
        );
    }
}

#[test]
fn h264_with_b_frames_in_avi_keeps_its_presentation_order() {
    presented_like_the_mp4("bframes.avi", "bframes.mp4");
}

#[test]
fn mpeg4_with_b_frames_in_avi_keeps_its_presentation_order() {
    presented_like_the_mp4("asp.avi", "asp.mp4");
}

/// A hardware decoder cannot present H.264 from AVI: VideoToolbox stamps a
/// picture with its packet's presentation time, which AVI does not store,
/// and Direct3D 11 pictures would lose the times of the last pictures and
/// the exact seek. The session must refuse the file so that the caller
/// prepares it another way.
#[cfg(any(windows, target_os = "macos"))]
fn hardware_refuses_h264_in_avi(options: DecodeOptions) {
    let refused = block_on(LibavVideoIo.open_decoder_with(&fixture("bframes.avi"), 0, options));
    match refused {
        Err(ferment_engine_media::VideoError::BackendUnavailable(reason)) => {
            assert!(reason.contains("presentation times"), "{reason}");
        }
        Err(other) => panic!("{other}"),
        Ok(_) => panic!("a hardware session opened on AVI"),
    }
}

#[cfg(target_os = "macos")]
#[test]
fn videotoolbox_refuses_h264_in_avi() {
    hardware_refuses_h264_in_avi(DecodeOptions {
        output: DecodeOutput::GpuPlanes,
        ..Default::default()
    });
}

#[cfg(windows)]
#[path = "windows_planes/adapter.rs"]
mod adapter;

#[cfg(windows)]
#[test]
#[ignore = "requires FERMENT_GATE_ADAPTER and an interactive D3D11 session"]
fn d3d11_refuses_h264_in_avi() {
    let (_card, adapter) = adapter::selected();
    hardware_refuses_h264_in_avi(DecodeOptions {
        adapter: Some(adapter),
        output: DecodeOutput::GpuPlanes,
        ..Default::default()
    });
}

/// A native picture gives a thumbnail whatever layout VideoToolbox chose:
/// 4:2:0 pictures come in two planes a thumbnail can read, and 4:4:4
/// pictures in two planes it cannot.
#[cfg(target_os = "macos")]
#[test]
fn a_native_picture_gives_a_thumbnail() {
    for name in ["bframes.mp4", "hevc-444.mp4"] {
        let mut decoder = block_on(LibavVideoIo.open_decoder_with(
            &fixture(name),
            0,
            DecodeOptions {
                output: DecodeOutput::Native,
                ..Default::default()
            },
        ))
        .unwrap();
        let picture = block_on(decoder.decode_next()).unwrap().unwrap();
        let small = picture
            .thumbnail_rgb(64, 64)
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!((small.width, small.height), (64, 64), "{name}");
        let cell = picture
            .thumbnail_rgb(picture.width, picture.height)
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(
            (cell.width, cell.height),
            (picture.width, picture.height),
            "{name}"
        );
        // The counter of `testsrc` is drawn, so the picture is not one flat colour.
        let first = &small.data[..3];
        assert!(
            small.data.chunks_exact(3).any(|pixel| pixel != first),
            "{name}"
        );
    }
}

#[cfg(any(windows, target_os = "macos"))]
mod proxy {
    use std::io::{Cursor, Read, Result, Seek, SeekFrom};
    use std::path::Path;

    use ferment_engine_media::platform::libav::{LibavVideoIo, ProxyPlan, write_proxy};
    use ferment_engine_media::{DecodeOptions, MediaInput, VideoIo};
    use futures_executor::block_on;

    struct Bytes(Cursor<Vec<u8>>);
    impl Read for Bytes {
        fn read(&mut self, bytes: &mut [u8]) -> Result<usize> {
            self.0.read(bytes)
        }
    }
    impl Seek for Bytes {
        fn seek(&mut self, at: SeekFrom) -> Result<u64> {
            self.0.seek(at)
        }
    }
    impl MediaInput for Bytes {
        fn byte_len(&self) -> u64 {
            self.0.get_ref().len() as u64
        }
        fn validate(&mut self) -> Result<()> {
            Ok(())
        }
    }

    /// The grey of the four bands across the middle of a clip's first picture.
    fn bands(path: &Path, options: DecodeOptions) -> [u8; 4] {
        let mut decoder = block_on(LibavVideoIo.open_decoder_with(path, 0, options)).unwrap();
        let picture = block_on(decoder.decode_next()).unwrap().unwrap();
        let pixels = picture.to_cpu_rgb().unwrap();
        let (width, row) = (pixels.width as usize, pixels.height as usize / 2);
        [1, 3, 5, 7].map(|eighth| pixels.data[(row * width + width * eighth / 8) * 3 + 1])
    }

    /// A proxy is the same picture, smaller. A clip in full range keeps its
    /// black, its greys and its white, whichever decoder reads the proxy.
    #[test]
    fn a_full_range_clip_keeps_its_levels_in_the_proxy() {
        let source = super::fixture("full-range.mp4");
        let original = bands(&source, super::software());
        for (band, level) in original.iter().zip([0u8, 85, 170, 255]) {
            assert!(
                band.abs_diff(level) <= 2,
                "the source reads as {original:?}"
            );
        }

        let folder = std::env::temp_dir().join(format!("ferment-review-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir(&folder).unwrap();
        let proxy = folder.join("proxy.mov");
        let written = block_on(write_proxy(
            Box::new(Bytes(Cursor::new(std::fs::read(&source).unwrap()))),
            0,
            &proxy,
            ProxyPlan::preferred(180),
            &mut |_| true,
        ));
        let read = written.map(|_| {
            [super::software(), DecodeOptions::default()].map(|options| bands(&proxy, options))
        });
        let _ = std::fs::remove_dir_all(&folder);
        for levels in read.unwrap() {
            for (proxy, original) in levels.iter().zip(original) {
                assert!(
                    proxy.abs_diff(original) <= 4,
                    "the proxy reads as {levels:?}, the source as {original:?}"
                );
            }
        }
    }
}
