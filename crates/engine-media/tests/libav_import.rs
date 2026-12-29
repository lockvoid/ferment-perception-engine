//! Import parity against three independent FFmpeg CLI pictures per source.
//! See tests/fixtures/generate_import.py for the synthetic sources and references.

use std::io::{self, Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use ferment_engine_media::platform::libav::{LibavAudioIo, LibavVideoIo, probe, probe_stream};
use ferment_engine_media::{
    AudioIo, Codec, DecodeAcceleration, DecodeOptions, DecodeOutput, FrameBuffer, MediaInput,
    MediaKind, VideoError, VideoFrame, VideoIo,
};
use futures_executor::block_on;

fn fixture(name: &str) -> PathBuf {
    std::env::var_os("FERMENT_TEST_FIXTURES")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures"))
        .join("import")
        .join(name)
}

struct Bytes(Cursor<Vec<u8>>, Arc<AtomicBool>);

impl Bytes {
    fn new(data: Vec<u8>) -> Self {
        Self(Cursor::new(data), Arc::default())
    }
}

impl Read for Bytes {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        self.0.read(out)
    }
}
impl Seek for Bytes {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.0.seek(pos)
    }
}
impl MediaInput for Bytes {
    fn byte_len(&self) -> u64 {
        self.0.get_ref().len() as u64
    }
    fn validate(&mut self) -> io::Result<()> {
        if self.1.load(Ordering::Relaxed) {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        Ok(())
    }
}

fn bytes(path: &Path) -> Box<dyn MediaInput> {
    Box::new(Bytes::new(std::fs::read(path).unwrap()))
}

// Change only sample descriptions in the two-video, two-AAC test movie.
// The AAC descriptor inside esds would otherwise override the new fourcc.
fn alternate_audio(replace: &[usize], tag: &[u8; 4]) -> Box<dyn MediaInput> {
    let mut data = std::fs::read(fixture("../generated/synthetic-multitrack.mp4")).unwrap();
    let entries: Vec<_> = data
        .windows(4)
        .enumerate()
        .filter_map(|(i, b)| (b == b"stsd").then_some(i + 16))
        .collect();
    assert_eq!(entries.len(), 4);
    for &index in replace {
        let offset = entries[index];
        assert_eq!(&data[offset..offset + 4], b"mp4a");
        assert_eq!(&data[offset + 36..offset + 40], b"esds");
        data[offset..offset + 4].copy_from_slice(tag);
        data[offset + 36..offset + 40].copy_from_slice(b"free");
    }
    Box::new(Bytes::new(data))
}

#[test]
fn alternate_audio_preserves_source_indices_and_decodes_the_selected_tracks() {
    let original = probe_stream(alternate_audio(&[], b"apac")).unwrap();
    for (skip, keep, tag) in [(2, 3, b"apac"), (3, 2, b"apac"), (2, 3, b"zzzz")] {
        let source = || alternate_audio(&[skip], tag);
        let info = probe_stream(source()).unwrap();
        assert_eq!(info.audio_streams().count(), 1);
        assert_eq!(info.audio_streams().next(), original.stream(keep));
        assert_eq!(info.video_streams().count(), 2);
        assert!(info.stream(skip as u32).is_none());
        assert!(LibavAudioIo.open_stream(source(), skip as u32).is_err());
        let mut audio = LibavAudioIo.open_stream(source(), keep).unwrap();
        let pcm = block_on(audio.decode_next()).unwrap().unwrap();
        assert!(pcm.samples.iter().any(|x| x.abs() > 0.001));
        block_on(audio.seek(ferment_engine_media::MediaTime::ZERO)).unwrap();
        let replay = block_on(audio.decode_next()).unwrap().unwrap();
        assert_eq!(replay.start, pcm.start);
        assert!(replay.samples.iter().any(|x| x.abs() > 0.001));
        let mut video = LibavVideoIo
            .open_stream(source(), 0, software(DecodeOutput::CpuBgra8))
            .unwrap();
        assert!(block_on(video.decode_next()).unwrap().is_some());
    }
}

#[test]
fn alternate_audio_without_a_playable_track_reports_the_audio_codec() {
    let error = probe_stream(alternate_audio(&[2, 3], b"apac")).unwrap_err();
    assert_eq!(error.to_string(), "unsupported audio codec: apple_apac");
}

#[test]
fn both_inputs_deny_unlisted_containers_and_still_png() {
    for name in ["denied.asf", "still.png"] {
        let path = fixture(name);
        let error = probe(&path).expect_err(name);
        assert!(error.to_string().contains(name), "{error}");
        probe_stream(bytes(&path)).expect_err(name);
        block_on(LibavVideoIo.open_decoder(&path, 0)).expect_err(name);
        LibavVideoIo
            .open_stream(bytes(&path), 0, DecodeOptions::default())
            .expect_err(name);
    }
}

#[test]
fn an_unlisted_codec_in_an_allowed_avi_has_a_name() {
    let path = fixture("wmv2.avi");
    for error in [
        probe(&path).unwrap_err(),
        probe_stream(bytes(&path)).unwrap_err(),
        block_on(LibavVideoIo.open_decoder(&path, 0)).unwrap_err(),
        LibavVideoIo
            .open_stream(bytes(&path), 0, DecodeOptions::default())
            .unwrap_err(),
    ] {
        assert!(
            matches!(error, VideoError::UnsupportedCodec(ref name) if name.contains("wmv2")),
            "{error}"
        );
    }
}

fn rgba(frame: &VideoFrame) -> Vec<u8> {
    let FrameBuffer::Cpu(cpu) = &frame.buffer else {
        panic!("expected packed pixels")
    };
    cpu.packed_rgba8().unwrap()
}

fn software(output: DecodeOutput) -> DecodeOptions {
    DecodeOptions {
        output,
        acceleration: DecodeAcceleration::Software,
        ..Default::default()
    }
}

fn assert_motion(pixels: &[u8], w: usize, h: usize) {
    // The stripe moves eight pixels between fields. Weaving leaves vertical
    // teeth with nearly full contrast along its two horizontal trajectories.
    // Compare adjacent scanlines well above the static horizontal boundary.
    let y = h / 4;
    let channel = |row, x| i32::from(pixels[(row * w + x) * 4]);
    let comb: i32 = (w / 2 - 12..w / 2 + 88)
        .map(|x| (channel(y, x) - channel(y + 1, x)).abs())
        .sum();
    assert!(comb < 500, "motion retained a woven field edge: {comb}");
}

fn video(name: &str, codec: Codec, alpha: bool, interlaced: bool) {
    let path = fixture(name);
    let info = probe(&path).unwrap();
    assert_eq!(probe_stream(bytes(&path)).unwrap(), info, "{name}");
    let stream = info.video_streams().next().unwrap();
    assert_eq!(stream.kind, MediaKind::Video);
    assert_eq!(stream.codec, codec);
    assert_eq!(stream.has_alpha, alpha, "{name} alpha metadata");
    let rgb = matches!(
        name,
        "animated.webp"
            | "animated.gif"
            | "animated.apng"
            | "cfhd.mov"
            | "dxv.mov"
            | "qtrle.mov"
            | "png.mov"
            | "r210.mov"
    );
    assert_eq!(stream.is_rgb, rgb, "{name} RGB metadata");
    // Keep the same channel tolerance for x86's integer MPEG-2 IDCT
    // and the default ARM implementation. Both references use the CLI.
    let suffix = if name == "mpeg2.ts" && cfg!(target_arch = "x86_64") {
        ".simple.png"
    } else {
        ".png"
    };
    let golden = image::open(fixture(&format!("{name}{suffix}")))
        .unwrap()
        .into_rgba8();
    let (width, height) = (golden.width(), golden.height() / 3);
    assert_eq!((stream.width, stream.height), (Some(width), Some(height)));
    let options = software(DecodeOutput::CpuBgra8);
    let mut reader =
        block_on(LibavVideoIo.open_decoder_with(&path, stream.index, options)).unwrap();
    let mut sequential = Vec::new();
    for expected in golden.as_raw().chunks_exact((width * height * 4) as usize) {
        let picture = block_on(reader.decode_next()).unwrap().unwrap();
        assert_eq!((picture.width, picture.height), (width, height));
        let pixels = rgba(&picture);
        assert_eq!(pixels.len(), expected.len());
        let peak = pixels
            .iter()
            .zip(expected)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap();
        // Integer swscale rounding differs between NEON and x86 SIMD.
        assert!(
            peak <= 2,
            "{name}, frame {}, maximum channel error {peak}",
            sequential.len()
        );
        if alpha {
            assert!(
                pixels[3] < 8 && pixels[width as usize * 4 - 1] > 247,
                "{name} lost alpha"
            );
        }
        if interlaced {
            assert_motion(&pixels, width as usize, height as usize);
        }
        sequential.push((picture.pts, pixels));
    }
    assert_eq!(sequential.len(), 3);
    assert!(
        sequential.windows(2).all(|p| p[1].0.value > p[0].0.value),
        "{name}: {:?}",
        sequential.iter().map(|p| p.0.value).collect::<Vec<_>>()
    );
    assert!(block_on(reader.decode_next()).unwrap().is_none());
    let mut checked = LibavVideoIo
        .open_stream(bytes(&path), stream.index, options)
        .unwrap();
    for index in [1, 0, 2] {
        let (pts, expected) = &sequential[index];
        for decoder in [&mut reader, &mut checked] {
            block_on(decoder.seek(*pts)).unwrap();
            let picture = block_on(decoder.decode_next()).unwrap().expect(name);
            assert_eq!(picture.pts, *pts, "seek in {name}");
            assert!(
                &rgba(&picture) == expected,
                "{name}: seek changed picture {index}"
            );
        }
    }
    if alpha {
        let mut native = LibavVideoIo
            .open_stream(bytes(&path), stream.index, software(DecodeOutput::Native))
            .unwrap();
        let first = block_on(native.decode_next()).unwrap().unwrap();
        assert!(
            rgba(&first) == sequential[0].1,
            "{name}: native lost transparency"
        );
    }
}

macro_rules! videos {
    ($($id:ident: $file:literal, $codec:expr, $alpha:literal, $fields:literal;)*) => {
        $(#[test] fn $id() { video($file, $codec, $alpha, $fields); })*
    }
}
videos! {
    gif: "animated.gif", Codec::Other("gif".into()), true, false;
    apng: "animated.apng", Codec::Other("apng".into()), true, false;
    mxf: "dnxhd.mxf", Codec::Other("dnxhd".into()), false, false;
    dnxhr: "dnxhr.mov", Codec::Other("dnxhd".into()), false, false;
    cineform: "cfhd.mov", Codec::Other("cfhd".into()), true, false;
    webp: "animated.webp", Codec::Other("webp_anim".into()), true, false;
    dxv: "dxv.mov", Codec::Other("dxv".into()), false, false;
    animation: "qtrle.mov", Codec::Other("qtrle".into()), true, false;
    mov_png: "png.mov", Codec::Other("png".into()), true, false;
    ps: "mpeg1.mpg", Codec::Other("mpeg1video".into()), false, false;
    ts: "mpeg2.ts", Codec::Other("mpeg2video".into()), false, true;
    avchd: "avchd.mts", Codec::H264, false, true;
    mpeg4: "mpeg4.avi", Codec::Other("mpeg4".into()), false, false;
    dv: "pal.dv", Codec::Other("dvvideo".into()), false, true;
    theora: "theora.ogv", Codec::Other("theora".into()), false, false;
    v210: "v210.mov", Codec::Other("v210".into()), false, false;
    v410: "v410.mov", Codec::Other("rawvideo".into()), false, false;
    r210: "r210.mov", Codec::Other("r210".into()), false, false;
    flv: "h264.flv", Codec::H264, false, false;
    vp8_alpha: "vp8.webm", Codec::Vp8, true, false;
    vp9_alpha: "vp9.webm", Codec::Vp9, true, false;
}

fn sound(name: &str, codec: &str) {
    let path = fixture(name);
    let info = probe(&path).unwrap();
    assert_eq!(probe_stream(bytes(&path)).unwrap(), info, "{name}");
    let stream = info.audio_streams().next().unwrap();
    assert_eq!(stream.kind, MediaKind::Audio);
    assert_eq!(stream.codec, Codec::Other(codec.into()));
    assert_eq!(
        (stream.sample_rate, stream.channels),
        (Some(48_000), Some(2))
    );
    let mut path_reader = block_on(LibavAudioIo.open_audio_decoder(&path, stream.index)).unwrap();
    let mut checked = LibavAudioIo
        .open_stream(bytes(&path), stream.index)
        .unwrap();
    let mut samples = vec![];
    while let Some(frame) = block_on(path_reader.decode_next()).unwrap() {
        let other = block_on(checked.decode_next()).unwrap().unwrap();
        assert_eq!(frame.start, other.start);
        assert!(
            frame.samples == other.samples,
            "{name}: PCM diverged across inputs"
        );
        samples.extend(frame.samples.iter().step_by(2).copied());
    }
    assert!(block_on(checked.decode_next()).unwrap().is_none());
    assert!(
        samples.len() >= 6_000,
        "{name}: {} decoded samples",
        samples.len()
    );
    // Check a contiguous 80 ms of the generated 1 kHz tone, away from codec padding.
    let tone = &samples[2048..2048 + 3840];
    let crossings = tone.windows(2).filter(|s| s[0] < 0. && s[1] >= 0.).count();
    assert!(
        (79..=81).contains(&crossings),
        "{name}: {crossings} crossings"
    );
    assert!(tone.iter().any(|x| x.abs() > 0.04));
}

macro_rules! sounds {
    ($($id:ident: $file:literal, $codec:literal;)*) => {
        $(#[test] fn $id() { sound($file, $codec); })*
    }
}
sounds! {
    ac3: "ac3.mka", "ac3";
    eac3: "eac3.mka", "eac3";
    mp2: "mp2.mka", "mp2";
    wav: "f64le.wav", "pcm_f64le";
    caf: "f64be.caf", "pcm_f64be";
    bluray: "bluray.m2ts", "pcm_bluray";
    dvd: "dvd.vob", "pcm_dvd";
    s302m: "s302m.ts", "s302m";
}

#[test]
fn single_picture_animations_are_distinct_from_attached_artwork() {
    for name in [
        "single.gif",
        "animated.gif",
        "single.apng",
        "animated.apng",
        "single.webp",
        "animated.webp",
    ] {
        let path = fixture(name);
        let info = probe(&path).unwrap();
        assert_eq!(probe_stream(bytes(&path)).unwrap(), info);
        let stream = info.video_streams().next().unwrap();
        assert_eq!(stream.kind, MediaKind::Video);
        assert_eq!(stream.still, name.starts_with("single"), "{name}");
        assert!(info.artwork.is_none());
    }
}

#[test]
fn quicktime_v410_is_ten_bit_rawvideo() {
    let path = fixture("v410.mov");
    let info = probe(&path).unwrap();
    let stream = info.video_streams().next().unwrap();
    assert_eq!(stream.codec, Codec::Other("rawvideo".to_owned()));
    assert_eq!(stream.color.bits_per_channel, Some(10));
    assert!(
        std::fs::read(path)
            .unwrap()
            .windows(4)
            .any(|tag| tag == b"v410")
    );
}

#[test]
fn headers_report_the_display_order_before_decoding() {
    use ferment_engine_media::FieldOrder::*;
    for (name, top) in [("mpeg2.ts", true), ("pal.dv", false), ("avchd.mts", true)] {
        let original = probe(&fixture(name)).unwrap();
        let stream = original.video_streams().next().unwrap();
        let order = stream.field_order;
        assert_eq!(stream.frame_rate, Some((25, 1)), "{name}");
        assert!(order.is_interlaced(), "{name} {order:?}");
        assert_eq!(
            matches!(order, TopFirst | BottomCodedTopDisplayedFirst),
            top,
            "{name} {order:?}"
        );
    }
}

#[test]
fn proxies_preserve_frame_cadence_and_remove_combing() {
    use ferment_engine_media::platform::libav::{ProxyPlan, write_proxy};
    let out = std::env::temp_dir().join(format!("fields-{}.mov", std::process::id()));
    let report = block_on(write_proxy(
        bytes(&fixture("mpeg2.ts")),
        0,
        &out,
        ProxyPlan::preferred(256),
        &mut |_| true,
    ))
    .unwrap();
    assert_eq!(report.pictures, 3);
    let info = probe(&out).unwrap();
    let stream = info.video_streams().next().unwrap();
    assert!(!stream.field_order.is_interlaced());
    let mut reader = block_on(LibavVideoIo.open_decoder_with(
        &out,
        stream.index,
        software(DecodeOutput::CpuBgra8),
    ))
    .unwrap();
    let mut times = Vec::new();
    while let Some(picture) = block_on(reader.decode_next()).unwrap() {
        assert_motion(&rgba(&picture), 256, 256);
        times.push(picture.pts.seconds());
    }
    drop(reader);
    std::fs::remove_file(out).unwrap();
    assert_eq!(times.len(), 3);
    assert!(times.windows(2).all(|p| (p[1] - p[0] - 0.04).abs() < 1e-4));
}

#[test]
fn unknown_quicktime_video_reports_the_sample_entry() {
    // The sample entry is the only name an unknown camera codec offers.
    // Exercise that header path without relying on proprietary camera footage.
    let mut source = std::fs::read(fixture("qtrle.mov")).unwrap();
    let tag = source.windows(4).position(|tag| tag == b"rle ").unwrap();
    source[tag..tag + 4].copy_from_slice(b"braw");
    let error = probe_stream(Box::new(Bytes::new(source))).unwrap_err();
    assert!(
        matches!(error, VideoError::UnsupportedCodec(ref name) if name.to_ascii_lowercase().contains("braw")),
        "{error}"
    );
}

// The source has eight opaque bars and a blue ramp on the right.
// Compare away from block boundaries and sample every row of the ramp.
fn bars(name: &str, rgba: &[u8], ramp: bool) {
    let colors = [
        [191, 191, 191],
        [191, 191, 0],
        [0, 191, 191],
        [0, 191, 0],
        [191, 0, 191],
        [191, 0, 0],
        [0, 0, 191],
        [16, 16, 16],
    ];
    let get = |x: usize, y: usize| {
        let offset = (y * 1280 + x) * 4;
        &rgba[offset..offset + 4]
    };
    let mut peak = 0;
    for (bar, expected) in colors.iter().enumerate() {
        for y in (8..712).step_by(5) {
            for x in (12..68).step_by(3) {
                let pixel = get(bar * 80 + x, y);
                for c in 0..3 {
                    peak = peak.max(pixel[c].abs_diff(expected[c]));
                }
                assert_eq!(pixel[3], 255);
            }
        }
    }
    let mut error = 0.0_f64;
    let notchlc = name.contains("notchlc");
    for y in 0..720 {
        let expected = if ramp {
            255.0 * y as f64 / 719.0
        } else {
            255.0
        };
        for x in (660..1270).step_by(101) {
            let pixel = get(x, y);
            error = error.max((f64::from(pixel[3]) - expected).abs());
            if notchlc {
                // The right half has constant straight RGB, even at zero alpha.
                for (&code, target) in pixel.iter().zip([64, 128, 192]) {
                    assert!(code.abs_diff(target) <= 2, "{name} ({x},{y}) {pixel:?}");
                }
            }
        }
    }
    let middle = get(960, 360);
    println!("{name} bars {peak}, alpha {error:.2}, middle {middle:?}");
    assert!(peak <= if notchlc { 2 } else { 3 }, "{name}: {peak}");
    assert!(error <= 2.0, "{name}: alpha {error}");
    if name.contains("dxv") && ramp {
        let expected = if name.contains("straight") {
            [128, 255, 255]
        } else {
            [64, 128, 192]
        };
        for c in 0..3 {
            assert!(middle[c].abs_diff(expected[c]) <= 12, "{name}: {middle:?}");
        }
    }
}

fn sample_pictures(path: &Path, expected: &str) {
    use ferment_engine_media::DxvFormat;
    let name = path.file_name().unwrap().to_str().unwrap();
    let options = software(DecodeOutput::CpuBgra8);
    if expected == "error notchlc" {
        let err = block_on(async {
            let mut session = LibavVideoIo.open_decoder_with(path, 0, options).await?;
            session.decode_next().await
        })
        .expect_err("malformed NotchLC alpha fields");
        assert!(err.to_string().to_lowercase().contains("notchlc"), "{err}");
        return;
    }
    let mut words = expected.split_whitespace();
    let codec = words.next().unwrap();
    let kind = words.next().unwrap();
    let (w, h) = words.next().unwrap().split_once('x').unwrap();
    let extent = (w.parse::<u32>().unwrap(), h.parse::<u32>().unwrap());
    let count = words.next().unwrap().parse::<usize>().unwrap();
    let info = probe(path).unwrap();
    assert_eq!(info, probe_stream(bytes(path)).unwrap());
    let video = info.video_streams().next().unwrap();
    assert_eq!(video.codec, Codec::Other(codec.into()));
    assert_eq!((video.width.unwrap(), video.height.unwrap()), extent);
    if codec == "dxv" {
        let layout = DxvFormat::from_tag(kind.as_bytes().try_into().unwrap()).unwrap();
        assert_eq!(video.dxv, Some(layout));
        assert!(video.is_rgb && video.all_keyframes);
        assert_eq!(video.has_alpha, layout.has_alpha());
    } else {
        assert!(video.has_alpha && !video.is_rgb);
        if kind == "pcm" {
            assert!(info.streams.iter().any(|s| s.kind == MediaKind::Audio));
        }
    }
    let mut session = block_on(LibavVideoIo.open_decoder_with(path, video.index, options)).unwrap();
    let mut frames = Vec::new();
    while let Some(frame) = block_on(session.decode_next()).unwrap() {
        let index = frames.len();
        assert!(index < count);
        assert_eq!((frame.width, frame.height), extent);
        let mut digest = None;
        if index < 3 || index == count / 2 || index + 1 == count {
            let rgba = rgba(&frame);
            digest = Some(<sha2::Sha256 as sha2::Digest>::digest(&rgba));
            if extent == (1280, 720) {
                bars(name, &rgba, matches!(kind, "DXT5" | "YG10" | "bars-alpha"));
            } else if kind == "alpha" {
                assert!(rgba.as_chunks::<4>().0.iter().any(|p| p[3] < 255));
            }
        }
        frames.push((frame.pts, digest));
    }
    assert_eq!(frames.len(), count, "{name}");
    for index in [count - 1, count / 2, 0] {
        let (pts, expected) = &frames[index];
        block_on(session.seek(*pts)).unwrap();
        let frame = block_on(session.decode_next()).unwrap().unwrap();
        assert_eq!(*pts, frame.pts);
        assert_eq!(
            expected.unwrap(),
            <sha2::Sha256 as sha2::Digest>::digest(rgba(&frame)),
            "{name} frame {index}"
        );
    }
    println!("{name} {count} pictures, metadata and seeks verified");
}

#[test]
fn alley_dxv_rgb_and_straight_pixels() {
    for (name, expected) in [
        ("dxv-normal-alpha.mov", "dxv DXT5 1280x720 2"),
        ("dxv-normal-alpha-straight.mov", "dxv DXT5 1280x720 2"),
        ("dxv-hq.mov", "dxv YCG6 1280x720 2"),
        ("dxv-hq-alpha.mov", "dxv YG10 1280x720 2"),
        ("dxv-hq-alpha-straight.mov", "dxv YG10 1280x720 2"),
    ] {
        sample_pictures(&fixture(name), expected);
    }
}

#[test]
#[ignore = "FERMENT_VIDEO_SAMPLES points to separately supplied media in fixtures/samples.toml"]
fn external_dxv_and_notchlc() {
    use sha2::{Digest, Sha256};
    let root = PathBuf::from(std::env::var_os("FERMENT_VIDEO_SAMPLES").unwrap());
    let mut checked = 0;
    for entry in include_str!("fixtures/samples.toml")
        .split("[[sample]]")
        .skip(1)
    {
        let field = |key: &str| {
            entry
                .lines()
                .filter_map(|l| l.split_once('='))
                .find(|(name, _)| name.trim() == key)
                .unwrap()
                .1
                .trim()
                .trim_matches('"')
        };
        let name = field("name");
        if !name.starts_with("notchlc/") && !name.starts_with("dxv/") {
            continue;
        }
        let path = root.join(name);
        assert_eq!(
            format!("{:x}", Sha256::digest(std::fs::read(&path).unwrap())),
            field("sha256"),
            "{name}"
        );
        sample_pictures(&path, field("expected"));
        checked += 1;
    }
    assert_eq!(checked, 14);
}

#[test]
fn dxv4_has_no_silent_legacy_decode() {
    let mut data = std::fs::read(fixture("dxv.mov")).unwrap();
    let start = data.windows(4).position(|t| t == b"DXD3").unwrap();
    data[start..start + 4].copy_from_slice(b"DXD4");
    assert!(
        matches!(probe_stream(Box::new(Bytes::new(data))),Err(VideoError::UnsupportedCodec(name)) if name == "DXD4")
    );
}

#[test]
fn hap_sample_entries_reach_the_texture_reader_without_a_libav_decoder() {
    use ferment_engine_media::HapFormat;
    for (tag, kind, alpha) in [
        (*b"Hap1", HapFormat::Hap, false),
        (*b"Hap5", HapFormat::Alpha, true),
        (*b"HapY", HapFormat::Q, false),
        (*b"HapM", HapFormat::QAlpha, true),
        (*b"HapA", HapFormat::AlphaOnly, false),
        (*b"Hap7", HapFormat::R, true),
        (*b"HapH", HapFormat::Hdr, false),
    ] {
        let mut data = std::fs::read(fixture("dxv.mov")).unwrap();
        let start = data.windows(4).position(|t| t == b"DXD3").unwrap();
        data[start..start + 4].copy_from_slice(&tag);
        let info = probe_stream(Box::new(Bytes::new(data))).unwrap();
        let stream = info.video_streams().next().unwrap();
        assert_eq!(stream.codec, Codec::Hap(kind));
        assert!(stream.all_keyframes && stream.is_rgb);
        assert_eq!(stream.has_alpha, alpha);
    }
}

#[test]
fn cached_texture_respects_revoked_input() {
    for external in [false, true] {
        let source = Bytes::new(std::fs::read(fixture("dxv.mov")).unwrap());
        let revoked = source.1.clone();
        let options = DecodeOptions {
            output: DecodeOutput::Blocks,
            ..Default::default()
        };
        let mut decoder = LibavVideoIo
            .open_stream(Box::new(source), 0, options)
            .unwrap();
        revoked.store(true, Ordering::Relaxed);
        let frame = if external {
            let mut buffers =
                ferment_engine_media::BlockBuffers::new(vec![0; 256 * 256 / 2], vec![]);
            block_on(decoder.decode_next_into(&mut buffers))
        } else {
            block_on(decoder.decode_next())
        };
        assert!(
            matches!(frame, Err(VideoError::Io(err)) if err.kind() == io::ErrorKind::PermissionDenied)
        );
        revoked.store(false, Ordering::Relaxed);
        assert!(
            block_on(decoder.decode_next()).is_err(),
            "revoked sessions must stay closed"
        );
    }
}
