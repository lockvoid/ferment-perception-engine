//! Synthetic, checked inputs for the software proxy and native Mac proxy paths.
#![cfg(any(windows, target_os = "macos"))]
use ferment_engine_media::{
    Codec, ColorInfo, DecodeAcceleration, MediaInput, ProResProfile,
    platform::libav::{
        PacketReader, ProxyCodec, ProxyPlan, ProxyThumbs, probe, write_proxy_with_thumbs,
    },
};
use futures_executor::block_on;
use std::{
    fs::File,
    io::{Read, Result, Seek, SeekFrom},
    path::{Path, PathBuf},
};

struct Source(File, u64);
impl Read for Source {
    fn read(&mut self, data: &mut [u8]) -> Result<usize> {
        self.0.read(data)
    }
}
impl Seek for Source {
    fn seek(&mut self, pos: SeekFrom) -> Result<u64> {
        self.0.seek(pos)
    }
}
impl MediaInput for Source {
    fn byte_len(&self) -> u64 {
        self.1
    }
    fn validate(&mut self) -> Result<()> {
        if self.0.metadata()?.len() != self.1 {
            return Err(std::io::Error::other("source changed"));
        }
        Ok(())
    }
}
fn input(path: &Path) -> Box<dyn MediaInput> {
    let file = File::open(path).unwrap();
    let size = file.metadata().unwrap().len();
    Box::new(Source(file, size))
}

struct Temporary(PathBuf);
impl Drop for Temporary {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn source(name: &str) -> PathBuf {
    std::env::var_os("FERMENT_TEST_FIXTURES")
        .map(|v| PathBuf::from(v).join("gpu"))
        .or_else(|| std::env::var_os("FERMENT_GATE_CLIPS").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gpu"))
        .join(name)
}
fn output(name: &str) -> Temporary {
    Temporary(std::env::temp_dir().join(format!("proxy-{name}-{}.mov", std::process::id())))
}

fn verify(name: &str, codec: ProxyCodec, acceleration: DecodeAcceleration, expected_pictures: u64) {
    let source = source(name);
    let target = output(&format!("{codec:?}-{name}-{acceleration:?}"));
    let mut seconds = Vec::new();
    let mut last = 0.0;
    let plan = ProxyPlan {
        short_edge: 192,
        codec,
        acceleration,
    };
    let thumbs = ProxyThumbs {
        interval: 0.25,
        edge: 64,
        take: &mut |thumb| {
            assert_eq!((thumb.image.width, thumb.image.height), (64, 64));
            assert!(thumb.image.data.iter().any(|&byte| byte > 20));
            seconds.push(thumb.seconds);
            true
        },
    };
    let report = block_on(write_proxy_with_thumbs(
        input(&source),
        0,
        &target.0,
        plan,
        Some(thumbs),
        &mut |progress| {
            assert!(progress >= last);
            last = progress;
            true
        },
    ))
    .unwrap();
    println!("proxy {name}: {report:?}");
    assert_eq!(report.pictures, expected_pictures);
    assert!(report.all_keyframes);
    assert!(!seconds.is_empty());
    assert!(seconds.windows(2).all(|w| w[1] > w[0]));

    fn tags(
        info: ColorInfo,
    ) -> (
        ferment_engine_media::ColorPrimaries,
        ferment_engine_media::TransferCharacteristic,
        ferment_engine_media::ColorMatrix,
    ) {
        (info.primaries, info.transfer, info.matrix)
    }
    let original = probe(&source).unwrap();
    let original = original.video_streams().next().unwrap();
    let info = probe(&target.0).unwrap();
    let stream = info.video_streams().next().unwrap();
    assert_eq!(tags(stream.color), tags(original.color));
    assert_eq!(stream.display_matrix, original.display_matrix);
    assert_eq!(
        stream.codec,
        match codec {
            ProxyCodec::ProRes => Codec::ProRes(ProResProfile::Proxy),
            ProxyCodec::Hevc => Codec::Hevc,
            ProxyCodec::H264 => Codec::H264,
            ProxyCodec::HapAlpha | ProxyCodec::HapQ => unreachable!(),
        }
    );
    if codec == ProxyCodec::Hevc {
        let config = &stream.decoder_configuration.description;
        assert_eq!(config[0], 1);
        assert_eq!(
            config[1] & 31,
            if original.color.bits_per_channel.unwrap_or(8) > 8
                || matches!(
                    original.color.transfer,
                    ferment_engine_media::TransferCharacteristic::Hlg
                        | ferment_engine_media::TransferCharacteristic::Pq
                )
            {
                2
            } else {
                1
            }
        );
    }
    let mut originals = PacketReader::open(&source, 0).unwrap();
    let mut timestamps = Vec::new();
    while let Some((packet, discard)) = originals.next_packet_with_discard().unwrap() {
        if !discard {
            timestamps.push(packet.pts.unwrap().rescale(stream.time_base).value);
        }
    }
    timestamps.sort_unstable();
    let mut packets = PacketReader::open(&target.0, 0).unwrap();
    let mut count = 0;
    while let Some(packet) = packets.next_packet().unwrap() {
        assert!(packet.is_sync);
        assert_eq!(packet.pts, packet.dts);
        assert!(packet.duration.is_some_and(|d| d.value > 0));
        let pts = packet.pts.unwrap().value;
        assert_eq!(pts, timestamps[count as usize]);
        if let Some(next) = timestamps.get(count as usize + 1) {
            assert_eq!(packet.duration.unwrap().value, *next - pts);
        }
        count += 1;
    }
    assert_eq!(count, expected_pictures);
}

#[test]
fn software_h264_keeps_times_and_tagged_hdr() {
    verify(
        "vfr-422.mp4",
        ProxyCodec::H264,
        DecodeAcceleration::Software,
        24,
    );
    verify("hlg.mp4", ProxyCodec::H264, DecodeAcceleration::Software, 3);
    verify(
        "edit.mp4",
        ProxyCodec::H264,
        DecodeAcceleration::Software,
        17,
    );
}

#[cfg(target_os = "macos")]
#[test]
fn native_mac_proxies_preserve_precision() {
    verify(
        "ref16.mp4",
        ProxyCodec::Hevc,
        DecodeAcceleration::Automatic,
        24,
    );
    verify(
        "hlg.mp4",
        ProxyCodec::Hevc,
        DecodeAcceleration::Automatic,
        3,
    );
    if ProxyPlan::preferred(192).codec == ProxyCodec::ProRes {
        verify(
            "ref16.mp4",
            ProxyCodec::ProRes,
            DecodeAcceleration::Automatic,
            24,
        );
    }
}

#[test]
fn stop_mid_pass_removes_the_incomplete_file() {
    let source = source("ref16.mp4");
    let target = output("cancel");
    let plan = ProxyPlan {
        short_edge: 192,
        codec: ProxyCodec::H264,
        acceleration: DecodeAcceleration::Software,
    };
    let mut calls = 0;
    let result = block_on(write_proxy_with_thumbs(
        input(&source),
        0,
        &target.0,
        plan,
        None,
        &mut |_| {
            calls += 1;
            calls < 5
        },
    ));
    assert!(result.is_err());
    assert_eq!(calls, 5);
    assert!(!target.0.exists());
}

#[test]
fn preferred_proxy_uses_the_available_encoder() {
    if std::env::var_os("PROXY_PROBE_CHILD").is_some() {
        let plan = ProxyPlan::preferred(192);
        if std::env::var_os("FERMENT_QA_HIDE_GPU_ENCODER").is_some() {
            assert_eq!(plan.codec, ProxyCodec::H264);
        } else {
            assert_eq!(plan.codec, ProxyCodec::Hevc);
        }
        verify("vfr-422.mp4", plan.codec, plan.acceleration, 24);
        return;
    }
    let check = |key, value| {
        assert!(
            std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "preferred_proxy_uses_the_available_encoder",
                    "--nocapture"
                ])
                .env("PROXY_PROBE_CHILD", "1")
                .env_remove("FERMENT_QA_HIDE_GPU_ENCODER")
                .env(key, value)
                .status()
                .unwrap()
                .success()
        );
    };
    check("FERMENT_QA_HIDE_GPU_ENCODER", "1");
    #[cfg(target_os = "macos")]
    check("FERMENT_QA_HIDE_GPU_DECODER", "prores");
}

#[test]
fn hap_proxy_packets_round_trip_with_opaque_or_transparent_sources() {
    use ferment_engine_media::{
        DecodeOptions, DecodeOutput, FrameBuffer, HapFormat, VideoIo, platform::libav::LibavVideoIo,
    };
    let fixtures = std::env::var_os("FERMENT_TEST_FIXTURES")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures"));
    for (file, codec, expected) in [
        ("import/qtrle.mov", ProxyCodec::HapAlpha, HapFormat::Alpha),
        ("gpu/vfr-422.mp4", ProxyCodec::HapQ, HapFormat::Q),
    ] {
        let source = fixtures.join(file);
        let target = output(&format!("{codec:?}"));
        let plan = ProxyPlan {
            short_edge: 191,
            codec,
            acceleration: DecodeAcceleration::Software,
        };
        let mut count = 0;
        let thumbs = ProxyThumbs {
            interval: 0.1,
            edge: 48,
            take: &mut |thumb| {
                count += 1;
                assert!(thumb.image.width <= 48);
                true
            },
        };
        let report = block_on(write_proxy_with_thumbs(
            input(&source),
            0,
            &target.0,
            plan,
            Some(thumbs),
            &mut |_| true,
        ))
        .unwrap();
        assert_eq!(report.encoder, "hap");
        assert!(report.all_keyframes && count > 0);
        assert_eq!(report.width.min(report.height), 188);
        let input = probe(&source).unwrap();
        let output = probe(&target.0).unwrap();
        let original = input.video_streams().next().unwrap();
        let result = output.video_streams().next().unwrap();
        assert_eq!(result.display_matrix, original.display_matrix);
        assert_eq!(result.codec, Codec::Hap(expected));
        let mut decoder = block_on(LibavVideoIo.open_decoder_with(
            &target.0,
            0,
            DecodeOptions {
                output: DecodeOutput::Blocks,
                ..Default::default()
            },
        ))
        .unwrap();
        let mut seen = 0;
        while let Some(frame) = block_on(decoder.decode_next()).unwrap() {
            assert!(matches!(frame.buffer, FrameBuffer::Blocks(_)));
            seen += 1;
        }
        assert_eq!(seen, report.pictures);
    }
}

fn reject_opaque_proxy(file: &str, alpha: bool) {
    let path = source(file);
    let info = probe(&path).unwrap();
    let stream = info.video_streams().next().unwrap();
    assert!(stream.is_rgb);
    assert_eq!(stream.has_alpha, alpha);
    let target = output(if alpha {
        "alpha-refusal"
    } else {
        "rgb-refusal"
    });
    let result = block_on(write_proxy_with_thumbs(
        input(&path),
        0,
        &target.0,
        ProxyPlan::preferred(192),
        None,
        &mut |_| true,
    ));
    assert!(
        matches!(
            result,
            Err(ferment_engine_media::VideoError::UnsupportedCodec(_))
        ),
        "{result:?}"
    );
    assert!(!target.0.exists());
}

#[test]
fn opaque_proxy_cannot_discard_source_alpha() {
    reject_opaque_proxy("../import/qtrle.mov", true);
}

#[test]
fn rgb_proxy_requires_hap() {
    reject_opaque_proxy("../import/r210.mov", false);
}
