//! Engine export tests use generated samples only, including on Windows.
use ferment_engine_media::{ProResProfile, platform::libav::export::*};
use futures_executor::block_on;
use std::path::PathBuf;

#[cfg(windows)]
#[path = "windows_planes/adapter.rs"]
mod adapter;

// The test executable may request the discrete encoder on hybrid laptops.
// Applications choose their adapter policy independently.
#[cfg(windows)]
#[unsafe(no_mangle)]
pub static NvOptimusEnablement: u32 = 1;

fn dest(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("ferment-export-{}-{name}", std::process::id()))
}
fn sound(codec: AudioFormat) -> AudioPlan {
    AudioPlan {
        format: codec,
        rate: 48000,
        channels: 2,
        dither: true,
    }
}
fn plan(codec: VideoFormat) -> VideoPlan {
    VideoPlan {
        width: 256,
        height: 144,
        rate: (30000, 1001),
        format: codec,
        quality: if cfg!(windows) { 72.0 } else { 0.72 },
    }
}
#[test]
fn export_audio() {
    let input = (0..9610)
        .map(|i| ((i % 271) - 135) as f32 / 256.)
        .collect::<Vec<_>>();
    for (codec, file) in [
        (AudioFormat::Wav16, "s16.wav"),
        (AudioFormat::Wav24, "s24.wav"),
        (AudioFormat::WavFloat, "float.wav"),
        (AudioFormat::Flac24, "24.flac"),
        (AudioFormat::Mp3(320), "lossy.mp3"),
        (AudioFormat::Aac(256), "aac.m4a"),
    ] {
        let path = dest(file);
        let mut writer = block_on(AudioExport::open(&path, sound(codec))).unwrap();
        for part in input.chunks(102) {
            block_on(writer.submit(part)).unwrap();
        }
        block_on(writer.finish()).unwrap();
        let mut reader = ffmpeg_next::format::input(&path).unwrap();
        let stream = reader.stream(0).unwrap();
        let decoder = ffmpeg_next::codec::context::Context::from_parameters(stream.parameters())
            .unwrap()
            .decoder()
            .audio()
            .unwrap();
        assert_eq!((decoder.rate(), decoder.channels()), (48000, 2));
        assert!(reader.packets().count() > 0);
        drop(reader);
        println!("{file} {}", path.metadata().unwrap().len());
        std::fs::remove_file(path).unwrap();
    }
}

#[test]
fn export_prores() {
    for profile in [
        ProResProfile::Lt,
        ProResProfile::Standard,
        ProResProfile::Hq,
        ProResProfile::P4444,
        ProResProfile::P4444Xq,
    ] {
        let path = dest("sample.mov");
        let settings = plan(VideoFormat::ProRes(
            profile,
            matches!(profile, ProResProfile::P4444 | ProResProfile::P4444Xq),
        ));
        let mut movie = block_on(MovieExport::open(
            &path,
            settings,
            Some(sound(AudioFormat::Wav24)),
            false,
        ))
        .unwrap();
        for n in 0..5 {
            block_on(movie.submit(&vec![128 + n; 256 * 144 * 4], &[0.; 3204])).unwrap();
        }
        let result = block_on(movie.finish()).unwrap();
        assert_eq!(result.packets, 5);
        let mut input = ffmpeg_next::format::input(&path).unwrap();
        assert_eq!(input.nb_streams(), 2);
        assert_eq!(
            input.stream(1).unwrap().parameters().id(),
            ffmpeg_next::codec::Id::PCM_S24LE
        );
        let times = input
            .packets()
            .filter(|(s, _)| s.index() == 0)
            .map(|(_, p)| p.pts().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(times, vec![0, 1001, 2002, 3003, 4004]);
        drop(input);
        std::fs::remove_file(path).unwrap();
    }
}

#[test]
fn export_refusal_and_retry() {
    let path = dest("failure.mov");
    let mut bad = plan(VideoFormat::H264);
    bad.width = 4100;
    assert!(block_on(MovieExport::open(&path, bad, None, false)).is_err());
    let good = plan(VideoFormat::ProRes(ProResProfile::Standard, false));
    let picture = vec![255; 256 * 144 * 4];
    let mut writer = block_on(MovieExport::open(&path, good, None, false)).unwrap();
    block_on(writer.submit(&picture, &[])).unwrap();
    assert!(block_on(writer.submit(&[0; 10], &[])).is_err());
    assert!(block_on(writer.finish()).is_err());
    assert!(!path.exists());
    let mut writer = block_on(MovieExport::open(&path, good, None, false)).unwrap();
    block_on(writer.submit(&picture, &[])).unwrap();
    block_on(writer.finish()).unwrap();
    std::fs::remove_file(path).unwrap();
}

#[test]
#[cfg(any(target_os = "macos", windows))]
fn export_platform_video() {
    // The two GPUs in a hybrid system need not have the same codecs.
    #[cfg(windows)]
    let selected = std::env::var_os("FERMENT_GATE_ADAPTER").map(|_| adapter::selected().1.0);
    #[cfg(target_os = "macos")]
    let selected = None;
    for codec in [
        VideoFormat::H264,
        VideoFormat::HevcHlg,
        VideoFormat::HevcPq {
            max_cll: 1000,
            max_fall: 400,
        },
    ] {
        let is_hdr = codec != VideoFormat::H264;
        let mut request = plan(codec);
        request.width = 640;
        request.height = 360;
        let path = dest("platform.mp4");
        let available = block_on(request.capability(selected));
        if cfg!(windows) && is_hdr && available.is_err() {
            println!("no Main10 encoder: {available:?}");
            continue;
        }
        let choice = available.unwrap();
        println!("{codec:?} {choice:?}");
        let mut movie = block_on(MovieExport::open_with_adapter(
            &path,
            request,
            Some(sound(AudioFormat::Aac(256))),
            false,
            selected,
        ))
        .unwrap();
        let size = (request.width * request.height) as usize;
        let mut codes = vec![128u8; size * 3 / 2];
        for row in codes[..size].chunks_exact_mut(request.width as usize) {
            for (x, y) in row.iter_mut().enumerate() {
                *y = 16 + (x * 219 / 639) as u8;
            }
        }
        if is_hdr {
            codes = codes.into_iter().flat_map(|v| [0, v]).collect();
        }
        for i in 0..65 {
            let samples = |n: usize| n * 48000 * 1001 / 30000;
            block_on(movie.submit(&codes, &vec![0.; (samples(i + 1) - samples(i)) * 2])).unwrap();
        }
        let report = block_on(movie.finish()).unwrap();
        assert_eq!(report.packets, 65);
        assert_eq!(report.encoder.family, choice.family);
        assert_eq!(report.encoder.hardware, choice.hardware);
        println!(
            "{codec:?} {report:?} bytes={}",
            path.metadata().unwrap().len()
        );
        let file = std::fs::read(&path).unwrap();
        if matches!(codec, VideoFormat::HevcPq { .. }) {
            assert!(file.windows(4).any(|b| b == b"mdcv"));
            assert!(file.windows(4).any(|b| b == b"clli"));
        }
        let mut mov = ffmpeg_next::format::input(&path).unwrap();
        assert_eq!(
            mov.stream(1).unwrap().parameters().id(),
            ffmpeg_next::codec::Id::AAC
        );
        let video = mov.stream(0).unwrap();
        let timebase = video.time_base();
        let params = video.parameters();
        let info = unsafe { &*params.as_ptr() };
        assert_eq!(info.color_primaries as u32, if is_hdr { 9 } else { 1 });
        assert_eq!(
            info.color_trc as u32,
            match codec {
                VideoFormat::HevcHlg => 18,
                VideoFormat::HevcPq { .. } => 16,
                _ => 1,
            }
        );
        let mut times = Vec::new();
        let mut audio_start = None;
        let mut keys = Vec::new();
        for (s, p) in mov.packets() {
            if s.index() == 0 {
                if p.is_key() {
                    keys.push(times.len());
                }
                assert_eq!(p.dts(), p.pts());
                times.push(p.pts().unwrap());
            } else if audio_start.is_none() {
                audio_start = p.pts();
            }
        }
        assert_eq!(times.len(), 65);
        for (i, t) in times.iter().enumerate() {
            assert_eq!(
                *t * 30000 * i64::from(timebase.numerator()),
                i as i64 * 1001 * i64::from(timebase.denominator())
            );
        }
        assert_eq!(audio_start, Some(-1024));
        assert!(keys.contains(&0) && keys.contains(&60), "{keys:?}");
        drop(params);
        drop(mov);
        std::fs::remove_file(path).unwrap();
    }
}

#[test]
fn export_hap_dimension_and_packets() {
    let path = dest("hap.mov");
    for format in [VideoFormat::Hap, VideoFormat::HapAlpha, VideoFormat::HapQ] {
        let mut plan = plan(format);
        plan.width = 254;
        assert!(block_on(MovieExport::open(&path, plan, None, false)).is_err());
        assert!(!path.exists());
        plan.width = 256;
        let mut encoder = block_on(MovieExport::open(&path, plan, None, false)).unwrap();
        block_on(encoder.submit(&vec![143; 256 * 144 * 4], &[])).unwrap();
        assert_eq!(block_on(encoder.finish()).unwrap().packets, 1);
        std::fs::remove_file(&path).unwrap();
    }
}

#[cfg(target_os = "macos")]
#[test]
fn prores_capability_matches_the_surface_encoder() {
    for profile in [
        ProResProfile::Lt,
        ProResProfile::Standard,
        ProResProfile::Hq,
    ] {
        let mut request = plan(VideoFormat::ProRes(profile, false));
        request.height = 256;
        let native = block_on(SurfaceEncoder::open(request, None)).map(|e| e.encoder());
        let choice = block_on(request.capability(None)).unwrap();
        println!("{profile:?} native={native:?}, reported={choice:?}");
        assert_eq!(choice.hardware, native.is_ok());
        if let Ok(encoder) = native {
            assert_eq!(choice.family, encoder.family);
            assert!(choice.fallback.is_none());
        } else {
            assert_eq!(choice.family, "prores_ks");
            assert!(choice.fallback.is_some());
        }
    }
    let alpha = plan(VideoFormat::ProRes(ProResProfile::P4444, true));
    assert!(!block_on(alpha.capability(None)).unwrap().hardware);
}
