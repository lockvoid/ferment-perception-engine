//! Files whose headers, tags or streams contradict themselves. Each one is
//! synthetic; tests/fixtures/hostile/README.md has the recipes.

use std::io::{self, Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{
    Arc,
    atomic::{AtomicU64, Ordering},
    mpsc,
};
use std::time::Duration;

use ferment_engine_media::platform::libav::{LibavAudioIo, LibavVideoIo, probe, probe_stream};
use ferment_engine_media::{
    AudioIo, Codec, ColorMatrix, ColorPrimaries, DecodeAcceleration, DecodeOptions, DecodeOutput,
    MediaInput, MediaTime, TimeBase, TransferCharacteristic, VideoIo,
};
use futures_executor::block_on;

/// `FERMENT_TEST_FIXTURES` names the fixtures folder on a machine that has
/// no checkout.
fn fixture(name: &str) -> PathBuf {
    std::env::var_os("FERMENT_TEST_FIXTURES")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures"))
        .join("hostile")
        .join(name)
}

/// Fail rather than block the suite when the library never returns.
fn within_ten_seconds<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> T {
    let (done, result) = mpsc::channel();
    std::thread::spawn(move || done.send(work()));
    match result.recv_timeout(Duration::from_secs(10)) {
        Ok(value) => value,
        Err(mpsc::RecvTimeoutError::Timeout) => panic!("did not finish within ten seconds"),
        Err(mpsc::RecvTimeoutError::Disconnected) => panic!("the worker panicked"),
    }
}

fn software(output: DecodeOutput) -> DecodeOptions {
    DecodeOptions {
        output,
        acceleration: DecodeAcceleration::Software,
        ..Default::default()
    }
}

#[test]
fn an_interlaced_stream_may_change_its_picture_size() {
    let pictures = within_ten_seconds(|| {
        let mut decoder = block_on(LibavVideoIo.open_decoder_with(
            &fixture("interlaced-240-then-64.ts"),
            0,
            software(DecodeOutput::CpuBgra8),
        ))
        .unwrap();
        let mut pictures = Vec::new();
        while let Some(picture) = block_on(decoder.decode_next()).unwrap() {
            pictures.push((picture.width, picture.height, picture.pts.value));
        }
        pictures
    });
    // The decoder itself gives up the last tall picture at the new sequence
    // header; the deinterlacer must not lose another one.
    let sizes: Vec<_> = pictures.iter().map(|&(w, h, _)| (w, h)).collect();
    assert_eq!(
        sizes,
        [[(320, 240)].repeat(5), [(320, 64)].repeat(6)].concat()
    );
    assert!(
        pictures.windows(2).all(|pair| pair[0].2 < pair[1].2),
        "{pictures:?}"
    );
}

/// Every frame has the promised shape, and the frames meet.
fn decode_audio(name: &'static str, seek: Option<i64>) -> i64 {
    within_ten_seconds(move || {
        let path = fixture(name);
        let info = probe(&path).unwrap();
        let shape = (
            info.streams[0].sample_rate.unwrap(),
            info.streams[0].channels.unwrap(),
        );
        let mut decoder = block_on(LibavAudioIo.open_audio_decoder(&path, 0)).unwrap();
        if let Some(milliseconds) = seek {
            let target = MediaTime::new(milliseconds, TimeBase::MILLISECONDS);
            block_on(decoder.seek(target)).unwrap();
        }
        let mut total = 0;
        let mut next = None;
        while let Some(frame) = block_on(decoder.decode_next()).unwrap() {
            assert_eq!((frame.sample_rate, frame.channels), shape);
            assert!(frame.samples.iter().all(|s| s.is_finite() && s.abs() < 1.5));
            assert!(next.is_none_or(|next| next == frame.start.value));
            let count = frame.frame_count() as i64;
            next = Some(frame.start.value + count);
            total += count;
        }
        total
    })
}

#[test]
fn a_channel_count_change_keeps_the_promised_channels() {
    for name in ["mono-then-stereo.mp3", "stereo-then-mono.mp3"] {
        // Two times forty frames of 1152 samples.
        assert_eq!(decode_audio(name, None), 80 * 1152, "{name}");
    }
}

#[test]
fn a_seek_past_a_channel_count_change_keeps_the_promised_channels() {
    for name in ["mono-then-stereo.mp3", "stereo-then-mono.mp3"] {
        for milliseconds in [500, 1_500] {
            let total = decode_audio(name, Some(milliseconds));
            assert!(total > 10_000, "{name} from {milliseconds} ms: {total}");
        }
    }
}

#[test]
fn a_sample_rate_change_keeps_the_promised_rate() {
    let path = fixture("44100-then-48000.mp3");
    assert_eq!(probe(&path).unwrap().streams[0].sample_rate, Some(48_000));
    // Forty frames at 44.1 kHz, then forty-three at 48 kHz: the first part
    // lasts as long as before, in samples of the promised rate.
    let expected = 40 * 1152 * 48_000 / 44_100 + 43 * 1152;
    let total = decode_audio("44100-then-48000.mp3", None);
    assert!((expected - 1..=expected + 1).contains(&total), "{total}");
    assert!(decode_audio("44100-then-48000.mp3", Some(1_500)) > 10_000);
}

#[test]
fn a_tag_that_is_not_utf8_reads_as_replacement_characters() {
    let info = within_ten_seconds(|| probe(&fixture("title-f0.mkv")).unwrap());
    assert_eq!(info.tags.title.as_deref(), Some("\u{FFFD}"));
    assert_eq!(info.tags.artist.as_deref(), Some("Artist"));
    assert_eq!(info.streams.len(), 1);
    assert_eq!(info.streams[0].language.as_deref(), Some("fre"));
    assert_eq!(info.streams[0].codec, Codec::Aac);
    assert_eq!(info.streams[0].sample_rate, Some(48_000));
}

#[test]
fn an_unknown_matrix_code_is_reported_as_other() {
    within_ten_seconds(|| {
        let path = fixture("matrix-200.ts");
        let info = probe(&path).unwrap();
        let color = info.streams[0].color;
        assert_eq!(color.matrix, ColorMatrix::Other(200));
        assert_eq!(color.primaries, ColorPrimaries::Bt709);
        assert_eq!(color.transfer, TransferCharacteristic::Bt709);

        // The samples themselves are readable whatever the matrix is.
        let open =
            |output| block_on(LibavVideoIo.open_decoder_with(&path, 0, software(output))).unwrap();
        let mut planes = open(DecodeOutput::CpuPlanes);
        let mut count = 0;
        while let Some(picture) = block_on(planes.decode_next()).unwrap() {
            assert_eq!((picture.width, picture.height), (64, 48));
            assert_eq!(picture.color.matrix, ColorMatrix::Other(200));
            count += 1;
        }
        assert_eq!(count, 3);
        // RGB needs a matrix the engine knows.
        let error = block_on(open(DecodeOutput::CpuBgra8).decode_next()).unwrap_err();
        assert!(error.to_string().contains("Other(200)"), "{error}");
    });
}

#[test]
fn a_caf_with_bytes_after_its_last_packet_does_not_hang_the_probe() {
    let info = within_ten_seconds(|| probe(&fixture("data-past-packets.caf")).unwrap());
    assert_eq!(info.streams.len(), 1);
    assert_eq!(info.streams[0].sample_rate, Some(48_000));
}

/// Counts what the demuxer reads.
struct Counted(Cursor<Vec<u8>>, Arc<AtomicU64>);

impl Read for Counted {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        let count = self.0.read(out)?;
        self.1.fetch_add(count as u64, Ordering::Relaxed);
        Ok(count)
    }
}
impl Seek for Counted {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        self.0.seek(position)
    }
}
impl MediaInput for Counted {
    fn byte_len(&self) -> u64 {
        self.0.get_ref().len() as u64
    }
    fn validate(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// The Info header declares one second, so the tail scan starts at the head
/// of a file that goes on for more than an hour.
#[test]
fn a_false_duration_does_not_make_the_probe_read_the_whole_file() {
    let mut data = std::fs::read(fixture("one-second.mp3")).unwrap();
    let info = data.windows(4).position(|w| w == b"Info").unwrap();
    // The tag is followed by its flags, the frame count and the byte count.
    assert_eq!(data[info + 7] & 3, 3, "frame and byte counts present");
    // Repeat the coded frames that follow the Info frame.
    let first = 4 + data[4..]
        .windows(2)
        .position(|w| w == [0xFF, 0xFB])
        .unwrap();
    let body = data[first..].to_vec();
    while data.len() < 16 * 1024 * 1024 {
        data.extend_from_slice(&body);
    }
    // A byte count that disagrees with the file makes libavformat distrust
    // the frame count, so state the true one.
    let length = u32::try_from(data.len()).unwrap();
    data[info + 12..info + 16].copy_from_slice(&length.to_be_bytes());

    let read = Arc::new(AtomicU64::new(0));
    let input = Box::new(Counted(Cursor::new(data), read.clone()));
    let info = within_ten_seconds(move || probe_stream(input).unwrap());
    let seconds = info.duration.unwrap().seconds();
    assert!((0.9..1.1).contains(&seconds), "declared {seconds} s");
    let read = read.load(Ordering::Relaxed);
    assert!(read < 4 * 1024 * 1024, "the probe read {read} bytes");
}
