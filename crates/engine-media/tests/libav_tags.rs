//! The tags and the cover picture a file carries: what a library or a DJ
//! deck shows. Cover art is a still picture, never a video track.
use std::sync::atomic::{AtomicU64, Ordering};

use ferment_engine_media::platform::libav::LibavAudioIo;
use ferment_engine_media::{AudioIo, MediaKind};
use futures_executor::block_on;

/// A 1×1 PNG.
const PNG: [u8; 67] = [
    0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x06, 0x00, 0x00, 0x00, 0x1F, 0x15, 0xC4,
    0x89, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9C, 0x63, 0x00, 0x01, 0x00, 0x00,
    0x05, 0x00, 0x01, 0x0D, 0x0A, 0x2D, 0xB4, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE,
    0x42, 0x60, 0x82,
];

/// One ID3v2.3 frame: id, big-endian size, no flags, data.
fn frame(id: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = id.to_vec();
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(&[0, 0]);
    out.extend_from_slice(data);
    out
}

/// A Latin-1 text frame.
fn text(id: &[u8; 4], value: &str) -> Vec<u8> {
    let mut data = vec![0];
    data.extend_from_slice(value.as_bytes());
    frame(id, &data)
}

/// An MP3 of silent MPEG-1 Layer III frames behind an ID3v2.3 tag with a
/// title, an artist, an album and a front cover.
fn tagged_mp3() -> Vec<u8> {
    let mut picture = vec![0];
    picture.extend_from_slice(b"image/png\0");
    picture.push(3); // front cover
    picture.push(0); // no description
    picture.extend_from_slice(&PNG);
    let frames = [
        text(b"TIT2", "  Sound Bath  "),
        text(b"TPE1", "Dubfire"),
        text(b"TALB", "Tests"),
        frame(b"APIC", &picture),
    ]
    .concat();
    let size = frames.len() as u32;
    // Sync-safe: seven bits per byte.
    let syncsafe = [
        (size >> 21 & 0x7F) as u8,
        (size >> 14 & 0x7F) as u8,
        (size >> 7 & 0x7F) as u8,
        (size & 0x7F) as u8,
    ];
    let mut out = b"ID3".to_vec();
    out.extend_from_slice(&[3, 0, 0]);
    out.extend_from_slice(&syncsafe);
    out.extend_from_slice(&frames);
    // 128 kbit/s, 44.1 kHz, stereo: 417 bytes a frame.
    for _ in 0..40 {
        let mut mpeg = vec![0u8; 417];
        mpeg[..4].copy_from_slice(&[0xFF, 0xFB, 0x90, 0x00]);
        out.extend_from_slice(&mpeg);
    }
    out
}

#[test]
fn an_mp3_gives_its_tags_and_its_cover_and_the_cover_is_no_video_track() {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let directory = std::env::temp_dir().join(format!(
        "ferment-tags-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir(&directory).unwrap();
    let path = directory.join("tagged.mp3");
    std::fs::write(&path, tagged_mp3()).unwrap();
    let info = block_on(LibavAudioIo.probe(&path));
    std::fs::remove_dir_all(&directory).unwrap();
    let info = info.unwrap();
    assert_eq!(info.tags.title.as_deref(), Some("Sound Bath"));
    assert_eq!(info.tags.artist.as_deref(), Some("Dubfire"));
    assert_eq!(info.tags.album.as_deref(), Some("Tests"));
    assert_eq!(info.tags.genre, None);
    assert_eq!(info.artwork.as_deref(), Some(&PNG[..]));
    assert_eq!(info.audio_streams().count(), 1);
    assert_eq!(info.video_streams().count(), 0, "{:?}", info.streams);
    assert!(
        info.streams
            .iter()
            .any(|stream| stream.kind == MediaKind::Picture),
        "{:?}",
        info.streams
    );
}
