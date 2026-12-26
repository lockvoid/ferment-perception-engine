//! Streaming exports from native GPU surfaces or CPU planes. A session owns the file until
//! the trailer succeeds. Dropping a session cancels it and removes its work.
//! Drive the futures on a worker that may block in the system codec.
mod audio;
mod hdr;
#[cfg(any(target_os = "macos", windows))]
mod surface;
#[cfg(any(target_os = "macos", windows))]
pub use surface::{ExportCancellation, Lease, Surface, SurfaceEncoder, SurfaceExport};
mod verify;
mod video;
use audio::Sound;
pub use audio::{AudioExport, AudioFormat, AudioPlan};
use ffmpeg_next as ff;
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};
use video::Picture;
pub use video::{EncoderChoice, VideoFormat, VideoPlan};

#[derive(Debug, thiserror::Error)]
pub enum ExportError {
    #[error("Invalid export plan: {0}")]
    Invalid(&'static str),
    #[error("No encoder for this output: {0}")]
    Unavailable(String),
    #[error("Export encoder failed: {0}")]
    Encoder(#[from] crate::MediaError),
    #[error("Export codec or muxer failed: {0}")]
    Libav(#[from] ff::Error),
    #[error("Export I/O failed: {0}")]
    Io(#[from] std::io::Error),
    #[error("Invalid encoder output: {0}")]
    Packet(&'static str),
    #[error("Discarded export after an earlier failure")]
    Aborted,
}
type Result<T> = std::result::Result<T, ExportError>;
type Mux = ff::format::context::Output;
type Options<'a> = ff::Dictionary<'a>;

/// Numbers the temporary outputs of this process.
static NEXT: AtomicU64 = AtomicU64::new(0);

struct Pending(PathBuf, PathBuf, bool);
impl Drop for Pending {
    fn drop(&mut self) {
        if !self.2 {
            let _ = fs::remove_file(&self.0);
        }
    }
}
struct File {
    mux: Mux,
    pending: Pending,
}
impl File {
    fn new(path: &Path, kind: &str) -> Result<Self> {
        if path.to_str().is_none()
            || path.as_os_str().as_encoded_bytes().contains(&0)
            || path.file_name().is_none()
        {
            return Err(ExportError::Invalid("invalid output path"));
        }
        // A crashed process that had this process id may have left its files.
        let mut attempts = 0;
        let work = loop {
            let candidate = path.with_file_name(format!(
                ".export-{}-{}.part",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            if candidate == path {
                continue;
            }
            attempts += 1;
            match fs::File::create_new(&candidate) {
                Ok(_) => break candidate,
                Err(error)
                    if error.kind() == std::io::ErrorKind::AlreadyExists && attempts < 1000 => {}
                Err(error) => return Err(error.into()),
            }
        };
        let pending = Pending(work, path.to_owned(), false);
        let mux = ff::format::output_as(&pending.0, kind)?;
        Ok(Self { mux, pending })
    }
    fn finish(mut self) -> Result<()> {
        self.mux.write_trailer()?;
        // SAFETY: the file is still open, AVIO belongs to this output only.
        unsafe {
            let pb = (*self.mux.as_mut_ptr()).pb;
            ff::ffi::avio_flush(pb);
            super::check_av("avio_flush", (*pb).error)?;
        }
        drop(self.mux);
        fs::rename(&self.pending.0, &self.pending.1)?;
        self.pending.2 = true;
        Ok(())
    }
}

fn write(mux: &mut Mux, stream: usize, time: ff::Rational, mut packet: ff::Packet) -> Result<()> {
    packet.set_stream(stream);
    packet.rescale_ts(
        time,
        mux.stream(stream)
            .ok_or(ExportError::Packet("missing stream"))?
            .time_base(),
    );
    packet.write_interleaved(mux)?;
    Ok(())
}

fn drain(
    codec: &mut ff::codec::encoder::Encoder,
    mut process: impl FnMut(ff::Packet) -> Result<()>,
) -> Result<()> {
    loop {
        let mut p = ff::Packet::empty();
        match codec.receive_packet(&mut p) {
            Ok(()) => process(p)?,
            Err(ff::Error::Eof) => return Ok(()),
            Err(ff::Error::Other { errno }) if errno == ff::error::EAGAIN => return Ok(()),
            Err(e) => return Err(e.into()),
        }
    }
}

/// A completed stream, including the actual codec family selected before frame zero.
#[derive(Debug)]
pub struct MovieReport {
    pub packets: u64,
    pub encoder: EncoderChoice,
}
pub struct MovieExport {
    file: File,
    video: Picture,
    audio: Option<Sound>,
    failed: bool,
    count: u64,
}

impl MovieExport {
    pub async fn open(
        path: &Path,
        plan: VideoPlan,
        audio: Option<AudioPlan>,
        software: bool,
    ) -> Result<Self> {
        Self::open_with_adapter(path, plan, audio, software, None).await
    }
    /// On Windows pass the rendering adapter LUID. The probe is a separate
    /// session so its keyframe and rate-control history cannot enter the file.
    pub async fn open_with_adapter(
        path: &Path,
        plan: VideoPlan,
        audio: Option<AudioPlan>,
        software: bool,
        adapter: Option<[u8; 8]>,
    ) -> Result<Self> {
        super::init()?;
        let video = Picture::open(plan, software, adapter).await?;
        Self::with_picture(path, video, audio)
    }
    fn with_picture(path: &Path, video: Picture, audio: Option<AudioPlan>) -> Result<Self> {
        let plan = video.plan;
        let mp4 = plan.mp4();
        if let Some(sound) = audio
            && !matches!(
                (mp4, sound.format),
                (true, AudioFormat::Aac(_)) | (false, AudioFormat::Wav24)
            )
        {
            return Err(ExportError::Invalid(
                "MP4 requires AAC and MOV requires PCM24",
            ));
        }
        let mut file = File::new(path, if mp4 { "mp4" } else { "mov" })?;
        video.add_stream(&mut file.mux)?;
        let audio = audio.map(|a| Sound::new(&mut file.mux, a)).transpose()?;
        let mut options = Options::new();
        options.set("video_track_timescale", &plan.rate.0.to_string());
        if mp4 {
            options.set("movflags", "+faststart");
        }
        file.mux.write_header_with(options)?;
        Ok(Self {
            file,
            video,
            audio,
            failed: false,
            count: 0,
        })
    }
    pub fn encoder(&self) -> &EncoderChoice {
        &self.video.choice
    }

    /// One frame, then the corresponding interleaved f32 samples. The caller
    /// owns channel mixing, alpha treatment and the exact final sample count.
    pub async fn submit(&mut self, pixels: &[u8], audio: &[f32]) -> Result<()> {
        if self.failed {
            return Err(ExportError::Aborted);
        }
        self.failed = true;
        let packets = self.video.encode(Some(pixels)).await?;
        self.accept(packets, audio)
    }
    fn accept(&mut self, packets: Vec<ff::Packet>, audio: &[f32]) -> Result<()> {
        self.write_packets(packets)?;
        if let Some(sound) = &mut self.audio {
            sound.push(&mut self.file.mux, audio)?;
        } else if !audio.is_empty() {
            return Err(ExportError::Invalid("unexpected audio"));
        }
        self.failed = false;
        Ok(())
    }
    fn write_packets(&mut self, packets: Vec<ff::Packet>) -> Result<()> {
        for mut packet in packets {
            let pts = Some(self.count as i64);
            if packet.pts() != pts
                || packet.dts().is_some_and(|t| Some(t) != pts)
                || packet.size() == 0
                || self.count >= self.video.sent
            {
                return Err(ExportError::Packet(
                    "empty, extra, missing or reordered video packet",
                ));
            }
            if self.count.is_multiple_of(u64::from(self.video.plan.gop())) && !packet.is_key() {
                return Err(ExportError::Packet("missing keyframe"));
            }
            packet.set_dts(pts);
            packet.set_duration(1);
            write(&mut self.file.mux, 0, self.video.plan.time(), packet)?;
            self.count += 1;
        }
        Ok(())
    }
    pub async fn finish(mut self) -> Result<MovieReport> {
        if self.failed {
            return Err(ExportError::Aborted);
        }
        let packets = self.video.encode(None).await?;
        self.write_packets(packets)?;
        if self.count == 0 || self.count != self.video.sent {
            return Err(ExportError::Packet("missing frames"));
        }
        if let Some(sound) = self.audio {
            sound.finish(&mut self.file.mux)?;
        }
        self.file.finish()?;
        Ok(MovieReport {
            packets: self.count,
            encoder: self.video.choice,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A crashed process with this process id leaves its temporary files.
    #[test]
    fn a_stale_temporary_file_does_not_fail_an_export() {
        let folder =
            std::env::temp_dir().join(format!("ferment-stale-export-{}", std::process::id()));
        fs::create_dir_all(&folder).unwrap();
        let first = NEXT.load(Ordering::Relaxed);
        // More than one, in case another test opens an export meanwhile.
        let stale = (first..first + 8)
            .map(|number| folder.join(format!(".export-{}-{number}.part", std::process::id())))
            .collect::<Vec<_>>();
        for path in &stale {
            fs::write(path, b"stale").unwrap();
        }
        let opened = File::new(&folder.join("out.wav"), "wav").map(drop);
        let kept = stale
            .iter()
            .all(|path| fs::read(path).is_ok_and(|bytes| bytes == b"stale"));
        fs::remove_dir_all(&folder).unwrap();
        opened.unwrap();
        assert!(
            kept,
            "an export must not take over a file it did not create"
        );
    }
}
