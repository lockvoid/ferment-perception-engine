//! Seekable, read-only libav input using ffmpeg-next's owned StreamIo.
//! Only format setup is unsafe here: secondary URL opens must be disabled
//! BEFORE probing, which the upstream convenience constructor cannot do.

use std::ffi::{c_char, c_int};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::ops::{Deref, DerefMut};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::ptr;
use std::sync::{Arc, Mutex};

use ffmpeg_next::{Dictionary, ffi, format::context::StreamIo};

use crate::{MediaInput, Result, VideoError};

const BUFFER_BYTES: usize = 32 * 1024;

pub(in crate::platform) struct Input {
    inner: ffmpeg_next::format::context::Input,
    source: Source,
    skipped_audio: Vec<usize>,
    pending: Option<ffmpeg_next::Packet>,
}

/// Keep the same file handle across probes, seeks and decoder retries.
struct FileInput {
    file: File,
    size: u64,
    modified: Option<std::time::SystemTime>,
}

impl Read for FileInput {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        self.file.read(buffer)
    }
}

impl Seek for FileInput {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        self.file.seek(position)
    }
}

impl MediaInput for FileInput {
    fn byte_len(&self) -> u64 {
        self.size
    }

    fn validate(&mut self) -> io::Result<()> {
        let metadata = self.file.metadata()?;
        if metadata.len() != self.size || metadata.modified().ok() != self.modified {
            return Err(io::Error::other("media file changed while reading"));
        }
        Ok(())
    }
}

impl Input {
    pub(in crate::platform) fn path(path: &Path) -> Result<Self> {
        let open = || {
            let file = File::open(path)?;
            let metadata = file.metadata()?;
            Self::stream(Box::new(FileInput {
                file,
                size: metadata.len(),
                modified: metadata.modified().ok(),
            }))
        };
        open().map_err(|error| {
            let message = format!("{}: {error}", path.display());
            match error {
                VideoError::Io(source) => VideoError::Io(io::Error::new(source.kind(), message)),
                VideoError::UnsupportedCodec(codec) => {
                    VideoError::UnsupportedCodec(format!("{}: {codec}", path.display()))
                }
                error @ VideoError::UnsupportedAudioCodec(_) => error,
                VideoError::InvalidData(_) => VideoError::InvalidData(message),
                _ => VideoError::Demux(message),
            }
        })
    }

    pub(super) fn stream(source: Box<dyn MediaInput>) -> Result<Self> {
        let len = source.byte_len();
        if len == 0 || len > i64::MAX as u64 {
            return Err(VideoError::InvalidData(
                "media input size is out of bounds".into(),
            ));
        }
        Self::open(Source(Arc::new(Mutex::new(State {
            source,
            failure: None,
        }))))
    }

    fn open(mut source: Source) -> Result<Self> {
        super::init()?;
        source.check()?;
        if source.seek(SeekFrom::Start(0))? != 0 {
            return Err(VideoError::InvalidData("media input did not rewind".into()));
        }
        let mut custom = StreamIo::from_read_seek_with_capacity(source.clone(), BUFFER_BYTES)
            .map_err(|error| VideoError::Demux(format!("media IO: {error}")))?;
        // SAFETY: allocate a fresh context. StreamIo owns its AVIO and callback
        // state and outlives format close, including every failure path below.
        let mut raw = unsafe { ffi::avformat_alloc_context() };
        if raw.is_null() {
            return Err(VideoError::BackendUnavailable(
                "allocating media input".into(),
            ));
        }
        // SAFETY: not yet opened. A media container must not turn its contents
        // into filesystem/network authority (playlists, reference movies, etc).
        unsafe {
            (*raw).pb = custom.as_mut_ptr();
            (*raw).flags |= ffi::AVFMT_FLAG_CUSTOM_IO;
            (*raw).io_open = Some(deny_open);
            (*raw).probesize = 4 * 1024 * 1024;
            (*raw).max_analyze_duration = 5_000_000;
        }
        let mut options = Dictionary::new();
        options.set("protocol_whitelist", "");
        options.set("format_whitelist", super::policy::FORMATS);
        options.set("codec_whitelist", super::policy::whitelist());
        options.set("max_streams", "32");
        // SAFETY: open owns raw on success and frees/nulls it on failure.
        // CUSTOM_IO leaves pb caller-owned. Reclaim unconsumed options.
        let status = unsafe {
            let mut opts = options.disown();
            let status = ffi::avformat_open_input(&mut raw, ptr::null(), ptr::null(), &mut opts);
            let _remaining = Dictionary::own(opts);
            status
        };
        if status < 0 {
            // SAFETY: null is accepted; handles any context left by failure.
            unsafe { ffi::avformat_close_input(&mut raw) };
            source.check()?;
            return Err(VideoError::Demux(format!(
                "media open: {}",
                ffmpeg_next::Error::from(status)
            )));
        }
        // SAFETY: successful open returned an owned context. ffmpeg-next closes
        // the format before dropping custom IO, including its current buffer.
        let mut input = Self {
            inner: unsafe { ffmpeg_next::format::context::Input::wrap_with_custom_io(raw, custom) },
            source,
            skipped_audio: Vec::new(),
            pending: None,
        };
        if input.format().name() == "mpeg" {
            // MPEG-PS can store several pictures in a packet with only one
            // PTS. Ask the demuxer to reconstruct missing PTS from DTS.
            // SAFETY: this open context is exclusively owned by the worker.
            unsafe { (*input.as_mut_ptr()).flags |= ffi::AVFMT_FLAG_GENPTS };
        }
        // SAFETY: live input with no per-stream option dictionaries.
        let status = unsafe { ffi::avformat_find_stream_info(input.as_mut_ptr(), ptr::null_mut()) };
        input.check()?;
        input.skipped_audio = super::policy::check(&input)?;
        super::check_av("avformat_find_stream_info(stream)", status)?;
        Ok(input)
    }

    /// Keep libav's original indices for packet reads, seeks and reopens.
    pub(super) fn admitted_streams(&self) -> impl Iterator<Item = ffmpeg_next::Stream<'_>> {
        self.inner
            .streams()
            .filter(|s| !self.skipped_audio.contains(&s.index()))
    }

    pub(super) fn check(&mut self) -> Result<()> {
        self.source.check()?;
        Ok(())
    }

    /// Own each packet separately so skipped audio and metadata packets are
    /// released before the next read. A verified seek may supply the first one.
    pub(super) fn read_packet(&mut self, index: usize) -> Result<Option<ffmpeg_next::Packet>> {
        self.check()?;
        if let Some(packet) = self.pending.take() {
            debug_assert_eq!(packet.stream(), index);
            return Ok(Some(packet));
        }
        loop {
            let mut packet = ffmpeg_next::Packet::empty();
            let result = packet.read(&mut self.inner);
            self.check()?;
            match result {
                Ok(()) if packet.stream() == index => return Ok(Some(packet)),
                Ok(()) => continue,
                Err(ffmpeg_next::Error::Eof) => return Ok(None),
                Err(error) => return super::check_av("av_read_frame", error.into()).map(|_| None),
            }
        }
    }

    /// The stream's first time in its own ticks, or zero when it states none.
    pub(super) fn start_time(&self, index: usize) -> i64 {
        self.stream(index)
            .map(|stream| stream.start_time())
            .filter(|start| *start != ffi::AV_NOPTS_VALUE)
            .unwrap_or(0)
    }

    pub(super) fn seek_video(&mut self, index: usize, target: crate::MediaTime) -> Result<()> {
        use ffi::AVFieldOrder::{AV_FIELD_PROGRESSIVE, AV_FIELD_UNKNOWN};
        self.pending = None;
        self.check()?;
        let stream = self
            .stream(index)
            .ok_or_else(|| VideoError::InvalidData("missing stream".into()))?;
        let start = self.start_time(index);
        let parameters = stream.parameters();
        // SAFETY: the stream retains the live parameters.
        let raw = unsafe { &*parameters.as_ptr() };
        // SAFETY: a four-byte field of the same parameters. The file sets it,
        // and the bindings' enum does not name every value.
        let field_order = unsafe {
            (&raw const (*parameters.as_ptr()).field_order)
                .cast::<i32>()
                .read()
        };
        let mut at = target.value;
        if raw.codec_id == ffi::AVCodecID::AV_CODEC_ID_DVVIDEO
            || (field_order != AV_FIELD_UNKNOWN as i32
                && field_order != AV_FIELD_PROGRESSIVE as i32)
        {
            // bwdif needs the previous picture even in all-intra formats.
            let step = super::probe::frame_rate(&stream).map_or(1, |(num, den)| {
                target.time_base.ticks_for(f64::from(den) / f64::from(num))
            });
            at = at.saturating_sub(step.max(1)).max(start);
        }
        let format = self.format();
        let animation = matches!(format.name(), "apng" | "gif" | "webp_anim" | "webp_pipe");
        let mov = format.name().split(',').any(|name| name == "mov");
        let verify = matches!(format.name(), "mpegts" | "flv" | "mpeg");
        let mut backoff = target.time_base.ticks_for(1.).max(1);
        while !animation && (!verify || at > start) {
            // SAFETY: the context is live and the stream index is one of its own.
            let status = unsafe {
                ffi::av_seek_frame(
                    self.as_mut_ptr(),
                    index as i32,
                    at,
                    ffi::AVSEEK_FLAG_BACKWARD,
                )
            };
            self.check()?;
            if !verify {
                super::check_av("av_seek_frame", status)?;
                if mov && let Some(packet) = self.read_packet(index)? {
                    // MOV indexes by decode time. Leading pictures before
                    // a CRA require references from the previous open GOP.
                    if packet.is_key()
                        && packet.pts().is_some_and(|pts| pts > at)
                        && let Some(before) = packet.dts().and_then(|dts| dts.checked_sub(1))
                        && before >= start
                    {
                        // SAFETY: same live context and validated stream.
                        let status = unsafe {
                            ffi::av_seek_frame(
                                self.as_mut_ptr(),
                                index as i32,
                                before.min(at.saturating_sub(1)),
                                ffi::AVSEEK_FLAG_BACKWARD,
                            )
                        };
                        self.check()?;
                        super::check_av("av_seek_frame(previous GOP)", status)?;
                    } else {
                        self.pending = Some(packet);
                    }
                }
                return Ok(());
            }
            // A time/byte search in unindexed transport streams can land on
            // a delta picture. Keep the checked sync packet, or back up.
            if status < 0 {
                break;
            }
            if let Some(packet) = self.read_packet(index)?
                && packet.is_key()
                && packet.pts().or(packet.dts()).is_some_and(|pts| pts <= at)
            {
                self.pending = Some(packet);
                return Ok(());
            }
            at = at.saturating_sub(backoff);
            backoff = backoff.saturating_mul(2);
        }
        // APNG/GIF updates depend on preceding canvas/disposal state. Reopen
        // over the same authorized handle, with the old demuxer idle.
        *self = Self::open(self.source.clone())?;
        Ok(())
    }

    /// Probe can seek through priming/padding. Recreate the demuxer over the
    /// SAME authorized stream; don't reopen a path or guess a seek origin.
    pub(super) fn reopen(self) -> Result<Self> {
        let Self { inner, source, .. } = self;
        drop(inner);
        Self::open(source)
    }

    /// Retain only the original input authority for a native setup fallback.
    /// The old demuxer must no longer read. Checked inputs share one cursor.
    pub(super) fn reopener(&self) -> impl FnOnce() -> Result<Self> + use<> {
        let source = self.source.clone();
        move || Self::open(source)
    }
}

impl Deref for Input {
    type Target = ffmpeg_next::format::context::Input;
    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl DerefMut for Input {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.inner
    }
}

// Shared only between this worker's demuxer callback and pre/post-frame fence.
// No I/O under a UI/owner lock; callbacks never run concurrently or recursively.
#[derive(Clone)]
struct Source(Arc<Mutex<State>>);

struct State {
    source: Box<dyn MediaInput>,
    failure: Option<(io::ErrorKind, String)>,
}

impl Source {
    fn run<T>(&mut self, op: impl FnOnce(&mut dyn MediaInput) -> io::Result<T>) -> io::Result<T> {
        let mut state = self
            .0
            .lock()
            .map_err(|_| io::Error::other("media input poisoned"))?;
        if let Some((kind, message)) = &state.failure {
            return Err(io::Error::new(*kind, message.clone()));
        }
        // Preserve the original error even if libav swallows it while probing
        // or has already buffered a packet. Never unwind through its C callbacks.
        let result = catch_unwind(AssertUnwindSafe(|| {
            state.source.validate()?;
            let result = op(state.source.as_mut())?;
            state.source.validate()?;
            Ok(result)
        }))
        .unwrap_or_else(|_| Err(io::Error::other("media input callback panicked")));
        if let Err(error) = &result {
            state.failure = Some((error.kind(), error.to_string()));
        }
        result
    }

    fn check(&mut self) -> io::Result<()> {
        self.run(|_| Ok(()))
    }
}

impl Read for Source {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let size = buffer.len().min(BUFFER_BYTES);
        self.run(|source| {
            let count = source.read(&mut buffer[..size])?;
            if count > size {
                return Err(io::Error::other("invalid media read length"));
            }
            Ok(count)
        })
    }
}

impl Seek for Source {
    fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
        self.run(|source| {
            let position = source.seek(from)?;
            if position > i64::MAX as u64 {
                return Err(io::Error::other("media seek overflow"));
            }
            Ok(position)
        })
    }
}

unsafe extern "C" fn deny_open(
    _: *mut ffi::AVFormatContext,
    _: *mut *mut ffi::AVIOContext,
    _: *const c_char,
    _: c_int,
    _: *mut *mut ffi::AVDictionary,
) -> c_int {
    ffi::AVERROR_EXTERNAL
}
