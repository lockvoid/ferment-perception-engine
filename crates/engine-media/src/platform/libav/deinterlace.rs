//! One presentation frame per interlaced picture, for both the original
//! and the proxy. Progressive inputs never allocate a filter graph.

use std::collections::VecDeque;

use ffmpeg_next::{ffi, filter, frame::Video};

use crate::{Result, TimeBase, VideoError};

#[derive(Default)]
pub(super) struct Deinterlacer {
    graph: Option<filter::Graph>,
    /// What `graph` was built for. Its filters size every read by this and
    /// never look at a frame's own height.
    shape: Option<Shape>,
    clocks: VecDeque<Clock>,
    /// Finished pictures, in order. More than one waits here only after the
    /// stream has changed its shape.
    ready: VecDeque<Video>,
    flushed: bool,
}

/// Width, height and `AVPixelFormat`.
type Shape = (i32, i32, i32);

fn shape_of(frame: &Video) -> Shape {
    // SAFETY: plain fields of a live frame.
    unsafe {
        let raw = frame.as_ptr();
        ((*raw).width, (*raw).height, (*raw).format)
    }
}

// bwdif changes the link time base even at send_frame cadence. Preserve
// the demuxer's exact timestamps and durations, including VFR and gaps.
struct Clock {
    pts: i64,
    timestamp: i64,
    duration: i64,
}

fn failure(error: ffmpeg_next::Error) -> VideoError {
    VideoError::Demux(format!("bwdif: {error}"))
}

fn graph(frame: &Video, base: TimeBase) -> Result<filter::Graph> {
    let required = |name: &str| {
        filter::find(name)
            .ok_or_else(|| VideoError::BackendUnavailable(format!("missing video filter {name}")))
    };
    let mut graph = filter::Graph::new();
    let parameters = format!(
        "video_size={}x{}:pix_fmt={}:time_base={}/{}:pixel_aspect=1/1",
        frame.width(),
        frame.height(),
        ffi::AVPixelFormat::from(frame.format()) as i32,
        base.numerator,
        base.denominator,
    );
    graph
        .add(&required("buffer")?, "in", &parameters)
        .map_err(failure)?;
    graph
        .add(&required("buffersink")?, "out", "")
        .map_err(failure)?;
    graph
        .output("in", 0)
        .map_err(failure)?
        .input("out", 0)
        .map_err(failure)?
        .parse("bwdif=mode=send_frame:parity=auto:deint=interlaced")
        .map_err(failure)?;
    graph.validate().map_err(failure)?;
    Ok(graph)
}

impl Deinterlacer {
    /// Supply None at decoder EOF until all buffered pictures are emitted.
    pub(super) fn push(&mut self, frame: Option<Video>, base: TimeBase) -> Result<Option<Video>> {
        let Some(input) = frame else {
            if self.ready.is_empty()
                && let Some(output) = self.drain()?
            {
                self.ready.push_back(output);
            }
            return Ok(self.ready.pop_front());
        };
        let shape = shape_of(&input);
        if self.graph.is_some() && self.shape != Some(shape) {
            // A capture may switch from 576 to 480 lines. The old graph still
            // holds its last picture; the new shape needs a graph of its own.
            while let Some(output) = self.drain()? {
                self.ready.push_back(output);
            }
            self.graph = None;
            self.flushed = false;
        }
        if self.graph.is_none() {
            if !input.is_interlaced() {
                self.ready.push_back(input);
                return Ok(self.ready.pop_front());
            }
            self.graph = Some(graph(&input, base)?);
            self.shape = Some(shape);
        }
        // SAFETY: the source references this live frame only after add succeeds.
        let raw = unsafe { &*input.as_ptr() };
        self.clocks.push_back(Clock {
            pts: raw.pts,
            timestamp: raw.best_effort_timestamp,
            duration: raw.duration,
        });
        self.graph
            .as_mut()
            .expect("initialized above")
            .get("in")
            .expect("buffer source")
            .source()
            .add(&input)
            .map_err(failure)?;
        if let Some(output) = self.receive()? {
            self.ready.push_back(output);
        }
        Ok(self.ready.pop_front())
    }

    /// The next picture the graph still holds after its last input.
    fn drain(&mut self) -> Result<Option<Video>> {
        let Some(graph) = self.graph.as_mut() else {
            return Ok(None);
        };
        if !self.flushed {
            graph
                .get("in")
                .expect("buffer source")
                .source()
                .flush()
                .map_err(failure)?;
            self.flushed = true;
        }
        self.receive()
    }

    fn receive(&mut self) -> Result<Option<Video>> {
        let Some(graph) = self.graph.as_mut() else {
            return Ok(None);
        };
        let mut output = Video::empty();
        match graph
            .get("out")
            .expect("buffer sink")
            .sink()
            .frame(&mut output)
        {
            Ok(()) => {
                let clock = self
                    .clocks
                    .pop_front()
                    .ok_or_else(|| VideoError::InvalidData("bwdif added a frame".into()))?;
                // SAFETY: the sink delivered a frame exclusively owned here.
                let raw = unsafe { &mut *output.as_mut_ptr() };
                raw.pts = clock.pts;
                raw.best_effort_timestamp = clock.timestamp;
                raw.duration = clock.duration;
                Ok(Some(output))
            }
            Err(ffmpeg_next::Error::Other {
                errno: ffmpeg_next::error::EAGAIN,
            }) if !self.flushed => Ok(None),
            Err(ffmpeg_next::Error::Eof) if self.clocks.is_empty() => Ok(None),
            Err(error) => Err(failure(error)),
        }
    }
}
