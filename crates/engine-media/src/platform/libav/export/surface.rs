//! Three in-flight pictures per export. Only the codec worker waits on the
//! native fence. A renderer may move the lease across threads but cannot
//! submit a surface to another session or return its allocation early.
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use super::{
    AudioPlan, EncoderChoice, ExportError, MovieExport, MovieReport, Path, Result, VideoPlan, ff,
    verify, video,
};
#[cfg(target_os = "macos")]
pub use crate::platform::macos::export::Surface;
#[cfg(target_os = "macos")]
use crate::platform::macos::export::Writer;
#[cfg(windows)]
pub use crate::platform::windows::gpu::export::Surface;
#[cfg(windows)]
use crate::platform::windows::{gpu::export::Writer, mf};
use crate::{AdapterLuid, MediaTime};

#[derive(Default)]
struct State {
    used: usize,
    cancelled: bool,
}

#[derive(Default)]
struct Queue {
    state: Mutex<State>,
    changed: Condvar,
}

struct Slot(Arc<Queue>);
impl Drop for Slot {
    fn drop(&mut self) {
        self.0.state.lock().unwrap().used -= 1;
        self.0.changed.notify_one();
    }
}
impl Queue {
    fn reserve(self: &Arc<Self>, wait: bool) -> Result<Option<Slot>> {
        let mut state = self.state.lock().unwrap();
        if wait {
            state = self
                .changed
                .wait_timeout_while(state, Duration::from_secs(10), |s| {
                    !s.cancelled && s.used == 3
                })
                .unwrap()
                .0;
        }
        if state.cancelled {
            return Err(ExportError::Aborted);
        }
        if state.used == 3 {
            return if wait {
                Err(ExportError::Unavailable(
                    "Timed out waiting for an export surface".into(),
                ))
            } else {
                Ok(None)
            };
        }
        state.used += 1;
        Ok(Some(Slot(self.clone())))
    }
}

/// May be held by a control thread while the encoder worker waits for a slot.
#[derive(Clone)]
pub struct ExportCancellation(Arc<Queue>);
impl ExportCancellation {
    pub fn cancel(&self) {
        self.0.state.lock().unwrap().cancelled = true;
        self.0.changed.notify_all();
    }
}

/// Return this lease after signalling the native event from the render queue.
pub struct Lease {
    surface: Surface,
    slot: Slot,
}
impl Lease {
    pub fn surface(&self) -> &Surface {
        &self.surface
    }
}

/// A native compressor. Poll packets after each submit and drain the tail
/// on finish. For audio and file output use SurfaceExport instead.
pub struct SurfaceEncoder {
    queue: Arc<Queue>,
    writer: Writer,
    #[cfg(windows)]
    encoder: mf::Encoder,
    plan: VideoPlan,
    sent: u64,
    header: Vec<u8>,
    failed: bool,
}

// Exact comparison in rational time. Truncating a rescale could accept
// a duplicate timestamp or a whole frame at a negative offset.
fn at_frame(pts: MediaTime, step: crate::TimeBase, frame: u64) -> bool {
    let base = pts.time_base;
    if base.numerator <= 0 || base.denominator <= 0 || pts.value < 0 {
        return false;
    }
    let actual = (i128::from(pts.value) * i128::from(base.numerator))
        .checked_mul(i128::from(step.denominator));
    let expected =
        (i128::from(frame) * i128::from(step.numerator)).checked_mul(i128::from(base.denominator));
    actual.is_some() && actual == expected
}

impl SurfaceEncoder {
    fn new(plan: VideoPlan, _adapter: Option<AdapterLuid>) -> Result<Self> {
        if crate::platform::gpu_encoder_hidden() {
            return Err(ExportError::Unavailable("hardware disabled".into()));
        }
        #[cfg(windows)]
        let (writer, encoder) = {
            let id = _adapter.ok_or(ExportError::Invalid("missing render adapter"))?;
            if !plan.mp4() {
                return Err(ExportError::Unavailable(
                    "No MF surface encoder for this format".into(),
                ));
            }
            let writer = Writer::new(
                id,
                plan.width,
                plan.height,
                plan.format != super::VideoFormat::H264,
            )?;
            let encoder = mf::Encoder::open_surface(
                id,
                writer.device(),
                plan.mf_settings(),
                plan.quality.round() as u32,
                None,
            )?;
            (writer, encoder)
        };
        #[cfg(target_os = "macos")]
        let writer = Writer::new(plan)?;
        Ok(Self {
            queue: Arc::default(),
            writer,
            #[cfg(windows)]
            encoder,
            plan,
            sent: 0,
            header: Vec::new(),
            failed: false,
        })
    }

    pub async fn open(plan: VideoPlan, adapter: Option<AdapterLuid>) -> Result<Self> {
        super::super::init()?;
        plan.validate()?;
        let mut probe = Self::new(plan, adapter)?;
        let pattern = if plan.mp4() {
            verify::pattern(plan)
        } else {
            Vec::new()
        };
        #[cfg(windows)]
        probe
            .writer
            .trial(
                &pattern,
                &mut probe.encoder,
                MediaTime::new(0, plan.base()),
                Some(MediaTime::new(1, plan.base())),
            )
            .await?;
        #[cfg(target_os = "macos")]
        probe.writer.trial(&pattern).await?;
        let packets = probe.drain().await?;
        if packets.len() != 1
            || !packets[0].is_key()
            || packets[0].pts() != Some(0)
            || packets[0].size() == 0
        {
            return Err(ExportError::Packet("missing first hardware keyframe"));
        }
        #[cfg(windows)]
        let header = probe
            .encoder
            .configuration()
            .ok_or(ExportError::Packet("missing parameter sets"))?
            .description
            .clone();
        #[cfg(target_os = "macos")]
        let header = probe.writer.configuration()?;
        if plan.mp4() {
            verify::decode(plan, Some(&header), &packets[0])?;
        }
        drop(probe);
        let mut session = Self::new(plan, adapter)?;
        session.header = header;
        Ok(session)
    }

    pub fn configuration(&self) -> &[u8] {
        &self.header
    }
    pub fn encoder(&self) -> EncoderChoice {
        EncoderChoice {
            #[cfg(windows)]
            family: self.encoder.family(),
            #[cfg(target_os = "macos")]
            family: "videotoolbox",
            hardware: true,
            fallback: None,
        }
    }
    pub fn cancellation(&self) -> ExportCancellation {
        ExportCancellation(self.queue.clone())
    }
    fn active(&self) -> Result<()> {
        if self.failed || self.queue.state.lock().unwrap().cancelled {
            Err(ExportError::Aborted)
        } else {
            Ok(())
        }
    }
    fn borrow(&self, wait: bool) -> Result<Option<Lease>> {
        self.active()?;
        let Some(slot) = self.queue.reserve(wait)? else {
            return Ok(None);
        };
        Ok(Some(Lease {
            surface: self.writer.lend()?,
            slot,
        }))
    }
    pub fn try_lend(&self) -> Result<Option<Lease>> {
        self.borrow(false)
    }
    pub async fn lend(&self) -> Result<Lease> {
        self.borrow(true)?.ok_or(ExportError::Aborted)
    }
    pub async fn submit(&mut self, lease: Lease, pts: MediaTime) -> Result<()> {
        self.active()?;
        self.failed = true;
        if !Arc::ptr_eq(&self.queue, &lease.slot.0) || !at_frame(pts, self.plan.base(), self.sent) {
            return Err(ExportError::Invalid(
                "foreign surface or nonsequential presentation time",
            ));
        }
        #[cfg(windows)]
        self.writer
            .submit(
                lease.surface,
                &mut self.encoder,
                MediaTime::new(self.sent as i64, self.plan.base()),
                Some(MediaTime::new(1, self.plan.base())),
            )
            .await?;
        #[cfg(target_os = "macos")]
        self.writer.submit(lease.surface, self.sent).await?;
        self.sent += 1;
        self.failed = false;
        Ok(())
    }
    pub fn packets(&mut self) -> Result<Vec<ff::Packet>> {
        self.active()?;
        #[cfg(windows)]
        {
            video::mf_packets(&mut self.encoder, &self.header)
        }
        #[cfg(target_os = "macos")]
        {
            let packets = self.writer.packets()?;
            if !packets.is_empty()
                && !self.header.is_empty()
                && self.writer.configuration()? != self.header
            {
                return Err(ExportError::Packet("encoder changed parameter sets"));
            }
            Ok(packets)
        }
    }
    pub(super) async fn drain(&mut self) -> Result<Vec<ff::Packet>> {
        self.active()?;
        if self.queue.state.lock().unwrap().used != 0 {
            return Err(ExportError::Invalid("unsubmitted export surfaces"));
        }
        #[cfg(windows)]
        self.encoder.finish().await?;
        #[cfg(target_os = "macos")]
        self.writer.finish().await?;
        self.packets()
    }
    pub async fn finish(mut self) -> Result<Vec<ff::Packet>> {
        self.drain().await
    }
}

/// Mux native video with optional interleaved sound, preserving the same
/// packet ordering and atomic file completion as MovieExport.
pub struct SurfaceExport(MovieExport);
impl SurfaceExport {
    pub async fn open(
        path: &Path,
        plan: VideoPlan,
        audio: Option<AudioPlan>,
        adapter: Option<AdapterLuid>,
    ) -> Result<Self> {
        let encoder = SurfaceEncoder::open(plan, adapter).await?;
        let video = video::Picture::native(plan, encoder);
        MovieExport::with_picture(path, video, audio).map(Self)
    }
    pub fn cancellation(&self) -> ExportCancellation {
        self.0.video.surface().cancellation()
    }
    pub fn encoder(&self) -> &EncoderChoice {
        self.0.encoder()
    }
    pub async fn lend(&self) -> Result<Lease> {
        if self.0.failed {
            return Err(ExportError::Aborted);
        }
        self.0.video.surface().lend().await
    }
    pub fn try_lend(&self) -> Result<Option<Lease>> {
        if self.0.failed {
            return Err(ExportError::Aborted);
        }
        self.0.video.surface().try_lend()
    }
    pub async fn submit(&mut self, lease: Lease, pts: MediaTime, audio: &[f32]) -> Result<()> {
        if self.0.failed {
            return Err(ExportError::Aborted);
        }
        self.0.failed = true;
        let packets = self.0.video.submit_surface(lease, pts).await?;
        self.0.accept(packets, audio)
    }
    pub async fn finish(self) -> Result<MovieReport> {
        self.0.finish().await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_exact_frame_times_are_accepted() {
        let step = crate::TimeBase::new_unchecked(1, 25);
        let ms = |value| MediaTime::new(value, crate::TimeBase::MILLISECONDS);
        assert!(!at_frame(ms(-1), step, 0));
        assert!(!at_frame(ms(39), step, 0));
        assert!(at_frame(ms(40), step, 1));
        assert!(!at_frame(ms(40), step, 2));
    }

    #[test]
    fn a_fourth_surface_waits_for_release_or_cancellation() {
        let queue = Arc::new(Queue::default());
        let mut slots = (0..3)
            .map(|_| queue.reserve(false).unwrap().unwrap())
            .collect::<Vec<_>>();
        assert!(queue.reserve(false).unwrap().is_none());
        slots.pop();
        slots.push(queue.reserve(false).unwrap().unwrap());
        std::thread::scope(|scope| {
            let worker = scope.spawn(|| queue.reserve(true));
            ExportCancellation(queue.clone()).cancel();
            assert!(matches!(worker.join().unwrap(), Err(ExportError::Aborted)));
        });
    }
}
