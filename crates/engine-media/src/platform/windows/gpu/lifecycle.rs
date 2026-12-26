//! One active LUID. The registry guards ownership, never a driver call,
//! including the last Release, so a watchdog can detach a stuck generation.
use super::{Device, unavailable};
use crate::{AdapterLuid, Result};
use std::{
    sync::{Arc, Condvar, Mutex, atomic::Ordering},
    time::{Duration, Instant},
};

struct Registry {
    generation: u64,
    adapter: Option<AdapterLuid>,
    device: Option<Arc<Device>>,
    creating: bool,
    failures: u32,
    retry_at: Option<Instant>,
    // Generation zero is never issued; record at most two distinct hangs.
    timeouts: [u64; 2],
}

const EMPTY: Registry = Registry {
    generation: 1,
    adapter: None,
    device: None,
    creating: false,
    failures: 0,
    retry_at: None,
    timeouts: [0; 2],
};
static STATE: Mutex<Registry> = Mutex::new(EMPTY);
static READY: Condvar = Condvar::new();

impl Registry {
    fn retry(&mut self) {
        let delay = Duration::from_millis(50 << self.failures.min(4));
        self.failures = self.failures.saturating_add(1);
        self.retry_at = Some(Instant::now() + delay);
    }

    fn disabled(&self) -> bool {
        self.timeouts[1] != 0
    }

    fn abandon(&mut self, generation: u64) -> bool {
        if self.disabled()
            || self.generation != generation
            || (!self.creating && self.device.is_none())
        {
            return false;
        }
        let slot = usize::from(self.timeouts[0] != 0);
        self.timeouts[slot] = generation;
        self.retry();
        if let Some(dev) = self.detach() {
            dev.abandoned.store(true, Ordering::Release);
            dev.cache.abandon();
            std::mem::forget(dev);
        }
        true
    }

    fn detach(&mut self) -> Option<Arc<Device>> {
        self.generation += 1;
        self.creating = false;
        READY.notify_all();
        let dev = self.device.take()?;
        dev.retired.store(true, Ordering::Release);
        Some(dev)
    }
}

/// Capture before a potentially blocking driver call. Timeouts from an old
/// generation must not disable a healthy replacement.
pub fn d3d11_generation() -> u64 {
    STATE.lock().unwrap().generation
}

/// The caller detaches the worker and must not wait for its destructor.
/// The second distinct timeout disables hardware decode until process exit.
pub fn abandon_d3d11(generation: u64) -> bool {
    STATE.lock().unwrap().abandon(generation)
}

/// Release idle surfaces and pairs under memory pressure. Returns the
/// number of bytes removed, excluding all live decoder and picture leases.
pub fn purge_d3d11() -> u64 {
    let dev = STATE.lock().unwrap().device.clone();
    dev.map_or(0, |dev| dev.cache.drain(false))
}

/// Call after closing decoder sessions and before replacing the renderer.
pub fn reset_d3d11() {
    let old = STATE.lock().unwrap().detach();
    if let Some(dev) = old {
        dev.cache.drain(true);
    }
}

impl Device {
    pub(crate) fn new(adapter: AdapterLuid) -> Result<Arc<Self>> {
        let mut state = STATE.lock().unwrap();
        loop {
            if state.disabled() {
                return Err(unavailable("two driver timeouts; restart required"));
            }
            if state.creating {
                let (next, wait) = READY.wait_timeout(state, Duration::from_secs(2)).unwrap();
                if wait.timed_out() {
                    return Err(unavailable("device creation still pending"));
                }
                state = next;
                continue;
            }
            if state.adapter.is_some_and(|id| id.0 != adapter.0) {
                let old = state.detach();
                state.adapter = None;
                state.failures = 0;
                state.retry_at = None;
                drop(state);
                if let Some(dev) = old {
                    dev.cache.drain(true);
                }
                state = STATE.lock().unwrap();
                continue;
            }
            if let Some(dev) = state.device.clone() {
                drop(state);
                // Removal may have happened while the device was idle.
                // Rebuild here so that the first open after removal recovers.
                match dev.check() {
                    Ok(()) => return Ok(dev),
                    Err(error) => {
                        drop(dev);
                        state = STATE.lock().unwrap();
                        if state.adapter.is_some_and(|id| id.0 != adapter.0) {
                            return Err(error);
                        }
                        continue;
                    }
                }
            }
            if let Some(delay) = state
                .retry_at
                .and_then(|deadline| deadline.checked_duration_since(Instant::now()))
            {
                // Reopen is attempted only once by the client. Delay here
                // instead of prematurely rejecting that first recovery.
                state = READY.wait_timeout(state, delay).unwrap().0;
                continue;
            }
            break;
        }
        state.adapter = Some(adapter);
        state.creating = true;
        let generation = state.generation;
        drop(state);
        let result = Self::create(adapter, generation);
        let mut state = STATE.lock().unwrap();
        if state.generation != generation {
            let abandoned = state.timeouts.contains(&generation);
            drop(state);
            if let Ok(dev) = result {
                if abandoned {
                    dev.cache.abandon();
                    std::mem::forget(dev);
                } else {
                    dev.cache.drain(true);
                }
            }
            return Err(unavailable("creation superseded"));
        }
        state.creating = false;
        READY.notify_all();
        match &result {
            Ok(dev) => state.device = Some(dev.clone()),
            Err(_) => {
                state.generation += 1;
                state.retry();
            }
        }
        result
    }

    pub(crate) fn check(&self) -> Result<()> {
        if self.retired.load(Ordering::Acquire) {
            return Err(unavailable("retired device"));
        }
        // SAFETY: the owning session retains the device across this call.
        if let Err(reason) = unsafe { self.dev.GetDeviceRemovedReason() } {
            self.lost();
            return Err(unavailable(format!("device removed: {reason}")));
        }
        Ok(())
    }

    /// Our own GPU work timed out. The registry ignores a device that was
    /// already reset or replaced, so mark this one here in every case.
    pub(super) fn hang(self: &Arc<Self>) {
        abandon_d3d11(self.generation);
        self.retired.store(true, Ordering::Release);
        if !self.abandoned.swap(true, Ordering::AcqRel) {
            self.cache.abandon();
            // The last owner must not release the device or its cache.
            std::mem::forget(self.clone());
        }
    }

    pub(super) fn lost(&self) {
        let mut state = STATE.lock().unwrap();
        if self.generation == state.generation {
            state.retry();
            let old = state.detach();
            drop(state);
            self.cache.drain(true);
            drop(old);
        }
    }

    pub(super) fn completed(&self) -> Result<()> {
        let mut state = STATE.lock().unwrap();
        if state.generation != self.generation {
            return Err(unavailable("device replaced during copy"));
        }
        state.retry_at = None;
        state.failures = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn watchdog_ignores_duplicate_and_late_notifications() {
        let mut state = EMPTY;
        assert!(!state.abandon(1));
        state.creating = true;
        assert!(state.abandon(1));
        assert_eq!(state.generation, 2);
        assert!(!state.disabled());
        state.creating = true;
        assert!(!state.abandon(1));
        assert!(state.creating);
        assert!(state.abandon(2));
        assert!(state.disabled());
        assert!(!state.abandon(2));
        assert_eq!(state.timeouts, [1, 2]);
        assert_eq!(state.failures, 2);
    }

    #[test]
    fn retries_back_off_and_remain_bounded() {
        let mut state = EMPTY;
        let mut previous = Instant::now();
        for _ in 0..5 {
            state.retry();
            assert!(state.retry_at.unwrap() > previous);
            previous = state.retry_at.unwrap();
        }
        state.retry();
        assert!(state.retry_at.unwrap() <= Instant::now() + Duration::from_millis(800));
    }
}
