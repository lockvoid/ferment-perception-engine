//! Shared D3D11 render targets for the hardware Media Foundation encoder.
//! Each pair owns a timeline. Odd values finish rendering on D3D12 and the
//! next even value finishes the D3D11 reads of both planes.
use super::{Device, DeviceBound, Key, Picture, unavailable};
use crate::{AdapterLuid, MediaTime, Result, VideoError, platform::windows::mf};
use std::{
    os::windows::io::{AsHandle, AsRawHandle, BorrowedHandle, FromRawHandle, OwnedHandle},
    sync::{Arc, Mutex, PoisonError},
};
use windows::{
    Win32::{
        Foundation::{HANDLE, WAIT_OBJECT_0, WAIT_TIMEOUT},
        Graphics::Direct3D11::*,
        System::Threading::{CreateEventW, WaitForSingleObject},
    },
    core::PCWSTR,
};

struct Slot {
    picture: Arc<Picture>,
    fence: ID3D11Fence,
    handle: OwnedHandle,
    event: OwnedHandle,
    value: u64,
}

impl Slot {
    fn new(dev: &Arc<Device>, Key(w, h, wide): Key) -> Result<Self> {
        let picture = dev.lend(w, h, wide)?;
        // SAFETY: successful creation returns one owned NT handle per call.
        // Each slot has a single waiter and its own auto-reset event.
        unsafe {
            let mut fence = None;
            dev.dev
                .CreateFence(0, D3D11_FENCE_FLAG_SHARED, &mut fence)?;
            let fence: ID3D11Fence = fence.ok_or_else(|| unavailable("missing export fence"))?;
            let handle = OwnedHandle::from_raw_handle(
                fence
                    .CreateSharedHandle(None, 0x1000_0000, PCWSTR::null())?
                    .0,
            );
            let event =
                OwnedHandle::from_raw_handle(CreateEventW(None, false, false, PCWSTR::null())?.0);
            Ok(Self {
                picture,
                fence,
                handle,
                event,
                value: 1,
            })
        }
    }

    /// `own` marks a value signalled by our D3D11 context. Only then does a
    /// timeout mean a hung device; otherwise the renderer is merely late.
    fn wait(&self, value: u64, own: bool) -> Result<()> {
        let dev = &self.picture.dev;
        dev.check()?;
        // SAFETY: the event belongs to this slot and stays valid through the
        // wait. No lock on the D3D11 immediate context is held here.
        unsafe {
            let event = HANDLE(self.event.as_raw_handle());
            self.fence.SetEventOnCompletion(value, event)?;
            let status = WaitForSingleObject(event, 2_000);
            if status == WAIT_TIMEOUT {
                if own {
                    dev.hang();
                }
                return Err(unavailable("export fence timeout after 2 seconds"));
            }
            if status != WAIT_OBJECT_0 {
                return Err(unavailable("export fence wait failed"));
            }
            let completed = self.fence.GetCompletedValue();
            dev.check()?;
            if completed != value || completed == u64::MAX {
                return Err(unavailable("unexpected export fence value"));
            }
        }
        Ok(())
    }
}

/// An exclusive pair of targets. Import the two NT handles on the selected
/// adapter and signal the shared fence with `value()` on the same D3D12 queue
/// immediately after submitting both draws. The caller never closes a handle.
pub struct Surface {
    slot: Option<Slot>,
    owner: Arc<()>,
}

impl Surface {
    fn slot(&self) -> &Slot {
        self.slot.as_ref().expect("unsubmitted export surface")
    }
    /// Luma, then interleaved CbCr at half width and height.
    pub fn handles(&self) -> [BorrowedHandle<'_>; 2] {
        self.slot()
            .picture
            .pair()
            .planes
            .each_ref()
            .map(|p| p.handle())
    }
    pub fn fence(&self) -> BorrowedHandle<'_> {
        self.slot().handle.as_handle()
    }
    pub fn value(&self) -> u64 {
        self.slot().value
    }
    pub fn width(&self) -> u32 {
        self.slot().picture.pair().key.0
    }
    pub fn height(&self) -> u32 {
        self.slot().picture.pair().key.1
    }
    pub fn bit_depth(&self) -> u8 {
        if self.slot().picture.pair().key.2 {
            10
        } else {
            8
        }
    }
    pub fn shift(&self) -> u8 {
        if self.slot().picture.pair().key.2 {
            6
        } else {
            0
        }
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        if let Some(mut slot) = self.slot.take() {
            // Cancellation, timeout, or a failed submission. The renderer
            // might still be writing, so never recycle this pair. Imported
            // resources retain their own COM references through completion.
            if slot.picture.dev.abandoned() {
                std::mem::forget(slot);
            } else if let Some(picture) = Arc::get_mut(&mut slot.picture) {
                drop(picture.pair.take());
            }
        }
    }
}

pub(crate) struct Writer {
    dev: Arc<Device>,
    key: Key,
    owner: Arc<()>,
    idle: Mutex<Vec<Slot>>,
}

impl Drop for Writer {
    fn drop(&mut self) {
        if self.dev.abandoned() {
            let idle = self.idle.get_mut().unwrap_or_else(PoisonError::into_inner);
            std::mem::forget(std::mem::take(idle));
        }
    }
}

impl Writer {
    pub(crate) fn new(adapter: AdapterLuid, width: u32, height: u32, wide: bool) -> Result<Self> {
        if !(2..=16_384).contains(&width)
            || !(2..=16_384).contains(&height)
            || (width | height) & 1 != 0
        {
            return Err(VideoError::InvalidData(
                "NV12 and P010 require positive even dimensions up to 16384".into(),
            ));
        }
        let dev = Device::new(adapter)?;
        dev.scaler()?;
        Ok(Self {
            dev,
            key: Key(width, height, wide),
            owner: Arc::new(()),
            idle: Mutex::new(Vec::new()),
        })
    }
    pub(crate) fn device(&self) -> &Arc<Device> {
        &self.dev
    }

    pub(crate) fn lend(&self) -> Result<Surface> {
        self.dev.check()?;
        let free = self.idle.lock().unwrap().pop();
        let slot = match free {
            Some(slot) => slot,
            None => Slot::new(&self.dev, self.key)?,
        };
        Ok(Surface {
            slot: Some(slot),
            owner: self.owner.clone(),
        })
    }

    /// Exercise the same merge and encoder with a known NV12 or P010 image
    /// before the renderer submits its first real frame.
    pub(crate) async fn trial(
        &self,
        data: &[u8],
        mf: &mut mf::Encoder,
        pts: MediaTime,
        duration: Option<MediaTime>,
    ) -> Result<()> {
        let Key(width, height, wide) = self.key;
        let pitch = width * if wide { 2 } else { 1 };
        let y_len = pitch as usize * height as usize;
        if data.len() != y_len + y_len / 2 {
            return Err(VideoError::InvalidData("wrong test image size".into()));
        }
        let surface = self.lend()?;
        let slot = surface.slot();
        // SAFETY: both planes have exactly pitch bytes per row and D3D11
        // copies the supplied data before UpdateSubresource returns.
        unsafe {
            let _guard = self.dev.guard();
            let ctx = &self.dev.ctx;
            let planes = &slot.picture.pair().planes;
            for (plane, bytes) in planes.iter().zip([&data[..y_len], &data[y_len..]]) {
                ctx.UpdateSubresource(&plane.texture, 0, None, bytes.as_ptr().cast(), pitch, 0);
            }
            ctx.Signal(&slot.fence, slot.value)?;
            ctx.Flush();
        }
        // Here D3D11 stands in for the renderer, so this wait is our own.
        slot.wait(slot.value, true)?;
        self.submit(surface, mf, pts, duration).await
    }

    pub(crate) async fn submit(
        &self,
        mut surface: Surface,
        mf: &mut mf::Encoder,
        pts: MediaTime,
        duration: Option<MediaTime>,
    ) -> Result<()> {
        if !Arc::ptr_eq(&self.owner, &surface.owner) {
            return Err(VideoError::InvalidData(
                "surface belongs to another export".into(),
            ));
        }
        let slot = surface.slot();
        slot.wait(slot.value, false)?;
        let texture = self.dev.scaler()?.merge(slot.picture.pair(), &self.dev)?;
        let texture = DeviceBound::new(texture, Some(self.dev.clone()));
        // SAFETY: Signal is ordered after the two draws on the same immediate
        // context. End the protected section before waiting for completion.
        unsafe {
            let _guard = self.dev.guard();
            self.dev.ctx.Signal(&slot.fence, slot.value + 1)?;
            self.dev.ctx.Flush();
        }
        slot.wait(slot.value + 1, true)?;
        // The MFT retains its own, freshly merged input. It does not refer
        // to either render target and may finish consuming it asynchronously.
        let mut free = surface.slot.take().unwrap();
        if free.value < u64::MAX - 2 {
            free.value += 2;
            self.idle.lock().unwrap().push(free);
        }
        mf.submit_surface(&texture, pts, duration).await
    }
}
