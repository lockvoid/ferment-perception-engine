//! Device and plane production. No render queue references.
mod cache;
mod copy;
pub(crate) mod export;
mod lifecycle;
mod pool;
mod sps;

pub(crate) use copy::Copier;
pub use lifecycle::{abandon_d3d11, d3d11_generation, purge_d3d11, reset_d3d11};
pub(crate) use pool::Pool;

use super::mf::PlaneScaler;
use crate::{AdapterLuid, MediaError, Result, platform::libav::check_av};
use ffmpeg_next::ffi as av;
use std::{
    ffi::c_void,
    mem::ManuallyDrop,
    os::windows::io::{AsHandle, BorrowedHandle, FromRawHandle, OwnedHandle},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};
use windows::{
    Win32::{
        Foundation::*,
        Graphics::{
            Direct3D::{Fxc::D3DCompile, *},
            Direct3D11::*,
            Dxgi::{Common::*, *},
        },
    },
    core::{Interface, PCSTR, PCWSTR, s},
};

fn unavailable(reason: impl std::fmt::Display) -> MediaError {
    MediaError::BackendUnavailable(format!("D3D11: {reason}"))
}

impl From<windows::core::Error> for MediaError {
    fn from(error: windows::core::Error) -> Self {
        unavailable(error)
    }
}

// Draw one full-screen triangle. StartVertexLocation selects the residual
// luma offset after the copy has rounded the source origin down to even.
// Chroma starts at floor(origin/2), so it always uses triangle zero.
const HLSL: &str = r#"
struct Vertex {
    float4 position: SV_Position;
    nointerpolation uint2 offset: TEXCOORD0;
};
Vertex vs(uint id:SV_VertexID) {
    Vertex o;
    uint v = id % 3;
    o.position = float4(v == 1 ? 3 : -1, v == 2 ? -3 : 1, 0, 1);
    o.offset = uint2((id / 3) & 1, id / 6);
    return o;
}
Texture2D<uint2> src : register(t0);
uint2 ps(Vertex v) : SV_Target {
    return src.Load(int3(uint2(v.position.xy) + v.offset, 0));
}
"#;
pub(super) fn shader(source: &[u8], entry: PCSTR, target: PCSTR) -> Result<Vec<u8>> {
    let mut code = None;
    let mut errors = None;
    // SAFETY: source length excludes no bytes. The returned blob owns the bytecode.
    unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            PCSTR::null(),
            None,
            None,
            entry,
            target,
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
        .map_err(|err| {
            let message = errors
                .map(|log| {
                    let bytes = std::slice::from_raw_parts(
                        log.GetBufferPointer().cast(),
                        log.GetBufferSize(),
                    );
                    String::from_utf8_lossy(bytes)
                        .trim_end_matches('\0')
                        .to_owned()
                })
                .unwrap_or_default();
            unavailable(format!("D3DCompile: {err} {message}"))
        })?;
        let code = code.ok_or_else(|| unavailable("no shader"))?;
        Ok(
            std::slice::from_raw_parts(code.GetBufferPointer().cast(), code.GetBufferSize())
                .to_vec(),
        )
    }
}
pub(crate) struct Device {
    generation: u64,
    retired: AtomicBool,
    abandoned: AtomicBool,
    cache: Arc<cache::Cache>,
    scaler: OnceLock<std::result::Result<PlaneScaler, String>>,
    pub dev: ID3D11Device5,
    pub ctx: ID3D11DeviceContext4,
    lock: ID3D11Multithread,
    pub(crate) vertex: ID3D11VertexShader,
    pub(crate) pixel: ID3D11PixelShader,
}
fn create(id: LUID) -> Result<(ID3D11Device5, ID3D11DeviceContext4)> {
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory1()?;
        let card: IDXGIAdapter = factory.EnumAdapterByLuid(id)?;
        let (mut dev, mut ctx) = (None, None);
        D3D11CreateDevice(
            &card,
            D3D_DRIVER_TYPE_UNKNOWN,
            HMODULE::default(),
            D3D11_CREATE_DEVICE_VIDEO_SUPPORT | D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            Some(&[D3D_FEATURE_LEVEL_11_1]),
            D3D11_SDK_VERSION,
            Some(&mut dev),
            None,
            Some(&mut ctx),
        )?;
        Ok((dev.unwrap().cast()?, ctx.unwrap().cast()?))
    }
}
unsafe extern "C" fn enter(ctx: *mut c_void) {
    unsafe { (&*ctx.cast::<ID3D11Multithread>()).Enter() }
}
unsafe extern "C" fn leave(ctx: *mut c_void) {
    unsafe { (&*ctx.cast::<ID3D11Multithread>()).Leave() }
}
unsafe extern "C" fn release_lock(ctx: *mut av::AVHWDeviceContext) {
    // SAFETY: attach transfers one Box to this context. FFmpeg runs free
    // exactly once, after the last cached pool and decoder release it.
    unsafe {
        drop(Box::from_raw(
            (*ctx).user_opaque.cast::<ID3D11Multithread>(),
        ))
    };
}

/// Drop a value, or leave it allocated if its device was abandoned.
///
/// # Safety
/// The caller never uses the value again.
unsafe fn release<T>(value: &mut ManuallyDrop<T>, abandoned: bool) {
    if !abandoned {
        unsafe { ManuallyDrop::drop(value) }
    }
}

/// An object whose release may call into the driver. It is leaked once its
/// device has been abandoned. Without a device it is always released.
pub(crate) struct DeviceBound<T> {
    value: ManuallyDrop<T>,
    dev: Option<Arc<Device>>,
}
impl<T> DeviceBound<T> {
    pub(crate) fn new(value: T, dev: Option<Arc<Device>>) -> Self {
        Self {
            value: ManuallyDrop::new(value),
            dev,
        }
    }
}
impl<T> std::ops::Deref for DeviceBound<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.value
    }
}
impl<T> std::ops::DerefMut for DeviceBound<T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.value
    }
}
impl<T> Drop for DeviceBound<T> {
    fn drop(&mut self) {
        let abandoned = self.dev.as_ref().is_some_and(|dev| dev.abandoned());
        // SAFETY: the value is released only here, once.
        unsafe { release(&mut self.value, abandoned) }
    }
}

pub(crate) struct Guard<'a>(&'a ID3D11Multithread, std::marker::PhantomData<*mut ()>);
impl Drop for Guard<'_> {
    fn drop(&mut self) {
        // SAFETY: the non-Send guard balances Enter on the same thread.
        unsafe { self.0.Leave() }
    }
}

impl Device {
    pub(crate) fn scaler(&self) -> Result<&PlaneScaler> {
        self.scaler
            .get_or_init(|| PlaneScaler::new(&self.dev).map_err(|e| e.to_string()))
            .as_ref()
            .map_err(unavailable)
    }

    pub(crate) fn abandoned(&self) -> bool {
        self.abandoned.load(Ordering::Acquire)
    }

    /// Borrow both render targets for the encoder. Their previous contents
    /// are undefined. The writer must hold the lease until its queue fence
    /// has completed, then until the last D3D11 reader finishes.
    ///
    /// Never lend a cached pair. D3D11 reads of it may still be queued, and
    /// nothing orders them before writes from the renderer's own queue.
    pub(crate) fn lend(
        self: &Arc<Self>,
        width: u32,
        height: u32,
        wide: bool,
    ) -> Result<Arc<Picture>> {
        self.check()?;
        let key = Key(width, height, wide);
        let pair = self.fresh_pair(key)?;
        Ok(Arc::new(Picture {
            dev: self.clone(),
            pair: Some(pair),
            live: Arc::new(AtomicU64::new(key.bytes())),
        }))
    }

    pub(crate) fn guard(&self) -> Guard<'_> {
        // SAFETY: the shared recursive D3D11 lock is retained by this borrow.
        unsafe { self.lock.Enter() };
        Guard(&self.lock, std::marker::PhantomData)
    }
    fn create(adapter: AdapterLuid, generation: u64) -> Result<Arc<Self>> {
        let value = u64::from_le_bytes(adapter.0);
        let id = LUID {
            LowPart: value as u32,
            HighPart: (value >> 32) as i32,
        };
        let (dev, ctx) = create(id)?;
        let lock: ID3D11Multithread = ctx.cast()?;
        let (mut vs, mut ps) = (None, None);
        unsafe {
            let _ = lock.SetMultithreadProtected(true);
            dev.CreateVertexShader(
                &shader(HLSL.as_bytes(), s!("vs"), s!("vs_5_0"))?,
                None,
                Some(&mut vs),
            )?;
            dev.CreatePixelShader(
                &shader(HLSL.as_bytes(), s!("ps"), s!("ps_5_0"))?,
                None,
                Some(&mut ps),
            )?;
        }
        Ok(Arc::new(Self {
            generation,
            retired: AtomicBool::new(false),
            abandoned: AtomicBool::new(false),
            cache: cache::Cache::new()?,
            scaler: OnceLock::new(),
            dev,
            ctx,
            lock,
            vertex: vs.unwrap(),
            pixel: ps.unwrap(),
        }))
    }
    /// # Safety
    /// This is an unopened codec context. Before opening, point opaque at
    /// the corresponding boxed Pool and keep it alive until the codec dies.
    pub unsafe fn attach(&self, ctx: &mut av::AVCodecContext) -> Result<()> {
        unsafe {
            ctx.hw_device_ctx =
                av::av_hwdevice_ctx_alloc(av::AVHWDeviceType::AV_HWDEVICE_TYPE_D3D11VA);
            if ctx.hw_device_ctx.is_null() {
                return Err(unavailable("no AVHWDeviceContext"));
            }
            let hw = &mut *(*ctx.hw_device_ctx).data.cast::<av::AVHWDeviceContext>();
            let va = &mut *hw.hwctx.cast::<av::AVD3D11VADeviceContext>();
            va.device = self.dev.clone().into_raw().cast();
            va.lock = Some(enter);
            va.unlock = Some(leave);
            hw.user_opaque = Box::into_raw(Box::new(self.lock.clone())).cast();
            hw.free = Some(release_lock);
            va.lock_ctx = hw.user_opaque;
            check_av(
                "av_hwdevice_ctx_init",
                av::av_hwdevice_ctx_init(ctx.hw_device_ctx),
            )?;
            ctx.thread_count = 1;
            ctx.get_format = Some(pool::select);
            ctx.err_recognition |= av::AV_EF_EXPLODE;
        }
        Ok(())
    }
    fn texture(&self, w: u32, h: u32, f: DXGI_FORMAT, shared: bool) -> Result<ID3D11Texture2D> {
        let mut t = None;
        let desc = D3D11_TEXTURE2D_DESC {
            Width: w,
            Height: h,
            MipLevels: 1,
            ArraySize: 1,
            Format: f,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            BindFlags: (D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET).0 as _,
            MiscFlags: if shared {
                (D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE).0 as _
            } else {
                0
            },
            ..Default::default()
        };
        unsafe {
            self.dev.CreateTexture2D(&desc, None, Some(&mut t))?;
        }
        t.ok_or_else(|| unavailable("no texture"))
    }
    fn plane(&self, w: u32, h: u32, wide: bool, uv: bool) -> Result<Plane> {
        let (ty, view) = formats(wide, uv);
        let tex = self.texture(w, h, ty, true)?;
        let mut rtv = None;
        unsafe {
            self.dev.CreateRenderTargetView(
                &tex,
                Some(&D3D11_RENDER_TARGET_VIEW_DESC {
                    Format: view,
                    ViewDimension: D3D11_RTV_DIMENSION_TEXTURE2D,
                    ..Default::default()
                }),
                Some(&mut rtv),
            )?;
            let handle = tex.cast::<IDXGIResource1>()?.CreateSharedHandle(
                None,
                (DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE).0,
                PCWSTR::null(),
            )?;
            Ok(Plane {
                texture: tex,
                handle: OwnedHandle::from_raw_handle(handle.0),
                rtv,
                w,
                h,
            })
        }
    }
    fn pair(&self, key: Key) -> Result<Pair> {
        if let Some(pair) = self.cache.take_pair(key) {
            return Ok(pair);
        }
        self.fresh_pair(key)
    }
    fn fresh_pair(&self, key: Key) -> Result<Pair> {
        let Key(w, h, wide) = key;
        Ok(Pair {
            key,
            planes: [
                self.plane(w, h, wide, false)?,
                self.plane(w.div_ceil(2), h.div_ceil(2), wide, true)?,
            ],
        })
    }
}
fn formats(wide: bool, uv: bool) -> (DXGI_FORMAT, DXGI_FORMAT) {
    match (wide, uv) {
        (false, false) => (DXGI_FORMAT_R8_TYPELESS, DXGI_FORMAT_R8_UINT),
        (false, true) => (DXGI_FORMAT_R8G8_TYPELESS, DXGI_FORMAT_R8G8_UINT),
        (true, false) => (DXGI_FORMAT_R16_TYPELESS, DXGI_FORMAT_R16_UINT),
        (true, true) => (DXGI_FORMAT_R16G16_TYPELESS, DXGI_FORMAT_R16G16_UINT),
    }
}
#[derive(Copy, Clone, PartialEq, Debug)]
pub(crate) struct Key(pub u32, pub u32, pub bool);
impl Key {
    fn bytes(self) -> u64 {
        let Self(w, h, wide) = self;
        let pixels = u64::from(w) * u64::from(h);
        let chroma = u64::from(w.div_ceil(2)) * u64::from(h.div_ceil(2));
        (pixels + 2 * chroma) * if wide { 2 } else { 1 }
    }
}

pub(crate) struct Plane {
    pub texture: ID3D11Texture2D,
    handle: OwnedHandle,
    rtv: Option<ID3D11RenderTargetView>,
    pub w: u32,
    pub h: u32,
}
impl Plane {
    pub fn handle(&self) -> BorrowedHandle<'_> {
        self.handle.as_handle()
    }
}
pub(crate) struct Pair {
    pub key: Key,
    pub planes: [Plane; 2],
}
pub(crate) struct Picture {
    pub dev: Arc<Device>,
    pair: Option<Pair>,
    live: Arc<AtomicU64>,
}
impl Picture {
    pub fn pair(&self) -> &Pair {
        self.pair.as_ref().unwrap()
    }
}
impl Drop for Picture {
    fn drop(&mut self) {
        if let Some(pair) = self.pair.take() {
            self.live.fetch_sub(pair.key.bytes(), Ordering::Relaxed);
            if self.dev.abandoned() {
                std::mem::forget(pair);
            } else {
                self.dev.cache.put_pair(pair);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_of_an_abandoned_device_are_leaked() {
        let owner = Arc::new(());
        let mut healthy = ManuallyDrop::new(owner.clone());
        let mut hung = ManuallyDrop::new(owner.clone());
        // SAFETY: neither value is used again.
        unsafe {
            release(&mut healthy, false);
            release(&mut hung, true);
        }
        assert_eq!(Arc::strong_count(&owner), 2);
    }

    #[test]
    fn values_without_a_device_are_released() {
        let owner = Arc::new(());
        drop(DeviceBound::new(owner.clone(), None));
        assert_eq!(Arc::strong_count(&owner), 1);
    }
}
