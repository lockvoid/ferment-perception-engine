//! Resolve mfplat entry points before startup. A Windows N installation without
//! the Media Feature Pack must be able to start the process and report the error.
use super::MfResult as Result;
use std::{ffi::c_void, ptr::null_mut};
use windows::{
    Win32::{
        Foundation::{FreeLibrary, HMODULE},
        Graphics::Direct3D11::ID3D11Texture2D,
        Media::MediaFoundation::*,
        System::{
            Com::{COINIT_MULTITHREADED, CoInitializeEx, CoTaskMemFree, CoUninitialize},
            LibraryLoader::{GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW},
        },
    },
    core::{GUID, HRESULT, Interface, PCSTR, w},
};

type Raw = *mut c_void;
type Proc = unsafe extern "system" fn() -> isize;
struct Library(HMODULE);
impl Drop for Library {
    fn drop(&mut self) {
        unsafe {
            let _ = FreeLibrary(self.0);
        }
    }
}

macro_rules! bindings {
    ($($name:ident ( $($arg:ty),* )),*) => {
        #[allow(non_snake_case)]
        pub struct Runtime {
            $($name: unsafe extern "system" fn($($arg),*) -> HRESULT,)*
            _library: Library,
        }

        impl Runtime {
            pub fn new() -> Result<Self> {
                // SAFETY: these are mfapi.h declarations. The handle stays live until
                // all activations, transforms, samples and startup ownership are gone.
                unsafe {
                    let lib = Library(LoadLibraryExW(w!("mfplat.dll"), None, LOAD_LIBRARY_SEARCH_SYSTEM32)
                        .map_err(|e| format!("Windows media components unavailable: {e:?}"))?);
                    $(#[allow(non_snake_case)]
                    let $name = std::mem::transmute::<Proc, unsafe extern "system" fn($($arg),*) -> HRESULT>(
                        GetProcAddress(lib.0, PCSTR::from_raw(concat!(stringify!($name), "\0").as_ptr())).ok_or(concat!("missing mfplat!", stringify!($name)))?
                    );)*
                    let startup = std::mem::transmute::<Proc, unsafe extern "system" fn(u32, u32) -> HRESULT>(
                        GetProcAddress(lib.0, windows::core::s!("MFStartup")).ok_or("missing mfplat!MFStartup")?
                    );
                    CoInitializeEx(None, COINIT_MULTITHREADED).ok()?;
                    if let Err(error) = startup(MF_VERSION, MFSTARTUP_FULL).ok() {
                        CoUninitialize();
                        return Err(error.into());
                    }
                    Ok(Self { $($name,)* _library: lib })
                }
            }
        }
    }
}

bindings! {
    MFShutdown(),
    MFCreateDXGIDeviceManager(*mut u32, *mut Raw),
    MFCreateDXGISurfaceBuffer(*const GUID, Raw, u32, i32, *mut Raw),
    MFCreateAttributes(*mut Raw, u32),
    MFCreateMediaType(*mut Raw),
    MFCreateSample(*mut Raw),
    MFCreateMemoryBuffer(u32, *mut Raw),
    MFTEnum2(GUID, u32, *const MFT_REGISTER_TYPE_INFO, *const MFT_REGISTER_TYPE_INFO,
        Raw, *mut *mut Option<IMFActivate>, *mut u32)
}

impl Drop for Runtime {
    fn drop(&mut self) {
        unsafe {
            if let Err(e) = (self.MFShutdown)().ok() {
                log::warn!("MFShutdown: {e:?}");
            }
            CoUninitialize();
        }
    }
}

// Each constructor writes one owned interface pointer of its declared type.
unsafe fn construct<T: Interface>(create: impl FnOnce(*mut Raw) -> HRESULT) -> Result<T> {
    let mut ptr = null_mut();
    create(&mut ptr).ok()?;
    if ptr.is_null() {
        return Err("mfplat returned a null interface".into());
    }
    Ok(unsafe { T::from_raw(ptr) })
}

impl Runtime {
    pub fn manager(&self) -> Result<(IMFDXGIDeviceManager, u32)> {
        let mut token = 0;
        let manager =
            unsafe { construct(|out| (self.MFCreateDXGIDeviceManager)(&mut token, out))? };
        Ok((manager, token))
    }

    pub fn input(&self, texture: &ID3D11Texture2D) -> Result<IMFSample> {
        unsafe {
            let buffer: IMFMediaBuffer = construct(|out| {
                (self.MFCreateDXGISurfaceBuffer)(&ID3D11Texture2D::IID, texture.as_raw(), 0, 0, out)
            })?;
            buffer.SetCurrentLength(buffer.cast::<IMF2DBuffer>()?.GetContiguousLength()?)?;
            self.sample(&buffer)
        }
    }

    pub fn media_type(&self) -> Result<IMFMediaType> {
        unsafe { construct(|out| (self.MFCreateMediaType)(out)) }
    }

    pub fn sample(&self, buffer: &IMFMediaBuffer) -> Result<IMFSample> {
        unsafe {
            let sample: IMFSample = construct(|out| (self.MFCreateSample)(out))?;
            sample.AddBuffer(buffer)?;
            Ok(sample)
        }
    }

    pub fn output(&self, size: u32) -> Result<IMFSample> {
        let buffer = unsafe { construct(|out| (self.MFCreateMemoryBuffer)(size, out))? };
        self.sample(&buffer)
    }

    pub fn candidates(&self, luid: Option<[u8; 8]>, output: GUID) -> Result<Vec<IMFActivate>> {
        let ty = MFT_REGISTER_TYPE_INFO {
            guidMajorType: MFMediaType_Video,
            guidSubtype: output,
        };
        let mut list = null_mut();
        let mut count = 0;
        unsafe {
            let attrs: IMFAttributes = construct(|out| (self.MFCreateAttributes)(out, 1))?;
            if let Some(luid) = luid {
                attrs.SetBlob(&MFT_ENUM_ADAPTER_LUID, &luid)?;
            }
            // Filter by output codec. Some hardware registers a partial list of
            // inputs. SetInputType and GetInputCurrentType must agree on NV12/P010.
            (self.MFTEnum2)(
                MFT_CATEGORY_VIDEO_ENCODER,
                (MFT_ENUM_FLAG_HARDWARE.0 | MFT_ENUM_FLAG_SORTANDFILTER.0) as u32,
                std::ptr::null(),
                &ty,
                attrs.as_raw(),
                &mut list,
                &mut count,
            )
            .ok()?;
            if list.is_null() {
                return Err("MFTEnum2 returned no hardware encoders".into());
            }
            // Move each reference exactly once before freeing the array.
            let all = std::slice::from_raw_parts_mut(list, count as usize)
                .iter_mut()
                .filter_map(Option::take)
                .collect::<Vec<_>>();
            CoTaskMemFree(Some(list.cast()));
            Ok(all)
        }
    }
}

impl Runtime {
    pub(super) fn packed(&self, bytes: &[u8]) -> Result<IMFSample> {
        // SAFETY: the buffer is allocated at the checked byte count. No
        // other owner sees it between Lock, Unlock and SetCurrentLength.
        let size = u32::try_from(bytes.len())?;
        unsafe {
            let buffer: IMFMediaBuffer = construct(|out| (self.MFCreateMemoryBuffer)(size, out))?;
            let mut destination = null_mut();
            let mut capacity = 0;
            buffer.Lock(&mut destination, Some(&mut capacity), None)?;
            if destination.is_null() || capacity < size {
                buffer.Unlock()?;
                return Err("short Media Foundation input buffer".into());
            }
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), destination, bytes.len());
            buffer.Unlock()?;
            buffer.SetCurrentLength(size)?;
            self.sample(&buffer)
        }
    }
}
