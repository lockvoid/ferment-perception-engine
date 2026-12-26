use std::os::windows::io::{AsRawHandle, BorrowedHandle};

use ferment_engine_media::AdapterLuid;
use windows::{
    Win32::{
        Foundation::{HANDLE, HMODULE},
        Graphics::{
            Direct3D::{D3D_DRIVER_TYPE_UNKNOWN, D3D_FEATURE_LEVEL_11_1},
            Direct3D11::*,
            Dxgi::Common::*,
        },
    },
    core::Interface,
};

pub(super) struct Reader {
    pub adapter: AdapterLuid,
    device: ID3D11Device1,
    context: ID3D11DeviceContext,
}

impl Reader {
    pub fn new() -> Self {
        let (card, adapter) = super::adapter::selected();
        // SAFETY: all COM objects own their references. This device and its
        // immediate context are confined to the thread running the test.
        unsafe {
            let (mut device, mut context) = (None, None);
            D3D11CreateDevice(
                &card,
                D3D_DRIVER_TYPE_UNKNOWN,
                HMODULE::default(),
                D3D11_CREATE_DEVICE_FLAG::default(),
                Some(&[D3D_FEATURE_LEVEL_11_1]),
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                Some(&mut context),
            )
            .unwrap();
            Self {
                adapter,
                device: device.unwrap().cast().unwrap(),
                context: context.unwrap(),
            }
        }
    }

    /// Copy only the visible rows of the imported texture. Keep the full
    /// words so the comparison also detects a missing or incorrect shift.
    pub fn plane(
        &self,
        handle: BorrowedHandle<'_>,
        size: [u32; 2],
        depth: u32,
        chroma: bool,
    ) -> Vec<u8> {
        let (format, bytes) = match (depth, chroma) {
            (8, false) => (DXGI_FORMAT_R8_TYPELESS, 1),
            (8, true) => (DXGI_FORMAT_R8G8_TYPELESS, 2),
            (10, false) => (DXGI_FORMAT_R16_TYPELESS, 2),
            (10, true) => (DXGI_FORMAT_R16G16_TYPELESS, 4),
            _ => panic!("unexpected depth {depth}"),
        };
        // SAFETY: the borrowed handle stays valid through OpenSharedResource1.
        // The imported resource and an identical staging texture are live
        // through the copy. Only mapped bytes within each row are read.
        unsafe {
            let source: ID3D11Texture2D = self
                .device
                .OpenSharedResource1(HANDLE(handle.as_raw_handle()))
                .unwrap();
            let mut desc = D3D11_TEXTURE2D_DESC::default();
            source.GetDesc(&mut desc);
            assert_eq!([desc.Width, desc.Height], size);
            assert_eq!(desc.Format, format);
            assert_eq!(
                (desc.ArraySize, desc.MipLevels, desc.SampleDesc.Count),
                (1, 1, 1)
            );
            let flags = (D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET).0 as u32;
            assert_eq!(desc.BindFlags & flags, flags);
            assert_eq!(desc.CPUAccessFlags, 0);
            desc.MiscFlags = 0;
            desc.BindFlags = 0;
            desc.Usage = D3D11_USAGE_STAGING;
            desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ.0 as u32;
            let mut staging = None;
            self.device
                .CreateTexture2D(&desc, None, Some(&mut staging))
                .unwrap();
            let staging = staging.unwrap();
            self.context.CopyResource(&staging, &source);
            let mut map = D3D11_MAPPED_SUBRESOURCE::default();
            self.context
                .Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut map))
                .unwrap();
            let row = desc.Width as usize * bytes;
            let stride = map.RowPitch as usize;
            assert!(!map.pData.is_null() && stride >= row);
            let mut result = Vec::with_capacity(row * desc.Height as usize);
            for y in 0..desc.Height as usize {
                let ptr = map.pData.cast::<u8>().add(y * stride);
                result.extend_from_slice(std::slice::from_raw_parts(ptr, row));
            }
            self.context.Unmap(&staging, 0);
            result
        }
    }
}
