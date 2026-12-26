//! Decoder-owned staging surface and GPU fence. The session can hold an
//! arbitrary number of published Pictures without pinning any decoder slice.
use super::{Arc, Device, Key, Picture, Result, av, formats, unavailable};
use std::{
    os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle},
    sync::atomic::{AtomicU64, Ordering},
};
use windows::{
    Win32::{
        Foundation::{HANDLE, WAIT_OBJECT_0, WAIT_TIMEOUT},
        Graphics::{Direct3D::*, Direct3D11::*, Dxgi::Common::*},
        System::Threading::*,
    },
    core::{Interface, PCWSTR},
};

// The vertex shader cannot apply a residual luma offset: SV_VertexID does not
// include StartVertexLocation.
fn even_origin(x: u32, y: u32) -> Result<()> {
    if (x | y) & 1 != 0 {
        return Err(unavailable(
            "an odd crop origin is not supported by the hardware path",
        ));
    }
    Ok(())
}

struct Scratch {
    key: Key,
    texture: ID3D11Texture2D,
    views: [Option<ID3D11ShaderResourceView>; 2],
}
pub(crate) struct Copier {
    live: Arc<AtomicU64>,
    dev: Arc<Device>,
    resources: Option<Resources>,
}

struct Resources {
    scratch: Option<Scratch>,
    fence: ID3D11Fence,
    event: OwnedHandle,
    next: u64,
}
impl Drop for Copier {
    fn drop(&mut self) {
        if self.dev.abandoned() {
            // The GPU may still access the copy buffer and the event.
            std::mem::forget(self.resources.take());
        }
    }
}

impl Copier {
    pub(crate) fn bytes(&self) -> u64 {
        let scratch = self.resources.as_ref().and_then(|r| r.scratch.as_ref());
        self.live.load(Ordering::Relaxed) + scratch.map_or(0, |s| s.key.bytes())
    }
    pub fn new(dev: Arc<Device>) -> Result<Self> {
        let mut fence = None;
        unsafe {
            dev.dev.CreateFence(0, D3D11_FENCE_FLAG_NONE, &mut fence)?;
            let event = CreateEventW(None, false, false, PCWSTR::null())?;
            Ok(Self {
                live: Arc::default(),
                dev,
                resources: Some(Resources {
                    scratch: None,
                    fence: fence.unwrap(),
                    event: OwnedHandle::from_raw_handle(event.0),
                    next: 0,
                }),
            })
        }
    }
    pub fn copy(&mut self, frame: ffmpeg_next::frame::Video) -> Result<Arc<Picture>> {
        self.dev.check()?;
        let resources = self.resources.as_mut().expect("live copier");
        // SAFETY: the frame owns data[0] until the CopySubresourceRegion call
        // has retained its input. FFmpeg stores the array index in data[1].
        let raw = unsafe { &*frame.as_ptr() };
        if raw.format != av::AVPixelFormat::AV_PIX_FMT_D3D11 as i32 || raw.decode_error_flags != 0 {
            return Err(unavailable("bad D3D11 frame"));
        }
        let ptr = raw.data[0].cast();
        let source = unsafe { ID3D11Texture2D::from_raw_borrowed(&ptr) }
            .ok_or_else(|| unavailable("missing D3D11 surface"))?;
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { source.GetDesc(&mut desc) };
        let wide = match desc.Format {
            DXGI_FORMAT_P010 => true,
            DXGI_FORMAT_NV12 => false,
            _ => return Err(unavailable("unsupported surface")),
        };
        let (x, y) = (raw.crop_left, raw.crop_top);
        let (width, height) = (frame.width(), frame.height());
        let slice = raw.data[1] as usize;
        if width > desc.Width
            || height > desc.Height
            || x >= width as usize
            || y >= height as usize
            || slice >= desc.ArraySize as usize
        {
            return Err(unavailable("invalid D3D11 frame region"));
        }
        let (x, y) = (x as u32, y as u32);
        even_origin(x, y)?;
        // FFmpeg has already subtracted right and bottom crop from width and height.
        let (w, h) = (width - x, height - y);
        let key = Key(w, h, wide);
        let (sw, sh) = (
            (w + x % 2).next_multiple_of(2),
            (h + y % 2).next_multiple_of(2),
        );
        let (left, top) = (x & !1, y & !1);
        if left + sw > desc.Width || top + sh > desc.Height || w == 0 || h == 0 {
            return Err(unavailable("bad crop"));
        }
        let pair = self.dev.pair(key)?;
        if resources
            .scratch
            .as_ref()
            .is_none_or(|s| s.key != Key(sw, sh, wide))
        {
            let texture = self.dev.texture(sw, sh, desc.Format, false)?;
            let mut views = [None, None];
            for (i, v) in views.iter_mut().enumerate() {
                let d = D3D11_SHADER_RESOURCE_VIEW_DESC {
                    Format: formats(wide, i == 1).1,
                    ViewDimension: D3D_SRV_DIMENSION_TEXTURE2D,
                    Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D11_TEX2D_SRV {
                            MostDetailedMip: 0,
                            MipLevels: 1,
                        },
                    },
                };
                unsafe {
                    self.dev
                        .dev
                        .CreateShaderResourceView(&texture, Some(&d), Some(v))?
                };
            }
            resources.scratch = Some(Scratch {
                texture,
                views,
                key: Key(sw, sh, wide),
            });
        }
        let scratch = resources.scratch.as_ref().unwrap();
        resources.next += 1;
        let c = &self.dev.ctx;
        // SAFETY: all context state is reset and rebound under the same
        // recursive lock used by the codec and Media Foundation.
        unsafe {
            let _locked = self.dev.guard();
            c.ClearState();
            c.CopySubresourceRegion(
                &scratch.texture,
                0,
                0,
                0,
                0,
                source,
                slice as u32,
                Some(&D3D11_BOX {
                    left,
                    top,
                    right: left + sw,
                    bottom: top + sh,
                    front: 0,
                    back: 1,
                }),
            );
            c.IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            c.VSSetShader(&self.dev.vertex, None);
            c.PSSetShader(&self.dev.pixel, None);
            for (i, p) in pair.planes.iter().enumerate() {
                c.OMSetRenderTargets(Some(std::slice::from_ref(&p.rtv)), None);
                c.PSSetShaderResources(0, Some(std::slice::from_ref(&scratch.views[i])));
                c.RSSetViewports(Some(&[D3D11_VIEWPORT {
                    Width: p.w as f32,
                    Height: p.h as f32,
                    MaxDepth: 1.,
                    ..Default::default()
                }]));
                let crop = if i == 0 { (x & 1) + 2 * (y & 1) } else { 0 };
                c.Draw(3, 3 * crop);
            }
            c.OMSetRenderTargets(None, None);
            c.PSSetShaderResources(0, Some(&[None]));
            c.Signal(&resources.fence, resources.next)?;
            c.Flush();
        }
        drop(frame);
        // SAFETY: the event belongs to this copier alone. Do not hold the
        // device lock while waiting, and never recycle an unfinished pair.
        unsafe {
            let event = HANDLE(resources.event.as_raw_handle());
            resources
                .fence
                .SetEventOnCompletion(resources.next, event)?;
            let status = WaitForSingleObject(event, 2_000);
            if status == WAIT_TIMEOUT {
                self.dev.hang();
                std::mem::forget(pair);
                return Err(unavailable("fence timeout after 2 seconds"));
            }
            if status != WAIT_OBJECT_0 {
                self.dev.lost();
                return Err(unavailable("fence wait failed"));
            }
            let done = resources.fence.GetCompletedValue();
            self.dev.check()?;
            if done == u64::MAX || done < resources.next {
                self.dev.lost();
                return Err(unavailable("device removed before fence completion"));
            }
        }
        self.dev.completed()?;
        self.live.fetch_add(key.bytes(), Ordering::Relaxed);
        Ok(Arc::new(Picture {
            dev: self.dev.clone(),
            pair: Some(pair),
            live: self.live.clone(),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_even_crop_origins_are_accepted() {
        assert!(even_origin(0, 0).is_ok());
        assert!(even_origin(2, 8).is_ok());
        for (x, y) in [(1, 0), (0, 1), (3, 2), (5, 7)] {
            assert!(matches!(
                even_origin(x, y),
                Err(crate::MediaError::BackendUnavailable(_))
            ));
        }
    }
}
