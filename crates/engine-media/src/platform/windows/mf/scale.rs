//! Scale the two YUV planes directly into an encoder-owned NV12/P010
//! texture. The only staging copy is for an explicitly requested thumbnail.
use super::{MfResult as Result, unavailable};
use crate::{
    ColorInfo, ColorRange, CpuFrame, D3d11Picture, VideoError,
    platform::windows::gpu::{Device, DeviceBound, Pair, shader},
};
use crate::{
    YcbcrFrame,
    hdr::{Picture, Plane},
};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};
use windows::{
    Win32::Graphics::{
        Direct3D::*, Direct3D11::*, Dxgi::Common::*, Dxgi::DXGI_ERROR_WAS_STILL_DRAWING,
    },
    core::s,
};

pub(crate) struct PlaneScaler {
    vertex: ID3D11VertexShader,
    pixel: ID3D11PixelShader,
    params: ID3D11Buffer,
}

const HLSL: &[u8] = include_bytes!("scale.hlsl");

#[derive(Clone, Copy)]
enum Operation {
    Copy,
    Scale,
    Promote(ColorRange),
}

impl PlaneScaler {
    pub(crate) fn new(dev: &ID3D11Device5) -> crate::Result<Self> {
        Self::build(dev).map_err(unavailable)
    }

    fn build(dev: &ID3D11Device5) -> Result<Self> {
        let (mut vs, mut ps, mut cb) = (None, None, None);
        // SAFETY: each constructor consumes the bytecode before returning.
        unsafe {
            dev.CreateVertexShader(&shader(HLSL, s!("vs"), s!("vs_5_0"))?, None, Some(&mut vs))?;
            dev.CreatePixelShader(&shader(HLSL, s!("ps"), s!("ps_5_0"))?, None, Some(&mut ps))?;
            dev.CreateBuffer(
                &D3D11_BUFFER_DESC {
                    ByteWidth: 32,
                    BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as _,
                    ..Default::default()
                },
                None,
                Some(&mut cb),
            )?;
        }
        Ok(Self {
            vertex: vs.ok_or("missing scaler VS")?,
            pixel: ps.ok_or("missing scaler PS")?,
            params: cb.ok_or("missing scaler constants")?,
        })
    }

    pub(crate) fn pack(
        &self,
        input: &D3d11Picture,
        extent: (u32, u32),
        promote: Option<ColorRange>,
    ) -> crate::Result<ID3D11Texture2D> {
        let pair = input.0.pair();
        let device = &input.0.dev;
        let operation = match promote {
            Some(range) => Operation::Promote(range),
            None if (pair.key.0, pair.key.1) == extent => Operation::Copy,
            None => Operation::Scale,
        };
        self.draw(pair, device, extent, operation)
            .map_err(unavailable)
    }

    /// Merge an exact-size pair with integer views. The renderer must wait
    /// for the D3D11 read to complete before drawing into these planes again.
    pub(crate) fn merge(&self, pair: &Pair, dev: &Device) -> crate::Result<ID3D11Texture2D> {
        self.draw(pair, dev, (pair.key.0, pair.key.1), Operation::Copy)
            .map_err(unavailable)
    }

    fn draw(
        &self,
        pair: &Pair,
        dev: &Device,
        (w, h): (u32, u32),
        operation: Operation,
    ) -> Result<ID3D11Texture2D> {
        dev.check()?;
        let exact = matches!(operation, Operation::Copy);
        if (exact && (w | h) & 1 != 0) || w == 0 || h == 0 {
            return Err("NV12/P010 destination must have positive even dimensions".into());
        }
        let wide = pair.key.2;
        let output_wide = wide || matches!(operation, Operation::Promote(_));
        let mut target = None;
        let mut views = [None, None];
        let mut outputs = [None, None];
        // SAFETY: target is a new single-layer resource. Plane formats
        // select luma and interleaved chroma on the same output texture.
        unsafe {
            dev.dev.CreateTexture2D(
                &D3D11_TEXTURE2D_DESC {
                    Width: w.next_multiple_of(2),
                    Height: h.next_multiple_of(2),
                    MipLevels: 1,
                    ArraySize: 1,
                    Format: if output_wide {
                        DXGI_FORMAT_P010
                    } else {
                        DXGI_FORMAT_NV12
                    },
                    SampleDesc: DXGI_SAMPLE_DESC {
                        Count: 1,
                        Quality: 0,
                    },
                    BindFlags: (D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET).0 as u32,
                    ..Default::default()
                },
                None,
                Some(&mut target),
            )?;
        }
        let target = target.ok_or("missing scaler target")?;
        for (i, p) in pair.planes.iter().enumerate() {
            let src = match (wide, i) {
                (true, 0) => DXGI_FORMAT_R16_UNORM,
                (true, _) => DXGI_FORMAT_R16G16_UNORM,
                (false, 0) => DXGI_FORMAT_R8_UNORM,
                (false, _) => DXGI_FORMAT_R8G8_UNORM,
            };
            let dst = match (output_wide, i) {
                (true, 0) => DXGI_FORMAT_R16_UINT,
                (true, _) => DXGI_FORMAT_R16G16_UINT,
                (false, 0) => DXGI_FORMAT_R8_UINT,
                (false, _) => DXGI_FORMAT_R8G8_UINT,
            };
            let srv = D3D11_SHADER_RESOURCE_VIEW_DESC {
                Format: if exact { dst } else { src },
                ViewDimension: D3D_SRV_DIMENSION_TEXTURE2D,
                Anonymous: D3D11_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D11_TEX2D_SRV {
                        MostDetailedMip: 0,
                        MipLevels: 1,
                    },
                },
            };
            let rtv = D3D11_RENDER_TARGET_VIEW_DESC {
                Format: dst,
                ViewDimension: D3D11_RTV_DIMENSION_TEXTURE2D,
                ..Default::default()
            };
            // SAFETY: immutable input and new, exclusively owned target.
            unsafe {
                dev.dev
                    .CreateShaderResourceView(&p.texture, Some(&srv), Some(&mut views[i]))?;
                dev.dev
                    .CreateRenderTargetView(&target, Some(&rtv), Some(&mut outputs[i]))?;
            }
        }
        let c = &dev.ctx;
        // SAFETY: protect the immediate context and the shared constant
        // buffer as one transaction, including both draws and unbinding.
        unsafe {
            let _lock = dev.guard();
            c.ClearState();
            c.IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            if exact {
                // Draw(3,0) selects the decoder's zero-offset UINT copy.
                c.VSSetShader(&dev.vertex, None);
                c.PSSetShader(&dev.pixel, None);
            } else {
                c.VSSetShader(&self.vertex, None);
                c.PSSetShader(&self.pixel, None);
                c.PSSetConstantBuffers(0, Some(&[Some(self.params.clone())]));
            }
            for i in 0..2 {
                let (width, height) = (w.div_ceil(1 << i) as f32, h.div_ceil(1 << i) as f32);
                if !exact {
                    // Limited codes scale by four (16..235 -> 64..940).
                    // Full range spans 0..1023 with chroma neutral at 512.
                    let (levels, bias): (f32, f32) = match operation {
                        Operation::Promote(ColorRange::Full) if i == 1 => {
                            (1023., 512. - 128. * 1023. / 255.)
                        }
                        Operation::Promote(ColorRange::Full) => (1023., 0.),
                        Operation::Promote(_) => (255. * 4., 0.),
                        _ if wide => (65535. / 64., 0.),
                        _ => (255., 0.),
                    };
                    let params = [
                        width.to_bits(),
                        height.to_bits(),
                        levels.to_bits(),
                        if output_wide { 6 } else { 0 },
                        bias.to_bits(),
                        0,
                        0,
                        0,
                    ];
                    c.UpdateSubresource(&self.params, 0, None, params.as_ptr().cast(), 0, 0);
                }
                c.OMSetRenderTargets(Some(std::slice::from_ref(&outputs[i])), None);
                c.PSSetShaderResources(0, Some(std::slice::from_ref(&views[i])));
                c.RSSetViewports(Some(&[D3D11_VIEWPORT {
                    Width: width,
                    Height: height,
                    MaxDepth: 1.,
                    ..Default::default()
                }]));
                c.Draw(3, 0);
            }
            c.ClearState();
            c.Flush();
        }
        if let Err(error) = dev.check() {
            if dev.abandoned() {
                std::mem::forget((target, views, outputs));
            }
            return Err(error.into());
        }
        Ok(target)
    }
}

impl D3d11Picture {
    /// Average Y'CbCr codes on the GPU. Only the reduced planes are mapped.
    /// Pass the source frame's ColorInfo to YcbcrFrame::to_rgb24.
    pub async fn scaled_planes(&self, width: u32, height: u32) -> crate::Result<YcbcrFrame> {
        reduced(self, (width, height))
    }
}

pub(crate) fn thumbnail(
    input: &D3d11Picture,
    extent: (u32, u32),
    color: ColorInfo,
) -> crate::Result<CpuFrame> {
    reduced(input, extent)?.to_rgb24(color)
}

fn reduced(input: &D3d11Picture, (w, h): (u32, u32)) -> crate::Result<YcbcrFrame> {
    if w == 0
        || h == 0
        || w > input.width()
        || h > input.height()
        || (w, h) == (input.width(), input.height())
    {
        return Err(VideoError::InvalidData("invalid thumbnail extent".into()));
    }
    let dev = &input.0.dev;
    // The device lock has no timeout. Never enter it on a dead device.
    dev.check()?;
    let surface = DeviceBound::new(dev.scaler()?.pack(input, (w, h), None)?, Some(dev.clone()));
    download(dev, &surface, w, h).map_err(unavailable)
}

fn download(
    dev: &Arc<Device>,
    texture: &ID3D11Texture2D,
    width: u32,
    height: u32,
) -> Result<YcbcrFrame> {
    let mut desc = D3D11_TEXTURE2D_DESC::default();
    let mut stage = None;
    // SAFETY: texture belongs to this device and describes both planes.
    unsafe {
        texture.GetDesc(&mut desc);
        desc.Usage = D3D11_USAGE_STAGING;
        desc.BindFlags = 0;
        desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ.0 as _;
        dev.dev.CreateTexture2D(&desc, None, Some(&mut stage))?;
    }
    let stage = stage.ok_or("missing thumbnail staging texture")?;
    let stage = DeviceBound::new(stage, Some(dev.clone()));
    let wide = desc.Format == DXGI_FORMAT_P010;
    let (step, shift, depth) = if wide { (2, 6, 10) } else { (1, 0, 8) };
    // SAFETY: a read-only map of the just-copied resource, consumed before
    // Unmap. Poll without blocking anyone else's use of this device.
    unsafe {
        dev.check()?;
        {
            let _lock = dev.guard();
            dev.ctx.CopyResource(&*stage, texture);
            dev.ctx.Flush();
        }
        let start = Instant::now();
        let mut map = D3D11_MAPPED_SUBRESOURCE::default();
        loop {
            dev.check()?;
            let status = {
                let _lock = dev.guard();
                dev.ctx.Map(
                    &*stage,
                    0,
                    D3D11_MAP_READ,
                    D3D11_MAP_FLAG_DO_NOT_WAIT.0 as _,
                    Some(&mut map),
                )
            };
            match status {
                Ok(()) => break,
                Err(e)
                    if e.code() == DXGI_ERROR_WAS_STILL_DRAWING
                        && start.elapsed() < Duration::from_secs(2) =>
                {
                    std::thread::sleep(Duration::from_millis(1))
                }
                Err(e) => return Err(e.into()),
            }
        }
        let pitch = map.RowPitch as usize;

        // The UV data follows the padded Y plane. For odd sizes, copy
        // only visible samples and preserve the extra chroma row/column.
        let rows = desc.Height as usize;
        let result = if map.pData.is_null()
            || pitch < desc.Width as usize * step
            || pitch
                .checked_mul(rows + rows / 2)
                .is_none_or(|v| v > isize::MAX as usize)
        {
            Err("invalid staging layout".into())
        } else {
            let base = map.pData.cast::<u8>();
            let y = Plane {
                data: std::slice::from_raw_parts(base, pitch * rows),
                stride: pitch,
                step,
                offset: 0,
                shift,
                subsampling: (0, 0),
            };
            let cb = Plane {
                data: std::slice::from_raw_parts(base.add(pitch * rows), pitch * (rows / 2)),
                step: step * 2,
                subsampling: (1, 1),
                ..y
            };
            let cr = Plane { offset: step, ..cb };
            YcbcrFrame::pack(&Picture {
                width,
                height,
                depth,
                planes: [y, cb, cr],
            })
            .map_err(Into::into)
        };
        dev.check()?;
        let _lock = dev.guard();
        dev.ctx.Unmap(&*stage, 0);
        result
    }
}
