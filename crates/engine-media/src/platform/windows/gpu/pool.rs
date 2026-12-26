//! An AVHWFramesContext belongs to one live decoder or one cache entry.
//! The cache sees it only after avcodec_free_context drops the last slice.
use super::{Device, av, sps};
use std::sync::Arc;
use windows::{
    Win32::Graphics::{Direct3D11::*, Dxgi::Common::*},
    core::Interface,
};
#[derive(Clone, Copy, PartialEq)]
pub(super) struct Layout {
    width: i32,
    height: i32,
    sw: av::AVPixelFormat,
    count: i32,
}
pub(super) struct Reference {
    raw: *mut av::AVBufferRef,
    pub(super) layout: Layout,
}
// SAFETY: a dormant, exclusively owned AVBufferRef is moved between sessions,
// never accessed concurrently. The backing D3D11 device is protected.
unsafe impl Send for Reference {}
impl Drop for Reference {
    fn drop(&mut self) {
        unsafe {
            av::av_buffer_unref(&mut self.raw);
        }
    }
}
impl Reference {
    pub(super) fn bytes(&self) -> u64 {
        let l = self.layout;
        l.width as u64 * l.height as u64 * 3 * l.count as u64
            / if l.sw == av::AVPixelFormat::AV_PIX_FMT_NV12 {
                2
            } else {
                1
            }
    }
}
pub(crate) struct Pool {
    dev: Arc<Device>,
    active: Option<Reference>,
    pub full: bool,
    // Also visible if allocating the smaller pool itself failed.
    requested: i32,
}
impl Pool {
    pub fn new(dev: Arc<Device>) -> Box<Self> {
        Box::new(Self {
            dev,
            active: None,
            full: false,
            requested: 0,
        })
    }
    pub fn bytes(&self) -> u64 {
        self.active.as_ref().map_or(0, Reference::bytes)
    }
    pub fn count(&self) -> i32 {
        self.requested
    }
    fn minimum(&self, ctx: &av::AVCodecContext, l: Layout) -> Option<i32> {
        let wide = l.sw == av::AVPixelFormat::AV_PIX_FMT_P010LE;
        use av::AVCodecID::*;
        let id = match ctx.codec_id {
            AV_CODEC_ID_H264 => D3D11_DECODER_PROFILE_H264_VLD_NOFGT,
            AV_CODEC_ID_HEVC if wide => D3D11_DECODER_PROFILE_HEVC_VLD_MAIN10,
            AV_CODEC_ID_HEVC => D3D11_DECODER_PROFILE_HEVC_VLD_MAIN,
            AV_CODEC_ID_VP9 if !wide => D3D11_DECODER_PROFILE_VP9_VLD_PROFILE0,
            AV_CODEC_ID_VP9 => D3D11_DECODER_PROFILE_VP9_VLD_10BIT_PROFILE2,
            AV_CODEC_ID_AV1 => D3D11_DECODER_PROFILE_AV1_VLD_PROFILE0,
            _ => return None,
        };
        let desc = D3D11_VIDEO_DECODER_DESC {
            Guid: id,
            SampleWidth: ctx.coded_width as u32,
            SampleHeight: ctx.coded_height as u32,
            OutputFormat: if wide {
                DXGI_FORMAT_P010
            } else {
                DXGI_FORMAT_NV12
            },
        };
        let video: ID3D11VideoDevice = self.dev.dev.cast().ok()?;
        let mut min = None;
        unsafe {
            for i in 0..video.GetVideoDecoderConfigCount(&desc).ok()? {
                let mut cfg = D3D11_VIDEO_DECODER_CONFIG::default();
                video.GetVideoDecoderConfig(&desc, i, &mut cfg).ok()?;
                min = Some(
                    min.unwrap_or(0)
                        .max(i32::from(cfg.ConfigMinRenderTargetBuffCount)),
                );
            }
        }
        min
    }
    unsafe fn setup(&mut self, ptr: *mut av::AVCodecContext) -> Option<()> {
        use av::AVCodecID::*;
        let mut raw = std::ptr::null_mut();
        unsafe {
            if av::avcodec_get_hw_frames_parameters(
                ptr,
                (*ptr).hw_device_ctx,
                av::AVPixelFormat::AV_PIX_FMT_D3D11,
                &mut raw,
            ) < 0
            {
                return None;
            }
            let ctx = &mut *ptr;
            let f = &mut *(*raw).data.cast::<av::AVHWFramesContext>();
            let mut layout = Layout {
                width: f.width,
                height: f.height,
                sw: f.sw_format,
                count: 20,
            };
            let mut fresh = Reference { raw, layout };
            if !matches!(
                layout.sw,
                av::AVPixelFormat::AV_PIX_FMT_NV12 | av::AVPixelFormat::AV_PIX_FMT_P010LE
            ) || layout.width <= 0
                || layout.height <= 0
            {
                return None;
            }
            let config = if ctx.extradata_size > 0 && !ctx.extradata.is_null() {
                std::slice::from_raw_parts(ctx.extradata, ctx.extradata_size as usize)
            } else {
                &[]
            };
            let needed = match ctx.codec_id {
                AV_CODEC_ID_H264 => sps::avc(config),
                AV_CODEC_ID_HEVC => sps::hevc(config),
                AV_CODEC_ID_AV1 | AV_CODEC_ID_VP9 => Some(8),
                _ => None,
            };
            layout.count = (if self.full {
                20
            } else {
                needed.unwrap_or(16) as i32 + 4
            })
            .max(self.minimum(ctx, layout).unwrap_or(20));
            f.initial_pool_size = layout.count;
            fresh.layout = layout;
            self.requested = layout.count;
            let pool = if let Some(r) = self.dev.cache.take_pool(layout) {
                r
            } else {
                if av::av_hwframe_ctx_init(fresh.raw) < 0 {
                    return None;
                }
                fresh
            };
            av::av_buffer_unref(&mut ctx.hw_frames_ctx);
            ctx.hw_frames_ctx = av::av_buffer_ref(pool.raw);
            if ctx.hw_frames_ctx.is_null() {
                return None;
            }
            self.active = Some(pool);
        }
        Some(())
    }
}
impl Drop for Pool {
    fn drop(&mut self) {
        if self.dev.abandoned() {
            std::mem::forget(self.active.take());
            return;
        }
        if let Some(r) = self.active.take()
            // SAFETY: the local reference keeps the counter alive. Only a
            // pool with no decoder or outstanding surface can change owners.
            && unsafe { av::av_buffer_get_ref_count(r.raw) } == 1
        {
            self.dev.cache.put_pool(r);
        }
    }
}
fn can_split(sw: av::AVPixelFormat) -> bool {
    use av::AVPixelFormat::*;
    matches!(
        sw,
        AV_PIX_FMT_YUV420P | AV_PIX_FMT_YUVJ420P | AV_PIX_FMT_YUV420P10LE
    )
}

// SAFETY: attach installs this callback only on a single-threaded decoder.
// Its owner keeps the boxed Pool alive until after avcodec_free_context.
pub(super) unsafe extern "C" fn select(
    c: *mut av::AVCodecContext,
    mut f: *const av::AVPixelFormat,
) -> av::AVPixelFormat {
    use av::AVPixelFormat::*;
    let result = std::panic::catch_unwind(move || unsafe {
        // ff_get_format sets sw_pix_fmt before calling us. Reject streams
        // that cannot be represented by NV12/P010, even on adapters whose
        // drivers advertise additional decoder formats.
        if !can_split((*c).sw_pix_fmt) {
            return None;
        }
        while *f != AV_PIX_FMT_NONE {
            if *f == AV_PIX_FMT_D3D11 {
                let pool = (*c).opaque.cast::<Pool>().as_mut()?;
                return pool.setup(c).map(|_| AV_PIX_FMT_D3D11);
            }
            f = f.add(1)
        }
        None
    });
    result.ok().flatten().unwrap_or(AV_PIX_FMT_NONE)
}

impl Layout {
    pub(super) fn same_format(self, other: Self) -> bool {
        self.width == other.width && self.height == other.height && self.sw == other.sw
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use av::AVPixelFormat::*;

    #[test]
    fn av1_422_never_selects_software() {
        // SAFETY: avcodec_alloc_context3 supplies a fully initialized
        // context. Unsupported formats require neither a pool nor a GPU.
        unsafe {
            let mut ctx = av::avcodec_alloc_context3(std::ptr::null());
            assert!(!ctx.is_null());
            (*ctx).codec_id = av::AVCodecID::AV_CODEC_ID_AV1;
            for sw in [
                AV_PIX_FMT_YUV422P,
                AV_PIX_FMT_YUV422P10LE,
                AV_PIX_FMT_YUV422P12LE,
            ] {
                assert!(!can_split(sw));
                (*ctx).sw_pix_fmt = sw;
                let list = [AV_PIX_FMT_D3D11, sw, AV_PIX_FMT_NONE];
                assert_eq!(select(ctx, list.as_ptr()), AV_PIX_FMT_NONE);
            }
            assert!(can_split(AV_PIX_FMT_YUV420P10LE));
            (*ctx).sw_pix_fmt = AV_PIX_FMT_YUV420P;
            let list = [AV_PIX_FMT_YUV420P, AV_PIX_FMT_NONE];
            assert_eq!(select(ctx, list.as_ptr()), AV_PIX_FMT_NONE);
            av::avcodec_free_context(&mut ctx);
        }
    }
}
