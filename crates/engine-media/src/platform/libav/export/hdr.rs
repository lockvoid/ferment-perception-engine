//! FFmpeg 9.1 exposes these allocators through libavutil. The public structs
//! can grow, so obtain the real allocation size and fill only the defined fields.
use super::*;
use ff::ffi::{self, AVPacketSideDataType::*, AVRational as Q};

#[repr(C)]
struct Display {
    rgb: [[Q; 2]; 3],
    white: [Q; 2],
    min: Q,
    max: Q,
    has_primaries: i32,
    has_luminance: i32,
}
#[repr(C)]
struct Light {
    max_cll: u32,
    max_fall: u32,
}
unsafe extern "C" {
    fn av_mastering_display_metadata_alloc_size(bytes: *mut usize) -> *mut Display;
    fn av_content_light_metadata_alloc(bytes: *mut usize) -> *mut Light;
}
pub(super) fn attach(p: &mut ffi::AVCodecParameters, max_cll: u32, max_fall: u32) -> Result<()> {
    fn xy(x: i32, y: i32) -> [Q; 2] {
        [x, y].map(|num| Q { num, den: 50000 })
    }
    let mut size = 0;
    let invalid = || ExportError::Packet("could not allocate HDR10 side data");
    let mut add = |kind, data: *mut std::ffi::c_void, size| {
        // SAFETY: both callers pass fresh av_malloc-backed structures. Only
        // a successful insertion transfers ownership to the stream.
        unsafe {
            if ffi::av_packet_side_data_add(
                &mut p.coded_side_data,
                &mut p.nb_coded_side_data,
                kind,
                data,
                size,
                0,
            )
            .is_null()
            {
                ffi::av_free(data);
                return Err(invalid());
            }
        }
        Ok(())
    };
    // SAFETY: non-null allocations have at least the public layout above.
    unsafe {
        let display = av_mastering_display_metadata_alloc_size(&mut size);
        if display.is_null() {
            return Err(invalid());
        }
        display.write(Display {
            rgb: [xy(34000, 16000), xy(13250, 34500), xy(7500, 3000)],
            white: xy(15635, 16450),
            min: Q { num: 1, den: 10000 },
            max: Q { num: 1000, den: 1 },
            has_primaries: 1,
            has_luminance: 1,
        });
        add(AV_PKT_DATA_MASTERING_DISPLAY_METADATA, display.cast(), size)?;
        let light = av_content_light_metadata_alloc(&mut size);
        if light.is_null() {
            return Err(invalid());
        }
        light.write(Light { max_cll, max_fall });
        add(AV_PKT_DATA_CONTENT_LIGHT_LEVEL, light.cast(), size)
    }
}
