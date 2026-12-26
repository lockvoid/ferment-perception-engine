//! Boundary to the single exported texture function in the desktop build.
use crate::{
    BlockFormat::*,
    DxvFormat, Result, VideoError,
    blocks::{Layout, Plane},
};

pub(super) fn layout(format: DxvFormat, (w, h): (u32, u32)) -> Layout {
    let primary = match format {
        DxvFormat::Dxt1 => Bc1,
        DxvFormat::Dxt5 => Bc3,
        DxvFormat::Ycg6 => Bc4,
        DxvFormat::Yg10 => Bc5,
    };
    let secondary = match format {
        DxvFormat::Ycg6 | DxvFormat::Yg10 => Plane::new(Bc5, w.div_ceil(2), h.div_ceil(2)),
        _ => Plane::absent(),
    };
    [Plane::new(primary, w, h), secondary]
}

// Android retains its minimal libavcodec without the DXV decoder.
#[cfg(target_os = "android")]
pub(super) fn read(
    _data: &[u8],
    _format: DxvFormat,
    _size: (u32, u32),
    _planes: [&mut [u8]; 2],
) -> Result<()> {
    Err(VideoError::UnsupportedCodec("DXV".into()))
}

#[cfg(not(target_os = "android"))]
pub(super) fn read(
    data: &[u8],
    format: DxvFormat,
    (w, h): (u32, u32),
    [primary, secondary]: [&mut [u8]; 2],
) -> Result<()> {
    unsafe extern "C" {
        fn av_dxv_texture(
            data: *const u8,
            size: usize,
            width: i32,
            height: i32,
            plane0: *mut u8,
            capacity0: usize,
            plane1: *mut u8,
            capacity1: usize,
        ) -> i32;
    }
    // SAFETY: all slices stay alive and non-overlapping for this synchronous
    // call. libavcodec checks the capacities and retains none of the pointers.
    let result = unsafe {
        av_dxv_texture(
            data.as_ptr(),
            data.len(),
            w as i32,
            h as i32,
            primary.as_mut_ptr(),
            primary.len(),
            secondary.as_mut_ptr(),
            secondary.len(),
        )
    };
    if result < 0 || DxvFormat::from_tag(result.to_le_bytes()) != Some(format) {
        return Err(VideoError::InvalidData(format!(
            "invalid or changed DXV texture ({result})"
        )));
    }
    Ok(())
}

#[cfg(all(test, not(target_os = "android")))]
mod tests {
    use super::*;
    #[test]
    fn truncated_and_corrupt_dxv_packets_are_rejected() {
        let mut primary = vec![0; 65536];
        let mut secondary = vec![0; 16384];
        for (tag, format) in [
            (*b"1TXD", DxvFormat::Dxt1),
            (*b"5TXD", DxvFormat::Dxt5),
            (*b"6GCY", DxvFormat::Ycg6),
            (*b"01GY", DxvFormat::Yg10),
        ] {
            let mut data = [0; 32];
            data[..4].copy_from_slice(&tag);
            data[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
            for length in [0, 4, 11, 32] {
                assert!(
                    read(
                        &data[..length],
                        format,
                        (256, 256),
                        [&mut primary, &mut secondary]
                    )
                    .is_err()
                );
            }
        }
    }
}
