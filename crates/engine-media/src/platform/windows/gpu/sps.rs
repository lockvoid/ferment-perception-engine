//! Read only the decoded picture buffer bound. On malformed, missing or
//! unsupported configuration keep libav's full pool.
struct Bits {
    rbsp: Vec<u8>,
    pos: usize,
}
impl Bits {
    fn new(bytes: &[u8]) -> Self {
        let mut zeros = 0;
        let mut rbsp = Vec::with_capacity(bytes.len());
        for &b in bytes {
            if zeros == 2 && b == 3 {
                zeros = 0;
                continue;
            }
            zeros = if b == 0 { zeros + 1 } else { 0 };
            rbsp.push(b);
        }
        Self { rbsp, pos: 0 }
    }
    fn u(&mut self, n: usize) -> Option<u32> {
        let mut out = 0;
        for _ in 0..n {
            out = (out << 1) | u32::from((self.rbsp.get(self.pos / 8)? >> (7 - self.pos % 8)) & 1);
            self.pos += 1;
        }
        Some(out)
    }
    fn skip(&mut self, n: usize) -> Option<()> {
        self.pos = self.pos.checked_add(n)?;
        (self.pos <= 8 * self.rbsp.len()).then_some(())
    }
    fn flag(&mut self) -> Option<bool> {
        Some(self.u(1)? != 0)
    }
    fn ue(&mut self) -> Option<u32> {
        let mut len = 0;
        while !self.flag()? {
            len += 1;
            if len > 30 {
                return None;
            }
        }
        Some((1 << len) - 1 + self.u(len)?)
    }
    fn se(&mut self) -> Option<i32> {
        let v = self.ue()? as i32;
        Some(if v % 2 == 0 { -(v / 2) } else { (v + 1) / 2 })
    }
    fn scale(&mut self, n: usize) -> Option<()> {
        let (mut prev, mut next) = (8, 8);
        for _ in 0..n {
            if next != 0 {
                next = (prev + self.se()?).rem_euclid(256)
            }
            if next != 0 {
                prev = next
            }
        }
        Some(())
    }
    fn hrd(&mut self) -> Option<()> {
        let size = self.ue()?;
        if size > 31 {
            return None;
        }
        self.skip(8)?;
        for _ in 0..=size {
            self.ue()?;
            self.ue()?;
            self.skip(1)?;
        }
        self.skip(20)
    }
    fn vui(&mut self) -> Option<u32> {
        if self.flag()? && self.u(8)? == 255 {
            self.skip(32)?
        }
        if self.flag()? {
            self.skip(1)?
        }
        if self.flag()? {
            self.skip(4)?;
            if self.flag()? {
                self.skip(24)?
            }
        }
        if self.flag()? {
            self.ue()?;
            self.ue()?;
        }
        if self.flag()? {
            self.skip(65)?
        }
        let nal = self.flag()?;
        if nal {
            self.hrd()?;
        }
        let vcl = self.flag()?;
        if vcl {
            self.hrd()?;
        }
        if nal || vcl {
            self.skip(1)?
        }
        self.skip(1)?;
        if !self.flag()? {
            return None;
        }
        self.skip(1)?;
        for _ in 0..5 {
            self.ue()?;
        }
        self.ue()
    }
}
fn take<'a>(s: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
    let (head, tail) = s.split_at_checked(n)?;
    *s = tail;
    Some(head)
}
fn nal<'a>(s: &mut &'a [u8]) -> Option<&'a [u8]> {
    let len = u16::from_be_bytes(take(s, 2)?.try_into().ok()?);
    take(s, len as usize)
}
// TS and elementary streams may supply Annex B extradata. Both forms
// have to account for every SPS, not just whichever appears first.
fn annex_b(
    config: &[u8],
    is_sps: impl Fn(u8) -> bool,
    parse: fn(&[u8]) -> Option<u32>,
) -> Option<u32> {
    let marker = |v: &[u8]| v.windows(3).position(|w| w == [0, 0, 1]);
    let mut data = config;
    let mut max = None;
    while let Some(start) = marker(data) {
        data = &data[start + 3..];
        let end = marker(data).unwrap_or(data.len());
        if is_sps(*data.first()?) {
            let unit = &data[..end];
            if unit.len() > u16::MAX as usize {
                return None;
            }
            max = max.max(Some(parse(unit)?));
        }
        data = &data[end..];
    }
    max
}

pub fn hevc(config: &[u8]) -> Option<u32> {
    if config.first() != Some(&1) {
        return annex_b(config, |byte| (byte >> 1) & 63 == 33, hevc_sps);
    }
    let mut max = None;
    let mut data = config.get(23..)?;
    for _ in 0..*config.get(22)? {
        let kind = take(&mut data, 1)?[0] & 63;
        let count = u16::from_be_bytes(take(&mut data, 2)?.try_into().ok()?);
        for _ in 0..count {
            let unit = nal(&mut data)?;
            if kind != 33 {
                continue;
            }
            max = max.max(Some(hevc_sps(unit)?));
        }
    }
    max
}

fn hevc_sps(unit: &[u8]) -> Option<u32> {
    if (*unit.first()? >> 1) & 63 != 33 {
        return None;
    }
    let mut b = Bits::new(unit.get(2..)?);
    b.skip(4)?;
    let top = b.u(3)? as usize;
    if top > 6 {
        return None;
    }
    b.skip(1 + 96)?;
    let mut sizes = [0; 7];
    for bits in &mut sizes[..top] {
        *bits = 88 * b.u(1)? + 8 * b.u(1)?;
    }
    if top > 0 {
        b.skip((8 - top) * 2)?;
    }
    b.skip(sizes.iter().sum::<u32>() as usize)?;
    b.ue()?;
    if b.ue()? == 3 {
        b.skip(1)?;
    }
    b.ue()?;
    b.ue()?;
    if b.flag()? {
        for _ in 0..4 {
            b.ue()?;
        }
    }
    for _ in 0..3 {
        b.ue()?;
    }
    if b.flag()? {
        for _ in 0..top * 3 {
            b.ue()?;
        }
    }
    b.ue()?.checked_add(1).filter(|n| *n <= 16)
}

pub fn avc(config: &[u8]) -> Option<u32> {
    if config.first() != Some(&1) {
        return annex_b(config, |byte| byte & 31 == 7, avc_sps);
    }
    let mut src = config.get(6..)?;
    let mut max = None;
    for _ in 0..(config[5] & 31) {
        max = max.max(Some(avc_sps(nal(&mut src)?)?));
    }
    max
}

fn avc_sps(unit: &[u8]) -> Option<u32> {
    if *unit.first()? & 31 != 7 {
        return None;
    }
    let mut b = Bits::new(unit.get(1..)?);
    let profile = b.u(8)?;
    let constraints = b.u(8)?;
    let level = b.u(8)?;
    b.ue()?;
    if matches!(
        profile,
        100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135
    ) {
        let chroma = b.ue()?;
        if chroma == 3 {
            b.skip(1)?
        }
        b.ue()?;
        b.ue()?;
        b.skip(1)?;
        if b.flag()? {
            for i in 0..if chroma == 3 { 12 } else { 8 } {
                if b.flag()? {
                    b.scale(if i < 6 { 16 } else { 64 })?;
                }
            }
        }
    }
    b.ue()?;
    match b.ue()? {
        0 => {
            b.ue()?;
        }
        1 => {
            b.skip(1)?;
            b.se()?;
            b.se()?;
            let count = b.ue()?;
            if count > 255 {
                return None;
            }
            for _ in 0..count {
                b.se()?;
            }
        }
        2 => {}
        _ => return None,
    }
    let refs = b.ue()?;
    b.skip(1)?;
    let cols = b.ue()?.checked_add(1)?;
    let rows = b.ue()?.checked_add(1)?;
    let fields = !b.flag()?;
    if fields {
        b.skip(1)?
    }
    b.skip(1)?;
    if b.flag()? {
        for _ in 0..4 {
            b.ue()?;
        }
    }
    let dpb = if b.flag()? { b.vui() } else { None };
    let count = if let Some(dpb) = dpb {
        dpb
    } else {
        let limit = match level {
            9 | 10 => 396,
            11 if constraints & 16 != 0 => 396,
            11 => 900,
            12 | 13 | 20 => 2376,
            21 => 4752,
            22 | 30 => 8100,
            31 => 18000,
            32 => 20480,
            40 | 41 => 32768,
            42 => 34816,
            50 => 110400,
            51 | 52 => 184320,
            60..=62 => 696320,
            _ => return None,
        };
        (limit
            / cols
                .checked_mul(rows)?
                .checked_mul(if fields { 2 } else { 1 })?)
        .min(16)
    };
    (count.max(refs) <= 16).then_some(count.max(refs).max(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    // SPS units from tests/fixtures/gpu/{ref16,hevc-8}.mp4. FFmpeg
    // trace_headers reports max_dec_frame_buffering=16 and
    // sps_max_dec_pic_buffering_minus1[0]=4, respectively.
    const H264: &[u8] = &[
        0x67, 0x64, 0, 0x15, 0xac, 0x54, 0x11, 4, 2, 0x1b, 1, 0x6a, 4, 4, 2, 0x80, 0, 0, 3, 0,
        0x80, 0, 0, 0x0c, 7, 0x8b, 0x16, 0x82, 0x30,
    ];
    const HEVC: &[u8] = &[
        0x42, 1, 1, 1, 0x60, 0, 0, 3, 0, 0x90, 0, 0, 3, 0, 0, 3, 0, 0x3c, 0xa0, 8, 8, 4, 5, 0x96,
        0x56, 0x69, 0x24, 0xca, 0xf0, 0x16, 0xa0, 0x40, 0x40, 0x20, 0x80, 0, 0, 3, 0, 0x80, 0, 0,
        6, 4,
    ];

    #[test]
    fn configuration_records_and_truncation() {
        let avcc = [&[1, 100, 0, 21, 255, 225, 0, H264.len() as u8][..], H264].concat();
        let mut hvcc = vec![0; 23];
        hvcc[0] = 1;
        hvcc[22] = 1;
        hvcc.extend([33, 0, 1, 0, HEVC.len() as u8]);
        hvcc.extend(HEVC);
        assert_eq!(avc(&avcc), Some(16));
        assert_eq!(hevc(&hvcc), Some(5));
        for end in 0..avcc.len() {
            assert_eq!(avc(&avcc[..end]), None);
        }
        for end in 0..hvcc.len() {
            assert_eq!(hevc(&hvcc[..end]), None);
        }
    }

    #[test]
    fn annex_b_skips_other_units() {
        let avc_units = [&[0, 0, 0, 1, 9, 0xf0, 0, 0, 1][..], H264].concat();
        let hevc_units = [&[0, 0, 1, 0x40, 1, 0, 0, 0, 1][..], HEVC].concat();
        assert_eq!(avc(&avc_units), Some(16));
        assert_eq!(hevc(&hevc_units), Some(5));
    }
}
