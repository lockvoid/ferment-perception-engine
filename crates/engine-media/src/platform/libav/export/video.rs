use super::*;
use crate::ProResProfile as Pro;
use ff::{
    color::{Primaries, Range, Space, TransferCharacteristic as Transfer},
    format::Pixel as P,
    frame::Video,
    software::scaling,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoFormat {
    /// Tight NV12, limited range BT.709.
    H264,
    /// Tight P010, limited range BT.2020 non-constant luminance.
    HevcHlg,
    HevcPq {
        max_cll: u32,
        max_fall: u32,
    },
    /// RGBA8. Alpha is legal only with 4444 and 4444 XQ.
    ProRes(Pro, bool),
    Hap,
    HapAlpha,
    HapQ,
}
use VideoFormat::*;
#[derive(Debug, Clone, Copy)]
pub struct VideoPlan {
    pub width: u32,
    pub height: u32,
    /// Constant frame rate, numerator and denominator.
    pub rate: (u32, u32),
    pub format: VideoFormat,
    /// Native VideoToolbox quality (0..=1) or MF quality (0..=100).
    pub quality: f32,
}
#[derive(Debug, Clone)]
pub struct EncoderChoice {
    pub family: &'static str,
    pub hardware: bool,
    pub fallback: Option<String>,
}
impl VideoPlan {
    pub async fn capability(self, adapter: Option<[u8; 8]>) -> Result<EncoderChoice> {
        super::super::init()?;
        // The RGBA file writer uses prores_ks. Only a native surface
        // session can prove that this Mac can encode the requested 4:2:2 profile.
        #[cfg(target_os = "macos")]
        if matches!(
            self.format,
            ProRes(Pro::Lt | Pro::Standard | Pro::Hq, false)
        ) {
            match SurfaceEncoder::open(self, None).await {
                Ok(encoder) => return Ok(encoder.encoder()),
                Err(error) => {
                    let mut choice = Picture::open(self, true, adapter).await?.choice;
                    choice.fallback = Some(error.to_string());
                    return Ok(choice);
                }
            }
        }
        Ok(Picture::open(self, false, adapter).await?.choice)
    }
    pub(super) fn mp4(self) -> bool {
        matches!(self.format, H264 | HevcHlg | HevcPq { .. })
    }
    pub(crate) fn gop(self) -> u32 {
        if self.mp4() {
            (2 * self.rate.0).div_ceil(self.rate.1)
        } else {
            1
        }
    }
    pub(super) fn time(self) -> ff::Rational {
        (self.rate.1 as i32, self.rate.0 as i32).into()
    }
    fn size(self) -> usize {
        let n = self.width as usize * self.height as usize;
        match self.format {
            H264 => n * 3 / 2,
            HevcHlg | HevcPq { .. } => n * 3,
            _ => n * 4,
        }
    }
    pub(super) fn validate(self) -> Result<()> {
        let (w, h) = (self.width, self.height);
        let invalid = |s| Err(ExportError::Invalid(s));
        if w == 0
            || h == 0
            || w > 16384
            || h > 16384
            || [self.rate.0, self.rate.1]
                .iter()
                .any(|&x| x == 0 || x > i32::MAX as u32)
        {
            return invalid("invalid video dimensions or cadence");
        }
        if self.mp4() {
            if self.format == H264 && w.max(h) > 4096 {
                return invalid("H.264 cannot be wider or taller than 4096. Choose HEVC.");
            }
            if (w | h) & 1 != 0 {
                return invalid("MP4 requires even dimensions");
            }
            if !(0.0..=if cfg!(windows) { 100.0 } else { 1.0 }).contains(&self.quality) {
                return invalid("quality outside encoder range");
            }
        }
        if matches!(self.format, Hap | HapAlpha | HapQ) && (w | h) & 3 != 0 {
            return invalid("HAP needs a width and height divisible by 4.");
        }
        if matches!(
            self.format,
            ProRes(Pro::Unknown, _) | ProRes(Pro::Lt | Pro::Standard | Pro::Hq | Pro::Proxy, true)
        ) {
            return invalid("invalid ProRes profile or alpha mode");
        }
        Ok(())
    }
    fn color(self) -> (Primaries, Transfer, Space) {
        match self.format {
            HevcHlg => (Primaries::BT2020, Transfer::ARIB_STD_B67, Space::BT2020NCL),
            HevcPq { .. } => (Primaries::BT2020, Transfer::SMPTE2084, Space::BT2020NCL),
            _ => (Primaries::BT709, Transfer::BT709, Space::BT709),
        }
    }
    fn av(self, software: bool) -> Result<Av> {
        let mut opts = Options::new();
        let (name, format) = match self.format {
            Hap | HapAlpha | HapQ => {
                opts.set("compressor", "snappy");
                opts.set("chunks", "4");
                opts.set("threads", "0");
                opts.set(
                    "format",
                    match self.format {
                        Hap => "hap",
                        HapAlpha => "hap_alpha",
                        _ => "hap_q",
                    },
                );
                ("hap", P::RGBA)
            }
            ProRes(profile, alpha) => {
                opts.set(
                    "profile",
                    match profile {
                        Pro::Proxy => "0",
                        Pro::Lt => "1",
                        Pro::Standard => "2",
                        Pro::Hq => "3",
                        Pro::P4444 => "4",
                        Pro::P4444Xq => "5",
                        Pro::Unknown => return Err(ExportError::Invalid("unknown ProRes profile")),
                    },
                );
                let format = if alpha {
                    opts.set("alpha_bits", "16");
                    P::YUVA444P10LE
                } else if matches!(profile, Pro::P4444 | Pro::P4444Xq) {
                    P::YUV444P10LE
                } else {
                    P::YUV422P10LE
                };
                ("prores_ks", format)
            }
            _ if cfg!(target_os = "macos") => {
                if software {
                    opts.set("allow_sw", "1");
                    opts.set("require_sw", "1");
                } else {
                    opts.set("allow_sw", "0");
                }
                if self.format == H264 {
                    opts.set("profile", "high");
                    ("h264_videotoolbox", P::NV12)
                } else {
                    opts.set("profile", "main10");
                    ("hevc_videotoolbox", P::P010LE)
                }
            }
            H264 if cfg!(windows) && software => {
                opts.set("hw_encoding", "0");
                opts.set("rate_control", "quality");
                opts.set("quality", &(self.quality.round() as u32).to_string());
                opts.set("profile", "100");
                ("h264_mf", P::NV12)
            }
            _ => {
                return Err(ExportError::Unavailable(
                    "no system encoder for this format".into(),
                ));
            }
        };
        let codec =
            ff::encoder::find_by_name(name).ok_or_else(|| ExportError::Unavailable(name.into()))?;
        let mut enc = ff::codec::Context::new_with_codec(codec)
            .encoder()
            .video()?;
        let (w, h) = (self.width, self.height);
        enc.set_width(w);
        enc.set_height(h);
        enc.set_time_base(self.time());
        enc.set_frame_rate(Some((self.rate.0 as i32, self.rate.1 as i32)));
        enc.set_format(format);
        enc.set_flags(ff::codec::Flags::GLOBAL_HEADER);
        enc.set_gop(self.gop());
        enc.set_max_b_frames(0);
        if self.mp4() && cfg!(target_os = "macos") {
            if software && self.format == H264 {
                // The software AVC implementation returns kVTPropertyNotSupportedErr
                // for kVTCompressionPropertyKey_Quality. Preserve the caller's
                // quality ordering using a rate per pixel per second here only.
                let pixels = f64::from(w) * f64::from(h);
                let fps = f64::from(self.rate.0) / f64::from(self.rate.1);
                let bpp = 0.04 + 0.36 * f64::from(self.quality).powi(2);
                enc.set_bit_rate((pixels * fps * bpp).clamp(64_000., 800_000_000.) as usize);
            } else {
                enc.set_quality((self.quality * 100.).round().max(1.) as usize);
            }
        }
        let (p, t, s) = self.color();
        enc.set_color_primaries(p);
        enc.set_color_transfer_characteristic(t);
        enc.set_colorspace(s);
        enc.set_color_range(if format == P::RGBA {
            Range::JPEG
        } else {
            Range::MPEG
        });
        let encoder = enc.open_as_with(codec, opts)?;
        #[cfg(windows)]
        let encoder = {
            let mut encoder = encoder;
            if name == "h264_mf"
                && let Some(data) = encoder.extradata()
            {
                let stamped = crate::platform::windows::mf::stamp_avc_header(data)?;
                encoder.set_extradata(Some(stamped));
            }
            encoder
        };
        let converter = if matches!(self.format, ProRes(..)) {
            let mut sws =
                scaling::Context::get(P::RGBA, w, h, format, w, h, scaling::Flags::LANCZOS)?;
            // SAFETY: swscale borrows the static BT.709 coefficient table,
            // and this session exclusively owns the initialized context.
            unsafe {
                let m = ff::ffi::sws_getCoefficients(ff::ffi::SWS_CS_ITU709);
                super::super::check_av(
                    "sws_setColorspaceDetails",
                    ff::ffi::sws_setColorspaceDetails(
                        sws.as_mut_ptr(),
                        m,
                        1,
                        m,
                        0,
                        0,
                        65536,
                        65536,
                    ),
                )?;
            }
            Some(sws)
        } else {
            None
        };
        Ok(Av {
            encoder,
            converter,
            name,
        })
    }
}
struct Av {
    encoder: ff::encoder::Video,
    converter: Option<scaling::Context>,
    name: &'static str,
}
impl Av {
    fn send(
        &mut self,
        plan: VideoPlan,
        index: u64,
        data: Option<&[u8]>,
    ) -> Result<Vec<ff::Packet>> {
        if let Some(mut bytes) = data {
            let (w, h) = (plan.width, plan.height);
            let mut frame = Video::new(
                if self.converter.is_some() {
                    P::RGBA
                } else {
                    self.encoder.format()
                },
                w,
                h,
            );
            let pitch = w as usize
                * match frame.format() {
                    P::NV12 => 1,
                    P::P010LE => 2,
                    _ => 4,
                };
            for plane in 0..frame.planes() {
                let stride = frame.stride(plane);
                let height = frame.plane_height(plane) as usize;
                for row in frame.data_mut(plane).chunks_exact_mut(stride).take(height) {
                    row[..pitch].copy_from_slice(&bytes[..pitch]);
                    bytes = &bytes[pitch..];
                }
            }
            if let Some(sws) = &mut self.converter {
                let mut out = Video::empty();
                sws.run(&frame, &mut out)?;
                frame = out;
            }
            let (p, t, s) = plan.color();
            frame.set_color_primaries(p);
            frame.set_color_transfer_characteristic(t);
            frame.set_color_space(s);
            frame.set_color_range(self.encoder.color_range());
            frame.set_pts(Some(index as i64));
            if index.is_multiple_of(u64::from(plan.gop())) {
                frame.set_kind(ff::picture::Type::I);
            }
            self.encoder.send_frame(&frame)?;
        } else {
            self.encoder.send_eof()?;
        }
        let mut packets = Vec::new();
        drain(&mut self.encoder, |p| {
            #[cfg(windows)]
            let p = if self.name == "h264_mf" && p.is_key() {
                let data =
                    crate::platform::windows::mf::stamp_avc_header(p.data().unwrap_or_default())?;
                let mut marked = ff::Packet::copy(&data);
                marked.set_flags(p.flags());
                marked.set_pts(p.pts());
                marked.set_dts(p.dts());
                marked
            } else {
                p
            };
            packets.push(p);
            Ok(())
        })?;
        Ok(packets)
    }
}

#[cfg(windows)]
impl VideoPlan {
    pub(super) fn mf_settings(self) -> crate::EncoderSettings {
        let plan = self;
        use crate::{Codec, ColorInfo, EncoderSettings, TransferCharacteristic as Tr};
        let mut settings = EncoderSettings::new(
            if plan.format == H264 {
                Codec::H264
            } else {
                Codec::Hevc
            },
            plan.width,
            plan.height,
            plan.base(),
        );
        settings.frame_rate = Some(plan.rate);
        settings.max_keyframe_interval = Some(plan.gop());
        settings.allow_frame_reordering = false;
        settings.color = Some(ColorInfo {
            transfer: match plan.format {
                HevcHlg => Tr::Hlg,
                HevcPq { .. } => Tr::Pq,
                _ => Tr::Bt709,
            },
            ..Default::default()
        });
        settings
    }
}
enum Backend {
    #[cfg(any(windows, target_os = "macos"))]
    Surface(Box<SurfaceEncoder>),
    Av(Av),
    #[cfg(windows)]
    Mf(Box<crate::platform::windows::mf::Encoder>, Vec<u8>),
}

pub(super) struct Picture {
    backend: Backend,
    pub plan: VideoPlan,
    pub choice: EncoderChoice,
    pub sent: u64,
}
impl Picture {
    pub async fn open(plan: VideoPlan, software: bool, adapter: Option<[u8; 8]>) -> Result<Self> {
        plan.validate()?;
        if !plan.mp4() {
            return Self::session(plan, true, adapter).await;
        }
        let force = software || crate::platform::gpu_encoder_hidden();
        let failure = if force {
            Some("hardware disabled".into())
        } else {
            match Self::checked(plan, false, adapter).await {
                Ok(pic) => return Ok(pic),
                Err(err) => Some(err.to_string()),
            }
        };
        let mut pic = Self::checked(plan, true, adapter).await.map_err(|e| {
            ExportError::Unavailable(format!(
                "{:?}, hardware: {}, software: {e}",
                plan.format,
                failure.as_deref().unwrap_or_default()
            ))
        })?;
        pic.choice.fallback = failure;
        Ok(pic)
    }
    async fn checked(plan: VideoPlan, software: bool, adapter: Option<[u8; 8]>) -> Result<Self> {
        let mut probe = Self::session(plan, software, adapter).await?;
        let data = super::verify::pattern(plan);
        let mut packets = probe.encode(Some(&data)).await?;
        packets.extend(probe.encode(None).await?);
        if packets.len() != 1
            || !packets[0].is_key()
            || packets[0].size() == 0
            || packets[0].pts() != Some(0)
        {
            return Err(ExportError::Packet("no initial key packet"));
        }
        #[cfg(windows)]
        if let Backend::Mf(mf, _) = &probe.backend {
            let config = mf
                .configuration()
                .ok_or(ExportError::Packet("missing parameter sets"))?
                .description
                .clone();
            super::verify::decode(plan, Some(&config), &packets[0])?;
            drop(probe);
            let mut session = Self::session(plan, software, adapter).await?;
            if let Backend::Mf(_, header) = &mut session.backend {
                *header = config;
            }
            return Ok(session);
        }
        let header = match &probe.backend {
            Backend::Av(av) => av.encoder.extradata(),
            #[cfg(any(windows, target_os = "macos"))]
            Backend::Surface(_) => unreachable!(),
            #[cfg(windows)]
            Backend::Mf(..) => unreachable!(),
        };
        super::verify::decode(plan, header, &packets[0])?;
        drop(probe);
        Self::session(plan, software, adapter).await
    }

    async fn session(plan: VideoPlan, software: bool, _adapter: Option<[u8; 8]>) -> Result<Self> {
        #[cfg(windows)]
        if !software {
            use crate::platform::windows::mf;
            let settings = plan.mf_settings();
            let mf = mf::Encoder::open(_adapter, settings, plan.quality.round() as u32).await?;
            let choice = EncoderChoice {
                family: mf.family(),
                hardware: true,
                fallback: None,
            };
            return Ok(Self {
                backend: Backend::Mf(Box::new(mf), Vec::new()),
                plan,
                choice,
                sent: 0,
            });
        }
        let av = plan.av(software)?;
        let choice = EncoderChoice {
            family: av.name,
            hardware: !software,
            fallback: None,
        };
        Ok(Self {
            backend: Backend::Av(av),
            plan,
            choice,
            sent: 0,
        })
    }
    #[cfg(any(windows, target_os = "macos"))]
    fn native_params(&self, header: &[u8]) -> Result<ff::codec::Parameters> {
        let (id, format, tag) = match self.plan.format {
            H264 => (ff::codec::Id::H264, P::NV12, None),
            HevcHlg | HevcPq { .. } => (ff::codec::Id::HEVC, P::P010LE, None),
            ProRes(profile, false) => (
                ff::codec::Id::PRORES,
                P::YUV422P10LE,
                Some(match profile {
                    Pro::Lt => *b"apcs",
                    Pro::Standard => *b"apcn",
                    Pro::Hq => *b"apch",
                    _ => return Err(ExportError::Invalid("unsupported native ProRes profile")),
                }),
            ),
            _ => return Err(ExportError::Invalid("unsupported native output")),
        };
        let codec = ff::decoder::find(id)
            .ok_or_else(|| ExportError::Unavailable("no codec descriptor".into()))?;
        let mut desc = ff::codec::Context::new_with_codec(codec)
            .encoder()
            .video()?;
        desc.set_width(self.plan.width);
        desc.set_height(self.plan.height);
        desc.set_format(format);
        if !header.is_empty() {
            desc.set_extradata(Some(header));
        }
        let (p, t, s) = self.plan.color();
        desc.set_color_primaries(p);
        desc.set_color_transfer_characteristic(t);
        desc.set_colorspace(s);
        desc.set_color_range(Range::MPEG);
        let mut params = ff::codec::Parameters::from(&desc);
        if let Some(tag) = tag {
            // SAFETY: params owns an unshared copy of the codec parameters.
            unsafe {
                (*params.as_mut_ptr()).codec_tag = u32::from_le_bytes(tag);
            }
        }
        Ok(params)
    }
    pub fn add_stream(&self, mux: &mut Mux) -> Result<()> {
        let params = match &self.backend {
            Backend::Av(av) => ff::codec::Parameters::from(&av.encoder),
            #[cfg(windows)]
            Backend::Mf(_, header) => self.native_params(header)?,
            #[cfg(any(windows, target_os = "macos"))]
            Backend::Surface(session) => self.native_params(session.configuration())?,
        };
        let mut stream = mux.add_stream(ff::encoder::find(params.id()))?;
        stream.set_time_base(self.plan.time());
        stream.set_parameters(params);
        // SAFETY: all streams and parameters are exclusively owned here.
        unsafe {
            let p = &mut *(*stream.as_mut_ptr()).codecpar;
            if matches!(self.plan.format, HevcHlg | HevcPq { .. }) {
                p.codec_tag = u32::from_le_bytes(*b"hvc1");
            }
            if let HevcPq { max_cll, max_fall } = self.plan.format {
                hdr::attach(p, max_cll, max_fall)?;
            }
        }
        Ok(())
    }
    pub async fn encode(&mut self, data: Option<&[u8]>) -> Result<Vec<ff::Packet>> {
        if data.is_some_and(|v| v.len() != self.plan.size()) {
            return Err(ExportError::Invalid("incorrect input frame length"));
        }
        let packets = match &mut self.backend {
            Backend::Av(av) => av.send(self.plan, self.sent, data)?,
            #[cfg(windows)]
            Backend::Mf(mf, header) => {
                use crate::MediaTime;
                if let Some(pixels) = data {
                    let time = |i| MediaTime::new(i, self.plan.base());
                    mf.submit_cpu(pixels, time(self.sent as i64), Some(time(1)))
                        .await?;
                } else {
                    mf.finish().await?;
                }
                mf_packets(mf, header)?
            }
            #[cfg(any(windows, target_os = "macos"))]
            Backend::Surface(encoder) => {
                if data.is_some() {
                    return Err(ExportError::Invalid("expected a surface"));
                }
                encoder.drain().await?
            }
        };
        if data.is_some() {
            self.sent += 1;
        }
        Ok(packets)
    }
}
#[cfg(any(windows, target_os = "macos"))]
impl VideoPlan {
    pub(crate) fn base(self) -> crate::TimeBase {
        crate::TimeBase::new_unchecked(self.rate.1.into(), self.rate.0.into())
    }
}

#[cfg(windows)]
pub(super) fn mf_packets(
    mf: &mut crate::platform::windows::mf::Encoder,
    header: &[u8],
) -> Result<Vec<ff::Packet>> {
    if !header.is_empty()
        && mf
            .configuration()
            .is_some_and(|actual| actual.description != header)
    {
        return Err(ExportError::Packet("encoder changed parameter sets"));
    }
    Ok(mf
        .packets()
        .into_iter()
        .map(|pkt| {
            let mut p = ff::Packet::copy(&pkt.data);
            p.set_pts(pkt.pts.map(|v| v.value));
            p.set_dts(pkt.dts.map(|v| v.value));
            if pkt.is_sync {
                p.set_flags(ff::packet::Flags::KEY);
            }
            p
        })
        .collect())
}
#[cfg(any(windows, target_os = "macos"))]
impl Picture {
    pub(super) fn native(plan: VideoPlan, encoder: SurfaceEncoder) -> Self {
        Self {
            choice: encoder.encoder(),
            backend: Backend::Surface(Box::new(encoder)),
            plan,
            sent: 0,
        }
    }
    pub(super) fn surface(&self) -> &SurfaceEncoder {
        let Backend::Surface(enc) = &self.backend else {
            unreachable!()
        };
        enc
    }
    pub(super) async fn submit_surface(
        &mut self,
        lease: Lease,
        pts: crate::MediaTime,
    ) -> Result<Vec<ff::Packet>> {
        let Backend::Surface(enc) = &mut self.backend else {
            unreachable!()
        };
        enc.submit(lease, pts).await?;
        self.sent += 1;
        enc.packets()
    }
}
