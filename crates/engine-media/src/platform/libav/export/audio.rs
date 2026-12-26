use super::*;
use ff::{
    ChannelLayout as Layout,
    format::{Sample, sample::Type::*},
    frame::Audio,
    software::resampling::Context,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioFormat {
    Wav16,
    Wav24,
    WavFloat,
    Flac24,
    /// Kilobits per second.
    Mp3(u32),
    /// Kilobits per second.
    Aac(u32),
}
#[derive(Clone, Copy, Debug)]
pub struct AudioPlan {
    pub format: AudioFormat,
    pub rate: u32,
    pub channels: u16,
    pub dither: bool,
}

pub struct AudioExport {
    file: File,
    sound: Sound,
    failed: bool,
}
impl AudioExport {
    pub async fn open(path: &Path, plan: AudioPlan) -> Result<Self> {
        super::super::init()?;
        use AudioFormat::*;
        let mut options = Options::new();
        let container = match plan.format {
            Mp3(_) => "mp3",
            Aac(_) => "ipod",
            Flac24 => "flac",
            _ => {
                options.set("rf64", "auto");
                "wav"
            }
        };
        let mut file = File::new(path, container)?;
        let sound = Sound::new(&mut file.mux, plan)?;
        file.mux.write_header_with(options)?;
        Ok(Self {
            file,
            sound,
            failed: false,
        })
    }
    pub async fn submit(&mut self, samples: &[f32]) -> Result<()> {
        if self.failed {
            return Err(ExportError::Aborted);
        }
        self.failed = true;
        self.sound.push(&mut self.file.mux, samples)?;
        self.failed = false;
        Ok(())
    }
    pub async fn finish(mut self) -> Result<()> {
        if self.failed {
            return Err(ExportError::Aborted);
        }
        self.sound.finish(&mut self.file.mux)?;
        self.file.finish()
    }
}

pub(super) struct Sound {
    stream: usize,
    encoder: ff::encoder::Audio,
    swr: Context,
    samples: Vec<f32>,
    block: usize,
    channels: usize,
    pts: i64,
}
impl Sound {
    pub(super) fn new(mux: &mut Mux, plan: AudioPlan) -> Result<Self> {
        use AudioFormat::*;
        let layout = match plan.channels {
            1 => Layout::MONO,
            2 => Layout::STEREO,
            _ => return Err(ExportError::Invalid("expected mono or stereo")),
        };
        if plan.rate == 0 || plan.rate > 768000 {
            return Err(ExportError::Invalid("sample rate"));
        }
        let (name, format, depth, rate) = match plan.format {
            Wav16 => ("pcm_s16le", Sample::I16(Packed), 16, None),
            Wav24 => ("pcm_s24le", Sample::I32(Packed), 24, None),
            WavFloat => ("pcm_f32le", Sample::F32(Packed), 0, None),
            Flac24 => ("flac", Sample::I32(Packed), 24, None),
            Mp3(k) => ("libmp3lame", Sample::F32(Planar), 0, Some(k.min(320))),
            Aac(k) => ("aac", Sample::F32(Planar), 0, Some(k)),
        };
        let codec =
            ff::encoder::find_by_name(name).ok_or_else(|| ExportError::Unavailable(name.into()))?;
        let mut enc = ff::codec::Context::new_with_codec(codec)
            .encoder()
            .audio()?;
        enc.set_rate(plan.rate as i32);
        enc.set_time_base((1, plan.rate as i32));
        enc.set_channel_layout(layout);
        enc.set_format(format);
        if let Some(kbps) = rate {
            if kbps == 0 || kbps > 2048 {
                return Err(ExportError::Invalid("audio bitrate"));
            }
            enc.set_bit_rate(kbps as usize * 1000);
        }
        // SAFETY: exclusive access to this not-yet-opened encoder.
        unsafe {
            (*enc.as_mut_ptr()).bits_per_raw_sample = depth;
            // Match the frame boundaries of the CLI FLAC stream. FFmpeg 9.1
            // otherwise chooses a 4608-sample frame at 48 kHz.
            if plan.format == Flac24 {
                (*enc.as_mut_ptr()).frame_size = 4096;
            }
        }
        if mux
            .format()
            .flags()
            .contains(ff::format::Flags::GLOBAL_HEADER)
        {
            enc.set_flags(ff::codec::Flags::GLOBAL_HEADER);
        }
        let encoder = enc.open_as(codec)?;
        let mut stream = mux.add_stream(codec)?;
        stream.set_parameters(&encoder);
        stream.set_time_base(encoder.time_base());
        let mut options = Options::new();
        if plan.dither && depth > 0 {
            options.set("dither_method", "triangular");
            options.set("output_sample_bits", &depth.to_string());
        }
        let swr = Context::get_with(
            Sample::F32(Packed),
            layout,
            plan.rate,
            format,
            layout,
            plan.rate,
            options,
        )?;
        let frame = match encoder.frame_size() {
            0 => 1024,
            n => n as usize,
        };
        let channels = usize::from(plan.channels);
        let block = frame * channels;
        Ok(Self {
            stream: stream.index(),
            encoder,
            swr,
            samples: Vec::with_capacity(block),
            block,
            channels,
            pts: 0,
        })
    }

    pub(super) fn push(&mut self, mux: &mut Mux, mut input: &[f32]) -> Result<()> {
        if !input.len().is_multiple_of(self.channels) {
            return Err(ExportError::Invalid("partial audio sample"));
        }
        while !input.is_empty() {
            let n = (self.block - self.samples.len()).min(input.len());
            self.samples.extend_from_slice(&input[..n]);
            input = &input[n..];
            if self.samples.len() == self.block {
                self.submit(mux)?;
            }
        }
        Ok(())
    }
    fn submit(&mut self, mux: &mut Mux) -> Result<()> {
        let n = self.samples.len() / self.channels;
        let mut input = Audio::new(Sample::F32(Packed), n, self.encoder.channel_layout());
        input.set_rate(self.encoder.rate());
        for (dest, v) in input
            .data_mut(0)
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(&self.samples)
        {
            dest.copy_from_slice(&v.to_ne_bytes());
        }
        let mut frame = Audio::empty();
        if self.swr.run(&input, &mut frame)?.is_some() || frame.samples() != n {
            return Err(ExportError::Packet(
                "unexpected delay at unchanged sample rate",
            ));
        }
        frame.set_pts(Some(self.pts));
        self.pts += n as i64;
        self.encoder.send_frame(&frame)?;
        self.samples.clear();
        self.receive(mux)
    }
    fn receive(&mut self, mux: &mut Mux) -> Result<()> {
        let time = self.encoder.time_base();
        drain(&mut self.encoder, |p| write(mux, self.stream, time, p))
    }
    pub(super) fn finish(mut self, mux: &mut Mux) -> Result<()> {
        if !self.samples.is_empty() {
            self.submit(mux)?;
        }
        self.encoder.send_eof()?;
        self.receive(mux)
    }
}
