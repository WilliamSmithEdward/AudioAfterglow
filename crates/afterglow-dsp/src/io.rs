use crate::error::{DspError, DspResult};
use afterglow_core::StereoBuffer;
use hound::{SampleFormat, WavSpec, WavWriter};
use std::fs::File;
use std::path::Path;
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

/// Decode WAV/FLAC/MP3/OGG into a planar StereoBuffer.
pub fn load_audio(path: &Path) -> DspResult<StereoBuffer> {
    let file = File::open(path)?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| DspError::Decode(e.to_string()))?;

    let mut format = probed.format;
    let track = format
        .default_track()
        .ok_or_else(|| DspError::Decode("no supported audio track found".into()))?;

    let track_id = track.id;
    let sample_rate = track
        .codec_params
        .sample_rate
        .ok_or_else(|| DspError::Decode("missing sample rate".into()))?;
    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| DspError::Decode(e.to_string()))?;

    let mut left = Vec::new();
    let mut right = Vec::new();

    loop {
        let packet = match format.next_packet() {
            Ok(pkt) => pkt,
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(e) => return Err(DspError::Decode(e.to_string())),
        };

        if packet.track_id() != track_id {
            continue;
        }

        match decoder.decode(&packet) {
            Ok(decoded) => {
                let spec = *decoded.spec();
                let channels = spec.channels.count().max(1);
                let mut sample_buf = SampleBuffer::<f32>::new(decoded.capacity() as u64, spec);
                sample_buf.copy_interleaved_ref(decoded);
                let data = sample_buf.samples();
                let frames = data.len() / channels;
                left.reserve(frames);
                right.reserve(frames);
                for f in 0..frames {
                    let base = f * channels;
                    let l = data[base];
                    let r = if channels >= 2 { data[base + 1] } else { l };
                    left.push(if l.is_finite() { l } else { 0.0 });
                    right.push(if r.is_finite() { r } else { 0.0 });
                }
            }
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(SymphoniaError::IoError(_)) => break,
            Err(e) => return Err(DspError::Decode(e.to_string())),
        }
    }

    if left.is_empty() {
        return Err(DspError::Decode("decoded 0 frames".into()));
    }

    Ok(StereoBuffer::from_channels(sample_rate, left, right))
}

/// Write a StereoBuffer as universally compatible 24-bit signed PCM WAV.
pub fn write_wav_i24(path: &Path, buf: &StereoBuffer) -> DspResult<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let spec = WavSpec {
        channels: 2,
        sample_rate: buf.sample_rate,
        bits_per_sample: 24,
        sample_format: SampleFormat::Int,
    };
    let mut writer =
        WavWriter::create(path, spec).map_err(|e| DspError::Encode(e.to_string()))?;
    let scale = ((1i32 << 23) - 1) as f32;
    for (&l, &r) in buf.left.iter().zip(buf.right.iter()) {
        let li = (l.clamp(-1.0, 1.0) * scale).round() as i32;
        let ri = (r.clamp(-1.0, 1.0) * scale).round() as i32;
        writer
            .write_sample(li)
            .map_err(|e| DspError::Encode(e.to_string()))?;
        writer
            .write_sample(ri)
            .map_err(|e| DspError::Encode(e.to_string()))?;
    }
    writer
        .finalize()
        .map_err(|e| DspError::Encode(e.to_string()))?;
    Ok(())
}

/// Compute a content-only BLAKE3 fingerprint of an audio buffer (never uses filenames).
pub fn fingerprint_buffer(buf: &StereoBuffer) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(&buf.sample_rate.to_le_bytes());
    hasher.update(&(buf.len() as u64).to_le_bytes());
    // Stride-sample across the full buffer for instant deterministic fingerprinting.
    let stride = (buf.len() / 65536).max(1);
    let mut i = 0;
    while i < buf.len() {
        hasher.update(&buf.left[i].to_bits().to_le_bytes());
        hasher.update(&buf.right[i].to_bits().to_le_bytes());
        i += stride;
    }
    hasher.finalize().to_hex()[..16].to_string()
}
