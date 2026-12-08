use serde::{Deserialize, Serialize};

/// Planar stereo f32 audio buffer for SIMD/cache-friendly DSP.
#[derive(Debug, Clone)]
pub struct StereoBuffer {
    pub sample_rate: u32,
    pub left: Vec<f32>,
    pub right: Vec<f32>,
}

impl StereoBuffer {
    pub fn silence(sample_rate: u32, frames: usize) -> Self {
        Self {
            sample_rate,
            left: vec![0.0; frames],
            right: vec![0.0; frames],
        }
    }

    pub fn from_channels(sample_rate: u32, left: Vec<f32>, right: Vec<f32>) -> Self {
        let len = left.len().min(right.len());
        let mut l = left;
        let mut r = right;
        l.truncate(len);
        r.truncate(len);
        Self {
            sample_rate,
            left: l,
            right: r,
        }
    }

    pub fn from_mono(sample_rate: u32, mono: Vec<f32>) -> Self {
        Self {
            sample_rate,
            right: mono.clone(),
            left: mono,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.left.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.left.is_empty()
    }

    #[inline]
    pub fn duration_secs(&self) -> f32 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.len() as f32 / self.sample_rate as f32
        }
    }

    pub fn slice(&self, start: usize, len: usize) -> Self {
        let s = start.min(self.len());
        let e = (s + len).min(self.len());
        Self {
            sample_rate: self.sample_rate,
            left: self.left[s..e].to_vec(),
            right: self.right[s..e].to_vec(),
        }
    }

    pub fn mono_mix(&self) -> Vec<f32> {
        let n = self.len();
        let mut out = vec![0.0f32; n];
        for i in 0..n {
            out[i] = 0.5 * (self.left[i] + self.right[i]);
        }
        out
    }

    pub fn peak(&self) -> f32 {
        let mut max_v = 0.0f32;
        for (&l, &r) in self.left.iter().zip(self.right.iter()) {
            let a = l.abs().max(r.abs());
            if a > max_v {
                max_v = a;
            }
        }
        max_v
    }

    pub fn rms(&self) -> f32 {
        if self.is_empty() {
            return 0.0;
        }
        let mut sum = 0.0f64;
        for (&l, &r) in self.left.iter().zip(self.right.iter()) {
            sum += (l as f64) * (l as f64) + (r as f64) * (r as f64);
        }
        (sum / (2.0 * self.len() as f64)).sqrt() as f32
    }

    pub fn has_non_finite(&self) -> bool {
        self.left.iter().any(|x| !x.is_finite()) || self.right.iter().any(|x| !x.is_finite())
    }

    pub fn mix_in(&mut self, other: &StereoBuffer, gain: f32) {
        let n = self.len().min(other.len());
        for i in 0..n {
            self.left[i] += other.left[i] * gain;
            self.right[i] += other.right[i] * gain;
        }
    }

    /// Soft-limits peaks gently and normalizes RMS/peak to a safe listening ceiling.
    pub fn normalize_and_soft_limit(&mut self, target_peak: f32) {
        // Remove any tiny DC bias first.
        let n = self.len();
        if n == 0 {
            return;
        }
        let mut dc_l = 0.0f64;
        let mut dc_r = 0.0f64;
        for i in 0..n {
            let l = if self.left[i].is_finite() { self.left[i] } else { 0.0 };
            let r = if self.right[i].is_finite() { self.right[i] } else { 0.0 };
            self.left[i] = l;
            self.right[i] = r;
            dc_l += l as f64;
            dc_r += r as f64;
        }
        let mean_l = (dc_l / n as f64) as f32;
        let mean_r = (dc_r / n as f64) as f32;
        for i in 0..n {
            self.left[i] -= mean_l;
            self.right[i] -= mean_r;
        }

        let pk = self.peak();
        if pk < 1e-7 {
            return;
        }
        let scale = target_peak / pk;
        for i in 0..n {
            let l = self.left[i] * scale;
            let r = self.right[i] * scale;
            // Gentle safety soft-clip above 0.96 so no hard digital clipping occurs.
            self.left[i] = soft_ceiling(l, 0.96);
            self.right[i] = soft_ceiling(r, 0.96);
        }
    }

    /// Apply smooth short fade-in / fade-out to eliminate click edges on snips.
    pub fn apply_edge_fades(&mut self, fade_ms: f32) {
        let fade_samples = ((fade_ms * 0.001 * self.sample_rate as f32) as usize).min(self.len() / 4);
        if fade_samples == 0 {
            return;
        }
        let n = self.len();
        for i in 0..fade_samples {
            let t = i as f32 / fade_samples as f32;
            let g = 0.5 - 0.5 * (std::f32::consts::PI * t).cos();
            self.left[i] *= g;
            self.right[i] *= g;
            self.left[n - 1 - i] *= g;
            self.right[n - 1 - i] *= g;
        }
    }

    /// Downsample by an integer factor (e.g., 2x for fast Tier-1 evaluation) with simple anti-alias FIR.
    pub fn downsample_half(&self) -> Self {
        let n = self.len() / 2;
        let mut left = Vec::with_capacity(n);
        let mut right = Vec::with_capacity(n);
        // 5-tap symmetric lowpass [0.1, 0.2, 0.4, 0.2, 0.1]
        let len = self.len() as isize;
        let tap = |buf: &[f32], idx: isize| -> f32 {
            let clamped = idx.clamp(0, len - 1) as usize;
            buf[clamped]
        };
        for i in 0..n {
            let c = (i * 2) as isize;
            let l = 0.1 * tap(&self.left, c - 2)
                + 0.2 * tap(&self.left, c - 1)
                + 0.4 * tap(&self.left, c)
                + 0.2 * tap(&self.left, c + 1)
                + 0.1 * tap(&self.left, c + 2);
            let r = 0.1 * tap(&self.right, c - 2)
                + 0.2 * tap(&self.right, c - 1)
                + 0.4 * tap(&self.right, c)
                + 0.2 * tap(&self.right, c + 1)
                + 0.1 * tap(&self.right, c + 2);
            left.push(l);
            right.push(r);
        }
        Self {
            sample_rate: (self.sample_rate / 2).max(1),
            left,
            right,
        }
    }
}

#[inline]
pub fn soft_ceiling(x: f32, knee: f32) -> f32 {
    let a = x.abs();
    if a <= knee {
        x
    } else {
        let excess = a - knee;
        let headroom = 1.0 - knee;
        let compressed = knee + headroom * (excess / headroom).tanh();
        compressed.copysign(x)
    }
}

#[inline]
pub fn db_to_lin(db: f32) -> f32 {
    10.0f32.powf(db / 20.0)
}

#[inline]
pub fn lin_to_db(lin: f32) -> f32 {
    20.0 * lin.max(1e-9).log10()
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct AudioDigest {
    pub sample_rate: u32,
    pub frames: usize,
    pub peak: f32,
    pub rms: f32,
}
