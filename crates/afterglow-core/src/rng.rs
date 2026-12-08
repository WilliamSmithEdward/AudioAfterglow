use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Order-independent deterministic PRNG derived via BLAKE3 domain separation.
/// Guarantees bit-identical results across threads, CPU counts, and runs.
#[derive(Debug, Clone)]
pub struct DeterministicRng {
    inner: ChaCha8Rng,
}

impl DeterministicRng {
    pub fn from_seed(master_seed: u64, domain: &str, indices: &[u64]) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"AudioAfterglow::v1::");
        hasher.update(domain.as_bytes());
        hasher.update(&master_seed.to_le_bytes());
        for &idx in indices {
            hasher.update(&idx.to_le_bytes());
        }
        let hash = hasher.finalize();
        let seed_bytes: [u8; 32] = *hash.as_bytes();
        Self {
            inner: ChaCha8Rng::from_seed(seed_bytes),
        }
    }

    pub fn fork(&mut self, domain: &str, index: u64) -> Self {
        let child_seed = self.next_u64();
        Self::from_seed(child_seed, domain, &[index])
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.inner.gen()
    }

    #[inline]
    pub fn f32(&mut self) -> f32 {
        self.inner.gen::<f32>()
    }

    #[inline]
    pub fn range_f32(&mut self, min: f32, max: f32) -> f32 {
        if max <= min {
            return min;
        }
        min + self.f32() * (max - min)
    }

    #[inline]
    pub fn log_range_f32(&mut self, min: f32, max: f32) -> f32 {
        let lo = min.max(1e-6).ln();
        let hi = max.max(min.max(1e-6)).ln();
        (lo + self.f32() * (hi - lo)).exp()
    }

    #[inline]
    pub fn range_usize(&mut self, min: usize, max_exclusive: usize) -> usize {
        if max_exclusive <= min {
            return min;
        }
        min + (self.next_u64() as usize % (max_exclusive - min))
    }

    #[inline]
    pub fn chance(&mut self, p: f32) -> bool {
        self.f32() < p.clamp(0.0, 1.0)
    }

    /// Approximate standard normal via Box-Muller (deterministic).
    pub fn normal(&mut self, mean: f32, std: f32) -> f32 {
        let u1 = self.f32().max(1e-7);
        let u2 = self.f32();
        let z0 = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
        mean + std * z0
    }

    pub fn choose<'a, T>(&mut self, slice: &'a [T]) -> Option<&'a T> {
        if slice.is_empty() {
            None
        } else {
            let idx = self.range_usize(0, slice.len());
            Some(&slice[idx])
        }
    }
}
