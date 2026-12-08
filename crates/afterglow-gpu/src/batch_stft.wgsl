// Batched 512-point radix-2 Cooley-Tukey STFT + perceptual feature + ear-sanitizer kernel.
// Each workgroup (256 threads) processes ONE 512-sample frame for ONE candidate in fast
// on-chip threadgroup memory (4 KB), enabling tens of thousands of concurrent STFT frames
// across Apple Silicon Metal / Vulkan / DX12 shader cores.

struct Params {
    num_candidates: u32,
    samples_per_cand: u32,
    frames_per_cand: u32,
    hop_size: u32,
    sample_rate: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

// 28 f32 values per frame (112 bytes, 4-byte aligned).
struct FrameStats {
    sum_mag: f32,
    weighted_freq: f32,
    sum_log_mag: f32,
    sum_energy: f32,
    band_sub: f32,
    band_low: f32,
    band_mid: f32,
    band_presence: f32,
    band_air: f32,
    fatigue_energy: f32,
    screech_ratio_db: f32,
    harmonic_peak_energy: f32,
    rolloff_freq: f32,
    slope_val: f32,
    onset_energy: f32,
    sensory_roughness: f32,
    chroma0: f32,
    chroma1: f32,
    chroma2: f32,
    chroma3: f32,
    chroma4: f32,
    chroma5: f32,
    chroma6: f32,
    chroma7: f32,
    chroma8: f32,
    chroma9: f32,
    chroma10: f32,
    chroma11: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> audio_mono: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_stats: array<FrameStats>;

var<workgroup> w_re: array<f32, 512>;
var<workgroup> w_im: array<f32, 512>;

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;

fn bit_reverse_9(x: u32) -> u32 {
    var v = x;
    var r = 0u;
    for (var b = 0u; b < 9u; b = b + 1u) {
        r = (r << 1u) | (v & 1u);
        v = v >> 1u;
    }
    return r;
}

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let frame_idx = wid.x;
    let cand_idx = wid.y;
    if (frame_idx >= params.frames_per_cand || cand_idx >= params.num_candidates) {
        return;
    }

    let tid = lid.x;
    let base = cand_idx * params.samples_per_cand + frame_idx * params.hop_size;

    // Bit-reversed load + Hann window for 2 samples per thread (512 total).
    let idx0 = tid;
    let idx1 = tid + 256u;

    let rev0 = bit_reverse_9(idx0);
    let rev1 = bit_reverse_9(idx1);

    let s0 = select(0.0, audio_mono[base + rev0], (frame_idx * params.hop_size + rev0) < params.samples_per_cand);
    let s1 = select(0.0, audio_mono[base + rev1], (frame_idx * params.hop_size + rev1) < params.samples_per_cand);

    let win0 = 0.5 - 0.5 * cos(TAU * f32(rev0) / 512.0);
    let win1 = 0.5 - 0.5 * cos(TAU * f32(rev1) / 512.0);

    w_re[idx0] = s0 * win0;
    w_im[idx0] = 0.0;
    w_re[idx1] = s1 * win1;
    w_im[idx1] = 0.0;
    workgroupBarrier();

    // 9 stages of radix-2 Cooley-Tukey butterflies.
    for (var stage = 0u; stage < 9u; stage = stage + 1u) {
        let half = 1u << stage;
        let step = half << 1u;
        let group = tid / half;
        let j = tid % half;
        let i0 = group * step + j;
        let i1 = i0 + half;

        let angle = -TAU * f32(j) / f32(step);
        let tw_re = cos(angle);
        let tw_im = sin(angle);

        let a_re = w_re[i0];
        let a_im = w_im[i0];
        let b_re = w_re[i1];
        let b_im = w_im[i1];

        let t_re = b_re * tw_re - b_im * tw_im;
        let t_im = b_re * tw_im + b_im * tw_re;

        w_re[i0] = a_re + t_re;
        w_im[i0] = a_im + t_im;
        w_re[i1] = a_re - t_re;
        w_im[i1] = a_im - t_im;
        workgroupBarrier();
    }

    // Store magnitude into w_re[0..256] for thread-0 reduction.
    let re = w_re[tid];
    let im = w_im[tid];
    let mag = sqrt(re * re + im * im);
    w_re[tid] = mag;
    workgroupBarrier();

    if (tid == 0u) {
        let bin_hz = params.sample_rate / 512.0;

        var sum_mag = 0.0;
        var weighted_freq = 0.0;
        var sum_log_mag = 0.0;
        var sum_energy = 0.0;

        var b_sub = 0.0;
        var b_low = 0.0;
        var b_mid = 0.0;
        var b_pres = 0.0;
        var b_air = 0.0;
        var fatigue_e = 0.0;
        var max_screech = 0.0;
        var harm_peak_e = 0.0;
        var onset_e = 0.0;

        // Low vs high log-energy for spectral slope estimate.
        var low_slope_e = 0.0;
        var high_slope_e = 0.0;

        var ch: array<f32, 12>;
        for (var c = 0u; c < 12u; c = c + 1u) {
            ch[c] = 0.0;
        }
        // Top 8 local spectral peaks (60..5000 Hz) for Plomp-Levelt (1965) critical-band roughness
        var pk_hz: array<f32, 8>;
        var pk_mag: array<f32, 8>;
        for (var p = 0u; p < 8u; p = p + 1u) {
            pk_hz[p] = 0.0;
            pk_mag[p] = 0.0;
        }

        for (var k = 1u; k < 256u; k = k + 1u) {
            let m = w_re[k];
            let e = m * m;
            let hz = f32(k) * bin_hz;

            sum_mag = sum_mag + m;
            weighted_freq = weighted_freq + m * hz;
            sum_log_mag = sum_log_mag + log(max(m, 1e-7));
            sum_energy = sum_energy + e;

            if (hz < 80.0) {
                b_sub = b_sub + e;
            } else if (hz < 300.0) {
                b_low = b_low + e;
            } else if (hz < 1500.0) {
                b_mid = b_mid + e;
            } else if (hz < 5000.0) {
                b_pres = b_pres + e;
            } else {
                b_air = b_air + e;
            }

            if (hz >= 2200.0 && hz <= 6000.0) {
                fatigue_e = fatigue_e + e;
            }
            if (hz >= 100.0 && hz <= 600.0) {
                low_slope_e = low_slope_e + e;
            }
            if (hz >= 1600.0 && hz <= 6400.0) {
                high_slope_e = high_slope_e + e;
            }
            if (hz >= 120.0 && hz <= 4000.0) {
                onset_e = onset_e + m;
            }

            // Local spectral peak / narrowband screech detection + Plomp-Levelt peak collection.
            if (k >= 2u && k < 254u) {
                let nb = 0.25 * (w_re[k - 2u] + w_re[k - 1u] + w_re[k + 1u] + w_re[k + 2u]);
                if (m > w_re[k - 1u] && m > w_re[k + 1u]) {
                    if (m > nb * 2.05) {
                        harm_peak_e = harm_peak_e + e;
                    }
                    if (hz >= 60.0 && hz <= 5000.0) {
                        var min_idx = 0u;
                        var min_val = pk_mag[0];
                        for (var p = 1u; p < 8u; p = p + 1u) {
                            if (pk_mag[p] < min_val) {
                                min_val = pk_mag[p];
                                min_idx = p;
                            }
                        }
                        if (m > min_val) {
                            pk_hz[min_idx] = hz;
                            pk_mag[min_idx] = m;
                        }
                    }
                }
                if (hz >= 1100.0 && hz <= 9500.0 && m > 0.15) {
                    let ratio = m / max(nb, 1e-4);
                    if (ratio > max_screech) {
                        max_screech = ratio;
                    }
                }
            }

            // Pitch-class chroma projection (65 Hz .. 4200 Hz).
            if (hz >= 65.0 && hz <= 4200.0) {
                let midi = 69.0 + 12.0 * log2(hz / 440.0);
                let pc_i = i32(round(midi)) % 12;
                let pc = u32((pc_i + 12) % 12);
                ch[pc] = ch[pc] + m;
            }
        }

        // 85% spectral rolloff frequency.
        let target_e = sum_energy * 0.85;
        var acc_e = 0.0;
        var rolloff = params.sample_rate * 0.45;
        for (var k = 1u; k < 256u; k = k + 1u) {
            let m = w_re[k];
            acc_e = acc_e + m * m;
            if (acc_e >= target_e) {
                rolloff = f32(k) * bin_hz;
                break;
            }
        }

        // Plomp-Levelt (1965) / Sethares analytical critical-band sensory roughness over top 8 peaks.
        var max_pk = 0.0;
        for (var p = 0u; p < 8u; p = p + 1u) {
            if (pk_mag[p] > max_pk) {
                max_pk = pk_mag[p];
            }
        }
        let pk_thresh = max(max_pk * 0.08, 1e-4);
        var rough_acc = 0.0;
        var sum_pk_mag = 0.0;
        for (var p = 0u; p < 8u; p = p + 1u) {
            if (pk_mag[p] < pk_thresh) {
                continue;
            }
            sum_pk_mag = sum_pk_mag + pk_mag[p];
            for (var q = p + 1u; q < 8u; q = q + 1u) {
                if (pk_mag[q] < pk_thresh) {
                    continue;
                }
                let f_lo = min(pk_hz[p], pk_hz[q]);
                let df = abs(pk_hz[p] - pk_hz[q]);
                let s = 0.24 / (0.021 * f_lo + 19.0);
                let x = s * df;
                let d = max(0.0, exp(-3.5 * x) - exp(-5.75 * x)) * 5.5;
                let w_pq = min(pk_mag[p], pk_mag[q]);
                rough_acc = rough_acc + w_pq * d;
            }
        }
        let sensory_roughness = clamp((rough_acc * 1.6) / max(sum_pk_mag, 1e-5), 0.0, 1.0);

        let screech_db = select(0.0, 20.0 * log(max(max_screech, 1.0)) / log(10.0), max_screech > 1.0);
        // Approximate spectral slope in dB/octave across ~3.5 octaves between low-mid and presence/air.
        let slope_db = (10.0 * log(max(high_slope_e, 1e-9) / max(low_slope_e, 1e-9)) / log(10.0)) / 3.5;

        let out_idx = cand_idx * params.frames_per_cand + frame_idx;
        var st: FrameStats;
        st.sum_mag = sum_mag;
        st.weighted_freq = weighted_freq;
        st.sum_log_mag = sum_log_mag;
        st.sum_energy = sum_energy;
        st.band_sub = b_sub;
        st.band_low = b_low;
        st.band_mid = b_mid;
        st.band_presence = b_pres;
        st.band_air = b_air;
        st.fatigue_energy = fatigue_e;
        st.screech_ratio_db = screech_db;
        st.harmonic_peak_energy = harm_peak_e;
        st.rolloff_freq = rolloff;
        st.slope_val = slope_db;
        st.onset_energy = onset_e;
        st.sensory_roughness = sensory_roughness;
        st.chroma0 = ch[0];
        st.chroma1 = ch[1];
        st.chroma2 = ch[2];
        st.chroma3 = ch[3];
        st.chroma4 = ch[4];
        st.chroma5 = ch[5];
        st.chroma6 = ch[6];
        st.chroma7 = ch[7];
        st.chroma8 = ch[8];
        st.chroma9 = ch[9];
        st.chroma10 = ch[10];
        st.chroma11 = ch[11];
        out_stats[out_idx] = st;
    }
}
