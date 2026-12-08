use bytemuck::{Pod, Zeroable};
use thiserror::Error;
use wgpu::util::DeviceExt;

pub const GPU_FFT_SIZE: usize = 512;

#[derive(Debug, Error)]
pub enum GpuError {
    #[error("no compatible GPU adapter found")]
    NoAdapter,
    #[error("failed to create GPU device: {0}")]
    Device(String),
    #[error("GPU buffer map failed")]
    BufferMap,
    #[error("empty batch")]
    EmptyBatch,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ShaderParams {
    num_candidates: u32,
    samples_per_cand: u32,
    frames_per_cand: u32,
    hop_size: u32,
    sample_rate: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Pod, Zeroable)]
pub struct GpuFrameStats {
    pub sum_mag: f32,
    pub weighted_freq: f32,
    pub sum_log_mag: f32,
    pub sum_energy: f32,
    pub band_sub: f32,
    pub band_low: f32,
    pub band_mid: f32,
    pub band_presence: f32,
    pub band_air: f32,
    pub fatigue_energy: f32,
    pub screech_ratio_db: f32,
    pub harmonic_peak_energy: f32,
    pub rolloff_freq: f32,
    pub slope_val: f32,
    pub onset_energy: f32,
    pub sensory_roughness: f32,
    pub chroma: [f32; 12],
}

pub struct GpuEvaluator {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    adapter_name: String,
    backend_name: String,
}

impl GpuEvaluator {
    /// Attempt to initialize a Metal / Vulkan / DX12 compute device.
    pub fn try_new() -> Result<Self, GpuError> {
        pollster::block_on(Self::init_async())
    }

    async fn init_async() -> Result<Self, GpuError> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or(GpuError::NoAdapter)?;

        let info = adapter.get_info();
        let limits = adapter.limits();
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("afterglow-gpu-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: limits,
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .map_err(|e| GpuError::Device(e.to_string()))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("batch_stft_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("batch_stft.wgsl").into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("batch_stft_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("batch_stft_pl"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("batch_stft_pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Ok(Self {
            device,
            queue,
            pipeline,
            bind_group_layout,
            adapter_name: info.name,
            backend_name: format!("{:?}", info.backend),
        })
    }

    pub fn adapter_info(&self) -> String {
        format!("{} ({})", self.adapter_name, self.backend_name)
    }

    /// Run batched 512-pt STFT + spectral feature + chroma + screech analysis on GPU.
    /// `packed_mono` contains `num_candidates * samples_per_cand` contiguous mono f32 samples.
    pub fn evaluate_batch_stft(
        &self,
        packed_mono: &[f32],
        num_candidates: usize,
        samples_per_cand: usize,
        hop_size: usize,
        sample_rate: u32,
    ) -> Result<(usize, Vec<GpuFrameStats>), GpuError> {
        if num_candidates == 0 || samples_per_cand < GPU_FFT_SIZE {
            return Err(GpuError::EmptyBatch);
        }
        let frames_per_cand = (samples_per_cand - GPU_FFT_SIZE) / hop_size + 1;
        // Chunk by candidate count so we stay comfortably inside max buffer / dispatch limits (65535).
        let max_cands_per_chunk = 256usize.min(num_candidates);
        let mut all_stats = Vec::with_capacity(num_candidates * frames_per_cand);

        let mut offset_cand = 0usize;
        while offset_cand < num_candidates {
            let batch_cands = (num_candidates - offset_cand).min(max_cands_per_chunk);
            let start_sample = offset_cand * samples_per_cand;
            let end_sample = start_sample + batch_cands * samples_per_cand;
            let slice = &packed_mono[start_sample..end_sample];

            let params = ShaderParams {
                num_candidates: batch_cands as u32,
                samples_per_cand: samples_per_cand as u32,
                frames_per_cand: frames_per_cand as u32,
                hop_size: hop_size as u32,
                sample_rate: sample_rate as f32,
                _pad0: 0,
                _pad1: 0,
                _pad2: 0,
            };

            let param_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("params_buf"),
                    contents: bytemuck::bytes_of(&params),
                    usage: wgpu::BufferUsages::UNIFORM,
                });

            let audio_buf = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("audio_mono_buf"),
                    contents: bytemuck::cast_slice(slice),
                    usage: wgpu::BufferUsages::STORAGE,
                });

            let out_elems = batch_cands * frames_per_cand;
            let out_bytes = (out_elems * std::mem::size_of::<GpuFrameStats>()) as u64;

            let output_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("frame_stats_buf"),
                size: out_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });

            let readback_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("frame_stats_readback"),
                size: out_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("batch_stft_bg"),
                layout: &self.bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: param_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: audio_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: output_buf.as_entire_binding(),
                    },
                ],
            });

            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("batch_stft_encoder"),
                });
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("batch_stft_pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.pipeline);
                cpass.set_bind_group(0, &bind_group, &[]);
                cpass.dispatch_workgroups(frames_per_cand as u32, batch_cands as u32, 1);
            }
            encoder.copy_buffer_to_buffer(&output_buf, 0, &readback_buf, 0, out_bytes);
            self.queue.submit(Some(encoder.finish()));

            let slice_view = readback_buf.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice_view.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            self.device.poll(wgpu::Maintain::Wait);
            rx.recv()
                .map_err(|_| GpuError::BufferMap)?
                .map_err(|_| GpuError::BufferMap)?;

            {
                let mapped = slice_view.get_mapped_range();
                let stats: &[GpuFrameStats] = bytemuck::cast_slice(&mapped);
                all_stats.extend_from_slice(stats);
            }
            readback_buf.unmap();
            offset_cand += batch_cands;
        }

        Ok((frames_per_cand, all_stats))
    }
}
