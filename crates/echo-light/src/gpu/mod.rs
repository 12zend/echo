//! GPU (wgpu/WGSL) fast implementations. The CPU reference lives in
//! `echo_core`; every kernel here must match it bit for bit (AGENTS.md §1-7).
//!
//! Terms: PH-30-037

mod intersect;

pub use intersect::{GpuHit, NO_HIT};

use std::sync::mpsc;

/// Counters per submission. Keeps each storage buffer at 64 MiB, below the
/// default `max_storage_buffer_binding_size` (128 MiB). Also keeps the
/// dispatch within the 65535-workgroup-per-dimension limit.
const MAX_COUNTERS_PER_SUBMIT: usize = 1 << 22;
const WORKGROUP_SIZE: u32 = 256;

/// A wgpu device with the compiled Philox compute pipeline.
///
/// Terms: PH-30-037
pub struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    intersect_pipeline: wgpu::ComputePipeline,
}

impl GpuContext {
    /// Initializes a headless wgpu device. Returns `None` (after printing the
    /// reason to stderr) when no adapter or device is available.
    ///
    /// Terms: PH-30-037
    pub fn new() -> Option<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter =
            match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })) {
                Ok(adapter) => adapter,
                Err(e) => {
                    eprintln!("echo-light gpu: no adapter: {e}");
                    return None;
                }
            };
        let (device, queue) =
            match pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("echo-light"),
                ..Default::default()
            })) {
                Ok(pair) => pair,
                Err(e) => {
                    eprintln!("echo-light gpu: no device: {e}");
                    return None;
                }
            };
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("philox4x32_10"),
            source: wgpu::ShaderSource::Wgsl(include_str!("philox.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("philox4x32_10"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let intersect_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("intersect"),
            source: wgpu::ShaderSource::Wgsl(include_str!("intersect.wgsl").into()),
        });
        let intersect_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("intersect"),
            layout: None,
            module: &intersect_module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Some(Self {
            device,
            queue,
            pipeline,
            intersect_pipeline,
        })
    }

    /// Evaluates Philox4x32-10 for every counter with the given key.
    /// Output `i` equals `echo_core::rng::philox4x32_10(counters[i], key)`.
    ///
    /// Panics if the GPU fails to run the kernel or read the result back.
    ///
    /// Terms: PH-30-037
    pub fn philox_batch(&self, counters: &[[u32; 4]], key: [u32; 2]) -> Vec<[u32; 4]> {
        let mut out = Vec::with_capacity(counters.len());
        for chunk in counters.chunks(MAX_COUNTERS_PER_SUBMIT) {
            out.extend(self.run_chunk(chunk, key));
        }
        out
    }

    fn run_chunk(&self, counters: &[[u32; 4]], key: [u32; 2]) -> Vec<[u32; 4]> {
        let n = counters.len();
        if n == 0 {
            return Vec::new();
        }
        let bytes = std::mem::size_of_val(counters) as u64;
        let dev = &self.device;

        // Uniform block; words are [key0, key1, count, pad] to match `Params`
        // in `philox.wgsl` (vec2<u32>, u32, u32).
        let params_buf = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("philox params"),
            size: std::mem::size_of::<[u32; 4]>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let params: [u32; 4] = [key[0], key[1], n as u32, 0];
        self.queue
            .write_buffer(&params_buf, 0, bytemuck::cast_slice(&[params]));

        let in_buf = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("philox counters"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&in_buf, 0, bytemuck::cast_slice(counters));

        let out_buf = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("philox outputs"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("philox readback"),
            size: bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let layout = self.pipeline.get_bind_group_layout(0);
        let bind_group = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("philox bind group"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: in_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        let groups = (n as u32).div_ceil(WORKGROUP_SIZE);
        let mut encoder = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("philox encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("philox pass"),
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&out_buf, 0, &readback, 0, bytes);
        self.queue.submit(Some(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        dev.poll(wgpu::PollType::wait_indefinitely())
            .expect("gpu poll failed");
        rx.recv()
            .expect("map callback dropped")
            .expect("buffer map failed");
        let data = slice.get_mapped_range().expect("mapped range unavailable");
        let result: Vec<[u32; 4]> = bytemuck::pod_collect_to_vec(&data);
        drop(data);
        readback.unmap();
        result
    }
}
