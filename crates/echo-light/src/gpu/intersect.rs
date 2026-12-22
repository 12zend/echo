//! GPU nearest-hit intersection of rays with spheres, planes and triangles.
//!
//! The kernel (`intersect.wgsl`) runs in f32 and mirrors the CPU f64 reference
//! in `geometry::Shape`. To limit rounding, every coordinate is sent relative to
//! a frame origin chosen in f64 on the CPU: the origin of the first ray, which is
//! the camera for a camera batch. Positions far from the world origin then keep
//! the same absolute error as positions near it (docs/05_performance.md §5).
//!
//! Terms: PH-30-037, PH-08-002

use std::sync::mpsc;

use echo_core::math::Vec3;

use super::{GpuContext, WORKGROUP_SIZE};
use crate::geometry::{Ray, Shape};

/// Object index reported for a ray that hits nothing.
pub const NO_HIT: u32 = u32::MAX;

/// Rays per submission. Keeps each storage buffer far below the default binding limit.
const MAX_RAYS_PER_SUBMIT: usize = 1 << 20;
/// Largest shape count whose index is exact in the f32 output slot.
const MAX_SHAPES: usize = 1 << 24;
/// Words (`f32`) per ray in the input buffer: origin/t_min, dir/t_max.
const RAY_WORDS: usize = 8;
/// Words (`f32`) per shape in the input buffer: three geometry slots and a kind.
const SHAPE_WORDS: usize = 16;
/// Words (`f32`) per hit in the output buffer: normal/t, then object index.
const HIT_WORDS: usize = 8;

/// Nearest hit reported by the GPU.
///
/// `t` is the ray parameter in metres along the unit direction. `normal` is the
/// geometric normal, using the same convention as the CPU `Hit::normal`.
/// `object` is the index of the shape in the input slice, or [`NO_HIT`].
///
/// Terms: PH-30-037
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuHit {
    /// Ray parameter of the hit in metres (meaningless when there is no hit).
    pub t: f32,
    /// Unit normal, outward (meaningless when there is no hit).
    pub normal: [f32; 3],
    /// Index of the nearest shape, or [`NO_HIT`].
    pub object: u32,
}

impl GpuHit {
    /// `true` when the ray hit a shape.
    ///
    /// Terms: PH-30-037
    pub fn is_hit(&self) -> bool {
        self.object != NO_HIT
    }
}

impl GpuContext {
    /// Nearest hit of every ray against every shape. Output `i` corresponds to `rays[i]`.
    ///
    /// The frame origin is `rays[0].origin`, so for a camera batch the coordinates are
    /// camera-relative. Rays from very different origins lose precision, because the
    /// shared frame is then far from some of them. Use
    /// [`GpuContext::intersect_batch_in_frame`] to choose the frame explicitly.
    ///
    /// Terms: PH-30-037
    pub fn intersect_batch(&self, rays: &[Ray], shapes: &[Shape]) -> Vec<GpuHit> {
        let frame = rays.first().map_or(Vec3::zero(), |r| r.origin);
        self.intersect_batch_in_frame(frame, rays, shapes)
    }

    /// As [`GpuContext::intersect_batch`], with coordinates taken relative to `frame` (metres).
    ///
    /// # Panics
    ///
    /// Panics if a shape is a cylinder, an annulus or a torus. The kernel has no code for them
    /// yet, so those shapes are CPU-only (T-0069).
    ///
    /// Terms: PH-30-037
    pub fn intersect_batch_in_frame(
        &self,
        frame: Vec3<f64>,
        rays: &[Ray],
        shapes: &[Shape],
    ) -> Vec<GpuHit> {
        assert!(
            shapes.iter().all(gpu_supports),
            "GPU intersection supports only sphere, plane and triangle; \
             cylinder, annulus and torus are CPU-only (T-0069)"
        );
        assert!(
            shapes.len() <= MAX_SHAPES,
            "too many shapes for the GPU object index"
        );
        if rays.is_empty() {
            return Vec::new();
        }
        if shapes.is_empty() {
            return vec![
                GpuHit {
                    t: 0.0,
                    normal: [0.0; 3],
                    object: NO_HIT,
                };
                rays.len()
            ];
        }
        let shape_words = encode_shapes(frame, shapes);
        let mut out = Vec::with_capacity(rays.len());
        for chunk in rays.chunks(MAX_RAYS_PER_SUBMIT) {
            out.extend(self.run_intersect(frame, chunk, shapes.len(), &shape_words));
        }
        out
    }

    fn run_intersect(
        &self,
        frame: Vec3<f64>,
        rays: &[Ray],
        shape_count: usize,
        shape_words: &[f32],
    ) -> Vec<GpuHit> {
        let n = rays.len();
        let dev = &self.device;
        let ray_words = encode_rays(frame, rays);
        let ray_bytes = std::mem::size_of_val(ray_words.as_slice()) as u64;
        let shape_bytes = std::mem::size_of_val(shape_words) as u64;
        let hit_bytes = (n * HIT_WORDS * std::mem::size_of::<f32>()) as u64;

        let params: [u32; 4] = [n as u32, shape_count as u32, 0, 0];
        let params_buf = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("intersect params"),
            size: std::mem::size_of_val(&params) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&params_buf, 0, bytemuck::cast_slice(&[params]));

        let ray_buf = storage_buffer(dev, "intersect rays", ray_bytes, false);
        self.queue
            .write_buffer(&ray_buf, 0, bytemuck::cast_slice(&ray_words));

        let shape_buf = storage_buffer(dev, "intersect shapes", shape_bytes, false);
        self.queue
            .write_buffer(&shape_buf, 0, bytemuck::cast_slice(shape_words));

        let hit_buf = storage_buffer(dev, "intersect hits", hit_bytes, true);
        let readback = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("intersect readback"),
            size: hit_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let layout = self.intersect_pipeline.get_bind_group_layout(0);
        let bind_group = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("intersect bind group"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: ray_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: shape_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: hit_buf.as_entire_binding(),
                },
            ],
        });

        let groups = (n as u32).div_ceil(WORKGROUP_SIZE);
        let mut encoder = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("intersect encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("intersect pass"),
                ..Default::default()
            });
            pass.set_pipeline(&self.intersect_pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&hit_buf, 0, &readback, 0, hit_bytes);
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
        let words: &[f32] = bytemuck::cast_slice(&data);
        let result = words
            .chunks_exact(HIT_WORDS)
            .map(|h| {
                let object = if h[4] < 0.0 { NO_HIT } else { h[4] as u32 };
                GpuHit {
                    t: h[3],
                    normal: [h[0], h[1], h[2]],
                    object,
                }
            })
            .collect();
        drop(data);
        readback.unmap();
        result
    }
}

/// `true` for the shape kinds the WGSL kernel implements.
fn gpu_supports(shape: &Shape) -> bool {
    matches!(
        shape,
        Shape::Sphere(_) | Shape::Plane(_) | Shape::Triangle(_)
    )
}

fn storage_buffer(dev: &wgpu::Device, label: &str, size: u64, writable: bool) -> wgpu::Buffer {
    let mut usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
    if writable {
        usage |= wgpu::BufferUsages::COPY_SRC;
    }
    dev.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

/// Converts a metre value of the f64 reference to the f32 used on the GPU, relative to `frame`.
fn rel(p: Vec3<f64>, frame: Vec3<f64>) -> [f32; 3] {
    let r = p - frame;
    [r.x as f32, r.y as f32, r.z as f32]
}

/// `t` values may be `+inf` on the CPU. The kernel uses the largest finite f32 instead.
fn finite_f32(t: f64) -> f32 {
    if t.is_finite() { t as f32 } else { f32::MAX }
}

fn encode_rays(frame: Vec3<f64>, rays: &[Ray]) -> Vec<f32> {
    let mut words = Vec::with_capacity(rays.len() * RAY_WORDS);
    for r in rays {
        let o = rel(r.origin, frame);
        let d = [r.dir.x as f32, r.dir.y as f32, r.dir.z as f32];
        words.extend_from_slice(&[o[0], o[1], o[2], finite_f32(r.t_min)]);
        words.extend_from_slice(&[d[0], d[1], d[2], finite_f32(r.t_max)]);
    }
    words
}

fn encode_shapes(frame: Vec3<f64>, shapes: &[Shape]) -> Vec<f32> {
    let mut words = Vec::with_capacity(shapes.len() * SHAPE_WORDS);
    for s in shapes {
        // Four vec4 slots per shape: geometry 0..2 (the w component is the scalar
        // when there is one) and the kind in slot 3.x.
        let (slots, kind): ([[f32; 4]; 3], f32) = match *s {
            Shape::Sphere(x) => {
                let c = rel(x.center, frame);
                (
                    [[c[0], c[1], c[2], x.radius as f32], [0.0; 4], [0.0; 4]],
                    0.0,
                )
            }
            Shape::Plane(x) => {
                let p = rel(x.point, frame);
                let n = [x.normal.x as f32, x.normal.y as f32, x.normal.z as f32];
                (
                    [[p[0], p[1], p[2], 0.0], [n[0], n[1], n[2], 0.0], [0.0; 4]],
                    1.0,
                )
            }
            Shape::Cylinder(_) | Shape::Annulus(_) | Shape::Torus(_) => {
                unreachable!("unsupported shapes are rejected by intersect_batch_in_frame")
            }
            Shape::Triangle(x) => {
                let [a, b, c] = x.v.map(|v| rel(v, frame));
                (
                    [
                        [a[0], a[1], a[2], 0.0],
                        [b[0], b[1], b[2], 0.0],
                        [c[0], c[1], c[2], 0.0],
                    ],
                    2.0,
                )
            }
        };
        for slot in slots {
            words.extend_from_slice(&slot);
        }
        words.extend_from_slice(&[kind, 0.0, 0.0, 0.0]);
    }
    words
}
