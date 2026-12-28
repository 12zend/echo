//! Fast working view: a small rasterizer into an off-screen texture. It shows shape, place and
//! base colour. Light and materials are only right in the rendered view.

use std::collections::HashMap;
use std::sync::Arc;

use eframe::egui_wgpu::RenderState;
use eframe::wgpu::{self, util::DeviceExt};
use glam::{DAffine3, DMat3, DVec3, Mat4, Vec3};

use crate::doc::{
    BaseColor, Camera, Document, EmissionColor, ImageData, LampShape, MeshData, ObjectKind,
};
use crate::render::build::lamp_mesh;

const COLOR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const SAMPLES: u32 = 4;
const SLOT: u64 = 256;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Vertex {
    p: [f32; 3],
    n: [f32; 3],
    uv: [f32; 2],
    color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Draw {
    clip: [[f32; 4]; 4],
    normal: [[f32; 4]; 3],
    model: [[f32; 4]; 3],
    color: [f32; 4],
    info: [f32; 4],
    uv: [[f32; 4]; 2],
}

const _: () = assert!(size_of::<Draw>() == 224);

struct Buffer {
    vertices: wgpu::Buffer,
    count: u32,
    /// Keeps the address used as the key alive.
    _data: Arc<MeshData>,
}

struct Target {
    size: [u32; 2],
    color: wgpu::TextureView,
    resolve: wgpu::TextureView,
    depth: wgpu::TextureView,
    id: egui::TextureId,
}

/// The rasterizer.
pub struct Raster {
    mesh_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    draw_layout: wgpu::BindGroupLayout,
    image_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    white: wgpu::BindGroup,
    meshes: HashMap<usize, Buffer>,
    lamps: HashMap<[u64; 3], Arc<MeshData>>,
    images: HashMap<usize, (Arc<Vec<u8>>, wgpu::BindGroup)>,
    target: Option<Target>,
}

use eframe::egui;

/// Clip matrix (reversed depth, infinite far plane) of a camera at the origin.
pub fn projection(c: &Camera, aspect: f64, near: f64) -> Mat4 {
    let f = c.focal_mm * 1e-3;
    let s = c.focus_distance();
    // The thin lens moves away from the sensor when focused close.
    let v = f * s / (s - f);
    let half_w = c.sensor_mm * 0.5e-3 / v;
    let half_h = half_w / aspect;
    let a = c.axes();
    let view = glam::DMat3::from_cols(a.x_axis, a.y_axis, -a.z_axis).transpose();
    let p = Mat4::from_cols_array(&[
        (1.0 / half_w) as f32,
        0.0,
        0.0,
        0.0,
        0.0,
        (1.0 / half_h) as f32,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        -1.0,
        0.0,
        0.0,
        near as f32,
        0.0,
    ]);
    p * Mat4::from_mat3(view.as_mat3())
}

fn vertices(m: &MeshData) -> Vec<Vertex> {
    m.triangles
        .iter()
        .enumerate()
        .flat_map(|(i, t)| {
            let [a, b, c] = t.map(|k| Vec3::from(m.positions[k as usize]));
            let flat = (b - a).cross(c - a).normalize_or_zero();
            std::array::from_fn::<_, 3, _>(|k| Vertex {
                p: m.positions[t[k] as usize],
                n: m.normals.as_ref().map_or(flat.into(), |n| n[i][k]),
                uv: m.uvs.as_ref().map_or([0.0; 2], |u| u[i][k]),
                color: m.colors.as_ref().map_or([1.0; 4], |c| c[i][k]),
            })
        })
        .collect()
}

impl Raster {
    /// Creates the pipelines.
    pub fn new(rs: &RenderState) -> Self {
        let device = &rs.device;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("viewport"),
            source: wgpu::ShaderSource::Wgsl(include_str!("viewport.wgsl").into()),
        });
        let draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let image_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&draw_layout), Some(&image_layout)],
            immediate_size: 0,
        });
        let pipeline = |topology, blend, write| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("viewport"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[Some(wgpu::VertexBufferLayout {
                        array_stride: size_of::<Vertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![
                            0 => Float32x3, 1 => Float32x3, 2 => Float32x2, 3 => Float32x4
                        ],
                    })],
                },
                primitive: wgpu::PrimitiveState {
                    topology,
                    ..wgpu::PrimitiveState::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH,
                    depth_write_enabled: Some(write),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: SAMPLES,
                    ..wgpu::MultisampleState::default()
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: COLOR,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..wgpu::SamplerDescriptor::default()
        });
        let white = image_group(rs, &image_layout, &sampler, 1, 1, &[255; 4]);
        Self {
            mesh_pipeline: pipeline(wgpu::PrimitiveTopology::TriangleList, None, true),
            line_pipeline: pipeline(
                wgpu::PrimitiveTopology::LineList,
                Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                false,
            ),
            draw_layout,
            image_layout,
            sampler,
            white,
            meshes: HashMap::new(),
            lamps: HashMap::new(),
            images: HashMap::new(),
            target: None,
        }
    }

    fn resize(&mut self, rs: &RenderState, size: [u32; 2]) {
        if self.target.as_ref().is_some_and(|t| t.size == size) {
            return;
        }
        let make = |format, samples, usage| {
            rs.device
                .create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d {
                        width: size[0],
                        height: size[1],
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: samples,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: usage | wgpu::TextureUsages::RENDER_ATTACHMENT,
                    view_formats: &[],
                })
                .create_view(&wgpu::TextureViewDescriptor::default())
        };
        let resolve = make(COLOR, 1, wgpu::TextureUsages::TEXTURE_BINDING);
        let mut renderer = rs.renderer.write();
        let filter = wgpu::FilterMode::Linear;
        let id = match &self.target {
            Some(t) => {
                renderer.update_egui_texture_from_wgpu_texture(&rs.device, &resolve, filter, t.id);
                t.id
            }
            None => renderer.register_native_texture(&rs.device, &resolve, filter),
        };
        self.target = Some(Target {
            size,
            color: make(COLOR, SAMPLES, wgpu::TextureUsages::empty()),
            depth: make(DEPTH, SAMPLES, wgpu::TextureUsages::empty()),
            resolve,
            id,
        });
    }

    fn upload(&mut self, rs: &RenderState, m: &Arc<MeshData>) {
        self.meshes
            .entry(Arc::as_ptr(m) as usize)
            .or_insert_with(|| {
                let v = vertices(m);
                Buffer {
                    vertices: rs
                        .device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: None,
                            contents: bytemuck::cast_slice(&v),
                            usage: wgpu::BufferUsages::VERTEX,
                        }),
                    count: v.len() as u32,
                    _data: m.clone(),
                }
            });
    }

    fn image(&mut self, rs: &RenderState, i: &ImageData) -> usize {
        let key = Arc::as_ptr(&i.encoded) as usize;
        self.images.entry(key).or_insert_with(|| {
            let img = image::load_from_memory(&i.encoded)
                .map(|d| d.thumbnail(1024, 1024).to_rgba8())
                .unwrap_or_else(|_| image::RgbaImage::from_pixel(1, 1, image::Rgba([128; 4])));
            let (w, h) = img.dimensions();
            (
                i.encoded.clone(),
                image_group(rs, &self.image_layout, &self.sampler, w, h, &img),
            )
        });
        key
    }

    /// Draws the document and returns the texture to show.
    pub fn draw(
        &mut self,
        rs: &RenderState,
        doc: &Document,
        camera: &Camera,
        size: [u32; 2],
        selected: Option<u64>,
    ) -> egui::TextureId {
        let size = size.map(|s| s.clamp(1, 8192));
        self.resize(rs, size);
        let distance = camera.eye.distance(camera.target).max(1e-3);
        let clip = projection(
            camera,
            f64::from(size[0]) / f64::from(size[1]),
            distance * 1e-3,
        );

        // Mesh key, image key and uniforms of each draw.
        let mut list: Vec<(usize, Option<usize>, Draw)> = Vec::new();
        for o in doc.objects.iter().filter(|o| o.visible) {
            let at = o.transform.affine();
            let hot = f32::from(u8::from(selected == Some(o.id)));
            match &o.kind {
                ObjectKind::Model(parts) => {
                    for p in parts {
                        let mesh = &doc.meshes[p.mesh];
                        if mesh.triangles.is_empty() {
                            continue;
                        }
                        self.upload(rs, mesh);
                        let m = &doc.materials[p.material];
                        let mut uv = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]];
                        let mut image = None;
                        let color = match &m.base {
                            BaseColor::Rgb { color: c, texture } => {
                                if let Some(t) = texture {
                                    image = Some(self.image(rs, &doc.images[t.image]));
                                    uv = t.transform.map(|r| [r[0], r[1], r[2], 0.0]);
                                }
                                *c
                            }
                            BaseColor::Measured(id) => measured_color(id),
                        };
                        let kind = if m.emission.is_some() { 2.0 } else { 0.0 };
                        // Glass is drawn as a pale solid, so that it can be seen and picked.
                        let metal = if m.metallic.texture.is_some() {
                            0.3
                        } else {
                            m.metallic.value
                        };
                        let info = [metal, m.roughness.value, kind, hot];
                        let color = [color[0], color[1], color[2], m.opacity.value.max(0.4)];
                        let mut d = uniforms(clip, at, camera.eye, color, info);
                        d.uv = uv;
                        list.push((Arc::as_ptr(mesh) as usize, image, d));
                    }
                }
                ObjectKind::Lamp(l) => {
                    let key = match l.shape {
                        LampShape::Panel([a, b]) => [0, a.to_bits(), b.to_bits()],
                        LampShape::Ball(r) => [1, r.to_bits(), 0],
                    };
                    let mesh = self
                        .lamps
                        .entry(key)
                        .or_insert_with(|| Arc::new(lamp_mesh(l.shape)))
                        .clone();
                    self.upload(rs, &mesh);
                    let [r, g, b] = match l.color {
                        EmissionColor::Rgb(c) => c,
                        EmissionColor::Blackbody(_) => [1.0, 0.9, 0.7],
                    };
                    let d = uniforms(clip, at, camera.eye, [r, g, b, 1.0], [0.0, 1.0, 2.0, hot]);
                    list.push((Arc::as_ptr(&mesh) as usize, None, d));
                }
                ObjectKind::Phenomenon(u) => {
                    let place = crate::phenomena::placement(&o.transform);
                    let done = crate::phenomena::peek(
                        o.id,
                        u,
                        doc.air().as_ref(),
                        &place,
                        &doc.world.changes,
                    );
                    // Still being computed, or impossible: nothing to draw. The list says which.
                    let Some(Ok(b)) = done else { continue };
                    let at = DAffine3::from_scale_rotation_translation(
                        glam::DVec3::splat(place.scale),
                        o.transform.rotation(),
                        o.transform.position,
                    );
                    for p in b.pieces.iter().filter(|p| !p.mesh.triangles.is_empty()) {
                        self.upload(rs, &p.mesh);
                        let [r, g, b] = p.color;
                        let kind = if p.shines { 2.0 } else { 0.0 };
                        let color = if p.shines {
                            [1.0, 0.75, 0.4, 1.0]
                        } else {
                            [r, g, b, 1.0]
                        };
                        let info = [f32::from(u8::from(p.metal)), 0.6, kind, hot];
                        list.push((
                            Arc::as_ptr(&p.mesh) as usize,
                            None,
                            uniforms(clip, at, camera.eye, color, info),
                        ));
                    }
                }
            }
        }
        // Forget what left the document (undo may bring it back: it is uploaded again).
        let live: std::collections::HashSet<usize> = list.iter().map(|l| l.0).collect();
        self.meshes.retain(|k, _| live.contains(k));
        if self.lamps.len() > 64 {
            self.lamps.clear();
        }

        let (grid, fade) = grid(camera, distance);
        let mut data = vec![0u8; (list.len() + 1) * SLOT as usize];
        let line = uniforms(
            clip,
            DAffine3::IDENTITY,
            camera.eye,
            [1.0; 4],
            [fade, 0.0, 1.0, 0.0],
        );
        for (i, d) in list.iter().map(|l| &l.2).chain([&line]).enumerate() {
            let at = i * SLOT as usize;
            data[at..at + size_of::<Draw>()].copy_from_slice(bytemuck::bytes_of(d));
        }
        let uniform = rs
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: &data,
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let group = rs.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.draw_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &uniform,
                    offset: 0,
                    size: std::num::NonZeroU64::new(size_of::<Draw>() as u64),
                }),
            }],
        });
        let grid_buffer = rs
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&grid),
                usage: wgpu::BufferUsages::VERTEX,
            });
        let Some(target) = &self.target else {
            return egui::TextureId::default();
        };
        let mut encoder = rs
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("viewport"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.color,
                    depth_slice: None,
                    resolve_target: Some(&target.resolve),
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.165,
                            g: 0.172,
                            b: 0.184,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Discard,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &target.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                ..wgpu::RenderPassDescriptor::default()
            });
            pass.set_pipeline(&self.mesh_pipeline);
            for (i, (mesh, image, _)) in list.iter().enumerate() {
                let b = &self.meshes[mesh];
                pass.set_bind_group(0, &group, &[(i as u64 * SLOT) as u32]);
                let image = image.map_or(&self.white, |k| &self.images[&k].1);
                pass.set_bind_group(1, image, &[]);
                pass.set_vertex_buffer(0, b.vertices.slice(..));
                pass.draw(0..b.count, 0..1);
            }
            pass.set_pipeline(&self.line_pipeline);
            pass.set_bind_group(0, &group, &[(list.len() as u64 * SLOT) as u32]);
            pass.set_bind_group(1, &self.white, &[]);
            pass.set_vertex_buffer(0, grid_buffer.slice(..));
            pass.draw(0..grid.len() as u32, 0..1);
        }
        rs.queue.submit([encoder.finish()]);
        target.id
    }
}

fn measured_color(id: &str) -> [f32; 3] {
    use echo_core::units::Length;
    let Ok(s) = crate::library::surface(id) else {
        return [0.6; 3];
    };
    // Mid-band reflectances: enough for a working view.
    [610e-9, 550e-9, 465e-9].map(|l| s.eval(Length::new(l)) as f32)
}

fn uniforms(clip: Mat4, at: DAffine3, eye: DVec3, color: [f32; 4], info: [f32; 4]) -> Draw {
    // Everything relative to the eye, so that `f32` is enough far from the origin.
    let t = at.translation - eye;
    let m = Mat4::from_cols(
        at.matrix3.x_axis.as_vec3().extend(0.0),
        at.matrix3.y_axis.as_vec3().extend(0.0),
        at.matrix3.z_axis.as_vec3().extend(0.0),
        t.as_vec3().extend(1.0),
    );
    let n: DMat3 = at.matrix3.inverse().transpose();
    let r = m.transpose();
    Draw {
        clip: (clip * m).to_cols_array_2d(),
        normal: [n.x_axis, n.y_axis, n.z_axis].map(|c| c.as_vec3().extend(0.0).into()),
        model: [r.x_axis.into(), r.y_axis.into(), r.z_axis.into()],
        color,
        info,
        uv: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
    }
}

/// Ground grid around the target with a step of a power of ten, and its fade per m².
fn grid(c: &Camera, distance: f64) -> (Vec<Vertex>, f32) {
    let step = 10f64.powf(distance.log10().round() - 1.0);
    const N: i32 = 60;
    let center = (c.target / step / 10.0).round() * step * 10.0;
    let half = f64::from(N) * step;
    let mut out = Vec::new();
    for i in -N..=N {
        let k = f64::from(i) * step;
        for axis in 0..2 {
            let at = if axis == 0 {
                center.z + k
            } else {
                center.x + k
            };
            let main = at.abs() < step * 1e-6;
            let color = match (main, axis) {
                (true, 0) => [0.85, 0.30, 0.30, 0.9],
                (true, _) => [0.30, 0.50, 0.90, 0.9],
                (false, _) if i % 10 == 0 => [0.75, 0.75, 0.78, 0.35],
                _ => [0.75, 0.75, 0.78, 0.14],
            };
            // Cut into pieces: the fade is evaluated along the line.
            let point = |s: f64| {
                let p = if axis == 0 {
                    [(center.x + s * half) as f32, 0.0, at as f32]
                } else {
                    [at as f32, 0.0, (center.z + s * half) as f32]
                };
                Vertex {
                    p,
                    n: [0.0; 3],
                    uv: [0.0; 2],
                    color,
                }
            };
            out.extend([point(-1.0), point(1.0)]);
        }
    }
    (out, (1.0 / (half * half * 0.12)) as f32)
}

fn image_group(
    rs: &RenderState,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    w: u32,
    h: u32,
    rgba: &[u8],
) -> wgpu::BindGroup {
    let texture = rs.device.create_texture_with_data(
        &rs.queue,
        &wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        rgba,
    );
    rs.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(
                    &texture.create_view(&wgpu::TextureViewDescriptor::default()),
                ),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}
