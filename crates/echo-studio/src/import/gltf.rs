//! glTF 2.0 / GLB. Node transforms and the rest pose of skins are baked, so the result is one
//! still model in metres with `y` up (glTF's own units).

use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::sync::Arc;

use base64::Engine;
use glam::{DAffine3, DMat3, DMat4, DVec3, Vec3};
use gltf::material::AlphaMode;
use gltf::mesh::Mode;
use gltf::texture::WrappingMode;

use super::mtl::{emission_note, ior_of_f0, metal_note, normal_note};
use super::{FileCamera, Imported};
use crate::doc::{
    BaseColor, ClearKind, ColorSpace, EmissionColor, EmissionSpec, ImageData, Interior, Lamp,
    LampShape, Material, MeshData, NoteLevel, Part, Scalar, TexUse, Transform, WrapMode,
};

/// Radius given to a punctual light, which has none in the file, m.
const LAMP_RADIUS: f64 = 0.05;

struct Context<'a> {
    doc: &'a gltf::Document,
    buffers: Vec<gltf::buffer::Data>,
    /// Image index in the file to index in the output.
    images: Vec<Result<usize, String>>,
    globals: HashMap<usize, DMat4>,
    materials: HashMap<Option<usize>, usize>,
    out: Imported,
}

/// Loads a `.gltf` or `.glb` file.
pub fn load(path: &Path) -> Result<Imported, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let base = path.parent();
    // Unknown required extensions are checked below with a readable message.
    let gltf::Gltf { document, blob } = gltf::Gltf::from_slice_without_validation(&bytes)
        .map_err(|e| format!("glTF として読めない: {e}"))?;
    for e in document.extensions_required() {
        let why = match e {
            "KHR_draco_mesh_compression"
            | "EXT_meshopt_compression"
            | "KHR_meshopt_compression" => "圧縮された形状",
            "KHR_texture_basisu" => "KTX2 圧縮テクスチャ",
            _ => continue,
        };
        return Err(format!(
            "{why} ({e}) には未対応です。圧縮なしで書き出し直してください"
        ));
    }
    let buffers = gltf::import_buffers(&document, base, blob)
        .map_err(|e| format!("バッファを読めない: {e}"))?;
    let mut c = Context {
        doc: &document,
        buffers,
        images: Vec::new(),
        globals: HashMap::new(),
        materials: HashMap::new(),
        out: Imported::default(),
    };
    c.read_images(base);
    let scene = document
        .default_scene()
        .or_else(|| document.scenes().next())
        .ok_or("シーンがない")?;
    let mut stack: Vec<(gltf::Node, DMat4)> = scene.nodes().map(|n| (n, DMat4::IDENTITY)).collect();
    let mut order = Vec::new();
    while let Some((node, parent)) = stack.pop() {
        if c.globals.contains_key(&node.index()) {
            return Err("ノードの親子関係が循環している".into());
        }
        let local = glam::Mat4::from_cols_array_2d(&node.transform().matrix()).as_dmat4();
        let global = parent * local;
        c.globals.insert(node.index(), global);
        stack.extend(node.children().map(|n| (n, global)));
        order.push(node);
    }
    order.sort_by_key(gltf::Node::index);
    for node in order {
        c.node(&node)?;
    }
    if document.animations().next().is_some() {
        c.out.note(
            NoteLevel::Dropped,
            "アニメーションは使わない（初期姿勢の静止モデルとして読む）",
        );
    }
    Ok(c.out)
}

impl Context<'_> {
    fn read_images(&mut self, base: Option<&Path>) {
        for image in self.doc.images() {
            let label = image
                .name()
                .map_or_else(|| format!("画像 {}", image.index()), str::to_owned);
            let bytes = match image.source() {
                gltf::image::Source::View { view, .. } => {
                    let start = view.offset();
                    self.buffers[view.buffer().index()]
                        .get(start..start + view.length())
                        .map(<[u8]>::to_vec)
                        .ok_or_else(|| "範囲外の参照".to_string())
                }
                gltf::image::Source::Uri { uri, .. } => read_uri(uri, base),
            };
            let loaded = bytes.and_then(|b| {
                crate::render::texture::size(&b)?;
                self.out.images.push(ImageData {
                    name: label.clone(),
                    encoded: Arc::new(b),
                });
                Ok(self.out.images.len() - 1)
            });
            self.images
                .push(loaded.map_err(|e| format!("{label}: {e}")));
        }
    }

    fn node(&mut self, node: &gltf::Node) -> Result<(), String> {
        let global = self.globals[&node.index()];
        if let Some(mesh) = node.mesh() {
            let skin = node.skin().map(|skin| {
                let bind: Vec<DMat4> = skin
                    .reader(|b| Some(&self.buffers[b.index()]))
                    .read_inverse_bind_matrices()
                    .map(|it| {
                        it.map(|m| glam::Mat4::from_cols_array_2d(&m).as_dmat4())
                            .collect()
                    })
                    .unwrap_or_default();
                skin.joints()
                    .enumerate()
                    .map(|(i, j)| {
                        self.globals
                            .get(&j.index())
                            .copied()
                            .unwrap_or(DMat4::IDENTITY)
                            * bind.get(i).copied().unwrap_or(DMat4::IDENTITY)
                    })
                    .collect::<Vec<_>>()
            });
            let name = node
                .name()
                .or(mesh.name())
                .unwrap_or("メッシュ")
                .to_string();
            for p in mesh.primitives() {
                self.primitive(&name, &p, global, skin.as_deref())?;
            }
        }
        if let Some(camera) = node.camera()
            && let gltf::camera::Projection::Perspective(p) = camera.projection()
            && self.out.camera.is_none()
        {
            self.out.camera = Some(FileCamera {
                eye: global.w_axis.truncate(),
                forward: -global.z_axis.truncate().normalize_or(DVec3::Z),
                yfov: f64::from(p.yfov()),
            });
            self.out
                .note(NoteLevel::Converted, "カメラの位置と画角を読み取った");
        }
        if let Some(light) = node.light() {
            self.light(&light, global);
        }
        Ok(())
    }

    fn light(&mut self, light: &gltf::khr_lights_punctual::Light, global: DMat4) {
        use gltf::khr_lights_punctual::Kind;
        let name = light.name().unwrap_or("照明").to_string();
        if matches!(light.kind(), Kind::Directional) {
            self.out.note(
                NoteLevel::Dropped,
                format!("平行光「{name}」は使わない。太陽は場所と時刻で決める"),
            );
            return;
        }
        let c = light.color();
        let k = c[0].max(c[1]).max(c[2]).max(1e-6);
        // Intensity I (cd) of a uniform sphere: I = π r² L and Φ = 4 π² r² L = 4 π I.
        let lumens = 4.0 * std::f64::consts::PI * f64::from(light.intensity() * super::luma(c));
        self.out.lamps.push((
            name.clone(),
            Transform {
                position: global.w_axis.truncate(),
                ..Transform::default()
            },
            Lamp {
                shape: LampShape::Ball(LAMP_RADIUS),
                lumens,
                color: EmissionColor::Rgb(c.map(|x| x / k)),
            },
        ));
        let spot = if matches!(light.kind(), Kind::Spot { .. }) {
            "。スポットの絞りは使わず全方向に光る"
        } else {
            ""
        };
        self.out.note(
            NoteLevel::Assumed,
            format!("照明「{name}」: 大きさのない点は現実にないので半径 5 cm の球にした（{lumens:.0} lm）{spot}"),
        );
    }

    fn primitive(
        &mut self,
        name: &str,
        p: &gltf::Primitive,
        global: DMat4,
        skin: Option<&[DMat4]>,
    ) -> Result<(), String> {
        if !matches!(
            p.mode(),
            Mode::Triangles | Mode::TriangleStrip | Mode::TriangleFan
        ) {
            self.out
                .note(NoteLevel::Dropped, format!("「{name}」の線や点は描かない"));
            return Ok(());
        }
        let buffers = &self.buffers;
        let r = p.reader(|b| Some(&buffers[b.index()]));
        let Some(positions) = r.read_positions() else {
            return Ok(());
        };
        let mut positions: Vec<Vec3> = positions.map(Vec3::from).collect();
        let n = positions.len();
        let mut normals: Option<Vec<Vec3>> = r
            .read_normals()
            .map(|it| it.map(Vec3::from).collect())
            .filter(|v: &Vec<Vec3>| v.len() == n);
        let index: Vec<u32> = match r.read_indices() {
            Some(i) => i.into_u32().collect(),
            None => (0..n as u32).collect(),
        };
        if index.iter().any(|&i| i as usize >= n) {
            return Err(format!("「{name}」の面が存在しない頂点を指している"));
        }
        let mut triangles: Vec<[u32; 3]> = match p.mode() {
            Mode::TriangleStrip => index
                .windows(3)
                .enumerate()
                .map(|(i, w)| {
                    if i % 2 == 0 {
                        [w[0], w[1], w[2]]
                    } else {
                        [w[1], w[0], w[2]]
                    }
                })
                .collect(),
            Mode::TriangleFan => index
                .windows(2)
                .skip(1)
                .map(|w| [index[0], w[0], w[1]])
                .collect(),
            _ => index.as_chunks::<3>().0.to_vec(),
        };
        triangles.retain(|t| t[0] != t[1] && t[1] != t[2] && t[0] != t[2]);

        // Pose.
        let weights = skin.and_then(|joints| {
            let j: Vec<[u16; 4]> = r.read_joints(0)?.into_u16().collect();
            let w: Vec<[f32; 4]> = r.read_weights(0)?.into_f32().collect();
            (j.len() == n && w.len() == n).then_some((joints, j, w))
        });
        let mut mirrored = 0usize;
        for i in 0..n {
            let m = match &weights {
                // The node's own transform does not apply to a skinned mesh.
                Some((joints, j, w)) => {
                    let mut m = DMat4::ZERO;
                    for k in 0..4 {
                        if let Some(a) = joints.get(j[i][k] as usize) {
                            m += *a * f64::from(w[i][k]);
                        }
                    }
                    if m.w_axis.w.abs() > 1e-6 {
                        m * (1.0 / m.w_axis.w)
                    } else {
                        global
                    }
                }
                None => global,
            };
            let a = DAffine3::from_mat4(m);
            positions[i] = a.transform_point3(positions[i].as_dvec3()).as_vec3();
            let det = a.matrix3.determinant();
            mirrored += usize::from(det < 0.0);
            if let Some(v) = &mut normals {
                // Cofactor matrix: the inverse transpose without its scale, valid for any det.
                let c = a.matrix3;
                let cof = DMat3::from_cols(
                    c.y_axis.cross(c.z_axis),
                    c.z_axis.cross(c.x_axis),
                    c.x_axis.cross(c.y_axis),
                );
                v[i] = (cof * v[i].as_dvec3() * det.signum())
                    .normalize_or_zero()
                    .as_vec3();
            }
        }
        if mirrored * 2 > n {
            triangles.iter_mut().for_each(|t| t.swap(1, 2));
        }
        if positions.iter().any(|p| !p.is_finite()) {
            return Err(format!("「{name}」の頂点座標が数値でない"));
        }

        let material = p.material();
        let set = uv_set(&material);
        let corner = |v: &Vec<[f32; 2]>| -> Vec<[[f32; 2]; 3]> {
            triangles.iter().map(|t| t.map(|i| v[i as usize])).collect()
        };
        let uvs = r
            .read_tex_coords(set)
            .map(|t| t.into_f32().collect::<Vec<_>>())
            .filter(|v| v.len() == n)
            .map(|v| corner(&v));
        let colors = r
            .read_colors(0)
            .map(|c| c.into_rgba_f32().collect::<Vec<_>>())
            .filter(|v| v.len() == n && v.iter().any(|c| c.iter().any(|&x| x < 0.999)))
            .map(|v| triangles.iter().map(|t| t.map(|i| v[i as usize])).collect());
        let normals = normals.map(|v| {
            triangles
                .iter()
                .map(|t| t.map(|i| v[i as usize].into()))
                .collect()
        });
        let key = material.index();
        let material = match self.materials.get(&key) {
            Some(&m) => m,
            None => {
                let m = self.convert(&material, set);
                self.out.materials.push(m);
                self.materials.insert(key, self.out.materials.len() - 1);
                self.out.materials.len() - 1
            }
        };
        self.out.parts.push(Part {
            name: name.into(),
            mesh: self.out.meshes.len(),
            material,
        });
        self.out.meshes.push(MeshData {
            positions: positions.into_iter().map(Into::into).collect(),
            triangles,
            normals,
            uvs,
            colors,
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    /// Texture use of the file as one of the document, with a note when it cannot be used.
    fn texture(
        &self,
        m: &mut Material,
        what: &str,
        t: &gltf::Texture,
        set: u32,
        used_set: u32,
        transform: Option<[[f32; 3]; 2]>,
        space: ColorSpace,
    ) -> Option<TexUse> {
        if set != used_set {
            m.note(
                NoteLevel::Dropped,
                format!("{what}の画像は別の UV を使うので読めない（UV は材質ごとに 1 組）"),
            );
            return None;
        }
        // WebP and similar images live in an extension of the texture.
        let source = ["EXT_texture_webp", "MSFT_texture_dds", "EXT_texture_avif"]
            .iter()
            .find_map(|e| t.extension_value(e)?.get("source")?.as_u64())
            .map(|i| i as usize)
            .unwrap_or_else(|| t.source().index());
        let image = match self.images.get(source) {
            Some(Ok(i)) => *i,
            Some(Err(e)) => {
                m.note(NoteLevel::Dropped, format!("{what}: {e}"));
                return None;
            }
            None => {
                m.note(NoteLevel::Dropped, format!("{what}: 画像の指定がない"));
                return None;
            }
        };
        let wrap = |w| match w {
            WrappingMode::ClampToEdge => WrapMode::Clamp,
            WrappingMode::MirroredRepeat => WrapMode::Mirror,
            WrappingMode::Repeat => WrapMode::Repeat,
        };
        let mut u = TexUse::new(image, space);
        u.wrap = [wrap(t.sampler().wrap_s()), wrap(t.sampler().wrap_t())];
        if let Some(t) = transform {
            u.transform = t;
        }
        Some(u)
    }

    fn info(
        &self,
        m: &mut Material,
        what: &str,
        info: Option<gltf::texture::Info>,
        used_set: u32,
        space: ColorSpace,
    ) -> Option<TexUse> {
        let info = info?;
        let t = info.texture_transform();
        let set = t
            .as_ref()
            .and_then(gltf::texture::TextureTransform::tex_coord)
            .unwrap_or(info.tex_coord());
        let transform = t.map(|t| affine(t.offset(), t.rotation(), t.scale()));
        self.texture(m, what, &info.texture(), set, used_set, transform, space)
    }

    #[allow(clippy::too_many_lines)]
    fn convert(&self, src: &gltf::Material, set: u32) -> Material {
        use NoteLevel::{Assumed, Converted, Dropped};
        let pbr = src.pbr_metallic_roughness();
        let name = src.name().unwrap_or("材質").to_string();
        let [r, g, b, a] = pbr.base_color_factor();
        let mut m = Material::matte(name, [r, g, b].map(|x| x.clamp(0.0, 1.0)));

        // Base, metal and roughness.
        let base = self.info(
            &mut m,
            "色",
            pbr.base_color_texture(),
            set,
            ColorSpace::Srgb,
        );
        let alpha = base.clone();
        if let BaseColor::Rgb { texture, .. } = &mut m.base {
            *texture = base;
        }
        m.note(
            Assumed,
            "色は RGB の 3 値しかないので、同じ色になる最も滑らかな反射スペクトルを当てた",
        );
        let mr = self.info(
            &mut m,
            "粗さと金属",
            pbr.metallic_roughness_texture(),
            set,
            ColorSpace::Linear,
        );
        m.roughness = Scalar {
            value: pbr.roughness_factor(),
            texture: mr.clone().map(|t| (t, 1)),
            invert: false,
        };
        m.metallic = Scalar {
            value: pbr.metallic_factor(),
            texture: mr.map(|t| (t, 2)),
            invert: false,
        };
        m.note(Converted, "粗さは GGX の幅 α = 粗さ² で、echo と同じ定義");
        let mut ior = src.ior().unwrap_or(1.5);

        if let Some(sg) = src.pbr_specular_glossiness() {
            let [r, g, b, _] = sg.diffuse_factor();
            let spec = sg.specular_factor();
            let ks = spec[0].max(spec[1]).max(spec[2]);
            let kd = r.max(g).max(b);
            let texture = self.info(
                &mut m,
                "拡散色",
                sg.diffuse_texture(),
                set,
                ColorSpace::Srgb,
            );
            let metal = ks > 0.4 && kd < 0.05;
            m.metallic = Scalar::new(f32::from(u8::from(metal)));
            m.base = BaseColor::Rgb {
                color: if metal { spec } else { [r, g, b] },
                texture: if metal { None } else { texture },
            };
            let gloss = self.info(
                &mut m,
                "光沢",
                sg.specular_glossiness_texture(),
                set,
                ColorSpace::Linear,
            );
            m.roughness = Scalar {
                value: if gloss.is_some() {
                    1.0
                } else {
                    1.0 - sg.glossiness_factor()
                },
                texture: gloss.map(|t| (t, 3)),
                invert: true,
            };
            if m.roughness.texture.is_none() {
                m.roughness.invert = false;
            }
            if !metal && ks > 0.0 && ks < 0.3 {
                ior = ior_of_f0(ks);
            }
            m.note(
                Assumed,
                "古い specular-glossiness 形式。光沢を反転して粗さに、鏡面色を屈折率に直した",
            );
        }
        if src.unlit() {
            m.metallic = Scalar::new(0.0);
            m.note(
                Assumed,
                "照明なし (unlit) の材質。画像を反射率とみなすので、焼き込まれた陰影は二重にかかる",
            );
        } else if let Some(s) = src.specular() {
            let c = s.specular_color_factor();
            let mean = (c[0] + c[1] + c[2]) / 3.0;
            let f0 = (((ior - 1.0) / (ior + 1.0)).powi(2) * mean).min(1.0) * s.specular_factor();
            if (mean * s.specular_factor() - 1.0).abs() > 1e-3 {
                ior = ior_of_f0(f0);
                m.note(
                    Converted,
                    format!(
                        "鏡面の強さを屈折率 {ior:.2} に直した（垂直反射率 {:.1}%）",
                        f0 * 100.0
                    ),
                );
            }
            if s.specular_texture().is_some() || s.specular_color_texture().is_some() {
                m.note(Dropped, "鏡面の強さの画像には未対応");
            }
        }
        if !src.unlit() && ior > 1.01 {
            m.coating = Some(ior);
            let covered = pbr.metallic_factor() < 1.0 || pbr.metallic_roughness_texture().is_some();
            let clear = src
                .transmission()
                .is_some_and(|t| t.transmission_factor() >= 1.0);
            if covered && !clear {
                super::gloss_note(&mut m);
            }
        }
        metal_note(&mut m);

        // Coverage.
        match src.alpha_mode() {
            AlphaMode::Opaque => {}
            mode => {
                m.opacity = Scalar {
                    value: a,
                    texture: alpha.map(|mut t| {
                        t.space = ColorSpace::Linear;
                        (t, 3)
                    }),
                    invert: false,
                };
                if mode == AlphaMode::Mask {
                    m.cutoff = Some(src.alpha_cutoff().unwrap_or(0.5));
                    m.note(Converted, "切り抜き (mask) をそのまま使う");
                } else if let Some(n) = super::clear_by_name(&m.name).filter(|_| {
                    a < 0.7 && m.opacity.texture.is_none() && src.transmission().is_none()
                }) {
                    // Older exporters have no other way to write a window.
                    m.opacity = Scalar::new(1.0);
                    m.transmission = Scalar::new(1.0);
                    m.metallic = Scalar::new(0.0);
                    m.clear = ClearKind::Constant(n);
                    m.note(
                        Assumed,
                        format!("半透明 (blend) で名前がガラスか水なので、屈折率 {n:.3} の透明体と判断した"),
                    );
                } else {
                    let text = if m.opacity.texture.is_some() {
                        "半透明 (blend) の画像は切り抜きにした（0.5 を境に、ある・ないの 2 値）"
                    } else {
                        "一様な半透明 (blend) は使わない（不透明にした）。ガラスなら種類を「透明体」にする"
                    };
                    m.note(Assumed, text);
                }
            }
        }

        // Transmission.
        if let Some(t) = src.transmission()
            && t.transmission_factor() > 0.0
        {
            let texture = self.info(
                &mut m,
                "透過",
                t.transmission_texture(),
                set,
                ColorSpace::Linear,
            );
            m.transmission = Scalar {
                value: t.transmission_factor(),
                texture: texture.map(|t| (t, 0)),
                invert: false,
            };
            m.clear = ClearKind::Constant(ior.max(1.0));
            m.note(Converted, format!("透過する材質。屈折率 {ior:.3}"));
            m.note(
                Assumed,
                "波長ごとの屈折率がないので、虹色の分散は出ない（実測ガラスに替えると出る）",
            );
            if let Some(v) = src.volume()
                && v.attenuation_distance().is_finite()
                && v.attenuation_distance() > 0.0
            {
                m.interior = Some(Interior {
                    color: v.attenuation_color(),
                    distance: v.attenuation_distance(),
                    scattering: 0.0,
                    g: 0.0,
                });
                m.note(Converted, "減衰の色と距離を、内部の吸収係数に直した");
            }
        }

        // Emission.
        let e = src.emissive_factor();
        let k = e[0].max(e[1]).max(e[2]);
        if k > 0.0 {
            let texture = self.info(
                &mut m,
                "発光",
                src.emissive_texture(),
                set,
                ColorSpace::Srgb,
            );
            m.emission = Some(EmissionSpec {
                color: EmissionColor::Rgb(e.map(|x| x / k)),
                luminance: k
                    * src.emissive_strength().unwrap_or(1.0)
                    * super::DISPLAY_WHITE
                    * super::luma(e.map(|x| x / k)),
                texture,
            });
            emission_note(&mut m);
        }

        // Relief.
        if let Some(n) = src.normal_texture() {
            let transform = n.extension_value("KHR_texture_transform").map(|v| {
                let pair = |k: &str, d: f32| {
                    let at = |i: usize| {
                        v.get(k)
                            .and_then(|x| x.get(i)?.as_f64())
                            .map_or(d, |x| x as f32)
                    };
                    [at(0), at(1)]
                };
                let rotation = v.get("rotation").and_then(|x| x.as_f64()).unwrap_or(0.0);
                affine(pair("offset", 0.0), rotation as f32, pair("scale", 1.0))
            });
            m.normal_map = self
                .texture(
                    &mut m,
                    "法線",
                    &n.texture(),
                    n.tex_coord(),
                    set,
                    transform,
                    ColorSpace::Linear,
                )
                .map(|t| (t, n.scale()));
            if m.normal_map.is_some() {
                normal_note(&mut m);
            }
        }
        if src.occlusion_texture().is_some() {
            m.note(
                Dropped,
                "陰の画像 (occlusion) は使わない。陰は光の計算から出る",
            );
        }

        // Extensions without a counterpart.
        let factor = |ext: &str, key: &str| {
            src.extension_value(ext)
                .and_then(|v| v.get(key)?.as_f64())
                .unwrap_or(0.0) as f32
        };
        let coat = factor("KHR_materials_clearcoat", "clearcoatFactor");
        if coat > 0.0 {
            m.note(Dropped, "クリアコートには未対応");
        }
        for (ext, text) in [
            ("KHR_materials_sheen", "布の起毛 (sheen)"),
            ("KHR_materials_anisotropy", "異方性の反射"),
            ("KHR_materials_iridescence", "薄膜の虹色"),
            ("KHR_materials_diffuse_transmission", "拡散透過"),
        ] {
            if src.extension_value(ext).is_some() {
                m.note(Dropped, format!("{text}には未対応"));
            }
        }
        if src.extension_value("KHR_materials_dispersion").is_some() {
            m.note(
                Dropped,
                "分散の強さは使わない。実測ガラスに替えると正しい分散になる",
            );
        }
        m
    }
}

/// `uv' = T R S uv`; a positive rotation is counter-clockwise on the image (`v` down).
fn affine(offset: [f32; 2], rotation: f32, scale: [f32; 2]) -> [[f32; 3]; 2] {
    let (s, c) = rotation.sin_cos();
    [
        [c * scale[0], s * scale[1], offset[0]],
        [-s * scale[0], c * scale[1], offset[1]],
    ]
}

/// The set of texture coordinates most textures of the material use.
fn uv_set(m: &gltf::Material) -> u32 {
    let pbr = m.pbr_metallic_roughness();
    let sets: Vec<u32> = [
        pbr.base_color_texture(),
        pbr.metallic_roughness_texture(),
        m.emissive_texture(),
        m.transmission().and_then(|t| t.transmission_texture()),
        m.pbr_specular_glossiness()
            .and_then(|s| s.diffuse_texture()),
    ]
    .into_iter()
    .flatten()
    .map(|i| {
        i.texture_transform()
            .and_then(|t| t.tex_coord())
            .unwrap_or(i.tex_coord())
    })
    .chain(m.normal_texture().map(|n| n.tex_coord()))
    .collect();
    let distinct: BTreeSet<u32> = sets.iter().copied().collect();
    distinct
        .into_iter()
        .max_by_key(|s| {
            (
                sets.iter().filter(|x| *x == s).count(),
                std::cmp::Reverse(*s),
            )
        })
        .unwrap_or(0)
}

fn read_uri(uri: &str, base: Option<&Path>) -> Result<Vec<u8>, String> {
    if let Some(data) = uri.strip_prefix("data:") {
        let (_, body) = data
            .split_once(";base64,")
            .ok_or("対応していない data URI")?;
        return base64::engine::general_purpose::STANDARD
            .decode(body)
            .map_err(|e| e.to_string());
    }
    if uri.contains("://") {
        return Err("ネットワーク上の画像は読まない".into());
    }
    let name = percent_decode(uri);
    let path = base.unwrap_or(Path::new(".")).join(&name);
    std::fs::read(path).map_err(|e| format!("{name}: {e}"))
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let hex = (b[i] == b'%')
            .then(|| b.get(i + 1..i + 3))
            .flatten()
            .and_then(|h| u8::from_str_radix(std::str::from_utf8(h).ok()?, 16).ok());
        out.push(hex.unwrap_or(b[i]));
        i += if hex.is_some() { 3 } else { 1 };
    }
    String::from_utf8_lossy(&out).into_owned()
}
