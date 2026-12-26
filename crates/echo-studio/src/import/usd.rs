//! OpenUSD text layers (`.usda`), the subset of `echo-scene`: meshes, spheres, cubes, the first
//! camera and `UsdPreviewSurface` materials without textures.

use std::collections::BTreeMap;
use std::path::Path;

use echo_scene::usd::{Layer, PreviewMaterial, Stage};
use glam::DVec3;

use super::{FileCamera, Imported, gloss_note, mtl, obj};
use crate::doc::{
    ClearKind, EmissionColor, EmissionSpec, Material, MeshData, NoteLevel, Part, Scalar,
};

/// Loads a `.usda` file. A `.usd` file is accepted when it holds text.
pub fn load(path: &Path) -> Result<Imported, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.starts_with(b"PXR-USDC") || bytes.starts_with(b"PK") {
        return Err(
            "バイナリの USD は読めません。`usdcat 入力 -o 出力.usda` でテキスト形式にしてください"
                .into(),
        );
    }
    let layer = Layer::parse(&String::from_utf8_lossy(&bytes)).map_err(|e| e.to_string())?;
    from_stage(&Stage::from_layer(&layer).map_err(|e| e.to_string())?)
}

fn from_stage(stage: &Stage) -> Result<Imported, String> {
    let mut out = Imported::default();
    let mut known: BTreeMap<String, usize> = BTreeMap::new();
    // One material per binding, or per display colour.
    let mut material = |out: &mut Imported, bound: Option<&str>, color: Option<[f64; 3]>| {
        let key = match (bound, color) {
            (Some(b), _) => b.to_string(),
            (None, Some(c)) => format!("{c:?}"),
            (None, None) => String::new(),
        };
        *known.entry(key).or_insert_with(|| {
            let found = bound.and_then(|b| stage.materials.iter().find(|m| m.path == b));
            out.materials.push(match (found, color) {
                (Some(m), _) => preview(m),
                (None, Some(c)) => {
                    let mut m = Material::matte("表示色", c.map(|x| x.clamp(0.0, 1.0) as f32));
                    m.note(
                        NoteLevel::Assumed,
                        "材質がないので、表示用の色を反射率とみなした",
                    );
                    m
                }
                (None, None) => {
                    let mut m = Material::matte("材質なし", [0.5; 3]);
                    m.note(NoteLevel::Assumed, "材質も色もないので灰色にした");
                    m
                }
            });
            out.materials.len() - 1
        })
    };
    for m in &stage.meshes {
        let id = material(&mut out, m.material.as_deref(), m.display_color);
        let mut mesh = MeshData {
            positions: m.points.iter().map(|p| p.map(|x| x as f32)).collect(),
            ..MeshData::default()
        };
        for f in &m.faces {
            let corners: Vec<DVec3> = f
                .iter()
                .map(|&i| DVec3::from(m.points[i as usize]))
                .collect();
            for t in obj::triangulate(&corners) {
                mesh.triangles.push(t.map(|k| f[k]));
            }
        }
        if let Some(uv) = &m.uvs {
            let corner = |i: u32| {
                let [u, v] = uv[i as usize];
                [u as f32, 1.0 - v as f32]
            };
            mesh.uvs = Some(mesh.triangles.iter().map(|t| t.map(corner)).collect());
        }
        push(&mut out, &m.path, mesh, id);
    }
    for s in &stage.spheres {
        let id = material(&mut out, s.material.as_deref(), s.display_color);
        push(&mut out, &s.path, sphere(s.center, s.radius), id);
    }
    if !stage.spheres.is_empty() {
        out.note(
            NoteLevel::Assumed,
            "球は 96 × 48 の多面体にした（陰影は球の法線）",
        );
    }
    for c in &stage.cubes {
        let id = material(&mut out, c.material.as_deref(), c.display_color);
        push(&mut out, &c.path, parallelepiped(c.origin, c.edges), id);
    }
    out.camera = stage.cameras.first().map(|c| FileCamera {
        eye: c.eye.into(),
        forward: c.forward.into(),
        yfov: 2.0 * (0.5 * c.aperture[1] / c.focal_length).atan(),
    });
    for line in &stage.ignored {
        out.note(NoteLevel::Dropped, line.clone());
    }
    Ok(out)
}

fn push(out: &mut Imported, path: &str, mesh: MeshData, material: usize) {
    out.parts.push(Part {
        name: path.rsplit('/').next().unwrap_or(path).into(),
        mesh: out.meshes.len(),
        material,
    });
    out.meshes.push(mesh);
}

fn preview(p: &PreviewMaterial) -> Material {
    use NoteLevel::{Assumed, Converted, Dropped};
    let name = p.path.rsplit('/').next().unwrap_or("材質");
    let mut m = Material::matte(name, p.diffuse.map(|x| x.clamp(0.0, 1.0) as f32));
    m.note(
        Assumed,
        "色は RGB の 3 値しかないので、同じ色になる最も滑らかな反射スペクトルを当てた",
    );
    m.roughness = Scalar::new(p.roughness.clamp(0.0, 1.0) as f32);
    m.note(Converted, "粗さは GGX の幅 α = 粗さ² で、echo と同じ定義");
    m.metallic = Scalar::new(p.metallic.clamp(0.0, 1.0) as f32);
    if p.opacity < 1.0 {
        m.transmission = Scalar::new((1.0 - p.opacity) as f32);
        m.clear = ClearKind::Constant(p.ior as f32);
        m.note(
            Assumed,
            "不透明度が 1 未満なので、残りの割合を屈折する透明体とした",
        );
    }
    let peak = p.emissive.into_iter().fold(0.0, f64::max);
    if peak > 0.0 {
        m.emission = Some(EmissionSpec {
            color: EmissionColor::Rgb(p.emissive.map(|x| (x / peak) as f32)),
            luminance: peak as f32 * super::DISPLAY_WHITE,
            texture: None,
        });
        mtl::emission_note(&mut m);
    }
    for t in &p.textured {
        m.note(Dropped, format!("{t} の画像は読まない（USD の対象外）"));
    }
    if p.metallic > 0.0 {
        mtl::metal_note(&mut m);
    }
    gloss_note(&mut m);
    m
}

fn sphere(center: [f64; 3], radius: f64) -> MeshData {
    const LON: u32 = 96;
    const LAT: u32 = 48;
    let mut m = MeshData::default();
    let mut normals = Vec::new();
    for j in 0..=LAT {
        let (st, ct) = (std::f64::consts::PI * f64::from(j) / f64::from(LAT)).sin_cos();
        for i in 0..LON {
            let (sp, cp) = (std::f64::consts::TAU * f64::from(i) / f64::from(LON)).sin_cos();
            let n = DVec3::new(st * cp, ct, -st * sp);
            normals.push(n.as_vec3().to_array());
            let p = DVec3::from(center) + radius * n;
            m.positions.push(p.as_vec3().to_array());
        }
    }
    // Each pole is one shared vertex: sin(pi) is not exactly zero, so its copies would not weld.
    let at = |i: u32, j: u32| j * LON + if j == 0 || j == LAT { 0 } else { i % LON };
    for j in 0..LAT {
        for i in 0..LON {
            let [a, b, c, d] = [at(i, j), at(i, j + 1), at(i + 1, j + 1), at(i + 1, j)];
            if j + 1 < LAT {
                m.triangles.push([a, b, c]);
            }
            if j > 0 {
                m.triangles.push([a, c, d]);
            }
        }
    }
    let corner = |i: u32| normals[i as usize];
    m.normals = Some(m.triangles.iter().map(|t| t.map(corner)).collect());
    m
}

fn parallelepiped(origin: [f64; 3], edges: [[f64; 3]; 3]) -> MeshData {
    let [x, y, z] = edges.map(DVec3::from);
    let mut m = MeshData::default();
    for i in 0..8 {
        let on = |b: i32| f64::from((i >> b) & 1);
        let p = DVec3::from(origin) + x * on(0) + y * on(1) + z * on(2);
        m.positions.push(p.as_vec3().to_array());
    }
    for [a, b, c, d] in [
        [0, 4, 6, 2],
        [1, 3, 7, 5],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 2, 3, 1],
        [4, 5, 7, 6],
    ] {
        m.triangles.push([a, b, c]);
        m.triangles.push([a, c, d]);
    }
    if x.cross(y).dot(z) < 0.0 {
        m.flip();
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_layer_becomes_closed_solids_in_metres() {
        let text = r#"#usda 1.0
(metersPerUnit = 1)
def Sphere "Glass" { double radius = 0.5
 rel material:binding = </M> }
def Cube "Box" { double size = 2
 color3f[] primvars:displayColor = [(0.1, 0.2, 0.3)] }
def Camera "C" { float focalLength = 24
 float verticalAperture = 24 }
def Material "M" { def Shader "S" { uniform token info:id = "UsdPreviewSurface"
 float inputs:opacity = 0
 float inputs:ior = 1.33 } }
"#;
        let stage = Stage::from_layer(&Layer::parse(text).unwrap()).unwrap();
        let out = from_stage(&stage).unwrap();
        assert!(out.meshes.iter().all(MeshData::is_closed));
        let ball = 4.0 / 3.0 * std::f64::consts::PI * 0.125;
        assert!((out.meshes[0].volume_area().0 / ball - 1.0).abs() < 5e-3);
        assert!((out.meshes[1].volume_area().0 - 8.0).abs() < 1e-5);
        assert_eq!(out.materials[0].clear, ClearKind::Constant(1.33));
        assert_eq!(out.materials[0].transmission.value, 1.0);
        let yfov = out.camera.unwrap().yfov;
        assert!((yfov - 2.0 * 0.5f64.atan()).abs() < 1e-12);
    }
}
