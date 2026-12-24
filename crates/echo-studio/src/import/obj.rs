//! Wavefront OBJ. Polygons are triangulated by ear clipping, parts are split by object and material.

use std::collections::HashMap;
use std::path::Path;

use glam::{DVec2, DVec3, Vec3};

use super::{Imported, mtl};
use crate::doc::{Material, MeshData, NoteLevel, Part};

/// Corner of a face: indices of position, texture coordinate and normal.
type Corner = (u32, Option<u32>, Option<u32>);

#[derive(Default)]
struct Group {
    object: String,
    material: String,
    faces: Vec<([Corner; 3], bool)>,
}

/// Loads an OBJ file with its MTL files.
pub fn load(path: &Path) -> Result<Imported, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let text = String::from_utf8_lossy(&bytes);
    let dir = path.parent().unwrap_or(Path::new("."));
    let mut out = Imported::default();
    let (positions, colors, uvs, normals, groups, libs) = parse(&text)?;

    // Materials.
    let mut raws: Vec<(mtl::Raw, bool)> = Vec::new();
    let mut images = mtl::Images::new(dir);
    let same_stem = path.with_extension("mtl");
    for lib in &libs {
        let file = dir.join(lib.replace('\\', "/"));
        let file = if file.is_file() { &file } else { &same_stem };
        match std::fs::read(file) {
            Ok(b) => {
                let t = String::from_utf8_lossy(&b);
                let blender = t.lines().take(5).any(|l| l.contains("Blender"));
                raws.extend(mtl::parse(&t).into_iter().map(|r| (r, blender)));
            }
            Err(_) => out.note(
                NoteLevel::Dropped,
                format!("材質ファイル {lib} が見つからない。灰色にした"),
            ),
        }
    }
    if raws.iter().any(|r| r.1) {
        out.note(
            NoteLevel::Assumed,
            "Blender の OBJ は透過の設定を書き出さない。ガラスや水を含むモデルは GLB で書き出すと正しく伝わる",
        );
    }
    if libs.is_empty() {
        out.note(
            NoteLevel::Assumed,
            "材質ファイル (MTL) の指定がない。灰色にした",
        );
    }
    out.note(
        NoteLevel::Assumed,
        "OBJ には長さの単位と上方向がない。1 = 1 m、y が上とみなした（右の欄で直せる）",
    );

    let mut material_of: HashMap<&str, usize> = HashMap::new();
    for g in &groups {
        let material = *material_of.entry(&g.material).or_insert_with(|| {
            out.materials
                .push(match raws.iter().find(|(r, _)| r.name == g.material) {
                    Some((r, blender)) => mtl::convert(r, *blender, &mut images),
                    None => {
                        let name = if g.material.is_empty() {
                            "材質なし"
                        } else {
                            &g.material
                        };
                        let mut m = Material::matte(name, [0.5; 3]);
                        m.note(NoteLevel::Assumed, "定義が見つからないので灰色にした");
                        m
                    }
                });
            out.materials.len() - 1
        });
        out.parts.push(Part {
            name: g.object.clone(),
            mesh: out.meshes.len(),
            material,
        });
        out.meshes
            .push(mesh(g, &positions, &colors, &uvs, &normals));
    }
    out.images = images.list;
    Ok(out)
}

fn mesh(
    g: &Group,
    positions: &[[f32; 3]],
    colors: &[Option<[f32; 3]>],
    uvs: &[[f32; 2]],
    normals: &[[f32; 3]],
) -> MeshData {
    let mut map: HashMap<u32, u32> = HashMap::new();
    let mut m = MeshData::default();
    for (f, _) in &g.faces {
        let t = f.map(|(p, ..)| {
            *map.entry(p).or_insert_with(|| {
                m.positions.push(positions[p as usize]);
                m.positions.len() as u32 - 1
            })
        });
        m.triangles.push(t);
    }
    let face_normal = |t: &[u32; 3]| {
        let [a, b, c] = t.map(|i| Vec3::from(m.positions[i as usize]));
        (b - a).cross(c - a)
    };
    let has_vn = g.faces.iter().any(|(f, _)| f.iter().any(|c| c.2.is_some()));
    let smooth = g.faces.iter().any(|f| f.1);
    if has_vn || smooth {
        // Smoothing groups without normals: area-weighted average at shared vertices.
        let mut sum = vec![Vec3::ZERO; m.positions.len()];
        for (t, (_, s)) in m.triangles.iter().zip(&g.faces) {
            if *s {
                t.iter().for_each(|&i| sum[i as usize] += face_normal(t));
            }
        }
        let list = m
            .triangles
            .iter()
            .zip(&g.faces)
            .map(|(t, (f, s))| {
                std::array::from_fn(|k| match f[k].2 {
                    Some(n) => Vec3::from(normals[n as usize]).normalize_or_zero().into(),
                    None if *s => sum[t[k] as usize].normalize_or_zero().into(),
                    None => face_normal(t).normalize_or_zero().into(),
                })
            })
            .collect();
        m.normals = Some(list);
    }
    if g.faces.iter().any(|(f, _)| f.iter().any(|c| c.1.is_some())) {
        m.uvs = Some(
            g.faces
                .iter()
                .map(|(f, _)| {
                    f.map(|c| {
                        c.1.map_or([0.0; 2], |i| {
                            let [u, v] = uvs[i as usize];
                            [u, 1.0 - v]
                        })
                    })
                })
                .collect(),
        );
    }
    if g.faces
        .iter()
        .any(|(f, _)| f.iter().any(|c| colors[c.0 as usize].is_some()))
    {
        m.colors = Some(
            g.faces
                .iter()
                .map(|(f, _)| {
                    f.map(|c| {
                        let [r, g, b] = colors[c.0 as usize].unwrap_or([1.0; 3]);
                        [r, g, b, 1.0]
                    })
                })
                .collect(),
        );
    }
    m
}

type Parsed = (
    Vec<[f32; 3]>,
    Vec<Option<[f32; 3]>>,
    Vec<[f32; 2]>,
    Vec<[f32; 3]>,
    Vec<Group>,
    Vec<String>,
);

fn parse(text: &str) -> Result<Parsed, String> {
    let joined;
    // A backslash at the end of a line continues it.
    let text = if text.contains("\\\n") || text.contains("\\\r\n") {
        joined = text.replace("\\\r\n", " ").replace("\\\n", " ");
        &joined
    } else {
        text
    };
    let (mut v, mut vc, mut vt, mut vn) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut groups: Vec<Group> = Vec::new();
    let mut index: HashMap<(String, String), usize> = HashMap::new();
    let (mut object, mut material, mut smooth) = (String::new(), String::new(), false);
    let mut current: Option<usize> = None;
    let mut libs = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        let Some((key, rest)) = line.split_once(char::is_whitespace) else {
            continue;
        };
        let rest = rest.trim();
        let fail = |what: &str| format!("{} 行目: {what}", n + 1);
        let nums = |min: usize| -> Result<Vec<f32>, String> {
            let x: Result<Vec<f32>, _> = rest.split_whitespace().map(str::parse).collect();
            x.ok()
                .filter(|x| x.len() >= min && x.iter().all(|a| a.is_finite()))
                .ok_or_else(|| fail("数値が読めない"))
        };
        match key {
            "v" => {
                let x = nums(3)?;
                v.push([x[0], x[1], x[2]]);
                vc.push((x.len() >= 6).then(|| [x[3], x[4], x[5]].map(|c| c.clamp(0.0, 1.0))));
            }
            "vt" => {
                let x = nums(1)?;
                vt.push([x[0], x.get(1).copied().unwrap_or(0.0)]);
            }
            "vn" => {
                let x = nums(3)?;
                vn.push([x[0], x[1], x[2]]);
            }
            "f" => {
                let mut corners: Vec<Corner> = Vec::new();
                for w in rest.split_whitespace() {
                    let mut it = w.split('/');
                    let mut get = |len: usize| -> Result<Option<u32>, String> {
                        let Some(s) = it.next().filter(|s| !s.is_empty()) else {
                            return Ok(None);
                        };
                        let i: i64 = s.parse().map_err(|_| fail("面の番号が読めない"))?;
                        // Negative indices count back from the latest element.
                        let i = if i < 0 { len as i64 + i } else { i - 1 };
                        u32::try_from(i)
                            .ok()
                            .filter(|&i| (i as usize) < len)
                            .map(Some)
                            .ok_or_else(|| fail("面が存在しない頂点を指している"))
                    };
                    let p = get(v.len())?.ok_or_else(|| fail("面に頂点がない"))?;
                    corners.push((p, get(vt.len())?, get(vn.len())?));
                }
                let g = *current.get_or_insert_with(|| {
                    *index
                        .entry((object.clone(), material.clone()))
                        .or_insert_with(|| {
                            groups.push(Group {
                                object: object.clone(),
                                material: material.clone(),
                                faces: Vec::new(),
                            });
                            groups.len() - 1
                        })
                });
                let points: Vec<DVec3> = corners
                    .iter()
                    .map(|c| Vec3::from(v[c.0 as usize]).as_dvec3())
                    .collect();
                for t in triangulate(&points) {
                    let f = t.map(|i| corners[i]);
                    if f[0].0 != f[1].0 && f[1].0 != f[2].0 && f[0].0 != f[2].0 {
                        groups[g].faces.push((f, smooth));
                    }
                }
            }
            "o" | "g" => {
                object = rest.into();
                current = None;
            }
            "usemtl" => {
                material = rest.into();
                current = None;
            }
            "s" => smooth = !matches!(rest, "off" | "0"),
            "mtllib" => libs.push(rest.to_string()),
            _ => {}
        }
    }
    groups.retain(|g| !g.faces.is_empty());
    Ok((v, vc, vt, vn, groups, libs))
}

/// Triangles of a simple polygon, by ear clipping in the plane of its area vector.
pub(super) fn triangulate(p: &[DVec3]) -> Vec<[usize; 3]> {
    let n = p.len();
    if n < 3 {
        return Vec::new();
    }
    if n == 3 {
        return vec![[0, 1, 2]];
    }
    let normal: DVec3 = (0..n).map(|i| p[i].cross(p[(i + 1) % n])).sum();
    let fan = || (1..n - 1).map(|i| [0, i, i + 1]).collect();
    if normal.length_squared() <= 0.0 {
        return fan();
    }
    let (x, y) = normal.normalize().any_orthonormal_pair();
    let q: Vec<DVec2> = p.iter().map(|a| DVec2::new(a.dot(x), a.dot(y))).collect();
    let turn = |a: usize, b: usize, c: usize| (q[b] - q[a]).perp_dot(q[c] - q[a]);
    // `any_orthonormal_pair` may be left-handed; fix the sign of a counter-clockwise turn.
    let sign = (0..n)
        .map(|i| q[i].perp_dot(q[(i + 1) % n]))
        .sum::<f64>()
        .signum();
    let mut ring: Vec<usize> = (0..n).collect();
    let mut out = Vec::with_capacity(n - 2);
    while ring.len() > 3 {
        let m = ring.len();
        let ear = (0..m).find(|&i| {
            let (a, b, c) = (ring[(i + m - 1) % m], ring[i], ring[(i + 1) % m]);
            sign * turn(a, b, c) > 0.0
                && !ring.iter().any(|&k| {
                    k != a
                        && k != b
                        && k != c
                        && sign * turn(a, b, k) >= 0.0
                        && sign * turn(b, c, k) >= 0.0
                        && sign * turn(c, a, k) >= 0.0
                })
        });
        // A degenerate or self-crossing rest has no ear: cut the first corner.
        let i = ear.unwrap_or(0);
        out.push([ring[(i + m - 1) % m], ring[i], ring[(i + 1) % m]]);
        ring.remove(i);
    }
    out.push([ring[0], ring[1], ring[2]]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concave_polygon_keeps_its_area() {
        // An L of area 3, starting at the corner a fan would get wrong.
        let p: Vec<DVec3> = [(2., 1.), (1., 1.), (1., 2.), (0., 2.), (0., 0.), (2., 0.)]
            .iter()
            .map(|&(x, y)| DVec3::new(x, y, 5.0))
            .collect();
        let t = triangulate(&p);
        assert_eq!(t.len(), 4);
        let areas: Vec<f64> = t
            .iter()
            .map(|[a, b, c]| 0.5 * (p[*b] - p[*a]).cross(p[*c] - p[*a]).z)
            .collect();
        assert!((areas.iter().sum::<f64>() - 3.0).abs() < 1e-12);
        assert!(areas.iter().all(|&a| a >= 0.0), "{areas:?}");
    }

    #[test]
    fn negative_indices_groups_and_continuations() {
        let text = "o a\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nusemtl x\nf -4 -3 \\\n -2 -1\nusemtl y\nf 1/1 2 3\n";
        assert!(parse(text).is_err(), "vt 1 does not exist");
        let text = text.replace("1/1", "1");
        let (v, _, _, _, g, _) = parse(&text).unwrap();
        assert_eq!(v.len(), 4);
        assert_eq!(g.len(), 2);
        assert_eq!(g[0].faces.len(), 2);
    }
}
