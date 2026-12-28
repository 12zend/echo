//! Meshes from formulas and points: where a formula is above 0, a sheet that a formula bends, what wraps a
//! set of balls, and plain triangles.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use echo_core::formula::Formula;
use echo_studio::doc::MeshData;
use glam::DVec3;
use rayon::prelude::*;

type Field = Arc<Formula>;
type Made = Result<Arc<MeshData>, String>;

/// What a mesh was made from.
#[derive(Clone, PartialEq)]
enum Key {
    Solid(Field, DVec3, usize),
    Sheet([Field; 3], [usize; 2]),
    Hull(Vec<DVec3>, f64),
    Faces(Vec<DVec3>, Vec<[usize; 3]>, f64),
}

/// The same recipe is the same mesh: the renderer keeps what it has prepared for it.
fn kept(key: Key, make: impl FnOnce() -> Result<MeshData, String>) -> Made {
    static KEPT: Mutex<Vec<(Key, Arc<MeshData>)>> = Mutex::new(Vec::new());
    let lock = || KEPT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(m) = lock().iter().find(|k| k.0 == key) {
        return Ok(m.1.clone());
    }
    let m = Arc::new(make()?);
    let mut list = lock();
    if list.len() > 256 {
        // Those that a scene still shows stay the same mesh.
        list.retain(|k| Arc::strong_count(&k.1) > 1);
    }
    list.push((key, m.clone()));
    Ok(m)
}

fn finite(points: &[DVec3]) -> Result<(), String> {
    if points
        .iter()
        .all(|p| p.is_finite() && p.abs().max_element() <= 1e7)
    {
        Ok(())
    } else {
        Err("点が遠すぎます（10000 km まで）".into())
    }
}

/// Mesh with a normal for each corner.
fn mesh(points: &[DVec3], triangles: Vec<[u32; 3]>, normals: Vec<[DVec3; 3]>) -> MeshData {
    MeshData {
        positions: points.iter().map(|p| p.as_vec3().to_array()).collect(),
        triangles,
        normals: Some(
            normals
                .into_iter()
                .map(|t| t.map(|n| n.as_vec3().to_array()))
                .collect(),
        ),
        uvs: None,
        colors: None,
    }
}

// Solids.

/// Formula inside a box; beyond the box there is nothing.
struct Body<'a> {
    formula: &'a Formula,
    half: DVec3,
    /// Size of a cell.
    cell: DVec3,
}

impl Body<'_> {
    fn field(&self, p: DVec3) -> f64 {
        self.formula.at(&[p.x, p.y, p.z])
    }

    /// Way from the nearest side of the box inwards.
    fn wall(&self, p: DVec3) -> f64 {
        (self.half - p.abs()).min_element()
    }

    fn at(&self, p: DVec3) -> f64 {
        let w = self.wall(p);
        // At the wall itself the formula has no say.
        if w <= 0.0 { w } else { self.field(p).min(w) }
    }

    /// Outward normal of the surface near a point on it.
    fn normal(&self, p: DVec3) -> Option<DVec3> {
        if self.wall(p) < 1e-7 * self.half.max_element() {
            let d = (self.half - p.abs()) / self.half;
            let i = (0..3).min_by(|&a, &b| d[a].total_cmp(&d[b])).unwrap_or(0);
            let mut n = DVec3::ZERO;
            n[i] = if p[i] < 0.0 { -1.0 } else { 1.0 };
            return Some(n);
        }
        // Formulas that only say yes or no are flat nearby: then the look goes farther.
        [0.02, 0.5].iter().find_map(|k| {
            let mut n = DVec3::ZERO;
            for i in 0..3 {
                let mut d = DVec3::ZERO;
                d[i] = k * self.cell[i];
                n[i] = (self.field(p - d) - self.field(p + d)) / d[i];
            }
            n.try_normalize()
        })
    }
}

/// Eigenvalues and eigenvectors of a symmetric matrix, by Jacobi's rotations.
fn eigen(mut a: [[f64; 3]; 3]) -> ([f64; 3], [DVec3; 3]) {
    let mut v = [DVec3::X, DVec3::Y, DVec3::Z];
    for _ in 0..12 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q].abs() < 1e-14 {
                continue;
            }
            let t = 0.5 * (a[q][q] - a[p][p]) / a[p][q];
            let t = t.signum() / (t.abs() + (t * t + 1.0).sqrt());
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for row in &mut a {
                let (x, y) = (row[p], row[q]);
                (row[p], row[q]) = (c * x - s * y, s * x + c * y);
            }
            let (x, y) = (a[p], a[q]);
            for k in 0..3 {
                a[p][k] = c * x[k] - s * y[k];
                a[q][k] = s * x[k] + c * y[k];
            }
            (v[p], v[q]) = (c * v[p] - s * v[q], s * v[p] + c * v[q]);
        }
    }
    ([a[0][0], a[1][1], a[2][2]], v)
}

/// Planes that cut the edges of a cell.
#[derive(Default)]
struct Cuts {
    points: Vec<(DVec3, DVec3)>,
}

impl Cuts {
    /// Point that lies on all of the planes as well as it can: on an edge or a corner of the shape where
    /// there is one. Source: T. Ju et al., "Dual Contouring of Hermite Data", SIGGRAPH 2002.
    fn vertex(&self, lo: DVec3, hi: DVec3) -> DVec3 {
        let mean = self.points.iter().map(|p| p.0).sum::<DVec3>() / self.points.len() as f64;
        let mut a = [[0.0; 3]; 3];
        let mut b = DVec3::ZERO;
        for (p, n) in &self.points {
            for i in 0..3 {
                for k in 0..3 {
                    a[i][k] += n[i] * n[k];
                }
            }
            b += *n * n.dot(*p - mean);
        }
        let (values, vectors) = eigen(a);
        let most = values.iter().copied().fold(0.0, f64::max);
        let mut x = mean;
        for (l, v) in values.iter().zip(vectors) {
            // Along the surface the planes say nothing.
            if *l > 0.05 * most {
                x += v * (v.dot(b) / l);
            }
        }
        x.clamp(lo, hi)
    }
}

/// Mesh of the places in a box around the origin where a formula of `x`, `y`, `z` is above 0. The longest
/// side has `cells` cells. Edges between smooth faces stay sharp.
///
/// # Errors
/// Fails for a box without a size and when there is nothing.
pub fn solid(f: &Field, size: DVec3, cells: usize) -> Made {
    if !size.is_finite() || size.min_element() < 1e-6 || size.max_element() > 1e7 {
        return Err("箱の大きさは 0 より大きくしてください（0.000001〜10000000 m）".into());
    }
    let cells = cells.clamp(2, 256);
    kept(Key::Solid(f.clone(), size, cells), || {
        contour(f, size, cells)
    })
}

fn contour(f: &Formula, size: DVec3, cells: usize) -> Result<MeshData, String> {
    let h = size.max_element() / cells as f64;
    let n = size
        .to_array()
        .map(|s| ((s / h - 1e-9).ceil() as usize).max(2));
    let body = Body {
        formula: f,
        half: 0.5 * size,
        cell: DVec3::from_array(std::array::from_fn(|i| size[i] / n[i] as f64)),
    };
    // One more cell on each side, so that the surface closes.
    let m = n.map(|n| n + 3);
    let place = |i: [usize; 3]| -> DVec3 {
        DVec3::from_array(std::array::from_fn(|k| {
            // The walls lie exactly at the nodes 1 and n + 1.
            (i[k] as f64 - 1.0 - 0.5 * n[k] as f64) * body.cell[k]
        }))
    };
    let index = |i: [usize; 3]| i[0] + m[0] * (i[1] + m[1] * i[2]);
    let node = |k: usize| [k % m[0], k / m[0] % m[1], k / (m[0] * m[1])];
    let within = |i: [usize; 3]| (0..3).all(|k| i[k] > 1 && i[k] <= n[k]);
    let values: Vec<bool> = (0..m[0] * m[1] * m[2])
        .into_par_iter()
        .map(|k| within(node(k)) && body.at(place(node(k))) > 0.0)
        .collect();
    // Edges of the grid that the surface cuts: axis, lower node, point, normal.
    let cuts: Vec<(usize, [usize; 3], DVec3, DVec3)> = (0..values.len())
        .into_par_iter()
        .flat_map_iter(|k| {
            let i = node(k);
            let (values, body) = (&values, &body);
            (0..3).filter_map(move |a| {
                let mut j = i;
                j[a] += 1;
                if j[a] >= m[a] || values[k] == values[index(j)] {
                    return None;
                }
                let (mut x, mut y) = (place(i), place(j));
                if !values[k] {
                    std::mem::swap(&mut x, &mut y);
                }
                // `x` is inside, `y` is not.
                for _ in 0..30 {
                    let mid = 0.5 * (x + y);
                    if body.at(mid) > 0.0 {
                        x = mid;
                    } else {
                        y = mid;
                    }
                }
                let out = (place(j) - place(i)).normalize() * if values[k] { 1.0 } else { -1.0 };
                Some((a, i, y, body.normal(y).unwrap_or(out)))
            })
        })
        .collect();
    if cuts.is_empty() {
        return Err("式が 0 より大きくなる所が、箱の中にありません".into());
    }
    if cuts.len() > 1_500_000 {
        return Err("形が細かすぎます。細かさを小さくしてください".into());
    }
    // Cells around a cut edge, counter-clockwise seen from the end of the axis.
    let around = |a: usize, i: [usize; 3]| -> [[usize; 3]; 4] {
        let (b, c) = ((a + 1) % 3, (a + 2) % 3);
        [(1, 1), (0, 1), (0, 0), (1, 0)].map(|(x, y)| {
            let mut j = i;
            j[b] -= x;
            j[c] -= y;
            j
        })
    };
    let mut ids: HashMap<usize, usize> = HashMap::new();
    let mut list: Vec<([usize; 3], Cuts)> = Vec::new();
    for (a, i, p, n) in &cuts {
        for c in around(*a, *i) {
            let id = *ids.entry(index(c)).or_insert_with(|| {
                list.push((c, Cuts::default()));
                list.len() - 1
            });
            list[id].1.points.push((*p, *n));
        }
    }
    let points: Vec<DVec3> = list
        .par_iter()
        .map(|(c, cuts)| {
            let hi = c.map(|x| x + 1);
            cuts.vertex(place(*c), place(hi))
        })
        .collect();
    let at_points: Vec<Option<DVec3>> = points.par_iter().map(|p| body.normal(*p)).collect();
    let faces: Vec<([u32; 3], [DVec3; 3])> = cuts
        .par_iter()
        .flat_map_iter(|(a, i, _, normal)| {
            let mut q = around(*a, *i).map(|c| ids[&index(c)]);
            if !values[index(*i)] {
                q.reverse();
            }
            let flat = |t: [usize; 3]| {
                let [a, b, c] = t.map(|i| points[i]);
                (b - a).cross(c - a).normalize_or_zero()
            };
            let ways = [
                [[q[0], q[1], q[2]], [q[0], q[2], q[3]]],
                [[q[1], q[2], q[3]], [q[1], q[3], q[0]]],
            ];
            // Along an edge of the shape, not across it.
            let fit = |w: &[[usize; 3]; 2]| {
                let d = w.map(|t| flat(t).dot(*normal));
                d[0].min(d[1])
            };
            let way = if fit(&ways[1]) > fit(&ways[0]) + 1e-6 {
                ways[1]
            } else {
                ways[0]
            };
            let (points, at_points, body) = (&points, &at_points, &body);
            way.into_iter()
                .filter(|t| t[0] != t[1] && t[1] != t[2] && t[2] != t[0])
                .map(move |t| {
                    let face = flat(t);
                    let mid = t.iter().map(|&i| points[i]).sum::<DVec3>() / 3.0;
                    let normals = t.map(|i| {
                        // On an edge of the shape each side has its own normal.
                        let own = body.normal(points[i].lerp(mid, 0.3)).unwrap_or(face);
                        let n = match at_points[i] {
                            Some(n) if n.dot(own) > 0.9 => n,
                            _ => own,
                        };
                        if n.dot(face) > 0.2 || face == DVec3::ZERO {
                            n
                        } else {
                            face
                        }
                    });
                    (t.map(|i| i as u32), normals)
                })
        })
        .collect();
    let (triangles, normals) = faces.into_iter().unzip();
    Ok(mesh(&points, triangles, normals))
}

// Sheets.

/// Mesh of a sheet: formulas of `u` and `v` (0 to 1) give the points. Edges that meet are joined.
///
/// # Errors
/// Fails for a sheet without a size.
pub fn sheet(f: &[Field; 3], steps: [usize; 2]) -> Made {
    let steps = steps.map(|n| n.clamp(1, 1024));
    kept(Key::Sheet(f.clone(), steps), || {
        let at = |u: f64, v: f64| {
            DVec3::from_array(std::array::from_fn(|i| {
                f[i].at(&[0.0, 0.0, 0.0, 0.0, u, v])
            }))
        };
        bent(at, steps)
    })
}

/// Tube of the diameter 1 and the height 1 about `y`, without ends.
pub fn tube() -> Arc<MeshData> {
    static TUBE: std::sync::OnceLock<Arc<MeshData>> = std::sync::OnceLock::new();
    TUBE.get_or_init(|| {
        let at = |u: f64, v: f64| {
            let (s, c) = (u * std::f64::consts::TAU).sin_cos();
            DVec3::new(0.5 * c, 0.5 - v, 0.5 * s)
        };
        Arc::new(bent(at, [24, 1]).unwrap_or_default())
    })
    .clone()
}

fn bent(at: impl Fn(f64, f64) -> DVec3 + Sync, [nu, nv]: [usize; 2]) -> Result<MeshData, String> {
    let part = |k: usize| (k % (nu + 1), k / (nu + 1));
    let grid: Vec<(DVec3, DVec3)> = (0..(nu + 1) * (nv + 1))
        .into_par_iter()
        .map(|k| {
            let (i, j) = part(k);
            let (u, v) = (i as f64 / nu as f64, j as f64 / nv as f64);
            // Beside the edges, where a pole still has a direction.
            let (a, b) = (u.clamp(1e-3, 1.0 - 1e-3), v.clamp(1e-3, 1.0 - 1e-3));
            const D: f64 = 1e-4;
            let du = at(a + D, b) - at(a - D, b);
            let dv = at(a, b + D) - at(a, b - D);
            (at(u, v), dv.cross(du).normalize_or_zero())
        })
        .collect();
    let mut points: Vec<DVec3> = grid.iter().map(|g| g.0).collect();
    finite(&points)?;
    let lo = points.iter().copied().fold(points[0], DVec3::min);
    let hi = points.iter().copied().fold(points[0], DVec3::max);
    let extent = (hi - lo).max_element();
    if extent < 1e-9 {
        return Err("面の点が全部同じ所にあります".into());
    }
    // Points of the four edges that are at the same place become one.
    let near = 1e-6 * extent;
    let mut id: Vec<usize> = (0..points.len()).collect();
    let mut seen: HashMap<[i64; 3], Vec<usize>> = HashMap::new();
    for k in 0..points.len() {
        let (i, j) = part(k);
        if i != 0 && j != 0 && i != nu && j != nv {
            continue;
        }
        let q = ((points[k] - lo) / (4.0 * near))
            .to_array()
            .map(|x| x.floor() as i64);
        let mut same = None;
        for c in 0..27 {
            let d = [c % 3 - 1, c / 3 % 3 - 1, c / 9 - 1];
            let cell = std::array::from_fn(|a| q[a] + d[a]);
            same = same.or_else(|| {
                let l = seen.get(&cell)?;
                l.iter()
                    .copied()
                    .find(|&o| points[o].distance(points[k]) < near)
            });
        }
        match same {
            Some(o) => {
                id[k] = o;
                points[k] = points[o];
            }
            None => seen.entry(q).or_default().push(k),
        }
    }
    // Joined points have one normal if the sheet goes on smoothly.
    let mut sum = vec![DVec3::ZERO; points.len()];
    for (k, g) in grid.iter().enumerate() {
        sum[id[k]] += g.1;
    }
    let normal = |k: usize| {
        let s = sum[id[k]].normalize_or_zero();
        if s.dot(grid[k].1) > 0.95 {
            s
        } else {
            grid[k].1
        }
    };
    let (mut triangles, mut normals) = (Vec::new(), Vec::new());
    for j in 0..nv {
        for i in 0..nu {
            let k = i + j * (nu + 1);
            let q = [k, k + nu + 1, k + nu + 2, k + 1];
            for t in [[q[0], q[1], q[2]], [q[0], q[2], q[3]]] {
                let p = t.map(|k| id[k]);
                if p[0] == p[1] || p[1] == p[2] || p[2] == p[0] {
                    continue;
                }
                let [a, b, c] = p.map(|i| points[i]);
                let face = (b - a).cross(c - a).normalize_or_zero();
                triangles.push(p.map(|i| i as u32));
                normals.push(t.map(|k| {
                    let n = normal(k);
                    if n.dot(face) > 0.0 { n } else { face }
                }));
            }
        }
    }
    let mut m = mesh(&points, triangles, normals);
    if m.is_closed() && m.volume_area().0 < 0.0 {
        m.flip();
    }
    Ok(m)
}

// Hulls.

/// Triangles of the convex hull, counter-clockwise from outside. `None` if the points are flat.
fn wrap(p: &[DVec3]) -> Option<Vec<([usize; 3], DVec3)>> {
    let mid = p.iter().sum::<DVec3>() / p.len() as f64;
    let mut order: Vec<usize> = (0..p.len()).collect();
    // From the outside in: a point between two others is never a corner.
    order.sort_by(|&a, &b| {
        let d = |i: usize| p[i].distance_squared(mid);
        d(b).total_cmp(&d(a)).then(a.cmp(&b))
    });
    let far = |f: &dyn Fn(usize) -> f64| {
        order
            .iter()
            .copied()
            .fold((0, f64::MIN), |m, i| if f(i) > m.1 { (i, f(i)) } else { m })
    };
    let a = *order.first()?;
    let (b, long) = far(&|i| p[i].distance(p[a]));
    let eps = 1e-9 * long;
    if long <= 1e-12 {
        return None;
    }
    let along = (p[b] - p[a]) / long;
    let (c, wide) = far(&|i| (p[i] - p[a]).cross(along).length());
    if wide <= 1e-7 * long {
        return None;
    }
    let up = (p[b] - p[a]).cross(p[c] - p[a]).normalize();
    let (d, high) = far(&|i| (p[i] - p[a]).dot(up).abs());
    if high <= 1e-7 * long {
        return None;
    }
    let face = |t: [usize; 3]| {
        let [x, y, z] = t.map(|i| p[i]);
        (t, (y - x).cross(z - x).normalize_or_zero())
    };
    let base = if (p[d] - p[a]).dot(up) > 0.0 {
        [a, c, b]
    } else {
        [a, b, c]
    };
    let [x, y, z] = base;
    let mut faces: Vec<_> = [base, [y, x, d], [z, y, d], [x, z, d]].map(face).into();
    for &i in &order {
        if [a, b, c, d].contains(&i) {
            continue;
        }
        let (seen, rest): (Vec<_>, Vec<_>) = faces
            .iter()
            .partition(|(t, n)| (p[i] - p[t[0]]).dot(*n) > eps);
        if seen.is_empty() {
            continue;
        }
        let edges: std::collections::HashSet<(usize, usize)> = seen
            .iter()
            .flat_map(|(t, _)| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])])
            .collect();
        faces = rest;
        for (t, _) in &seen {
            for (x, y) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                if !edges.contains(&(y, x)) {
                    faces.push(face([x, y, i]));
                }
            }
        }
    }
    Some(faces)
}

fn turn(a: DVec3, b: DVec3, t: f64) -> DVec3 {
    let angle = a.dot(b).clamp(-1.0, 1.0).acos();
    if angle < 1e-9 {
        return a;
    }
    let s = angle.sin();
    (a * (((1.0 - t) * angle).sin() / s) + b * ((t * angle).sin() / s)).normalize()
}

/// Mesh of what wraps balls of the radius `r` around the points, tightly.
///
/// # Errors
/// Fails without points, and for points without thickness when the balls have none either.
pub fn hull(points: &[DVec3], r: f64) -> Made {
    if points.is_empty() {
        return Err("点がありません".into());
    }
    if points.len() > 3000 {
        return Err("点が多すぎます（3000 まで）".into());
    }
    if !(0.0..=1e6).contains(&r) {
        return Err("半径は 0 以上にしてください".into());
    }
    finite(points)?;
    kept(Key::Hull(points.to_vec(), r), || wrapped(points, r))
}

fn wrapped(points: &[DVec3], r: f64) -> Result<MeshData, String> {
    let mut p = points.to_vec();
    let faces = match wrap(&p) {
        Some(f) => f,
        None if r > 0.0 => {
            // A point, a line or a plate: with a little thickness it is like all others.
            let e = 1e-3 * r;
            let ways = [DVec3::X, DVec3::Y, DVec3::Z];
            p = points
                .iter()
                .flat_map(|q| ways.iter().flat_map(move |w| [*q + *w * e, *q - *w * e]))
                .collect();
            wrap(&p).ok_or("この点は包めません")?
        }
        None => return Err("点が平らに並んでいて、厚みがありません".into()),
    };
    // Triangles that lie in one plane belong to one face with one normal.
    let mut side: HashMap<(usize, usize), usize> = HashMap::new();
    for (k, (t, _)) in faces.iter().enumerate() {
        for e in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            side.insert(e, k);
        }
    }
    let mut group: Vec<Option<usize>> = vec![None; faces.len()];
    let mut normals = Vec::new();
    for k in 0..faces.len() {
        if group[k].is_some() {
            continue;
        }
        let g = normals.len();
        let n = faces[k].1;
        normals.push(n);
        let mut open = vec![k];
        group[k] = Some(g);
        while let Some(k) = open.pop() {
            let t = faces[k].0;
            for e in [(t[1], t[0]), (t[2], t[1]), (t[0], t[2])] {
                if let Some(&o) = side.get(&e)
                    && group[o].is_none()
                    && faces[o].1.dot(n) > 1.0 - 1e-7
                {
                    group[o] = Some(g);
                    open.push(o);
                }
            }
        }
    }
    let group: Vec<usize> = group.into_iter().flatten().collect();
    let mut out = Rounded {
        r,
        ..Rounded::default()
    };
    for ((t, _), &g) in faces.iter().zip(&group) {
        out.triangle(t.map(|i| (p[i], normals[g])));
    }
    if r > 0.0 {
        let extent = p.iter().map(|q| q.distance(p[0])).fold(r, f64::max);
        // A small radius needs only a hint of its roundness.
        let step = if r > 0.1 * extent { 6.0_f64 } else { 18.0 }.to_radians();
        // Edges of the patch around each corner, by their normals.
        let mut patches: Vec<Vec<(DVec3, DVec3)>> = vec![Vec::new(); p.len()];
        for (k, (t, _)) in faces.iter().enumerate() {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                let Some(&o) = side.get(&(b, a)) else {
                    continue;
                };
                let (g, h) = (group[k], group[o]);
                // Each edge once, always from the same side.
                if g >= h {
                    continue;
                }
                let (x, y) = (normals[g], normals[h]);
                let n = (x.angle_between(y) / step).ceil().max(1.0) as usize;
                let at: Vec<DVec3> = (0..=n)
                    .map(|i| match i {
                        0 => x,
                        i if i == n => y,
                        i => turn(x, y, i as f64 / n as f64),
                    })
                    .collect();
                for w in at.windows(2) {
                    out.triangle([(p[b], w[0]), (p[a], w[0]), (p[a], w[1])]);
                    out.triangle([(p[b], w[0]), (p[a], w[1]), (p[b], w[1])]);
                    patches[a].push((w[1], w[0]));
                    patches[b].push((w[0], w[1]));
                }
            }
        }
        for (i, patch) in patches.iter().enumerate() {
            let mid = patch.iter().map(|e| e.0 + e.1).sum::<DVec3>();
            let Some(mid) = mid.try_normalize() else {
                continue;
            };
            let wide = patch
                .iter()
                .map(|e| e.0.angle_between(mid))
                .fold(0.0, f64::max);
            let n = (wide / step).ceil().max(1.0) as usize;
            let at = |q: DVec3, k: usize| match k {
                0 => (p[i], mid),
                k if k == n => (p[i], q),
                k => (p[i], turn(mid, q, k as f64 / n as f64)),
            };
            for (a, b) in patch {
                for k in 0..n {
                    out.triangle([at(*a, k), at(*a, k + 1), at(*b, k + 1)]);
                    out.triangle([at(*a, k), at(*b, k + 1), at(*b, k)]);
                }
            }
        }
    }
    Ok(mesh(&out.points, out.triangles, out.normals))
}

/// Points of balls, by the middle of the ball and the direction from it.
#[derive(Default)]
struct Rounded {
    r: f64,
    ids: HashMap<[u32; 3], u32>,
    points: Vec<DVec3>,
    triangles: Vec<[u32; 3]>,
    normals: Vec<[DVec3; 3]>,
}

impl Rounded {
    fn triangle(&mut self, t: [(DVec3, DVec3); 3]) {
        let i = t.map(|(p, n)| {
            let p = p + n * self.r;
            let key = p.as_vec3().to_array().map(|x| (x + 0.0).to_bits());
            *self.ids.entry(key).or_insert_with(|| {
                self.points.push(p);
                self.points.len() as u32 - 1
            })
        });
        if i[0] != i[1] && i[1] != i[2] && i[2] != i[0] {
            self.triangles.push(i);
            self.normals.push(t.map(|p| p.1));
        }
    }
}

/// Mesh of triangles between points; the numbers of the points begin at 1. Triangles that share a point and
/// meet at less than `smooth` degrees look like one round face.
///
/// # Errors
/// Fails for numbers of points that are not there.
pub fn faces(points: &[DVec3], triangles: &[[usize; 3]], smooth: f64) -> Made {
    if triangles.is_empty() {
        return Err("三角形がありません".into());
    }
    if let Some(i) = triangles
        .iter()
        .flatten()
        .find(|i| !(1..=points.len()).contains(i))
    {
        return Err(format!(
            "{i} 番目の点はありません（点は {} 個）",
            points.len()
        ));
    }
    finite(points)?;
    kept(
        Key::Faces(points.to_vec(), triangles.to_vec(), smooth),
        || {
            let index: Vec<[u32; 3]> = triangles.iter().map(|t| t.map(|i| i as u32 - 1)).collect();
            if smooth <= 0.0 {
                return Ok(MeshData {
                    positions: points.iter().map(|p| p.as_vec3().to_array()).collect(),
                    triangles: index,
                    ..MeshData::default()
                });
            }
            // By the area: large faces say more about the shape than slivers.
            let flat: Vec<DVec3> = index
                .iter()
                .map(|t| {
                    let [a, b, c] = t.map(|i| points[i as usize]);
                    (b - a).cross(c - a)
                })
                .collect();
            let mut around: Vec<Vec<u32>> = vec![Vec::new(); points.len()];
            for (k, t) in index.iter().enumerate() {
                t.iter().for_each(|&i| around[i as usize].push(k as u32));
            }
            let least = smooth.min(180.0).to_radians().cos();
            let normals = index
                .par_iter()
                .zip(&flat)
                .map(|(t, own)| {
                    let n = own.normalize_or_zero();
                    t.map(|i| {
                        let near = around[i as usize].iter().map(|&k| flat[k as usize]);
                        let sum: DVec3 =
                            near.filter(|f| f.normalize_or_zero().dot(n) >= least).sum();
                        let sum = sum.normalize_or(n);
                        if sum.dot(n) > 0.0 { sum } else { n }
                    })
                })
                .collect();
            Ok(mesh(points, index, normals))
        },
    )
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;
    use crate::formula::testing::field;

    /// Closed, with this volume and size, and with normals that look the way of the triangles.
    fn check(m: &MeshData, volume: f64, size: DVec3, part: f64, name: &str) {
        assert!(m.is_closed(), "{name}");
        let v = m.volume_area().0;
        assert!((v / volume - 1.0).abs() < part, "{name}: {v} {volume}");
        let [lo, hi] = m.bounds().unwrap().map(|p| p.as_dvec3());
        let d = (hi - lo - size).abs().max_element();
        assert!(d < part * size.max_element(), "{name}: {}", hi - lo);
        for (t, n) in m.triangles.iter().zip(m.normals.as_ref().unwrap()) {
            let [a, b, c] = t.map(|i| glam::Vec3::from(m.positions[i as usize]).as_dvec3());
            let flat = (b - a).cross(c - a);
            if flat.length() < 1e-9 * size.max_element().powi(2) {
                continue;
            }
            for n in n {
                let n = glam::Vec3::from(*n).as_dvec3();
                assert!(flat.normalize().dot(n) > 0.0, "{name}: {flat} {n}");
            }
        }
    }

    #[test]
    fn solids_have_their_volume_and_sharp_edges() {
        let s = |text: &str, size: DVec3, n| solid(&field(text), size, n).unwrap();
        let ball = s("0.5-length(x,y,z)", DVec3::splat(1.1), 40);
        check(&ball, PI / 6.0, DVec3::ONE, 4e-3, "ball");
        // A turned box: no face lies along the grid, and still its edges are where they belong.
        let text = "min(0.3-abs(0.8*x+0.6*z), 0.2-abs(y), 0.4-abs(0.8*z-0.6*x))";
        let wide = DVec3::new(0.96, 0.4, 1.0);
        let b = s(text, DVec3::splat(1.2), 24);
        check(&b, 0.6 * 0.4 * 0.8, wide, 5e-3, "box");
        // The box around it cuts what sticks out.
        let half = s("0.5-length(x,y+0.5,z)", DVec3::new(1.2, 1.0, 1.2), 40);
        check(&half, PI / 12.0, DVec3::new(1.0, 0.5, 1.0), 6e-3, "half");
        // Yes or no is enough.
        let rough = s("length(x,y,z)<0.5", DVec3::splat(1.2), 40);
        assert!((rough.volume_area().0 / (PI / 6.0) - 1.0).abs() < 0.03);
        assert!(rough.is_closed());
        assert!(solid(&field("-1"), DVec3::ONE, 8).is_err());
        assert!(solid(&field("1"), DVec3::ZERO, 8).is_err());
        check(&s("1", DVec3::ONE, 8), 1.0, DVec3::ONE, 1e-6, "all");
        // The same recipe is the same mesh.
        let again = s("0.5-length(x,y,z)", DVec3::splat(1.1), 40);
        assert!(Arc::ptr_eq(&ball, &again));
    }

    #[test]
    fn sheets_close_where_they_meet() {
        let s =
            |x: &str, y: &str, z: &str| sheet(&[field(x), field(y), field(z)], [96, 48]).unwrap();
        let ring = s(
            "(1+0.3*cos(360*v))*cos(360*u)",
            "0.3*sin(360*v)",
            "(1+0.3*cos(360*v))*sin(360*u)",
        );
        let size = DVec3::new(2.6, 0.6, 2.6);
        check(&ring, 2.0 * PI * PI * 0.09, size, 5e-3, "ring");
        let ball = s(
            "sin(180*v)*cos(360*u)",
            "cos(180*v)",
            "sin(180*v)*sin(360*u)",
        );
        check(&ball, 4.0 / 3.0 * PI, DVec3::splat(2.0), 5e-3, "ball");
        assert!(!s("u", "0", "v").is_closed());
        assert!(sheet(&[field("1"), field("1"), field("1")], [4, 4]).is_err());
        let t = tube().volume_area().1;
        assert!((t / PI - 1.0).abs() < 0.01);
    }

    #[test]
    fn hulls_wrap_balls() {
        let mut c = Vec::new();
        for i in 0..8 {
            let s = |b: i32| if i >> b & 1 == 1 { 0.5 } else { -0.5 };
            c.push(DVec3::new(s(0), 2.0 * s(1), 3.0 * s(2)));
        }
        // Points inside and on the faces and edges change nothing.
        c.extend([
            DVec3::ZERO,
            DVec3::new(0.5, 0.2, 0.1),
            DVec3::new(0.5, 1.0, 0.3),
        ]);
        let size = DVec3::new(1.0, 2.0, 3.0);
        let sharp = hull(&c, 0.0).unwrap();
        check(&sharp, 6.0, size, 1e-6, "sharp");
        assert_eq!(sharp.positions.len(), 8);
        // Steiner: volume, faces, edges, corners.
        let r = 0.1;
        let v = 6.0 + 22.0 * r + 24.0 * PI * r * r / 4.0 + 4.0 / 3.0 * PI * r * r * r;
        check(&hull(&c, r).unwrap(), v, size + 2.0 * r, 2e-3, "round");
        let ball = hull(&[DVec3::X], 0.5).unwrap();
        check(&ball, PI / 6.0, DVec3::ONE, 1e-2, "ball");
        let rod = hull(&[DVec3::ZERO, DVec3::new(0.0, 2.0, 0.0)], 0.5).unwrap();
        let v = 0.5 * PI + PI / 6.0;
        check(&rod, v, DVec3::new(1.0, 3.0, 1.0), 1e-2, "rod");
        let plate = [DVec3::ZERO, DVec3::X, DVec3::Z, DVec3::X + DVec3::Z];
        let m = hull(&plate, 0.01).unwrap();
        check(
            &m,
            0.02 + 0.0004 * PI / 2.0,
            DVec3::new(1.02, 0.02, 1.02),
            1e-2,
            "plate",
        );
        assert!(hull(&plate, 0.0).is_err() && hull(&[], 1.0).is_err());
        // Many points on a ball.
        let many: Vec<DVec3> = (0..400)
            .map(|i| {
                let y = 1.0 - (f64::from(i) + 0.5) / 200.0;
                let f = f64::from(i) * 2.399_963;
                let s = (1.0 - y * y).sqrt();
                DVec3::new(s * f.cos(), y, s * f.sin())
            })
            .collect();
        assert!(hull(&many, 0.0).unwrap().is_closed());
        assert!(hull(&many, 0.05).unwrap().is_closed());
    }

    #[test]
    fn triangles_are_taken_as_they_are() {
        let p = [DVec3::ZERO, DVec3::X, DVec3::Y, DVec3::Z];
        let t = [[1, 3, 2], [1, 2, 4], [2, 3, 4], [1, 4, 3]];
        let m = faces(&p, &t, 0.0).unwrap();
        assert!(m.normals.is_none());
        let round = faces(&p, &t, 180.0).unwrap();
        check(&round, 1.0 / 6.0, DVec3::ONE, 1e-6, "round");
        // The angle between a side and the slanted face is about 125°: nothing is joined below it.
        let sharp = faces(&p, &t, 80.0).unwrap();
        assert!(
            sharp
                .normals
                .as_ref()
                .unwrap()
                .iter()
                .all(|n| n[0] == n[1] && n[1] == n[2])
        );
        assert!(m.is_closed() && (m.volume_area().0 - 1.0 / 6.0).abs() < 1e-7);
        assert!(faces(&p, &[[0, 1, 2]], 0.0).is_err() && faces(&p, &[[1, 2, 5]], 0.0).is_err());
    }
}
