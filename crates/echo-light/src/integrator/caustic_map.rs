//! Caustic irradiance map (T-0101, ADR-0004 decision 3, PH-08-051).
//!
//! The light tracer walks paths from the Sun's disk through a chain of `1..max_specular` specular
//! vertices to its first non-specular vertex `D`. For every such arrival on a Lambertian target
//! face, the power per wavelength is added to a grid on that face. The grid is sparse: only the
//! cells that received a path are stored. A cell is a square of side `cell_m` in the tangent
//! coordinates of the face, and it is keyed by the primitive, the face's plane, the side from which
//! the light arrives, and the cell index.
//!
//! Units. A path's deposit `d_i` (W m⁻¹, the power per unit wavelength) is a sample of the spectral
//! irradiance `E(λ)` (W m⁻² m⁻¹) times the cell area. With `M` light paths, the wavelength bin `k`
//! of width `Δ` and the `N` stratified hero wavelengths of width `R = 470 nm / N` per path, the
//! irradiance of a cell is
//!
//! `E_k = (R / (N Δ)) · (1 / M) · Σ_paths Σ_{i : λ_i ∈ k} d_i / A_cell`,
//!
//! where `A_cell` is the area of the cell that lies on the face. The wavelengths `λ_i` are marginally
//! uniform on the sampled range, so `E[Σ_i d_i 1(λ_i ∈ k)] = N Δ/R · ⟨E⟩_k`: the bin value is the
//! bin average of `E`, and the integral over the bins is exact in expectation. Reading the map at a
//! wavelength `λ_j` returns the average over its bin. That is a box smoothing over `Δ`, a bias of the
//! order of `Δ² E''`. The total flux is preserved exactly: `Σ_cells A_cell Σ_k E_k Δ = (R/N)(1/M) Σ d_i`.
//!
//! Targets. Only Lambertian surfaces without clip, exclusion or medium on a plane (an analytic
//! plane or a triangle mesh) are targets. Other surfaces are not read, and their paths are not
//! deposited, so the two estimators classify the same arrivals.
//!
//! Terms: PH-08-051, PH-08-085

use std::collections::{BTreeMap, HashMap};

use echo_core::math::Vec3;
use echo_core::spectral::{LAMBDA_MIN_NM, LAMBDA_RANGE_NM};
use echo_core::units::Length;

use super::HERO_WAVELENGTHS;
use super::light::{LightConfig, walk_path};
use super::path::Frame;
use super::scene::{Primitive, PrimitiveShape, Scene};
use super::surface::SpectralSurface;
use crate::geometry::{Hit, Shape};

/// Light paths per chunk. Chunk sums are added in chunk order, so the map does not depend on the
/// thread count.
const CHUNK_PATHS: usize = 1 << 16;
/// Scale of the quantized normal components (1 nm⁻¹ resolution on the unit normal).
const NORMAL_QUANTUM: f64 = 1e9;
/// Scale of the quantized plane offset (0.1 µm resolution).
const OFFSET_QUANTUM: f64 = 1e7;
/// Tolerance when a unit normal component is treated as zero (orientation canonicalisation).
const NORMAL_EPS: f64 = 1e-9;

/// Settings of the caustic map.
///
/// Terms: PH-08-051
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CausticMapConfig {
    /// Side of a grid cell on the face, in metres (the CLI default is 0.2 mm).
    pub cell_m: f64,
    /// Width of a wavelength bin, in nanometres. It must divide the sampled range (470 nm).
    pub bin_nm: f64,
}

impl Default for CausticMapConfig {
    fn default() -> Self {
        Self {
            cell_m: 0.2e-3,
            bin_nm: 10.0,
        }
    }
}

/// Quantized plane: the canonical unit normal (×1e9) and the offset `n · p` (×1e7).
type PlaneKey = [i64; 4];

/// One cell of the map: the primitive, its plane, the side the light arrives from, and the index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct CellKey {
    prim: u32,
    plane: PlaneKey,
    side: bool,
    ix: i64,
    iy: i64,
}

/// A stored cell: the irradiance per wavelength bin (W m⁻² m⁻¹) and the area of the cell on the face.
#[derive(Debug, Clone, PartialEq)]
struct Cell {
    irradiance: Box<[f64]>,
    area: f64,
}

/// The caustic irradiance map. Read by the path tracer at its Lambertian vertices (see
/// [`crate::integrator::trace_path_mapped`]).
///
/// Terms: PH-08-051
#[derive(Debug, Clone, PartialEq)]
pub struct CausticMap {
    cell_m: f64,
    bin_nm: f64,
    bins: usize,
    max_specular: u32,
    drop_max: u32,
    paths: u32,
    arrivals: u64,
    cells: HashMap<CellKey, Cell>,
}

impl CausticMap {
    /// Side of a cell, in metres.
    ///
    /// Terms: PH-08-051
    pub fn cell_m(&self) -> f64 {
        self.cell_m
    }

    /// Width of a wavelength bin, in nanometres.
    ///
    /// Terms: PH-08-051
    pub fn bin_nm(&self) -> f64 {
        self.bin_nm
    }

    /// Number of wavelength bins.
    ///
    /// Terms: PH-08-051
    pub fn bins(&self) -> usize {
        self.bins
    }

    /// Number of light paths `M` used to build the map.
    ///
    /// Terms: PH-08-051
    pub fn paths(&self) -> u32 {
        self.paths
    }

    /// Number of light paths that arrived on a target (and were deposited).
    ///
    /// Terms: PH-08-051
    pub fn arrivals(&self) -> u64 {
        self.arrivals
    }

    /// Number of stored cells.
    ///
    /// Terms: PH-08-051
    pub fn cell_count(&self) -> usize {
        self.cells.len()
    }

    /// Longest chain of specular vertices that the light tracer can build (`LightConfig::max_depth`
    /// minus one, since the chain must end before the `max_depth`-th vertex).
    ///
    /// Terms: PH-08-051
    pub fn max_specular(&self) -> u32 {
        self.max_specular
    }

    /// Longest chain whose escapes the path tracer discards. It equals `max_specular − 1` for an
    /// unbiased split; other values exist only for the sabotage tests, which must then fail.
    ///
    /// Terms: PH-08-051
    pub fn drop_max(&self) -> u32 {
        self.drop_max
    }

    /// Returns the map with a different discard bound (sabotage tests only).
    ///
    /// Terms: PH-08-051
    pub fn with_drop_max(mut self, drop_max: u32) -> Self {
        self.drop_max = drop_max;
        self
    }

    /// Total power the map holds (W): `Σ_cells A_cell Σ_k E_k Δ`. It equals
    /// [`arrival_flux`] of the same light paths.
    ///
    /// Terms: PH-08-051
    pub fn total_flux(&self) -> f64 {
        let width = self.bin_nm * 1e-9;
        self.cells
            .values()
            .map(|c| c.area * c.irradiance.iter().sum::<f64>() * width)
            .sum()
    }

    /// Irradiance per wavelength bin (W m⁻² m⁻¹) of the cell that `hit` lies in, on the side that
    /// `toward_eye` points to. `None` when `primitive` is not a target or the cell received no path.
    ///
    /// Terms: PH-08-051
    pub(crate) fn lookup(
        &self,
        scene: &Scene,
        primitive: &Primitive,
        hit: &Hit,
        toward_eye: Vec3<f64>,
    ) -> Option<&[f64]> {
        if !caustic_target(primitive) {
            return None;
        }
        let prim = primitive_index(scene, primitive)?;
        let n = canonical_normal(hit.normal.normalized());
        let key = cell_key(prim, n, hit.point, toward_eye.dot(n) > 0.0, self.cell_m);
        self.cells.get(&key).map(|c| &*c.irradiance)
    }

    /// Wavelength bin of `lambda` (clamped to the sampled range).
    ///
    /// Terms: PH-08-051
    pub(crate) fn bin_of(&self, lambda: Length) -> usize {
        bin_index(lambda, self.bin_nm, self.bins)
    }
}

/// Whether a primitive is a target of the map: a Lambertian surface on a plane (analytic or a
/// triangle mesh), without clip, exclusion or attached media.
///
/// Terms: PH-08-051
pub fn caustic_target(primitive: &Primitive) -> bool {
    primitive.clip.is_none()
        && primitive.excluded.is_empty()
        // An image scales the power in the light walk; the map would count it twice (T-0300).
        && primitive.masks.is_empty()
        && primitive.material.reflectance_map.is_none()
        && primitive.material.interior.is_none()
        && primitive.material.exterior.is_none()
        && matches!(primitive.material.surface, SpectralSurface::Lambert { .. })
        && matches!(
            primitive.shape,
            PrimitiveShape::Analytic(Shape::Plane(_)) | PrimitiveShape::Mesh(_)
        )
}

/// Builds the caustic map from the light paths `0..paths` of the stream `seed`.
///
/// Paths are split into fixed chunks; each chunk is summed in path order and the chunk sums are
/// added in chunk order, so the map does not depend on `threads`.
///
/// Terms: PH-08-051, PH-08-085
pub fn build_caustic_map(
    scene: &Scene,
    light: &LightConfig,
    config: &CausticMapConfig,
    paths: u32,
    seed: u64,
    threads: usize,
) -> CausticMap {
    assert!(paths > 0, "paths must be positive");
    assert!(config.cell_m > 0.0, "cell size must be positive");
    let bins = bin_count(config.bin_nm);
    let chunks = (paths as usize).div_ceil(CHUNK_PATHS);
    let batch = threads.max(1);
    let mut partials: Vec<(HashMap<CellKey, Vec<f64>>, u64)> = Vec::with_capacity(chunks);
    let mut start = 0;
    while start < chunks {
        let end = (start + batch).min(chunks);
        let mut done: Vec<(HashMap<CellKey, Vec<f64>>, u64)> = std::thread::scope(|scope| {
            let handles: Vec<_> = (start..end)
                .map(|c| {
                    let lo = c * CHUNK_PATHS;
                    let hi = ((c + 1) * CHUNK_PATHS).min(paths as usize);
                    scope.spawn(move || {
                        chunk_sums(scene, light, config, bins, seed, lo as u32, hi as u32)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("caustic map chunk panicked"))
                .collect()
        });
        partials.append(&mut done);
        start = end;
    }

    let mut flux: HashMap<CellKey, Vec<f64>> = HashMap::new();
    let mut arrivals = 0_u64;
    for (partial, count) in partials {
        arrivals += count;
        for (key, values) in partial {
            let slot = flux.entry(key).or_insert_with(|| vec![0.0; bins]);
            for (s, v) in slot.iter_mut().zip(values) {
                *s += v;
            }
        }
    }

    // E_k = (R / (N Δ)) (1 / M) flux_k / A_cell.
    let scale = LAMBDA_RANGE_NM / (HERO_WAVELENGTHS as f64 * config.bin_nm) / f64::from(paths);
    let mut mesh_planes: BTreeMap<u32, BTreeMap<PlaneKey, Vec<Tri2d>>> = BTreeMap::new();
    for key in flux.keys() {
        if let PrimitiveShape::Mesh(mesh) = &scene.primitives()[key.prim as usize].shape {
            mesh_planes
                .entry(key.prim)
                .or_insert_with(|| build_mesh_planes(mesh));
        }
    }
    let mut cells = HashMap::with_capacity(flux.len());
    for (key, values) in flux {
        let primitive = &scene.primitives()[key.prim as usize];
        let area = match &primitive.shape {
            PrimitiveShape::Analytic(_) => config.cell_m * config.cell_m,
            PrimitiveShape::Mesh(_) => mesh_planes
                .get(&key.prim)
                .and_then(|planes| planes.get(&key.plane))
                .map_or(0.0, |tris| cell_area_tris(tris, &key, config.cell_m)),
        };
        if area <= 0.0 {
            continue;
        }
        let irradiance: Box<[f64]> = values.iter().map(|&f| f * scale / area).collect();
        cells.insert(key, Cell { irradiance, area });
    }

    let max_specular = light.max_depth.saturating_sub(1);
    CausticMap {
        cell_m: config.cell_m,
        bin_nm: config.bin_nm,
        bins,
        max_specular,
        drop_max: max_specular,
        paths,
        arrivals,
        cells,
    }
}

/// Power (W) that the light paths `0..paths` deposit on the targets, summed directly from the
/// walks: `(R/N)(1/M) Σ_arrivals Σ_i d_i`. The map's [`CausticMap::total_flux`] must equal it.
///
/// Terms: PH-08-051
pub fn arrival_flux(scene: &Scene, light: &LightConfig, paths: u32, seed: u64) -> f64 {
    let mut sum = 0.0;
    for k in 0..paths {
        if let Some(w) = accepted_walk(scene, light, seed, k) {
            sum += w.power.iter().sum::<f64>();
        }
    }
    // The stratified wavelengths carry R/N each (R in metres).
    LAMBDA_RANGE_NM * 1e-9 / HERO_WAVELENGTHS as f64 * sum / f64::from(paths)
}

/// Number of bins of width `bin_nm` over the sampled range.
fn bin_count(bin_nm: f64) -> usize {
    assert!(bin_nm > 0.0, "bin width must be positive");
    let bins = LAMBDA_RANGE_NM / bin_nm;
    assert!(
        (bins - bins.round()).abs() < 1e-9 && bins >= 1.0,
        "the bin width must divide the sampled range ({LAMBDA_RANGE_NM} nm)"
    );
    bins.round() as usize
}

/// Bin of `lambda` in `[0, bins)`.
fn bin_index(lambda: Length, bin_nm: f64, bins: usize) -> usize {
    let nm = lambda.value() * 1e9;
    let k = ((nm - LAMBDA_MIN_NM) / bin_nm).floor();
    k.clamp(0.0, (bins - 1) as f64) as usize
}

/// Walk of light path `k`, when it is one the map counts: a medium-free path whose first
/// non-specular vertex is a target after at least one specular vertex.
fn accepted_walk<'a>(
    scene: &'a Scene,
    light: &LightConfig,
    seed: u64,
    k: u32,
) -> Option<super::light::Walk<'a>> {
    let w = walk_path(scene, light, seed, k)?;
    (w.medium_free && w.depth >= 1 && caustic_target(w.primitive)).then_some(w)
}

/// Sums of the paths `lo..hi` of one chunk, in path order: the flux per cell and the number of
/// deposited paths.
fn chunk_sums(
    scene: &Scene,
    light: &LightConfig,
    config: &CausticMapConfig,
    bins: usize,
    seed: u64,
    lo: u32,
    hi: u32,
) -> (HashMap<CellKey, Vec<f64>>, u64) {
    let mut map: HashMap<CellKey, Vec<f64>> = HashMap::new();
    let mut count = 0_u64;
    for k in lo..hi {
        let Some(w) = accepted_walk(scene, light, seed, k) else {
            continue;
        };
        let Some(prim) = primitive_index(scene, w.primitive) else {
            continue;
        };
        let n = canonical_normal(w.hit.normal.normalized());
        let key = cell_key(prim, n, w.hit.point, w.wi.dot(n) > 0.0, config.cell_m);
        let slot = map.entry(key).or_insert_with(|| vec![0.0; bins]);
        for (i, &p) in w.power.iter().enumerate() {
            if p != 0.0 {
                slot[bin_index(w.lambdas[i], config.bin_nm, bins)] += p;
            }
        }
        count += 1;
    }
    (map, count)
}

/// Index of `primitive` in the scene, found by address.
fn primitive_index(scene: &Scene, primitive: &Primitive) -> Option<u32> {
    scene
        .primitives()
        .iter()
        .position(|p| std::ptr::eq(p, primitive))
        .and_then(|i| u32::try_from(i).ok())
}

/// Canonical orientation of a unit normal: the first non-negligible component (z, then y, then x)
/// is positive. Two triangles of one plane then share the same normal.
fn canonical_normal(n: Vec3<f64>) -> Vec3<f64> {
    let flip = if n.z.abs() > NORMAL_EPS {
        n.z < 0.0
    } else if n.y.abs() > NORMAL_EPS {
        n.y < 0.0
    } else {
        n.x < 0.0
    };
    if flip { -n } else { n }
}

/// Quantized plane of a canonical normal `n` through `point`.
fn plane_key(n: Vec3<f64>, point: Vec3<f64>) -> PlaneKey {
    [
        (n.x * NORMAL_QUANTUM).round() as i64,
        (n.y * NORMAL_QUANTUM).round() as i64,
        (n.z * NORMAL_QUANTUM).round() as i64,
        (n.dot(point) * OFFSET_QUANTUM).round() as i64,
    ]
}

/// Cell of `point` on the plane with canonical normal `n`.
fn cell_key(prim: u32, n: Vec3<f64>, point: Vec3<f64>, side: bool, cell_m: f64) -> CellKey {
    let local = Frame::new(n).to_local(point);
    CellKey {
        prim,
        plane: plane_key(n, point),
        side,
        ix: (local.x / cell_m).floor() as i64,
        iy: (local.y / cell_m).floor() as i64,
    }
}

/// Precomputed 2D triangle in its plane's tangent frame with bounding box.
struct Tri2d {
    p: [(f64, f64); 3],
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
}

/// Groups a mesh's triangles by quantized plane key once per mesh.
fn build_mesh_planes(mesh: &crate::geometry::Mesh) -> BTreeMap<PlaneKey, Vec<Tri2d>> {
    let tm = mesh.mesh();
    let mut planes: BTreeMap<PlaneKey, Vec<Tri2d>> = BTreeMap::new();
    for tri in &tm.triangles {
        let c = tri.map(|v| tm.vertices[v as usize]);
        let raw = (c[1] - c[0]).cross(c[2] - c[0]);
        if raw.norm_sq() == 0.0 {
            continue;
        }
        let n = canonical_normal(raw.normalized());
        let pkey = plane_key(n, c[0]);
        let frame = Frame::new(n);
        let p = c.map(|v| {
            let l = frame.to_local(v);
            (l.x, l.y)
        });
        let min_x = p[0].0.min(p[1].0).min(p[2].0);
        let max_x = p[0].0.max(p[1].0).max(p[2].0);
        let min_y = p[0].1.min(p[1].1).min(p[2].1);
        let max_y = p[0].1.max(p[1].1).max(p[2].1);
        planes.entry(pkey).or_default().push(Tri2d {
            p,
            min_x,
            max_x,
            min_y,
            max_y,
        });
    }
    planes
}

/// Area of the cell `key` covered by the pre-bucketed plane triangles `tris`.
fn cell_area_tris(tris: &[Tri2d], key: &CellKey, cell_m: f64) -> f64 {
    let (x0, y0) = (key.ix as f64 * cell_m, key.iy as f64 * cell_m);
    let (x1, y1) = (x0 + cell_m, y0 + cell_m);
    let mut area = 0.0;
    for t in tris {
        if t.max_x <= x0 || t.min_x >= x1 || t.max_y <= y0 || t.min_y >= y1 {
            continue;
        }
        area += clip_area(t.p, (x0, x1), (y0, y1));
    }
    area
}

/// Area of the intersection of the triangle `tri` (in 2D) with the box `[x0, x1] × [y0, y1]`,
/// by Sutherland–Hodgman clipping of the box against the three edges (stack-allocated).
fn clip_area(tri: [(f64, f64); 3], (x0, x1): (f64, f64), (y0, y1): (f64, f64)) -> f64 {
    let s = signed_area(tri);
    if s == 0.0 {
        return 0.0;
    }
    let tri = if s > 0.0 {
        tri
    } else {
        [tri[0], tri[2], tri[1]]
    };
    let mut poly = [(0.0f64, 0.0f64); 8];
    poly[0] = (x0, y0);
    poly[1] = (x1, y0);
    poly[2] = (x1, y1);
    poly[3] = (x0, y1);
    let mut len = 4usize;
    let mut next_poly = [(0.0f64, 0.0f64); 8];
    for k in 0..3 {
        len = clip_half_plane(&poly[..len], &mut next_poly, tri[k], tri[(k + 1) % 3]);
        if len == 0 {
            return 0.0;
        }
        poly[..len].copy_from_slice(&next_poly[..len]);
    }
    signed_area_poly(&poly[..len]).abs()
}

/// Twice the signed area is `cross(b − a, c − a)`; here the area itself.
fn signed_area(t: [(f64, f64); 3]) -> f64 {
    0.5 * ((t[1].0 - t[0].0) * (t[2].1 - t[0].1) - (t[1].1 - t[0].1) * (t[2].0 - t[0].0))
}

/// Signed area of a polygon (shoelace formula).
fn signed_area_poly(p: &[(f64, f64)]) -> f64 {
    let n = p.len();
    let mut s = 0.0;
    for i in 0..n {
        let (a, b) = (p[i], p[(i + 1) % n]);
        s += a.0 * b.1 - b.0 * a.1;
    }
    0.5 * s
}

/// Keeps the part of `poly` on the left of the directed line `a → b` (a counter-clockwise edge).
fn clip_half_plane(
    poly: &[(f64, f64)],
    out: &mut [(f64, f64); 8],
    a: (f64, f64),
    b: (f64, f64),
) -> usize {
    let side = |p: (f64, f64)| (b.0 - a.0) * (p.1 - a.1) - (b.1 - a.1) * (p.0 - a.0);
    let mut len = 0usize;
    let n = poly.len();
    for i in 0..n {
        let cur = poly[i];
        let next = poly[(i + 1) % n];
        let (sc, sn) = (side(cur), side(next));
        if sc >= 0.0 {
            out[len] = cur;
            len += 1;
        }
        if (sc >= 0.0) != (sn >= 0.0) {
            let t = sc / (sc - sn);
            out[len] = (cur.0 + t * (next.0 - cur.0), cur.1 + t * (next.1 - cur.1));
            len += 1;
        }
    }
    len
}
