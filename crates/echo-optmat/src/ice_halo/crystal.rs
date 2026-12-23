//! Ray tracing through ideal hexagonal ice crystals.
//!
//! Terms: PH-08-054, PH-08-113, PH-08-114, PH-08-115
//!
//! A right regular hexagonal prism (plate or column; the aspect ratio is set by
//! `circumradius` and `height`) is traced with geometric optics: Snell
//! refraction, Fresnel reflection and transmission at every face hit, and
//! Stokes `S0`/`S1` tracking where `S1` is the linear polarization along the
//! s-axis (perpendicular to the plane of incidence at each interface, and
//! finally relative to the scattering plane defined by the sun and viewing
//! directions). Absorption is zero (real refractive index), `U` and `V` Stokes
//! parameters are dropped, and diffraction is excluded.
//!
//! Energy bookkeeping: each incident ray carries unit `S0` power. At every
//! interface the powers split with `R + T = 1` for each polarization, so
//! `Σ S0_out + truncated_s0 = 1` for every traced ray. Branches below
//! `min_power` or needing more than `max_internal_hits` internal face hits are
//! added to `truncated_s0` instead of being followed further.

use core::f64::consts::PI;

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::units::{Area, Length};

use crate::fresnel::{self, ComplexIor};

use super::HaloError;
use super::orientation::Orientation;

const SQRT_3: f64 = 1.732_050_807_568_877_2;
/// Refractive index of air, approximated as 1 (standard in halo optics).
const AIR_INDEX: f64 = 1.0;

/// Identifies one face of the hexagonal prism in the crystal local frame.
///
/// Terms: PH-08-054
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FaceId {
    /// Top basal face, local outward normal `(0, 0, +1)`.
    BasalTop,
    /// Bottom basal face, local outward normal `(0, 0, -1)`.
    BasalBottom,
    /// Prism face `k` (`0..=5`) with outward normal
    /// `(cos(k π/3), sin(k π/3), 0)`.
    Prism(u8),
}

/// Coarse face class: basal or prism.
///
/// Terms: PH-08-054
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FaceKind {
    /// Basal face (hexagonal end face).
    Basal,
    /// Prism face (rectangular side face).
    Prism,
}

impl FaceId {
    /// Basal or prism face class.
    ///
    /// Terms: PH-08-054
    pub fn kind(self) -> FaceKind {
        match self {
            FaceId::BasalTop | FaceId::BasalBottom => FaceKind::Basal,
            FaceId::Prism(_) => FaceKind::Prism,
        }
    }
}

/// Classification of an outgoing ray path.
///
/// Terms: PH-08-054, PH-08-113, PH-08-114, PH-08-115
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PathKind {
    /// Externally reflected at the entry face before entering the ice.
    ExternalReflection {
        /// Entry face.
        entry: FaceId,
    },
    /// Entered the ice and exited after internal reflections.
    Transmitted {
        /// Face through which the ray entered.
        entry: FaceId,
        /// Face through which the ray exited.
        exit: FaceId,
    },
}

/// One outgoing ray from a traced incident ray.
///
/// `s0` and `s1` are fractions of the incident ray's power (dimensionless,
/// `s0 >= 0`, `|s1| <= s0`).
///
/// Terms: PH-08-054, PH-08-113, PH-08-114, PH-08-115
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OutgoingRay {
    /// Sky direction (unit vector from observer toward sky, opposite to the
    /// outgoing ray's propagation direction), world frame.
    pub direction: Vec3<f64>,
    /// Stokes `S0`: total outgoing power fraction.
    pub s0: f64,
    /// Stokes `S1`: linear polarization `I_s − I_p` relative to the scattering
    /// plane (positive means s-polarized, perpendicular to the plane containing
    /// the sun and viewing directions).
    pub s1: f64,
    /// Entry/exit classification.
    pub path: PathKind,
    /// Number of internal reflections before exit (0 for direct transmission).
    pub internal_reflections: u32,
}

/// Result of tracing one ray through a crystal.
///
/// Terms: PH-08-054
#[derive(Clone, Debug, PartialEq)]
pub struct CrystalTrace {
    /// Outgoing rays with their power fractions.
    pub rays: Vec<OutgoingRay>,
    /// Truncated `S0` power fraction (depth or power cutoffs).
    pub truncated_s0: f64,
    /// Signed `S1` fraction of the truncated branches (diagnostic).
    pub truncated_s1: f64,
    /// Projected silhouette area of the crystal perpendicular to the sun
    /// direction (m²), equal to the incident beam area represented by this ray.
    pub projected_area: Area,
}

/// Trace limits and truncation controls.
///
/// Terms: PH-08-054
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TraceConfig {
    /// Maximum number of internal face hits processed after entry. Must be at
    /// least 1 (the first hit permits direct transmission).
    pub max_internal_hits: u32,
    /// Branches whose `S0` fraction falls below this value are truncated.
    /// Must satisfy `0 <= min_power <= 1`.
    pub min_power: f64,
}

impl Default for TraceConfig {
    fn default() -> Self {
        Self {
            max_internal_hits: 16,
            min_power: 1e-9,
        }
    }
}

impl TraceConfig {
    pub(crate) fn validate(self) -> Result<(), HaloError> {
        if self.max_internal_hits < 1
            || !self.min_power.is_finite()
            || self.min_power < 0.0
            || self.min_power > 1.0
        {
            Err(HaloError::InvalidConfig)
        } else {
            Ok(())
        }
    }
}

/// Ideal right regular hexagonal prism crystal.
///
/// `circumradius` is the centre-to-vertex radius of the hexagonal cross-section
/// (distance to the prism edges); `height` is the basal-face separation along
/// the c-axis. Local frame: c-axis = `+z`, basal faces at `z = ±height/2`,
/// prism face `k` outward normal `(cos(k π/3), sin(k π/3), 0)` at distance
/// `apothem = circumradius * sqrt(3)/2`.
///
/// Terms: PH-08-054, PH-08-113, PH-08-114, PH-08-115
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HexPrism {
    /// Centre-to-vertex radius of the hexagonal cross-section (m).
    pub circumradius: Length,
    /// Distance between the two basal faces along the c-axis (m).
    pub height: Length,
}

#[derive(Clone, Copy)]
struct FaceData {
    id: FaceId,
    normal: Vec3<f64>,
    offset: f64,
    area: f64,
}

impl HexPrism {
    /// Creates a prism after checking that both dimensions are finite and
    /// strictly positive.
    ///
    /// Terms: PH-08-054
    pub fn new(circumradius: Length, height: Length) -> Result<Self, HaloError> {
        let r = circumradius.value();
        let h = height.value();
        if r.is_finite() && r > 0.0 && h.is_finite() && h > 0.0 {
            Ok(Self {
                circumradius,
                height,
            })
        } else {
            Err(HaloError::InvalidShape)
        }
    }

    /// Builds a plate-like crystal (thin along the c-axis).
    ///
    /// Terms: PH-08-113
    pub fn plate(circumradius: Length, thickness: Length) -> Result<Self, HaloError> {
        Self::new(circumradius, thickness)
    }

    /// Builds a column-like crystal (elongated along the c-axis).
    ///
    /// Terms: PH-08-114
    pub fn column(circumradius: Length, length: Length) -> Result<Self, HaloError> {
        Self::new(circumradius, length)
    }

    pub(crate) fn validate(&self) -> Result<(), HaloError> {
        Self::new(self.circumradius, self.height).map(|_| ())
    }

    /// Distance from the axis to each prism face (inradius), m.
    ///
    /// Terms: PH-08-054
    pub fn apothem(&self) -> Length {
        Length::new(self.circumradius.value() * SQRT_3 * 0.5)
    }

    /// Total surface area of the six prism faces and two basal faces, m².
    ///
    /// Terms: PH-08-054
    pub fn surface_area(&self) -> Area {
        let r = self.circumradius.value();
        let h = self.height.value();
        Area::new(3.0 * SQRT_3 * r * r + 6.0 * r * h)
    }

    /// Area of one face, m².
    ///
    /// Terms: PH-08-054
    pub fn face_area(&self, face: FaceId) -> Area {
        let r = self.circumradius.value();
        let h = self.height.value();
        match face {
            FaceId::BasalTop | FaceId::BasalBottom => Area::new(1.5 * SQRT_3 * r * r),
            FaceId::Prism(_) => Area::new(r * h),
        }
    }

    /// Outward unit normal of a face in the crystal local frame.
    ///
    /// Terms: PH-08-054
    pub fn face_normal(&self, face: FaceId) -> Vec3<f64> {
        match face {
            FaceId::BasalTop => Vec3::new(0.0, 0.0, 1.0),
            FaceId::BasalBottom => Vec3::new(0.0, 0.0, -1.0),
            FaceId::Prism(k) => {
                let phi = f64::from(k % 6) * PI / 3.0;
                Vec3::new(phi.cos(), phi.sin(), 0.0)
            }
        }
    }

    /// Projected silhouette area of the crystal perpendicular to the sun
    /// direction for a given orientation, m².
    ///
    /// Computed as `Σ_f A_f max(0, n_f · s_local)` over the eight faces (exact
    /// for a convex body).
    ///
    /// Terms: PH-08-054, PH-08-113, PH-08-114
    pub fn projected_area(
        &self,
        orientation: &Orientation,
        sun_direction: Vec3<f64>,
    ) -> Result<Area, HaloError> {
        let sun = normalize_direction(sun_direction)?;
        let sun_local = orientation.world_to_local(sun);
        let mut area = 0.0;
        for face in self.faces() {
            let dot = face.normal.dot(sun_local);
            if dot > 0.0 {
                area += face.area * dot;
            }
        }
        Ok(Area::new(area))
    }

    fn faces(&self) -> [FaceData; 8] {
        let r = self.circumradius.value();
        let h = self.height.value();
        let a = r * SQRT_3 * 0.5;
        let basal_area = 1.5 * SQRT_3 * r * r;
        let side_area = r * h;
        let prism = |k: u8| {
            let phi = f64::from(k) * PI / 3.0;
            FaceData {
                id: FaceId::Prism(k),
                normal: Vec3::new(phi.cos(), phi.sin(), 0.0),
                offset: a,
                area: side_area,
            }
        };
        [
            FaceData {
                id: FaceId::BasalTop,
                normal: Vec3::new(0.0, 0.0, 1.0),
                offset: 0.5 * h,
                area: basal_area,
            },
            FaceData {
                id: FaceId::BasalBottom,
                normal: Vec3::new(0.0, 0.0, -1.0),
                offset: 0.5 * h,
                area: basal_area,
            },
            prism(0),
            prism(1),
            prism(2),
            prism(3),
            prism(4),
            prism(5),
        ]
    }

    fn sample_face_point(&self, face: FaceId, u5: f64, u6: f64, u7: f64) -> Vec3<f64> {
        let r = self.circumradius.value();
        let h = self.height.value();
        match face {
            FaceId::BasalTop | FaceId::BasalBottom => {
                let k = ((u5 * 6.0).floor() as usize).min(5);
                let theta_a = PI / 6.0 + k as f64 * PI / 3.0;
                let theta_b = theta_a + PI / 3.0;
                let va = Vec3::new(r * theta_a.cos(), r * theta_a.sin(), 0.0);
                let vb = Vec3::new(r * theta_b.cos(), r * theta_b.sin(), 0.0);
                let s = u6.sqrt();
                let xy = va * ((1.0 - u7) * s) + vb * (u7 * s);
                let z = if matches!(face, FaceId::BasalTop) {
                    0.5 * h
                } else {
                    -0.5 * h
                };
                Vec3::new(xy.x, xy.y, z)
            }
            FaceId::Prism(k) => {
                let phi = f64::from(k % 6) * PI / 3.0;
                let theta_a = phi - PI / 6.0;
                let theta_b = phi + PI / 6.0;
                let va = Vec3::new(r * theta_a.cos(), r * theta_a.sin(), 0.0);
                let vb = Vec3::new(r * theta_b.cos(), r * theta_b.sin(), 0.0);
                let xy = va * (1.0 - u5) + vb * u5;
                let z = (2.0 * u6 - 1.0) * 0.5 * h;
                Vec3::new(xy.x, xy.y, z)
            }
        }
    }

    fn next_face(&self, point: Vec3<f64>, direction: Vec3<f64>) -> Option<(FaceId, f64)> {
        let mut best: Option<(FaceId, f64)> = None;
        for face in self.faces() {
            let denom = face.normal.dot(direction);
            if denom <= 1e-15 {
                continue;
            }
            let t = (face.offset - face.normal.dot(point)) / denom;
            if t >= 0.0 && t.is_finite() && best.is_none_or(|(_, tb)| t < tb) {
                best = Some((face.id, t));
            }
        }
        best
    }
}

fn normalize_direction(v: Vec3<f64>) -> Result<Vec3<f64>, HaloError> {
    let n = v.norm();
    if n.is_finite() && n > 1e-12 {
        Ok(v * (1.0 / n))
    } else {
        Err(HaloError::InvalidDirection)
    }
}

fn perpendicular(k: Vec3<f64>) -> Vec3<f64> {
    let reference = if k.z.abs() < 0.9 {
        Vec3::new(0.0, 0.0, 1.0)
    } else {
        Vec3::new(1.0, 0.0, 0.0)
    };
    let p = k.cross(reference);
    let n = p.norm();
    if n > 1e-12 {
        p * (1.0 / n)
    } else {
        Vec3::new(1.0, 0.0, 0.0)
    }
}

fn s_direction(k: Vec3<f64>, normal: Vec3<f64>, fallback: Vec3<f64>) -> Vec3<f64> {
    let c = k.cross(normal);
    let n = c.norm();
    if n > 1e-12 { c * (1.0 / n) } else { fallback }
}

#[derive(Clone, Copy)]
struct InsideState {
    direction: Vec3<f64>,
    point: Vec3<f64>,
    s0: f64,
    s1: f64,
    ref_basis: Vec3<f64>,
    entry: FaceId,
    depth: u32,
}

#[allow(clippy::too_many_arguments)]
fn emit_ray(
    orientation: &Orientation,
    sun_world: Vec3<f64>,
    k_out_local: Vec3<f64>,
    s0: f64,
    s1: f64,
    ref_basis_local: Vec3<f64>,
    path: PathKind,
    internal_reflections: u32,
    rays: &mut Vec<OutgoingRay>,
) {
    let direction = orientation.local_to_world(-k_out_local).normalized();
    let ref_world = orientation.local_to_world(ref_basis_local);
    let s1_final = project_to_scattering_plane(direction, sun_world, ref_world, s1);
    rays.push(OutgoingRay {
        direction,
        s0,
        s1: s1_final,
        path,
        internal_reflections,
    });
}

fn project_to_scattering_plane(
    sky_direction: Vec3<f64>,
    sun_world: Vec3<f64>,
    ref_world: Vec3<f64>,
    s1: f64,
) -> f64 {
    // Outgoing propagation is -sky_direction, incoming propagation is
    // -sun_world, so the scattering-plane normal is sky_direction × sun_world.
    let normal = sky_direction.cross(sun_world);
    let norm = normal.norm();
    if norm < 1e-12 {
        return s1;
    }
    let e_s = normal * (1.0 / norm);
    let cos_phi = ref_world.dot(e_s);
    s1 * (2.0 * cos_phi * cos_phi - 1.0)
}

/// Traces one incident parallel ray through a crystal at a randomly sampled
/// point of its projected silhouette.
///
/// The entry face is chosen with probability proportional to its projected
/// area `A_f max(0, n_f · s_local)`; the entry point is uniform on that face.
/// The ray is incident from `sun_direction` (unit vector pointing toward the
/// source in the world frame) with unpolarized power `S0 = 1`, `S1 = 0`.
///
/// Random dimensions used: 4 (face selection) and 5, 6, 7 (face point). The
/// orientation sampler uses dimensions 0..=3, so [`super::HaloModel`] can pass
/// the same `(pixel, sample_index)` to both.
///
/// Terms: PH-08-054, PH-08-113, PH-08-114, PH-08-115
#[allow(clippy::too_many_arguments)]
pub fn trace_ray(
    shape: &HexPrism,
    orientation: &Orientation,
    sun_direction: Vec3<f64>,
    n_ice: f64,
    config: &TraceConfig,
    rng: &Rng,
    pixel: u32,
    sample_index: u32,
) -> Result<CrystalTrace, HaloError> {
    shape.validate()?;
    config.validate()?;
    if !(n_ice.is_finite() && n_ice > AIR_INDEX) {
        return Err(HaloError::InvalidRefractiveIndex);
    }
    let sun_world = normalize_direction(sun_direction)?;
    let sun_local = orientation.world_to_local(sun_world);

    let faces = shape.faces();
    let mut weights = [0.0_f64; 8];
    let mut projected_area = 0.0;
    for (i, face) in faces.iter().enumerate() {
        let w = face.area * face.normal.dot(sun_local).max(0.0);
        weights[i] = w;
        projected_area += w;
    }
    if !projected_area.is_finite() || projected_area <= 0.0 {
        return Err(HaloError::InvalidDirection);
    }

    // Choose entry face proportional to projected area.
    let u_face = rng.uniform_f64(pixel, sample_index, 4);
    let target = u_face * projected_area;
    let mut cumulative = 0.0;
    let mut chosen = 0usize;
    for (i, w) in weights.iter().enumerate() {
        if *w <= 0.0 {
            continue;
        }
        cumulative += *w;
        chosen = i;
        if cumulative >= target {
            break;
        }
    }
    let entry_face = faces[chosen].id;
    let entry_normal = faces[chosen].normal;

    let u5 = rng.uniform_f64(pixel, sample_index, 5);
    let u6 = rng.uniform_f64(pixel, sample_index, 6);
    let u7 = rng.uniform_f64(pixel, sample_index, 7);
    let entry_point = shape.sample_face_point(entry_face, u5, u6, u7);

    let mut rays: Vec<OutgoingRay> = Vec::new();
    let mut truncated_s0 = 0.0;
    let mut truncated_s1 = 0.0;
    let min_power = config.min_power;

    // Incident propagation direction (toward the crystal).
    let k_in = -sun_local;
    let cos_i = (-k_in.dot(entry_normal)).clamp(1e-15, 1.0);
    let theta_i = cos_i.acos();
    let entry_energy = fresnel::energy(
        ComplexIor::real(AIR_INDEX),
        ComplexIor::real(n_ice),
        theta_i,
    );
    let e_s = s_direction(k_in, entry_normal, perpendicular(k_in));
    let half = 0.5;
    let i_s = half;
    let i_p = half;

    // External reflection at the entry face.
    let r_s0 = entry_energy.reflectance_s * i_s + entry_energy.reflectance_p * i_p;
    let r_s1 = entry_energy.reflectance_s * i_s - entry_energy.reflectance_p * i_p;
    let k_reflected = (k_in + entry_normal * (2.0 * cos_i)).normalized();
    if r_s0 < min_power {
        truncated_s0 += r_s0;
        truncated_s1 += r_s1;
    } else {
        emit_ray(
            orientation,
            sun_world,
            k_reflected,
            r_s0,
            r_s1,
            e_s,
            PathKind::ExternalReflection { entry: entry_face },
            0,
            &mut rays,
        );
    }

    // Transmitted branch entering the ice.
    let t_s0 = entry_energy.transmittance_s * i_s + entry_energy.transmittance_p * i_p;
    let t_s1 = entry_energy.transmittance_s * i_s - entry_energy.transmittance_p * i_p;
    let eta = AIR_INDEX / n_ice;
    let cos_t = (1.0 - eta * eta * (1.0 - cos_i * cos_i)).max(0.0).sqrt();
    let k_inside = (k_in * eta + entry_normal * (eta * cos_i - cos_t)).normalized();

    let mut stack: Vec<InsideState> = Vec::new();
    if t_s0 < min_power {
        truncated_s0 += t_s0;
        truncated_s1 += t_s1;
    } else {
        stack.push(InsideState {
            direction: k_inside,
            point: entry_point,
            s0: t_s0,
            s1: t_s1,
            ref_basis: e_s,
            entry: entry_face,
            depth: 0,
        });
    }

    while let Some(state) = stack.pop() {
        let Some((hit_face, t)) = shape.next_face(state.point, state.direction) else {
            truncated_s0 += state.s0;
            truncated_s1 += state.s1;
            continue;
        };
        let hit_point = state.point + state.direction * t;
        let hit_normal = shape.face_normal(hit_face);
        let cos_hit = state.direction.dot(hit_normal).clamp(0.0, 1.0);
        if cos_hit <= 1e-15 {
            // Grazing hit: treat as truncated rather than producing NaNs.
            truncated_s0 += state.s0;
            truncated_s1 += state.s1;
            continue;
        }
        let theta_hit = cos_hit.acos();
        let energy = fresnel::energy(
            ComplexIor::real(n_ice),
            ComplexIor::real(AIR_INDEX),
            theta_hit,
        );
        let hit_es = s_direction(state.direction, hit_normal, state.ref_basis);
        let cos_phi = state.ref_basis.dot(hit_es);
        let q_s = state.s1 * (2.0 * cos_phi * cos_phi - 1.0);
        let i_s = 0.5 * (state.s0 + q_s);
        let i_p = 0.5 * (state.s0 - q_s);

        // Reflected branch (continues inside).
        let refl_s0 = energy.reflectance_s * i_s + energy.reflectance_p * i_p;
        let refl_s1 = energy.reflectance_s * i_s - energy.reflectance_p * i_p;
        if refl_s0 < min_power {
            truncated_s0 += refl_s0;
            truncated_s1 += refl_s1;
        } else if state.depth + 1 < config.max_internal_hits {
            let k_reflected = (state.direction - hit_normal * (2.0 * cos_hit)).normalized();
            stack.push(InsideState {
                direction: k_reflected,
                point: hit_point,
                s0: refl_s0,
                s1: refl_s1,
                ref_basis: hit_es,
                entry: state.entry,
                depth: state.depth + 1,
            });
        } else {
            truncated_s0 += refl_s0;
            truncated_s1 += refl_s1;
        }

        // Transmitted (exiting) branch.
        let sin_i_sq = 1.0 - cos_hit * cos_hit;
        let n_sin_i_sq = n_ice * n_ice * sin_i_sq;
        if n_sin_i_sq < 1.0 {
            let trans_s0 = energy.transmittance_s * i_s + energy.transmittance_p * i_p;
            let trans_s1 = energy.transmittance_s * i_s - energy.transmittance_p * i_p;
            if trans_s0 > 0.0 {
                if trans_s0 < min_power {
                    truncated_s0 += trans_s0;
                    truncated_s1 += trans_s1;
                } else {
                    let cos_t_out = (1.0 - n_sin_i_sq).max(0.0).sqrt();
                    let k_out = (state.direction * n_ice
                        + hit_normal * (cos_t_out - n_ice * cos_hit))
                        .normalized();
                    emit_ray(
                        orientation,
                        sun_world,
                        k_out,
                        trans_s0,
                        trans_s1,
                        hit_es,
                        PathKind::Transmitted {
                            entry: state.entry,
                            exit: hit_face,
                        },
                        state.depth,
                        &mut rays,
                    );
                }
            }
        }
    }

    Ok(CrystalTrace {
        rays,
        truncated_s0,
        truncated_s1,
        projected_area: Area::new(projected_area),
    })
}
