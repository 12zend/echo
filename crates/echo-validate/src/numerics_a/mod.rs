//! Numerical analysis foundations: governing equations, boundaries, schemes and stability.
//!
//! Terms: PH-30-001, PH-30-002, PH-30-003, PH-30-004, PH-30-005, PH-30-006,
//! PH-30-007, PH-30-008, PH-30-009, PH-30-010, PH-30-011, PH-30-012, PH-30-013,
//! PH-30-014

use core::fmt;

use echo_core::frames::{CameraRelative, FrameTree};
use echo_core::math::{Quat, RigidTransform, Vec3};
use echo_core::units::{Acceleration, Length, Time, Velocity};

/// Error of a numerics model.
#[derive(Debug, Clone, PartialEq)]
pub struct NumericsError(pub String);

impl NumericsError {
    /// Creates an error with a message.
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for NumericsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for NumericsError {}

/// Result of the explicit one-dimensional diffusion experiment.
///
/// Terms: PH-30-001, PH-30-002
#[derive(Debug, Clone, PartialEq)]
pub struct DiffusionRun {
    /// Grid spacing (m).
    pub dx: Length,
    /// Time step (s).
    pub dt: Time,
    /// Number of steps.
    pub steps: usize,
    /// Time of the final profile (s).
    pub final_time: Time,
    /// Initial Gaussian profile (dimensionless, peak 1).
    pub initial: Vec<f64>,
    /// Final profile (dimensionless).
    pub final_profile: Vec<f64>,
}

/// Solves `u_t = D u_xx` with a Gaussian initial state of width `sigma0` and zero ends.
///
/// Terms: PH-30-001, PH-30-002
pub fn diffuse_gaussian(
    diffusivity_m2_s: f64,
    length: Length,
    grid_points: usize,
    duration: Time,
    sigma0: Length,
) -> Result<DiffusionRun, NumericsError> {
    let l = length.value();
    let s = sigma0.value();
    let t_end = duration.value();
    if !(diffusivity_m2_s.is_finite() && diffusivity_m2_s > 0.0) {
        return Err(NumericsError::new("diffusivity must be positive"));
    }
    if !(l.is_finite() && l > 0.0 && s.is_finite() && s > 0.0 && t_end.is_finite() && t_end > 0.0) {
        return Err(NumericsError::new(
            "length, sigma0 and duration must be positive",
        ));
    }
    if grid_points < 5 {
        return Err(NumericsError::new("grid_points must be >= 5"));
    }
    if s * 6.0 > l * 0.5 {
        return Err(NumericsError::new("sigma0 too large for the domain"));
    }
    let dx = l / (grid_points - 1) as f64;
    let r = 0.1;
    let dt = r * dx * dx / diffusivity_m2_s;
    let steps = (t_end / dt).ceil() as usize;
    if steps == 0 {
        return Err(NumericsError::new("duration shorter than one step"));
    }
    let x0 = 0.5 * l;
    let initial: Vec<f64> = (0..grid_points)
        .map(|i| {
            let x = i as f64 * dx;
            (-(x - x0).powi(2) / (2.0 * s * s)).exp()
        })
        .collect();
    let mut prev = initial.clone();
    let mut next = vec![0.0; grid_points];
    for _ in 0..steps {
        next[0] = 0.0;
        next[grid_points - 1] = 0.0;
        for i in 1..grid_points - 1 {
            next[i] = prev[i] + r * (prev[i - 1] - 2.0 * prev[i] + prev[i + 1]);
        }
        core::mem::swap(&mut prev, &mut next);
    }
    Ok(DiffusionRun {
        dx: Length::new(dx),
        dt: Time::new(dt),
        steps,
        final_time: Time::new(steps as f64 * dt),
        initial,
        final_profile: prev,
    })
}

/// Signed distance (m) from a point to an analytic sphere surface: negative inside.
///
/// Terms: PH-30-003
pub fn sphere_signed_distance(center_m: Vec3<f64>, radius_m: f64, point_m: Vec3<f64>) -> f64 {
    (point_m - center_m).norm() - radius_m
}

/// Whether a point is inside or on an analytic sphere.
///
/// Terms: PH-30-003
pub fn sphere_contains(center_m: Vec3<f64>, radius_m: f64, point_m: Vec3<f64>) -> bool {
    sphere_signed_distance(center_m, radius_m, point_m) <= 0.0
}

/// A triangle of an indexed polygonal mesh; positions are metres.
///
/// Terms: PH-30-003
#[derive(Debug, Clone, PartialEq)]
pub struct TriangleMesh {
    /// Vertex positions (m).
    pub vertices: Vec<Vec3<f64>>,
    /// Triangle vertex indices.
    pub triangles: Vec<[usize; 3]>,
}

impl TriangleMesh {
    /// Builds a convex closed polyhedral approximation of a sphere centred at the origin.
    ///
    /// Starts from an octahedron and subdivides each triangle `subdivisions` times,
    /// projecting new vertices onto the sphere. A convex closed mesh is assumed.
    ///
    /// Terms: PH-30-003
    pub fn icosphere(radius_m: f64, subdivisions: u32) -> Result<Self, NumericsError> {
        if !(radius_m.is_finite() && radius_m > 0.0) {
            return Err(NumericsError::new("radius must be positive"));
        }
        if subdivisions > 5 {
            return Err(NumericsError::new("subdivisions must be <= 5"));
        }
        let mut vertices = vec![
            Vec3::new(0.0, 0.0, radius_m),
            Vec3::new(0.0, 0.0, -radius_m),
            Vec3::new(radius_m, 0.0, 0.0),
            Vec3::new(-radius_m, 0.0, 0.0),
            Vec3::new(0.0, radius_m, 0.0),
            Vec3::new(0.0, -radius_m, 0.0),
        ];
        let mut triangles: Vec<[usize; 3]> = vec![
            [0, 2, 4],
            [0, 4, 3],
            [0, 3, 5],
            [0, 5, 2],
            [1, 4, 2],
            [1, 3, 4],
            [1, 5, 3],
            [1, 2, 5],
        ];
        for _ in 0..subdivisions {
            let mut next = Vec::with_capacity(triangles.len() * 4);
            let midpoint = |a: usize, b: usize, vertices: &mut Vec<Vec3<f64>>| -> usize {
                let m = (vertices[a] + vertices[b]) * 0.5;
                let scaled = m * (radius_m / m.norm());
                vertices.push(scaled);
                vertices.len() - 1
            };
            for [a, b, c] in triangles {
                let ab = midpoint(a, b, &mut vertices);
                let bc = midpoint(b, c, &mut vertices);
                let ca = midpoint(c, a, &mut vertices);
                next.push([a, ab, ca]);
                next.push([b, bc, ab]);
                next.push([c, ca, bc]);
                next.push([ab, bc, ca]);
            }
            triangles = next;
        }
        Ok(Self {
            vertices,
            triangles,
        })
    }

    /// Signed distance (m) to the mesh surface. The mesh is convex and outward-oriented.
    ///
    /// Terms: PH-30-003
    pub fn signed_distance(&self, point: Vec3<f64>) -> f64 {
        let mut nearest = f64::INFINITY;
        let mut inside = true;
        for tri in &self.triangles {
            let (a, b, c) = (
                self.vertices[tri[0]],
                self.vertices[tri[1]],
                self.vertices[tri[2]],
            );
            let normal = (b - a).cross(c - a);
            let len = normal.norm();
            if len > 0.0 && normal.dot(point - a) > 0.0 {
                inside = false;
            }
            let d = distance_point_triangle(point, a, b, c);
            if d < nearest {
                nearest = d;
            }
        }
        if inside { -nearest } else { nearest }
    }
}

fn distance_point_triangle(p: Vec3<f64>, a: Vec3<f64>, b: Vec3<f64>, c: Vec3<f64>) -> f64 {
    // Ericson, Real-Time Collision Detection (2005), closest point on a triangle.
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (p - a).norm();
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (p - b).norm();
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (p - (a + ab * v)).norm();
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (p - c).norm();
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (p - (a + ac * w)).norm();
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (p - (b + (c - b) * w)).norm();
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    (p - (a + ab * v + ac * w)).norm()
}

/// Boundary treatment of the one-dimensional heat equation.
///
/// Terms: PH-30-004
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ThermalBoundary {
    /// Fixed temperature values (K) at both ends.
    Dirichlet {
        /// Left end temperature (K).
        left: f64,
        /// Right end temperature (K).
        right: f64,
    },
    /// Periodic wrap from the right end to the left end.
    Periodic,
}

/// Result of a one-dimensional heat equation run.
///
/// Terms: PH-30-004
#[derive(Debug, Clone, PartialEq)]
pub struct HeatRun {
    /// Final profile (K).
    pub final_profile: Vec<f64>,
    /// Initial profile (K).
    pub initial: Vec<f64>,
}

/// Advances a one-dimensional heat equation with explicit FTCS and the given boundary treatment.
///
/// Terms: PH-30-004
pub fn heat_1d(
    initial: &[f64],
    diffusivity_m2_s: f64,
    dx: Length,
    dt: Time,
    steps: usize,
    boundary: ThermalBoundary,
) -> Result<HeatRun, NumericsError> {
    let n = initial.len();
    let dx_v = dx.value();
    let dt_v = dt.value();
    if n < 3 {
        return Err(NumericsError::new("grid must have at least 3 points"));
    }
    if !(diffusivity_m2_s > 0.0 && dx_v > 0.0 && dt_v > 0.0) {
        return Err(NumericsError::new(
            "diffusivity, dx and dt must be positive",
        ));
    }
    let r = diffusivity_m2_s * dt_v / (dx_v * dx_v);
    if r > 0.5 {
        return Err(NumericsError::new(
            "explicit FTCS is unstable: diffusivity * dt / dx^2 > 0.5",
        ));
    }
    let mut cur = initial.to_vec();
    let mut next = vec![0.0; n];
    for _ in 0..steps {
        match boundary {
            ThermalBoundary::Dirichlet { left, right } => {
                next[0] = left;
                next[n - 1] = right;
                for i in 1..n - 1 {
                    next[i] = cur[i] + r * (cur[i - 1] - 2.0 * cur[i] + cur[i + 1]);
                }
            }
            ThermalBoundary::Periodic => {
                for i in 0..n {
                    let im = (i + n - 1) % n;
                    let ip = (i + 1) % n;
                    next[i] = cur[i] + r * (cur[im] - 2.0 * cur[i] + cur[ip]);
                }
            }
        }
        core::mem::swap(&mut cur, &mut next);
    }
    Ok(HeatRun {
        final_profile: cur,
        initial: initial.to_vec(),
    })
}

/// One-dimensional constitutive law: stress (Pa) from strain and strain rate (1/s).
///
/// Terms: PH-30-007
pub trait ConstitutiveLaw {
    /// Uniaxial stress (Pa) for a uniaxial strain and strain rate.
    fn stress_pa(&self, strain: f64, strain_rate_per_s: f64) -> f64;
    /// Dissipated power per unit volume (W/m^3) at a strain rate.
    fn dissipated_power_w_per_m3(&self, strain_rate_per_s: f64) -> f64;
    /// Stored elastic energy per unit volume (J/m^3) at a strain.
    fn stored_energy_j_per_m3(&self, strain: f64) -> f64;
}

/// Linear elastic solid: sigma = E * epsilon.
///
/// Terms: PH-30-007
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearElastic {
    /// Young's modulus (Pa).
    pub youngs_modulus_pa: f64,
}

impl ConstitutiveLaw for LinearElastic {
    fn stress_pa(&self, strain: f64, _strain_rate_per_s: f64) -> f64 {
        self.youngs_modulus_pa * strain
    }
    fn dissipated_power_w_per_m3(&self, _strain_rate_per_s: f64) -> f64 {
        0.0
    }
    fn stored_energy_j_per_m3(&self, strain: f64) -> f64 {
        0.5 * self.youngs_modulus_pa * strain * strain
    }
}

/// Linear viscous fluid: sigma = mu * strain_rate.
///
/// Terms: PH-30-007
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearViscous {
    /// Dynamic viscosity (Pa s).
    pub viscosity_pa_s: f64,
}

impl ConstitutiveLaw for LinearViscous {
    fn stress_pa(&self, _strain: f64, strain_rate_per_s: f64) -> f64 {
        self.viscosity_pa_s * strain_rate_per_s
    }
    fn dissipated_power_w_per_m3(&self, strain_rate_per_s: f64) -> f64 {
        self.viscosity_pa_s * strain_rate_per_s * strain_rate_per_s
    }
    fn stored_energy_j_per_m3(&self, _strain: f64) -> f64 {
        0.0
    }
}

/// External field returning acceleration (m/s^2) as a function of time (s) and position (m).
///
/// Terms: PH-30-006
pub trait ExternalField {
    /// Acceleration at `time` and `position`.
    fn acceleration(&self, time: Time, position_m: Vec3<f64>) -> Vec3<f64>;
}

/// Uniform gravitational acceleration.
///
/// Terms: PH-30-006
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UniformGravity {
    /// Gravitational acceleration (m/s^2).
    pub gravity: Acceleration,
}

impl ExternalField for UniformGravity {
    fn acceleration(&self, _time: Time, _position_m: Vec3<f64>) -> Vec3<f64> {
        let g = self.gravity.value();
        Vec3::new(0.0, -g, 0.0)
    }
}

/// Uniform gravity plus a time-harmonic driving acceleration in x.
///
/// Terms: PH-30-006
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HarmonicField {
    /// Steady gravity (m/s^2).
    pub gravity: Acceleration,
    /// Drive amplitude (m/s^2).
    pub amplitude: Acceleration,
    /// Angular frequency (rad/s).
    pub angular_frequency: f64,
}

impl ExternalField for HarmonicField {
    fn acceleration(&self, time: Time, _position_m: Vec3<f64>) -> Vec3<f64> {
        Vec3::new(
            self.amplitude.value() * (self.angular_frequency * time.value()).cos(),
            -self.gravity.value(),
            0.0,
        )
    }
}

/// Result of integrating a particle under an external field with velocity Verlet.
///
/// Terms: PH-30-006
#[derive(Debug, Clone, PartialEq)]
pub struct FallingRun {
    /// Sample times (s).
    pub times: Vec<Time>,
    /// Positions (m).
    pub positions: Vec<Vec3<f64>>,
    /// Velocities (m/s).
    pub velocities: Vec<Vec3<f64>>,
}

/// Integrates a point mass from rest under `field` with velocity Verlet, evaluating the field
/// at step boundaries (the synchronisation points).
///
/// Terms: PH-30-006
pub fn integrate_field(
    field: &dyn ExternalField,
    position0_m: Vec3<f64>,
    velocity0_m_s: Vec3<f64>,
    dt: Time,
    steps: usize,
) -> Result<FallingRun, NumericsError> {
    let h = dt.value();
    if !(h.is_finite() && h > 0.0) {
        return Err(NumericsError::new("dt must be positive"));
    }
    let mut x = position0_m;
    let mut v = velocity0_m_s;
    let mut t = Time::new(0.0);
    let mut a = field.acceleration(t, x);
    let mut times = Vec::with_capacity(steps + 1);
    let mut positions = Vec::with_capacity(steps + 1);
    let mut velocities = Vec::with_capacity(steps + 1);
    times.push(t);
    positions.push(x);
    velocities.push(v);
    for _ in 0..steps {
        x = x + v * h + a * (0.5 * h * h);
        let t_next = Time::new(t.value() + h);
        let a_next = field.acceleration(t_next, x);
        v = v + (a + a_next) * (0.5 * h);
        t = t_next;
        a = a_next;
        times.push(t);
        positions.push(x);
        velocities.push(v);
    }
    Ok(FallingRun {
        times,
        positions,
        velocities,
    })
}

/// Scale class of a characteristic length.
///
/// Terms: PH-30-008
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ScaleClass {
    /// Below 1 micrometre.
    Microscopic,
    /// From 1 micrometre to 1 kilometre.
    Continuum,
    /// Above 1 kilometre.
    Planetary,
}

/// Classifies a characteristic length (m) into a scale class.
///
/// Terms: PH-30-008
pub fn classify_scale(length: Length) -> Result<ScaleClass, NumericsError> {
    let l = length.value();
    if !(l.is_finite() && l > 0.0) {
        return Err(NumericsError::new(
            "characteristic length must be positive and finite",
        ));
    }
    if l < 1e-6 {
        Ok(ScaleClass::Microscopic)
    } else if l < 1e3 {
        Ok(ScaleClass::Continuum)
    } else {
        Ok(ScaleClass::Planetary)
    }
}

/// Camera-relative conversion error (m) for two points separated by `separation` in a frame
/// 1 AU from the root, seen by a camera near that frame.
///
/// Terms: PH-30-008
pub fn camera_relative_separation_error(separation: Length) -> Result<f64, NumericsError> {
    const AU_M: f64 = 149_597_870_700.0;
    let s = separation.value();
    if !(s.is_finite() && s > 0.0) {
        return Err(NumericsError::new("separation must be positive"));
    }
    let mut tree = FrameTree::new("root");
    let planet = tree.add_frame(
        "planet",
        tree.root(),
        RigidTransform::new(Quat::identity(), Vec3::new(AU_M, 0.0, 0.0)),
    );
    let camera = tree.add_frame(
        "camera",
        planet,
        RigidTransform::new(Quat::identity(), Vec3::new(-2000.0, 1000.0, 10.0)),
    );
    let cam = CameraRelative::new(&tree, camera);
    let p1 = Vec3::new(100.0, 200.0, 300.0);
    let p2 = Vec3::new(100.0 + s, 200.0, 300.0);
    let c1 = cam.to_camera_relative_f32(planet, p1);
    let c2 = cam.to_camera_relative_f32(planet, p2);
    let d32 = Vec3::new(
        f64::from(c2.x) - f64::from(c1.x),
        f64::from(c2.y) - f64::from(c1.y),
        f64::from(c2.z) - f64::from(c1.z),
    );
    let exact = cam.to_camera_f64(planet, p2) - cam.to_camera_f64(planet, p1);
    Ok((d32 - exact).norm())
}

/// Central difference derivative of a sampled function on a uniform grid of spacing `h`.
///
/// Terms: PH-30-009
pub fn central_difference(values: &[f64], i: usize, h: f64) -> Option<f64> {
    if i == 0 || i + 1 >= values.len() || !h.is_finite() || h <= 0.0 {
        return None;
    }
    Some((values[i + 1] - values[i - 1]) / (2.0 * h))
}

/// First-order upwind derivative for positive velocity from a sampled function.
///
/// Terms: PH-30-009
pub fn upwind_difference_first(values: &[f64], i: usize, h: f64) -> Option<f64> {
    if i == 0 || i >= values.len() || !h.is_finite() || h <= 0.0 {
        return None;
    }
    Some((values[i] - values[i - 1]) / h)
}

/// Harmonic oscillator trajectories from two one-step integrators.
///
/// Terms: PH-30-010, PH-30-011
#[derive(Debug, Clone, PartialEq)]
pub struct OscillatorRun {
    /// Sample times (s).
    pub times: Vec<Time>,
    /// Positions (m).
    pub positions: Vec<f64>,
    /// Velocities (m/s).
    pub velocities: Vec<f64>,
}

/// Integrates x'' = -omega^2 x with explicit Euler.
///
/// Terms: PH-30-010, PH-30-011
pub fn oscillator_euler(
    omega_rad_s: f64,
    x0_m: f64,
    dt: Time,
    steps: usize,
) -> Result<OscillatorRun, NumericsError> {
    if !(omega_rad_s.is_finite() && omega_rad_s > 0.0) {
        return Err(NumericsError::new("omega must be positive"));
    }
    let h = dt.value();
    if !(h.is_finite() && h > 0.0) {
        return Err(NumericsError::new("dt must be positive"));
    }
    let (mut x, mut v) = (x0_m, 0.0);
    let (mut times, mut positions, mut velocities) = (Vec::new(), Vec::new(), Vec::new());
    times.push(Time::new(0.0));
    positions.push(x);
    velocities.push(v);
    for i in 1..=steps {
        let a = -omega_rad_s * omega_rad_s * x;
        x += h * v;
        v += h * a;
        times.push(Time::new(i as f64 * h));
        positions.push(x);
        velocities.push(v);
    }
    Ok(OscillatorRun {
        times,
        positions,
        velocities,
    })
}

/// Integrates x'' = -omega^2 x with Störmer-Verlet (symplectic, second order).
///
/// Terms: PH-30-010, PH-30-011
pub fn oscillator_verlet(
    omega_rad_s: f64,
    x0_m: f64,
    dt: Time,
    steps: usize,
) -> Result<OscillatorRun, NumericsError> {
    if !(omega_rad_s.is_finite() && omega_rad_s > 0.0) {
        return Err(NumericsError::new("omega must be positive"));
    }
    let h = dt.value();
    if !(h.is_finite() && h > 0.0) {
        return Err(NumericsError::new("dt must be positive"));
    }
    let (mut x, mut v) = (x0_m, 0.0);
    let (mut times, mut positions, mut velocities) = (Vec::new(), Vec::new(), Vec::new());
    times.push(Time::new(0.0));
    positions.push(x);
    velocities.push(v);
    for i in 1..=steps {
        v -= 0.5 * h * omega_rad_s * omega_rad_s * x;
        x += h * v;
        v -= 0.5 * h * omega_rad_s * omega_rad_s * x;
        times.push(Time::new(i as f64 * h));
        positions.push(x);
        velocities.push(v);
    }
    Ok(OscillatorRun {
        times,
        positions,
        velocities,
    })
}

/// Result of a linear advection run for one sine mode.
///
/// Terms: PH-30-012
#[derive(Debug, Clone, PartialEq)]
pub struct AdvectionModeRun {
    /// Amplitude measured from the first harmonic at each sample time.
    pub amplitudes: Vec<f64>,
    /// Sample times (s).
    pub times: Vec<Time>,
    /// Grid spacing (m).
    pub dx: Length,
    /// Time step (s).
    pub dt: Time,
}

/// Amplifies a single sine mode on a periodic grid by one advection step with the first-order
/// upwind scheme (positive velocity).
///
/// Terms: PH-30-012
pub fn upwind_amplitude_factor(courant: f64, k_dx: f64) -> f64 {
    let g_re = 1.0 - courant + courant * k_dx.cos();
    let g_im = -courant * k_dx.sin();
    (g_re * g_re + g_im * g_im).sqrt()
}

/// Amplifies a single sine mode by one step with the second-order Lax-Wendroff scheme.
///
/// Terms: PH-30-012
pub fn lax_wendroff_amplitude_factor(courant: f64, k_dx: f64) -> f64 {
    let g_re = 1.0 - courant * courant * (1.0 - k_dx.cos());
    let g_im = -courant * k_dx.sin();
    (g_re * g_re + g_im * g_im).sqrt()
}

/// Runs linear advection `u_t + c u_x = 0` on a periodic grid with first-order upwind from a
/// sine initial mode, returning the amplitude of the Fourier mode at sample times.
///
/// Terms: PH-30-012
pub fn advect_sine_upwind(
    speed: Velocity,
    courant: f64,
    mode: usize,
    grid_points: usize,
    steps: usize,
    sample_every: usize,
) -> Result<AdvectionModeRun, NumericsError> {
    let c = speed.value();
    if !(c.is_finite() && c > 0.0) {
        return Err(NumericsError::new("speed must be positive"));
    }
    if grid_points < 16 || grid_points % 2 != 0 {
        return Err(NumericsError::new("grid_points must be even and >= 16"));
    }
    if !(courant.is_finite() && courant > 0.0 && courant <= 1.0) {
        return Err(NumericsError::new("courant must be in (0, 1]"));
    }
    if mode == 0 || mode >= grid_points / 2 {
        return Err(NumericsError::new("mode must be in 1..grid_points/2"));
    }
    let length = 1.0;
    let dx = length / grid_points as f64;
    let dt = courant * dx / c;
    let k = core::f64::consts::TAU * mode as f64 / length;
    let mut u: Vec<f64> = (0..grid_points)
        .map(|j| (k * j as f64 * dx).sin())
        .collect();
    let amplitude = |field: &[f64]| -> f64 {
        let mut re = 0.0;
        let mut im = 0.0;
        for (j, &v) in field.iter().enumerate() {
            let angle = k * j as f64 * dx;
            re += v * angle.cos();
            im -= v * angle.sin();
        }
        2.0 * (re * re + im * im).sqrt() / grid_points as f64
    };
    let mut amplitudes = vec![amplitude(&u)];
    let mut times = vec![Time::new(0.0)];
    for n in 1..=steps {
        let mut next = vec![0.0; grid_points];
        for j in 0..grid_points {
            let jm = (j + grid_points - 1) % grid_points;
            next[j] = u[j] - courant * (u[j] - u[jm]);
        }
        u = next;
        if n % sample_every == 0 || n == steps {
            amplitudes.push(amplitude(&u));
            times.push(Time::new(n as f64 * dt));
        }
    }
    Ok(AdvectionModeRun {
        amplitudes,
        times,
        dx: Length::new(dx),
        dt: Time::new(dt),
    })
}

/// Runs linear advection with Lax-Wendroff; returns the mode amplitude at sample times.
///
/// Terms: PH-30-012
pub fn advect_sine_lax_wendroff(
    speed: Velocity,
    courant: f64,
    mode: usize,
    grid_points: usize,
    steps: usize,
    sample_every: usize,
) -> Result<AdvectionModeRun, NumericsError> {
    let c = speed.value();
    if !(c.is_finite() && c > 0.0) {
        return Err(NumericsError::new("speed must be positive"));
    }
    if grid_points < 16 || grid_points % 2 != 0 {
        return Err(NumericsError::new("grid_points must be even and >= 16"));
    }
    if !(courant.is_finite() && courant > 0.0 && courant <= 1.0) {
        return Err(NumericsError::new("courant must be in (0, 1]"));
    }
    if mode == 0 || mode >= grid_points / 2 {
        return Err(NumericsError::new("mode must be in 1..grid_points/2"));
    }
    let length = 1.0;
    let dx = length / grid_points as f64;
    let dt = courant * dx / c;
    let k = core::f64::consts::TAU * mode as f64 / length;
    let mut u: Vec<f64> = (0..grid_points)
        .map(|j| (k * j as f64 * dx).sin())
        .collect();
    let amplitude = |field: &[f64]| -> f64 {
        let mut re = 0.0;
        let mut im = 0.0;
        for (j, &v) in field.iter().enumerate() {
            let angle = k * j as f64 * dx;
            re += v * angle.cos();
            im -= v * angle.sin();
        }
        2.0 * (re * re + im * im).sqrt() / grid_points as f64
    };
    let mut amplitudes = vec![amplitude(&u)];
    let mut times = vec![Time::new(0.0)];
    let c2 = 0.5 * courant * courant;
    for n in 1..=steps {
        let mut next = vec![0.0; grid_points];
        for j in 0..grid_points {
            let jm = (j + grid_points - 1) % grid_points;
            let jp = (j + 1) % grid_points;
            next[j] = u[j] - 0.5 * courant * (u[jp] - u[jm]) + c2 * (u[jp] - 2.0 * u[j] + u[jm]);
        }
        u = next;
        if n % sample_every == 0 || n == steps {
            amplitudes.push(amplitude(&u));
            times.push(Time::new(n as f64 * dt));
        }
    }
    Ok(AdvectionModeRun {
        amplitudes,
        times,
        dx: Length::new(dx),
        dt: Time::new(dt),
    })
}

/// Samples a cosine at `sample_rate_hz` (with optional box prefilter of one sample interval).
///
/// Terms: PH-30-013
pub fn sample_cosine(
    frequency_hz: f64,
    sample_rate_hz: f64,
    samples: usize,
    prefilter: bool,
) -> Result<Vec<f64>, NumericsError> {
    if !(frequency_hz.is_finite() && frequency_hz >= 0.0) {
        return Err(NumericsError::new("frequency must be non-negative"));
    }
    if !(sample_rate_hz.is_finite() && sample_rate_hz > 0.0) {
        return Err(NumericsError::new("sample rate must be positive"));
    }
    if samples < 8 {
        return Err(NumericsError::new("need at least 8 samples"));
    }
    let dt = 1.0 / sample_rate_hz;
    let mut out = Vec::with_capacity(samples);
    for n in 0..samples {
        let t = n as f64 * dt;
        let v = if prefilter {
            // Average over one sample interval [t, t + dt].
            let a = t;
            let b = t + dt;
            let w = core::f64::consts::TAU * frequency_hz;
            ((w * b).sin() - (w * a).sin()) / (w * (b - a))
        } else {
            (core::f64::consts::TAU * frequency_hz * t).cos()
        };
        out.push(v);
    }
    Ok(out)
}

/// Frequency (Hz) with the largest Fourier magnitude of a uniformly sampled real signal.
///
/// Terms: PH-30-013
pub fn dominant_frequency(samples: &[f64], sample_rate_hz: f64) -> Result<f64, NumericsError> {
    let n = samples.len();
    if n < 4 || !(sample_rate_hz.is_finite() && sample_rate_hz > 0.0) {
        return Err(NumericsError::new(
            "need at least 4 samples and a valid rate",
        ));
    }
    let mut best_bin = 0usize;
    let mut best = -1.0_f64;
    for bin in 0..=n / 2 {
        let mut re = 0.0;
        let mut im = 0.0;
        for (k, &x) in samples.iter().enumerate() {
            let angle = core::f64::consts::TAU * bin as f64 * k as f64 / n as f64;
            re += x * angle.cos();
            im -= x * angle.sin();
        }
        let mag = re * re + im * im;
        if mag > best {
            best = mag;
            best_bin = bin;
        }
    }
    Ok(best_bin as f64 * sample_rate_hz / n as f64)
}

/// Magnitude of the Fourier coefficient at `frequency_hz` for uniformly sampled data.
///
/// Terms: PH-30-013
pub fn fourier_amplitude(
    samples: &[f64],
    sample_rate_hz: f64,
    frequency_hz: f64,
) -> Result<f64, NumericsError> {
    let n = samples.len();
    if n < 4 || !(sample_rate_hz.is_finite() && sample_rate_hz > 0.0) {
        return Err(NumericsError::new(
            "need at least 4 samples and a valid rate",
        ));
    }
    let mut re = 0.0;
    let mut im = 0.0;
    for (k, &x) in samples.iter().enumerate() {
        let angle = core::f64::consts::TAU * frequency_hz * k as f64 / sample_rate_hz;
        re += x * angle.cos();
        im -= x * angle.sin();
    }
    Ok(2.0 * (re * re + im * im).sqrt() / n as f64)
}

/// Richardson extrapolation of two approximations with step sizes h and h/2, order p.
///
/// Terms: PH-30-014
pub fn richardson_extrapolate(coarse: f64, fine: f64, order: f64) -> f64 {
    let factor = 2.0_f64.powf(order);
    (factor * fine - coarse) / (factor - 1.0)
}

/// Derivative of `f(x) = exp(k x)` sampled on a grid with spacing `h`, by central difference at
/// `x = 0`, and its Richardson-extrapolated value.
///
/// Terms: PH-30-014
pub fn central_derivative_h(k: f64, h: f64) -> Result<f64, NumericsError> {
    if !(k > 0.0 && h > 0.0) {
        return Err(NumericsError::new("k and h must be positive"));
    }
    let values = [(-k * h).exp(), 1.0, (k * h).exp()];
    central_difference(&values, 1, h).ok_or_else(|| NumericsError::new("difference failed"))
}
