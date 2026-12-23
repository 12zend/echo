//! Motion of charged particles in electromagnetic fields.
//!
//! The integrator is the relativistic Boris push (Birdsall & Langdon,
//! *Plasma Physics via Computer Simulation*, 1991, ch. 4; relativistic form as in
//! Vay, Phys. Plasmas 15, 056701 (2008), unverified). It works on the proper
//! velocity `u = gamma v`, so `|u|` is exact in a pure magnetic field.
//!
//! Guiding-centre results used for checks (textbook, Chen, *Introduction to
//! Plasma Physics and Controlled Fusion*, 3rd ed., 2016, ch. 5, unverified):
//! - gradient drift `v = m v_perp^2 / (2 q B) * (B x grad B) / B^2`,
//! - E x B drift `v = E x B / B^2`.
//!
//! Terms: PH-21-005, PH-21-006

use echo_core::units::{ElectricCharge, Frequency, Length, Mass, Time, Velocity};

use super::constants::{ELECTRON_MASS, ELEMENTARY_CHARGE, PROTON_MASS, SPEED_OF_LIGHT};
use super::{ElectricField, MagneticFluxDensity};

type V3 = [f64; 3];

/// A charged species, given by its rest mass and charge.
///
/// Terms: PH-21-005
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Species {
    mass_kg: f64,
    charge_c: f64,
}

impl Species {
    /// Creates a species from a mass and a charge (SI).
    ///
    /// Terms: PH-21-005
    pub fn new(mass: Mass, charge: ElectricCharge) -> Self {
        Self {
            mass_kg: mass.value(),
            charge_c: charge.value(),
        }
    }

    /// Electron: rest mass `m_e`, charge `-e`.
    ///
    /// Terms: PH-21-005
    pub fn electron() -> Self {
        Self {
            mass_kg: ELECTRON_MASS,
            charge_c: -ELEMENTARY_CHARGE,
        }
    }

    /// Proton: rest mass `m_p`, charge `+e`.
    ///
    /// Terms: PH-21-005
    pub fn proton() -> Self {
        Self {
            mass_kg: PROTON_MASS,
            charge_c: ELEMENTARY_CHARGE,
        }
    }

    /// Rest mass.
    ///
    /// Terms: PH-21-005
    pub fn mass(&self) -> Mass {
        Mass::new(self.mass_kg)
    }

    /// Electric charge (signed).
    ///
    /// Terms: PH-21-005
    pub fn charge(&self) -> ElectricCharge {
        ElectricCharge::new(self.charge_c)
    }

    /// Non-relativistic cyclotron angular frequency `|q| B / m` (rad s^-1, carried as `Frequency`).
    ///
    /// Terms: PH-21-005
    pub fn cyclotron_angular_frequency(&self, b: MagneticFluxDensity) -> Frequency {
        Frequency::new(self.charge_c.abs() * b.value() / self.mass_kg)
    }
}

/// Position and proper velocity of one particle, in SI units.
///
/// The velocity is the ordinary velocity; the Lorentz factor is applied inside the push.
///
/// Terms: PH-21-005
#[derive(Debug, Clone, Copy)]
pub struct ParticleState {
    /// Position vector.
    pub position: [Length; 3],
    /// Velocity vector (ordinary, not proper).
    pub velocity: [Velocity; 3],
}

/// Electromagnetic field seen by a particle. Time-independent in this version.
///
/// Terms: PH-21-005
pub trait FieldModel {
    /// Electric field at a position.
    ///
    /// Terms: PH-21-005
    fn electric_field(&self, position: [Length; 3]) -> [ElectricField; 3];
    /// Magnetic flux density at a position.
    ///
    /// Terms: PH-21-005
    fn magnetic_field(&self, position: [Length; 3]) -> [MagneticFluxDensity; 3];
}

/// Uniform electric and magnetic fields.
///
/// Terms: PH-21-005
#[derive(Debug, Clone, Copy)]
pub struct UniformField {
    /// Electric field.
    pub e: [ElectricField; 3],
    /// Magnetic flux density.
    pub b: [MagneticFluxDensity; 3],
}

impl FieldModel for UniformField {
    fn electric_field(&self, _position: [Length; 3]) -> [ElectricField; 3] {
        self.e
    }
    fn magnetic_field(&self, _position: [Length; 3]) -> [MagneticFluxDensity; 3] {
        self.b
    }
}

/// Divergence-free mirror field `B_z = B0 (1 + min(z^2/L^2, c))` with `c = max_ratio - 1`,
/// and `B_x = -x dB_z/dz`. The growth stops at `B_max = max_ratio B0`, which is a caller
/// choice (no default). `div B = 0` holds everywhere, including the cap.
///
/// This is a test geometry for the loss cone, not an Earth field; see [`DipoleField`].
///
/// Terms: PH-21-006
#[derive(Debug, Clone, Copy)]
pub struct MirrorField {
    /// Field at the mirror centre `z = 0`, on the axis.
    pub b0: MagneticFluxDensity,
    /// Length scale `L` of the quadratic growth.
    pub length: Length,
    /// Ratio `B_max / B0` at which the growth stops (at least 1).
    pub max_ratio: f64,
}

impl MirrorField {
    /// Creates the mirror field. `max_ratio` must be at least 1.
    ///
    /// Terms: PH-21-006
    pub fn new(b0: MagneticFluxDensity, length: Length, max_ratio: f64) -> Self {
        assert!(max_ratio >= 1.0, "max_ratio must be at least 1");
        Self {
            b0,
            length,
            max_ratio,
        }
    }
}

impl FieldModel for MirrorField {
    fn electric_field(&self, _position: [Length; 3]) -> [ElectricField; 3] {
        [ElectricField::new(0.0); 3]
    }
    fn magnetic_field(&self, position: [Length; 3]) -> [MagneticFluxDensity; 3] {
        let x = position[0].value();
        let z = position[2].value();
        let b0 = self.b0.value();
        let l = self.length.value();
        let c = self.max_ratio - 1.0;
        let u = z * z / (l * l);
        let growing = u < c;
        let bz = b0 * (1.0 + u.min(c));
        let dbz_dz = if growing { 2.0 * b0 * z / (l * l) } else { 0.0 };
        let bx = -x * dbz_dz;
        [
            MagneticFluxDensity::new(bx),
            MagneticFluxDensity::new(0.0),
            MagneticFluxDensity::new(bz),
        ]
    }
}

/// Magnetic field `B = B0 (1 + x / L) z-hat`, which has a gradient along `x` and no curvature.
///
/// Terms: PH-21-005
#[derive(Debug, Clone, Copy)]
pub struct GradientField {
    /// Field at `x = 0`.
    pub b0: MagneticFluxDensity,
    /// Scale length `L` of the gradient.
    pub scale_length: Length,
}

impl FieldModel for GradientField {
    fn electric_field(&self, _position: [Length; 3]) -> [ElectricField; 3] {
        [ElectricField::new(0.0); 3]
    }
    fn magnetic_field(&self, position: [Length; 3]) -> [MagneticFluxDensity; 3] {
        let x = position[0].value();
        let bz = self.b0.value() * (1.0 + x / self.scale_length.value());
        [
            MagneticFluxDensity::new(0.0),
            MagneticFluxDensity::new(0.0),
            MagneticFluxDensity::new(bz),
        ]
    }
}

/// Advances one particle by `dt` with the relativistic Boris push.
///
/// Steps: half electric kick, magnetic rotation with `t = q B dt / (2 gamma^- m)`,
/// half electric kick, then `x += v dt`.
///
/// Terms: PH-21-005, PH-21-006
pub fn boris_push(
    species: &Species,
    state: ParticleState,
    field: &dyn FieldModel,
    dt: Time,
) -> ParticleState {
    let x = state.position.map(|c| c.value());
    let v = state.velocity.map(|c| c.value());
    let e = field.electric_field(state.position).map(|c| c.value());
    let b = field.magnetic_field(state.position).map(|c| c.value());
    let (x_new, v_new) = boris_si(species.charge_c, species.mass_kg, x, v, e, b, dt.value());
    ParticleState {
        position: x_new.map(Length::new),
        velocity: v_new.map(Velocity::new),
    }
}

/// Lorentz factor for a speed `|v|` in m s^-1.
///
/// Terms: PH-21-005
pub fn lorentz_factor(speed: Velocity) -> f64 {
    let beta2 = (speed.value() / SPEED_OF_LIGHT).powi(2);
    1.0 / (1.0 - beta2).sqrt()
}

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// SI-unit Boris step. Returns the new position and ordinary velocity.
fn boris_si(q: f64, m: f64, x: V3, v: V3, e: V3, b: V3, dt: f64) -> (V3, V3) {
    let c2 = SPEED_OF_LIGHT * SPEED_OF_LIGHT;
    // Proper velocity u = gamma v.
    let gamma_old = 1.0 / (1.0 - dot(v, v) / c2).sqrt();
    let u = scale(v, gamma_old);
    let h = q * dt / (2.0 * m);
    let u_minus = add(u, scale(e, h));
    let gamma_minus = (1.0 + dot(u_minus, u_minus) / c2).sqrt();
    let t = scale(b, h / gamma_minus);
    let s = scale(t, 2.0 / (1.0 + dot(t, t)));
    let u_prime = add(u_minus, cross(u_minus, t));
    let u_plus = add(u_minus, cross(u_prime, s));
    let u_new = add(u_plus, scale(e, h));
    let gamma_new = (1.0 + dot(u_new, u_new) / c2).sqrt();
    let v_new = scale(u_new, 1.0 / gamma_new);
    // Position update with the mid-step velocity. The trapezoid of the end-point
    // velocities leaves a secular bias of order (w dt)^2 per step on a gyrating
    // particle, which shifts the guiding centre; the mid-step velocity does not.
    let u_mid = mid_step_velocity(u_minus, u_prime, b);
    let gamma_mid = (1.0 + dot(u_mid, u_mid) / c2).sqrt();
    let x_new = add(x, scale(u_mid, dt / gamma_mid));
    (x_new, v_new)
}

/// Velocity at the middle of the magnetic rotation.
///
/// `u_prime` is the half-rotated velocity: its perpendicular part points at the
/// exact half angle, but its magnitude is off by `sqrt(1 + t^2)`. The parallel
/// part is unchanged by the rotation. So the perpendicular part is rescaled to
/// the magnitude of the incoming perpendicular part.
fn mid_step_velocity(u_minus: V3, u_prime: V3, b: V3) -> V3 {
    let bb = dot(b, b);
    if bb == 0.0 {
        return u_minus;
    }
    let bh = scale(b, 1.0 / bb.sqrt());
    let par = dot(u_minus, bh);
    let p = add(u_minus, scale(bh, -par));
    let pp = add(u_prime, scale(bh, -dot(u_prime, bh)));
    let np = dot(pp, pp).sqrt();
    if np == 0.0 {
        return u_minus;
    }
    let p_norm = dot(p, p).sqrt();
    add(scale(bh, par), scale(pp, p_norm / np))
}
