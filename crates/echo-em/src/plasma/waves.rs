//! Plasma frequency, Debye screening, cold magnetized refraction, ionospheric
//! reflection and Alfven waves.
//!
//! References (textbook, versions and pages unverified):
//! - Chen, *Introduction to Plasma Physics and Controlled Fusion*, 3rd ed., Springer, 2016.
//! - Budden, *The Propagation of Radio Waves*, Cambridge, 1985 (Appleton-Hartree form).
//! - Davies, *Ionospheric Radio*, IEE, 1990 (group path and reflection in a layer).
//!
//! Terms: PH-21-003, PH-21-004, PH-21-008, PH-21-016

use echo_core::units::{
    Density, ElectricCharge, Frequency, InverseLength, Length, Temperature, Time, Velocity,
};

use super::constants::{
    BOLTZMANN, ELECTRON_MASS, ELEMENTARY_CHARGE, EPSILON_0, MU_0, SPEED_OF_LIGHT,
};
use super::{ElectricPotential, MagneticFluxDensity, NumberDensity};

/// Electron plasma angular frequency `w_pe = sqrt(n e^2 / (eps0 m_e))`, rad s^-1
/// (carried as a `Frequency`).
///
/// Terms: PH-21-003
pub fn angular_plasma_frequency(n_e: NumberDensity) -> Frequency {
    let e = ELEMENTARY_CHARGE;
    Frequency::new((n_e.value() * e * e / (EPSILON_0 * ELECTRON_MASS)).sqrt())
}

/// Electron plasma frequency `f_pe = w_pe / (2 pi)`, Hz.
///
/// Numerically `f_pe = 8.98 sqrt(n_e) Hz` with `n_e` in m^-3 (NRL Plasma Formulary, unverified version).
///
/// Terms: PH-21-003
pub fn plasma_frequency(n_e: NumberDensity) -> Frequency {
    Frequency::new(angular_plasma_frequency(n_e).value() / (2.0 * std::f64::consts::PI))
}

/// Debye length of one species, `sqrt(eps0 k_B T / (n q^2))`.
///
/// Terms: PH-21-004
pub fn debye_length(
    temperature: Temperature,
    density: NumberDensity,
    charge: ElectricCharge,
) -> Length {
    let q = charge.value();
    Length::new((EPSILON_0 * BOLTZMANN * temperature.value() / (density.value() * q * q)).sqrt())
}

/// Total Debye length of several species, `1/lambda^2 = sum_s n_s q_s^2 / (eps0 k_B T_s)`.
///
/// Terms: PH-21-004
pub fn total_debye_length(species: &[(Temperature, NumberDensity, ElectricCharge)]) -> Length {
    let inv2: f64 = species
        .iter()
        .map(|(t, n, q)| n.value() * q.value() * q.value() / (EPSILON_0 * BOLTZMANN * t.value()))
        .sum();
    Length::new(inv2.recip().sqrt())
}

/// Bohm-Gross angular frequency of a Langmuir wave,
/// `w^2 = w_pe^2 + 3 k^2 k_B T_e / m_e`.
///
/// Terms: PH-21-003
pub fn bohm_gross_angular_frequency(
    n_e: NumberDensity,
    t_e: Temperature,
    wavenumber: InverseLength,
) -> Frequency {
    let wp = angular_plasma_frequency(n_e).value();
    let k = wavenumber.value();
    let w2 = wp * wp + 3.0 * k * k * BOLTZMANN * t_e.value() / ELECTRON_MASS;
    Frequency::new(w2.sqrt())
}

/// Radial potential of a point charge screened by a linearized (Debye-Hueckel) plasma,
/// solved numerically on a finite-difference grid.
///
/// Writing `u = r phi`, the equation `(1/r^2)(r^2 phi')' = phi / lambda^2` becomes
/// `u'' = u / lambda^2`. Boundary values: `u(r_in) = q / (4 pi eps0)` (bare Coulomb at the
/// inner radius) and `u(r_out) = u(r_in) exp(-(r_out - r_in)/lambda)`, the screened value at
/// the outer radius, so that the grid solves the same boundary-value problem as the
/// Debye-Huckel solution. The grid is `n + 1` points with a second-order central difference.
/// The discretization error is `O(h^2)`.
///
/// Returns `(r_i, phi_i)` for each grid point.
///
/// Terms: PH-21-004
pub fn screened_potential_fd(
    charge: ElectricCharge,
    debye: Length,
    r_inner: Length,
    r_outer: Length,
    n: usize,
) -> Vec<(Length, ElectricPotential)> {
    let lambda = debye.value();
    let a = r_inner.value();
    let b = r_outer.value();
    let h = (b - a) / n as f64;
    let c = charge.value() / (4.0 * std::f64::consts::PI * EPSILON_0);
    // Interior unknowns u_1..u_{n-1}; u_0 = c (Coulomb), u_n = c exp(-(b - a)/lambda).
    let u_outer = c * (-(b - a) / lambda).exp();
    let m = n - 1;
    // Thomas algorithm for the tridiagonal system (diag = -(2/h^2) - 1/lambda^2 form):
    // u_{i-1} - (2 + h^2/lambda^2) u_i + u_{i+1} = 0.
    let diag = -(2.0 + h * h / (lambda * lambda));
    let mut rhs = vec![0.0f64; m];
    rhs[0] = -c;
    rhs[m - 1] -= u_outer;
    let mut cp = vec![0.0f64; m];
    let mut dp = vec![0.0f64; m];
    let mut denom = diag;
    cp[0] = 1.0 / denom;
    dp[0] = rhs[0] / denom;
    for i in 1..m {
        denom = diag - cp[i - 1];
        cp[i] = 1.0 / denom;
        dp[i] = (rhs[i] - dp[i - 1]) / denom;
    }
    let mut u = vec![0.0f64; m];
    u[m - 1] = dp[m - 1];
    for i in (0..m - 1).rev() {
        u[i] = dp[i] - cp[i] * u[i + 1];
    }
    let mut out = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let r = a + h * i as f64;
        let ui = if i == 0 {
            c
        } else if i == n {
            u_outer
        } else {
            u[i - 1]
        };
        out.push((Length::new(r), ElectricPotential::new(ui / r)));
    }
    out
}

/// Polarization branch of the cold-plasma Appleton-Hartree formula.
///
/// `Plus` takes `+sqrt` in the denominator, `Minus` takes `-sqrt`.
/// For `theta = 0`: Plus gives `1 - X/(1+Y)`, Minus gives `1 - X/(1-Y)`.
/// For `theta = 90 deg`: Plus gives the ordinary mode `1 - X`, Minus gives the
/// extraordinary mode `1 - X(1-X)/(1-X-Y^2)`.
///
/// Terms: PH-21-016
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaveMode {
    /// `+sqrt` branch.
    Plus,
    /// `-sqrt` branch.
    Minus,
}

/// Squared refractive index of a cold, collisionless, magnetized plasma (Appleton-Hartree):
/// `n^2 = 1 - X / (1 - Y^2 sin^2 / (2(1-X)) +- sqrt(Y^4 sin^4 / (4(1-X)^2) + Y^2 cos^2))`
/// with `X = (f_p/f)^2`, `Y = f_c/f` (the gyrofrequency ratio, magnitude only) and
/// `theta` the angle between the wave vector and `B`.
///
/// Returns `None` where `X = 1` (the formula is singular there).
/// Negative values are evanescent. Collisions are neglected.
///
/// Terms: PH-21-016
pub fn appleton_hartree_index_squared(
    plasma_frequency: Frequency,
    gyrofrequency: Frequency,
    wave_frequency: Frequency,
    theta: f64,
    mode: WaveMode,
) -> Option<f64> {
    let x = (plasma_frequency.value() / wave_frequency.value()).powi(2);
    let y = gyrofrequency.value() / wave_frequency.value();
    let u = 1.0 - x;
    if u == 0.0 {
        return None;
    }
    let s2 = theta.sin().powi(2);
    let c2 = theta.cos().powi(2);
    let root = (y.powi(4) * s2 * s2 / (4.0 * u * u) + y * y * c2).sqrt();
    let sign = match mode {
        WaveMode::Plus => 1.0,
        WaveMode::Minus => -1.0,
    };
    let denom = 1.0 - y * y * s2 / (2.0 * u) + sign * root;
    if denom == 0.0 {
        return None;
    }
    Some(1.0 - x / denom)
}

/// Alfven speed `v_A = B / sqrt(mu0 rho)`.
///
/// Terms: PH-21-008
pub fn alfven_speed(b: MagneticFluxDensity, mass_density: Density) -> Velocity {
    Velocity::new(b.value() / (MU_0 * mass_density.value()).sqrt())
}

/// Relativistic Alfven speed `v_A / sqrt(1 + v_A^2 / c^2)`, the form with the displacement current.
///
/// Terms: PH-21-008
pub fn alfven_speed_relativistic(b: MagneticFluxDensity, mass_density: Density) -> Velocity {
    let va = alfven_speed(b, mass_density).value();
    Velocity::new(va / (1.0 + va * va / (SPEED_OF_LIGHT * SPEED_OF_LIGHT)).sqrt())
}

/// Result of a vertical-incidence sounding of a horizontally stratified layer.
///
/// Terms: PH-21-016
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sounding {
    /// Reflection height, where `X(h) = 1`.
    pub reflection_height: Length,
    /// Virtual height `h' = h_base + integral dh / n(h)` (group path, ground index 1).
    pub virtual_height: Length,
}

/// Vertical sounding of a layer whose `X(h) = (f_p(h)/f)^2` increases monotonically from `base` to `top`.
///
/// The reflection height is found by bisection on `X = 1`. The group path is
/// integrated with the substitution `h = h_r - s^2`, which removes the inverse
/// square-root singularity at the reflection point, using a midpoint rule.
///
/// Returns `None` if `X(base) >= 1` or `X(top) < 1` (no reflection in the range).
///
/// Terms: PH-21-016
pub fn vertical_sounding(
    x_of_height: &dyn Fn(Length) -> f64,
    base: Length,
    top: Length,
) -> Option<Sounding> {
    let g = |h: f64| x_of_height(Length::new(h)) - 1.0;
    let (mut lo, mut hi) = (base.value(), top.value());
    if g(lo) >= 0.0 || g(hi) < 0.0 {
        return None;
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if g(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let h_r = 0.5 * (lo + hi);
    let s_max = (h_r - base.value()).sqrt();
    let n_cells = 200_000usize;
    let ds = s_max / n_cells as f64;
    let mut integral = 0.0;
    for i in 0..n_cells {
        let s = (i as f64 + 0.5) * ds;
        let h = h_r - s * s;
        let one_minus_x = 1.0 - x_of_height(Length::new(h));
        integral += 2.0 * s * ds / one_minus_x.sqrt();
    }
    Some(Sounding {
        reflection_height: Length::new(h_r),
        virtual_height: Length::new(base.value() + integral),
    })
}

/// Oblique critical frequency `f_max = f_c sec(theta)` for a flat layer (secant law).
///
/// Terms: PH-21-016
pub fn oblique_critical_frequency(critical: Frequency, zenith_angle: f64) -> Frequency {
    Frequency::new(critical.value() / zenith_angle.cos())
}

/// Periodic one-dimensional linear Alfven wave on a staggered grid, with the
/// transverse velocity `v_y` at nodes and the transverse field `b_y` at half nodes.
///
/// The linearized equations for a field `B0 x-hat` are
/// `d v / d t = -(B0 / (mu0 rho)) d b / d x` and `d b / d t = -B0 d v / d x`,
/// so `v_A = B0 / sqrt(mu0 rho)` is the wave speed. The scheme is leapfrog in time.
///
/// Terms: PH-21-008
#[derive(Debug, Clone)]
pub struct AlfvenGrid1D {
    dx: f64,
    dt: f64,
    b0: f64,
    /// Transverse velocity at nodes `x_i = i dx`.
    v: Vec<f64>,
    /// Transverse magnetic field at half nodes `x_{i+1/2} = (i + 1/2) dx`, at the staggered time.
    b: Vec<f64>,
    va: f64,
}

impl AlfvenGrid1D {
    /// Initializes a travelling wave `v = A sin(k x)` with mode number `mode` on a periodic
    /// domain of length `length` and `cells` cells, with `b` set for `dt/2` ahead.
    ///
    /// Terms: PH-21-008
    pub fn new(
        length: Length,
        cells: usize,
        b0: MagneticFluxDensity,
        mass_density: Density,
        mode: usize,
        amplitude: Velocity,
        dt: Time,
    ) -> Self {
        let l = length.value();
        let dx = l / cells as f64;
        let k = 2.0 * std::f64::consts::PI * mode as f64 / l;
        let va = alfven_speed(b0, mass_density).value();
        let omega = k * va;
        let a = amplitude.value();
        let b0v = b0.value();
        let v: Vec<f64> = (0..cells).map(|i| a * (k * i as f64 * dx).sin()).collect();
        let b: Vec<f64> = (0..cells)
            .map(|i| {
                let x = (i as f64 + 0.5) * dx;
                (b0v * a / va) * (k * x - omega * 0.5 * dt.value()).sin()
            })
            .collect();
        Self {
            dx,
            dt: dt.value(),
            b0: b0v,
            v,
            b,
            va,
        }
    }

    /// Advances one leapfrog step.
    ///
    /// Terms: PH-21-008
    pub fn step(&mut self) {
        let n = self.v.len();
        // v^{n+1} = v^n - dt (B0 / (mu0 rho)) (b_{i+1/2} - b_{i-1/2}) / dx
        // with B0 / (mu0 rho) = v_A^2 / B0.
        let coef = self.va * self.va / self.b0;
        for i in 0..n {
            let bl = self.b[(i + n - 1) % n];
            let br = self.b[i];
            self.v[i] -= self.dt * coef * (br - bl) / self.dx;
        }
        // b^{n+3/2} = b^{n+1/2} - dt B0 (v_{i+1} - v_i) / dx
        for i in 0..n {
            let vr = self.v[(i + 1) % n];
            self.b[i] -= self.dt * self.b0 * (vr - self.v[i]) / self.dx;
        }
    }

    /// Transverse velocity at the grid nodes.
    ///
    /// Terms: PH-21-008
    pub fn velocity(&self) -> &[f64] {
        &self.v
    }

    /// Alfven speed of the medium.
    ///
    /// Terms: PH-21-008
    pub fn alfven_speed(&self) -> Velocity {
        Velocity::new(self.va)
    }
}
