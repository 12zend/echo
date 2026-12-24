//! Cosmology models (T-0398): CMB blackbody and dipole, Press-Schechter halos,
//! dark-matter NFW halos and lensing, Friedmann expansion with CPL dark energy,
//! restricted three-body galaxy encounters and the Zel'dovich approximation.
//!
//! Terms: PH-18-013, PH-18-024, PH-18-025, PH-18-026, PH-18-050, PH-18-051

use core::f64::consts::PI;
use std::fmt;

use echo_core::units::{Density, Frequency, Length, Mass, Temperature, Velocity};

/// Errors of the cosmology models.
#[derive(Debug, Clone, PartialEq)]
pub enum CosmologyError {
    /// Input outside domain.
    OutOfRange(&'static str, f64),
    /// Numerical iteration failed.
    NoConvergence(&'static str),
}

impl fmt::Display for CosmologyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfRange(what, v) => write!(f, "{what} out of range: {v}"),
            Self::NoConvergence(what) => write!(f, "{what} did not converge"),
        }
    }
}

impl std::error::Error for CosmologyError {}

fn positive(what: &'static str, value: f64) -> Result<f64, CosmologyError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(CosmologyError::OutOfRange(what, value))
    }
}

// ---------------------------------------------------------------------------
// PH-18-013 CMB
// ---------------------------------------------------------------------------

/// Planck spectral radiance `B_nu(T)` (W sr^-1 m^-2 Hz^-1).
///
/// Terms: PH-18-013
pub fn planck_b_nu(
    nu: Frequency,
    temp: Temperature,
    h: f64,
    k_b: f64,
    c: f64,
) -> Result<f64, CosmologyError> {
    positive("frequency", nu.value())?;
    positive("temperature", temp.value())?;
    let x = h * nu.value() / (k_b * temp.value());
    if x > 700.0 {
        return Ok(0.0);
    }
    Ok(2.0 * h * nu.value().powi(3) / (c * c) / (x.exp() - 1.0))
}

/// Photon number density `n_gamma = (2 zeta(3)/pi^2) (k_B T / (hbar c))^3` (m^-3).
///
/// Terms: PH-18-013
pub fn cmb_number_density(
    temp: Temperature,
    k_b: f64,
    hbar: f64,
    c: f64,
) -> Result<f64, CosmologyError> {
    positive("temperature", temp.value())?;
    let zeta3 = 1.202_056_903_159_594_2_f64;
    Ok(2.0 * zeta3 / (PI * PI) * (k_b * temp.value() / (hbar * c)).powi(3))
}

/// Energy density `u = a T^4` with `a = 4 sigma_SB / c` (J m^-3).
///
/// Terms: PH-18-013
pub fn cmb_energy_density(temp: Temperature, sigma_sb: f64, c: f64) -> Result<f64, CosmologyError> {
    positive("temperature", temp.value())?;
    positive("sigma_SB", sigma_sb)?;
    Ok(4.0 * sigma_sb / c * temp.value().powi(4))
}

/// Peak of the Planck spectrum per unit frequency, `nu_max = 2.821439... k_B T/h`.
///
/// Terms: PH-18-013
pub fn cmb_peak_frequency(
    temp: Temperature,
    k_b: f64,
    h: f64,
) -> Result<Frequency, CosmologyError> {
    positive("temperature", temp.value())?;
    Ok(Frequency::new(2.821_439_372_333_8 * k_b * temp.value() / h))
}

/// Wien displacement peak wavelength `lambda_max = b / T`, b = 2.897771955e-3 m K.
///
/// Terms: PH-18-013
pub fn cmb_peak_wavelength(temp: Temperature) -> Result<Length, CosmologyError> {
    positive("temperature", temp.value())?;
    Ok(Length::new(2.897_771_955e-3 / temp.value()))
}

/// Relativistic dipole temperature `T(theta) = T0 / (Gamma (1 - beta cos theta))`.
///
/// Terms: PH-18-013
pub fn dipole_temperature(
    temp: Temperature,
    beta: f64,
    cos_theta: f64,
) -> Result<Temperature, CosmologyError> {
    positive("temperature", temp.value())?;
    if !(0.0..1.0).contains(&beta) {
        return Err(CosmologyError::OutOfRange("beta", beta));
    }
    let gamma = 1.0 / (1.0 - beta * beta).sqrt();
    Ok(Temperature::new(
        temp.value() / (gamma * (1.0 - beta * cos_theta.clamp(-1.0, 1.0))),
    ))
}

// ---------------------------------------------------------------------------
// PH-18-024 galaxy formation / Press-Schechter / NFW
// ---------------------------------------------------------------------------

/// Critical density `rho_c = 3 H0^2 / (8 pi G)`.
///
/// Terms: PH-18-024, PH-18-025
pub fn critical_density(h0: Frequency, g: f64) -> Result<Density, CosmologyError> {
    positive("H0", h0.value())?;
    positive("G", g)?;
    Ok(Density::new(3.0 * h0.value() * h0.value() / (8.0 * PI * g)))
}

/// Press-Schechter differential halo mass function `dn/dM` (m^-3 kg^-1), with
/// the Bond et al. normalisation `sqrt(2/pi)`.
///
/// Terms: PH-18-024
pub fn press_schechter_dndm(
    mass: Mass,
    sigma: f64,
    dsigma_dmass: f64,
    rho_bar: f64,
    delta_c: f64,
) -> Result<f64, CosmologyError> {
    positive("mass", mass.value())?;
    positive("sigma", sigma)?;
    positive("rho_bar", rho_bar)?;
    positive("delta_c", delta_c)?;
    let nu = delta_c / sigma;
    Ok((2.0 / PI).sqrt()
        * (rho_bar / mass.value())
        * (delta_c / (sigma * sigma))
        * dsigma_dmass.abs()
        * (-0.5 * nu * nu).exp())
}

/// Power-law rms fluctuation `sigma(M) = sigma8 (M / M8)^(-slope)`.
///
/// Terms: PH-18-024
pub fn sigma_of_mass(mass: Mass, sigma8: f64, m8: f64, slope: f64) -> Result<f64, CosmologyError> {
    positive("mass", mass.value())?;
    positive("sigma8", sigma8)?;
    positive("M8", m8)?;
    Ok(sigma8 * (mass.value() / m8).powf(-slope))
}

/// NFW enclosed mass `M(<r) = 4 pi rho_s r_s^3 [ln(1+x) - x/(1+x)]`.
///
/// Terms: PH-18-024, PH-18-025
pub fn nfw_mass(r: Length, rho_s: f64, r_s: f64) -> Result<Mass, CosmologyError> {
    positive("radius", r.value())?;
    positive("rho_s", rho_s)?;
    positive("r_s", r_s)?;
    let x = r.value() / r_s;
    Ok(Mass::new(
        4.0 * PI * rho_s * r_s.powi(3) * ((1.0 + x).ln() - x / (1.0 + x)),
    ))
}

/// NFW density `rho_s / (x (1+x)^2)` in kg m^-3.
///
/// Terms: PH-18-024, PH-18-025
pub fn nfw_density(r: Length, rho_s: f64, r_s: f64) -> Result<f64, CosmologyError> {
    positive("radius", r.value())?;
    let x = r.value() / r_s;
    Ok(rho_s / (x * (1.0 + x).powi(2)))
}

/// NFW parameters `(rho_s, r_s)` from halo mass and concentration at 200 rho_crit.
///
/// Terms: PH-18-025
pub fn nfw_from_mass_concentration(
    halo_mass: Mass,
    concentration: f64,
    rho_crit: f64,
) -> Result<(f64, f64), CosmologyError> {
    positive("halo mass", halo_mass.value())?;
    positive("concentration", concentration)?;
    positive("rho_crit", rho_crit)?;
    let r200 = (3.0 * halo_mass.value() / (4.0 * PI * 200.0 * rho_crit)).cbrt();
    let r_s = r200 / concentration;
    let f = (1.0 + concentration).ln() - concentration / (1.0 + concentration);
    let rho_s = halo_mass.value() / (4.0 * PI * r_s.powi(3) * f);
    Ok((rho_s, r_s))
}

// ---------------------------------------------------------------------------
// PH-18-025 dark matter gravity and lensing
// ---------------------------------------------------------------------------

/// Circular speed `v_c = sqrt(G M(<r)/r)` for an NFW halo.
///
/// Terms: PH-18-025
pub fn nfw_velocity(r: Length, rho_s: f64, r_s: f64, g: f64) -> Result<Velocity, CosmologyError> {
    let m = nfw_mass(r, rho_s, r_s)?.value();
    Ok(Velocity::new((g * m / r.value()).sqrt()))
}

/// Isothermal-sphere rotation speed `v_c = sqrt(2) sigma_v`, independent of r.
///
/// Terms: PH-18-025
pub fn isothermal_velocity(sigma_v: f64) -> Result<Velocity, CosmologyError> {
    positive("velocity dispersion", sigma_v)?;
    Ok(Velocity::new((2.0_f64).sqrt() * sigma_v))
}

/// Thin-lens deflection by a point mass `alpha = 4 G M / (c^2 b)` (rad).
///
/// Terms: PH-18-025
pub fn point_lens_deflection(
    mass: Mass,
    impact_parameter: Length,
    g: f64,
    c: f64,
) -> Result<f64, CosmologyError> {
    positive("mass", mass.value())?;
    positive("impact parameter", impact_parameter.value())?;
    Ok(4.0 * g * mass.value() / (c * c * impact_parameter.value()))
}

/// Einstein radius `theta_E = sqrt(4GM/c^2 * D_LS / (D_L D_S))` (rad).
///
/// Terms: PH-18-025
pub fn einstein_radius(
    mass: Mass,
    d_l: Length,
    d_s: Length,
    d_ls: Length,
    g: f64,
    c: f64,
) -> Result<f64, CosmologyError> {
    positive("mass", mass.value())?;
    positive("D_L", d_l.value())?;
    positive("D_S", d_s.value())?;
    positive("D_LS", d_ls.value())?;
    Ok((4.0 * g * mass.value() / (c * c) * d_ls.value() / (d_l.value() * d_s.value())).sqrt())
}

// ---------------------------------------------------------------------------
// PH-18-026 expansion history
// ---------------------------------------------------------------------------

/// CPL dark-energy equation of state `w(a) = w0 + wa (1 - a)`.
///
/// Terms: PH-18-026
pub fn w_de(a: f64, w0: f64, wa: f64) -> Result<f64, CosmologyError> {
    positive("scale factor", a)?;
    Ok(w0 + wa * (1.0 - a))
}

/// CPL dark-energy density relative to today:
/// `a^(-3(1+w0+wa)) exp(-3 wa (1-a))`.
///
/// Terms: PH-18-026
pub fn de_density_ratio(a: f64, w0: f64, wa: f64) -> Result<f64, CosmologyError> {
    positive("scale factor", a)?;
    Ok(a.powf(-3.0 * (1.0 + w0 + wa)) * (-3.0 * wa * (1.0 - a)).exp())
}

/// `E(a)^2 = Omega_m a^-3 + Omega_DE a^(-3(1+w0+wa)) exp(-3 wa (1-a))`
/// for a flat universe (`Omega_DE = 1 - Omega_m`).
///
/// Terms: PH-18-026
pub fn hubble_e2(a: f64, omega_m: f64, w0: f64, wa: f64) -> Result<f64, CosmologyError> {
    positive("scale factor", a)?;
    if !(0.0..1.0).contains(&omega_m) {
        return Err(CosmologyError::OutOfRange("omega_m", omega_m));
    }
    Ok(omega_m * a.powi(-3) + (1.0 - omega_m) * de_density_ratio(a, w0, wa)?)
}

/// Hubble parameter `H(a) = H0 sqrt(E(a)^2)`.
///
/// Terms: PH-18-026
pub fn hubble_parameter(
    a: f64,
    h0: Frequency,
    omega_m: f64,
    w0: f64,
    wa: f64,
) -> Result<Frequency, CosmologyError> {
    Ok(Frequency::new(
        h0.value() * hubble_e2(a, omega_m, w0, wa)?.sqrt(),
    ))
}

/// Analytic flat LCDM scale factor `a(t) = (Om/Ol)^(1/3) sinh^(2/3)((3/2) sqrt(Ol) H0 t)`.
///
/// Terms: PH-18-026
pub fn lcdm_scale_factor(
    t: f64,
    h0: f64,
    omega_m: f64,
    omega_lambda: f64,
) -> Result<f64, CosmologyError> {
    if t < 0.0 || !t.is_finite() {
        return Err(CosmologyError::OutOfRange("time", t));
    }
    positive("omega_m", omega_m)?;
    positive("omega_lambda", omega_lambda)?;
    let x = 1.5 * omega_lambda.sqrt() * h0 * t;
    Ok((omega_m / omega_lambda).cbrt() * x.sinh().powf(2.0 / 3.0))
}

/// Deceleration parameter at scale factor a for flat dark energy:
/// `q = 1/2 Omega_m(a) + 1/2 (1 + 3 w(a)) Omega_DE(a)`.
///
/// Terms: PH-18-026
pub fn deceleration_parameter(
    a: f64,
    omega_m: f64,
    w0: f64,
    wa: f64,
) -> Result<f64, CosmologyError> {
    let e2 = hubble_e2(a, omega_m, w0, wa)?;
    let om_a = omega_m * a.powi(-3) / e2;
    let ode_a = (1.0 - omega_m) * de_density_ratio(a, w0, wa)? / e2;
    let w = w_de(a, w0, wa)?;
    Ok(0.5 * om_a + 0.5 * (1.0 + 3.0 * w) * ode_a)
}

/// Comoving distance `c/H0 int_0^z dz'/E(z')` (m).
///
/// Terms: PH-18-026
pub fn comoving_distance(
    z: f64,
    h0: Frequency,
    omega_m: f64,
    w0: f64,
    wa: f64,
    c: f64,
) -> Result<Length, CosmologyError> {
    if z < 0.0 || !z.is_finite() {
        return Err(CosmologyError::OutOfRange("redshift", z));
    }
    let n = 4000_usize;
    let h = z / n as f64;
    let f = |zz: f64| {
        let a = 1.0 / (1.0 + zz);
        hubble_e2(a, omega_m, w0, wa)
            .map(|e2| 1.0 / e2.sqrt())
            .unwrap_or(f64::NAN)
    };
    let mut sum = f(0.0) + f(z);
    for i in 1..n {
        let val = f(i as f64 * h);
        sum += if i % 2 == 1 { 4.0 * val } else { 2.0 * val };
    }
    let integral = sum * h / 3.0;
    Ok(Length::new(c / h0.value() * integral))
}

/// Luminosity distance `d_L = (1+z) d_M` for a flat universe.
///
/// Terms: PH-18-026
pub fn luminosity_distance(
    z: f64,
    h0: Frequency,
    omega_m: f64,
    w0: f64,
    wa: f64,
    c: f64,
) -> Result<Length, CosmologyError> {
    Ok(Length::new(
        (1.0 + z) * comoving_distance(z, h0, omega_m, w0, wa, c)?.value(),
    ))
}

// ---------------------------------------------------------------------------
// PH-18-050 galaxy collision (restricted three-body)
// ---------------------------------------------------------------------------

/// Plummer acceleration `-G M r / (r^2 + a^2)^(3/2)` in 2D.
///
/// Terms: PH-18-050
pub fn plummer_acceleration(
    pos: [f64; 2],
    mass: f64,
    scale: f64,
    g: f64,
) -> Result<[f64; 2], CosmologyError> {
    positive("mass", mass)?;
    positive("scale", scale)?;
    let r2 = pos[0] * pos[0] + pos[1] * pos[1] + scale * scale;
    let k = -g * mass / (r2 * r2.sqrt());
    Ok([k * pos[0], k * pos[1]])
}

/// Plummer potential `-G M / sqrt(r^2 + a^2)` (J kg^-1 = m^2 s^-2).
///
/// Terms: PH-18-050
pub fn plummer_potential(pos: [f64; 2], mass: f64, scale: f64, g: f64) -> f64 {
    -g * mass / (pos[0] * pos[0] + pos[1] * pos[1] + scale * scale).sqrt()
}

/// Rotating-frame acceleration of a test particle in the restricted three-body
/// problem with two Plummer galaxies on a circular orbit.
///
/// Positions of the galaxies are at `x1 = -(m2/M) d` and `x2 = +(m1/M) d`,
/// angular speed `Omega = sqrt(G M / d^3)`.
///
/// Terms: PH-18-050
pub fn rotating_cr3bp_acceleration(
    pos: [f64; 2],
    vel: [f64; 2],
    m1: f64,
    m2: f64,
    separation: f64,
    softening: f64,
    g: f64,
) -> Result<[f64; 2], CosmologyError> {
    positive("m1", m1)?;
    positive("m2", m2)?;
    positive("separation", separation)?;
    positive("softening", softening)?;
    let total = m1 + m2;
    let mu = m2 / total;
    let omega = (g * total / separation.powi(3)).sqrt();
    let x1 = -mu * separation;
    let x2 = (1.0 - mu) * separation;
    let a1 = plummer_acceleration([pos[0] - x1, pos[1]], m1, softening, g)?;
    let a2 = plummer_acceleration([pos[0] - x2, pos[1]], m2, softening, g)?;
    Ok([
        a1[0] + a2[0] + 2.0 * omega * vel[1] + omega * omega * pos[0],
        a1[1] + a2[1] - 2.0 * omega * vel[0] + omega * omega * pos[1],
    ])
}

/// Jacobi integral `C = v^2 - Omega^2 r^2 + 2 Phi_grav` in the rotating frame.
///
/// Terms: PH-18-050
pub fn jacobi_integral(
    pos: [f64; 2],
    vel: [f64; 2],
    m1: f64,
    m2: f64,
    separation: f64,
    softening: f64,
    g: f64,
) -> f64 {
    let total = m1 + m2;
    let mu = m2 / total;
    let omega = (g * total / separation.powi(3)).sqrt();
    let x1 = -mu * separation;
    let x2 = (1.0 - mu) * separation;
    let phi = plummer_potential([pos[0] - x1, pos[1]], m1, softening, g)
        + plummer_potential([pos[0] - x2, pos[1]], m2, softening, g);
    vel[0] * vel[0] + vel[1] * vel[1] - omega * omega * (pos[0] * pos[0] + pos[1] * pos[1])
        + 2.0 * phi
}

// ---------------------------------------------------------------------------
// PH-18-051 growth, BBKS power spectrum and Zel'dovich approximation
// ---------------------------------------------------------------------------

/// Linear growth factor `D(a)` for flat LCDM, normalised to D(1) = 1:
/// `D(a) = (5/2) Omega_m E(a) integral_0^a da' / (a'^3 E(a')^3)`.
///
/// Terms: PH-18-051
pub fn growth_factor(a: f64, omega_m: f64) -> Result<f64, CosmologyError> {
    positive("scale factor", a)?;
    if !(0.0..=1.0).contains(&omega_m) || omega_m == 0.0 {
        return Err(CosmologyError::OutOfRange("omega_m", omega_m));
    }
    let e2 = |aa: f64| omega_m * aa.powi(-3) + (1.0 - omega_m);
    let integrand = |aa: f64| {
        let e = e2(aa).sqrt();
        1.0 / (aa.powi(3) * e * e * e)
    };
    let n = 2000_usize;
    let h = a / n as f64;
    let mut sum = 0.0;
    for i in 1..=n {
        let aa = i as f64 * h;
        let val = integrand(aa);
        sum += if i == n {
            val
        } else if i % 2 == 1 {
            4.0 * val
        } else {
            2.0 * val
        };
    }
    let integral = sum * h / 3.0;
    Ok(2.5 * omega_m * e2(a).sqrt() * integral)
}

/// BBKS transfer function `T(k)` with `k` in Mpc^-1 and `q = k / (Omega_m h^2)`.
///
/// Terms: PH-18-051
pub fn bbks_transfer(k_per_mpc: f64, omega_m: f64, h: f64) -> Result<f64, CosmologyError> {
    positive("k", k_per_mpc)?;
    positive("omega_m", omega_m)?;
    positive("h", h)?;
    let q = k_per_mpc / (omega_m * h * h);
    let poly = 1.0 + 3.89 * q + (16.1 * q).powi(2) + (5.46 * q).powi(3) + (6.71 * q).powi(4);
    Ok((1.0 + 2.34 * q).ln() / (2.34 * q) * poly.powf(-0.25))
}

/// Matter power spectrum `P(k) = A k^n_s T(k)^2` (Mpc^3).
///
/// Terms: PH-18-051
pub fn power_spectrum(
    k_per_mpc: f64,
    amplitude: f64,
    n_s: f64,
    omega_m: f64,
    h: f64,
) -> Result<f64, CosmologyError> {
    positive("amplitude", amplitude)?;
    let t = bbks_transfer(k_per_mpc, omega_m, h)?;
    Ok(amplitude * k_per_mpc.powf(n_s) * t * t)
}

/// Spherical top-hat window `W(x) = 3 (sin x - x cos x) / x^3`.
///
/// Terms: PH-18-051
pub fn tophat_window(x: f64) -> f64 {
    if x.abs() < 1e-5 {
        1.0 - x * x / 10.0
    } else {
        3.0 * (x.sin() - x * x.cos()) / (x * x * x)
    }
}

/// Two-dimensional Zel'dovich map: returns Eulerian position `x = q + Psi(q)`
/// and the deformation determinant `det(I + dPsi/dq)`.
///
/// `amplitude` and coordinates are in metres; `k` is in m^-1.
///
/// Terms: PH-18-051
pub fn zeldovich(q: [f64; 2], amplitude: f64, k: f64) -> Result<([f64; 2], f64), CosmologyError> {
    if !amplitude.is_finite() || !k.is_finite() || k <= 0.0 {
        return Err(CosmologyError::OutOfRange("Zel'dovich parameters", k));
    }
    let phase1 = k * q[0];
    let phase2 = k * (0.6 * q[0] + 0.8 * q[1]);
    let s1 = phase1.sin();
    let s2 = phase2.sin();
    let c1 = phase1.cos();
    let c2 = phase2.cos();
    let psi = [amplitude * (s1 + 0.24 * s2), amplitude * (0.32 * s2)];
    let ak = amplitude * k;
    let dx_dx = ak * (c1 + 0.144 * c2);
    let dx_dy = ak * (0.192 * c2);
    let dy_dx = ak * (0.192 * c2);
    let dy_dy = ak * (0.256 * c2);
    let jac = (1.0 + dx_dx) * (1.0 + dy_dy) - dx_dy * dy_dx;
    Ok(([q[0] + psi[0], q[1] + psi[1]], jac))
}
