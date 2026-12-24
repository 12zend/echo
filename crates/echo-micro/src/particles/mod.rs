//! Fundamental interactions, particles and nuclei at the phenomenological level
//! needed for observation (card section 2 of the glossary).
//!
//! Every public quantity is dimensioned with `echo_core::units`; inputs whose
//! SI dimension has no named alias are documented with their SI unit. All
//! models stay in the textbook / phenomenological range of the cards; limits
//! and unverified inputs are reported by the labs as warnings.
//!
//! Terms: PH-02-001, PH-02-002, PH-02-003, PH-02-004, PH-02-005, PH-02-006,
//! PH-02-007, PH-02-008, PH-02-009, PH-02-010, PH-02-011, PH-02-022,
//! PH-02-031, PH-02-032, PH-02-033, PH-02-034, PH-02-037, PH-02-038, PH-02-039

use core::f64::consts::{PI, SQRT_2};
use std::fmt;

use echo_core::math::complex::Complex64;
use echo_core::rng::Rng;
use echo_core::units::{
    Area, ElectricCharge, Energy, Force, Frequency, Length, Mass, Pressure, Temperature, Time,
    Velocity,
};

/// Error of a particles model evaluation.
///
/// Terms: PH-02-001
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelError(pub String);

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ModelError {}

fn domain(message: &str) -> ModelError {
    ModelError(message.to_string())
}

// ---------------------------------------------------------------------------
// Interactions (PH-02-001, PH-02-002, PH-02-003, PH-02-004, PH-02-007)
// ---------------------------------------------------------------------------

/// Newtonian gravitational force magnitude with a counterfactual distance
/// exponent: `F = G m1 m2 (r / 1 m)^(-exponent) / (1 m)^2`.
///
/// `g` is the gravitational constant in m^3 kg^-1 s^-2. The reference length
/// 1 m keeps the expression dimensionally consistent; `exponent = 2` is
/// Newton's inverse-square law.
///
/// Terms: PH-02-001
pub fn gravity_force(
    m1: Mass,
    m2: Mass,
    r: Length,
    g: f64,
    exponent: f64,
) -> Result<Force, ModelError> {
    if !(r.value() > 0.0 && g > 0.0 && exponent.is_finite()) {
        return Err(domain(
            "gravity force needs r > 0, G > 0 and finite exponent",
        ));
    }
    let f = g * m1.value() * m2.value() * r.value().powf(-exponent);
    Ok(Force::new(f))
}

/// Coulomb force magnitude with a counterfactual distance exponent:
/// `F = k_e q1 q2 (r / 1 m)^(-exponent) / (1 m)^2`.
///
/// `k_e` is the Coulomb constant in N m^2 C^-2. `exponent = 2` is Coulomb's law.
///
/// Terms: PH-02-002
pub fn coulomb_force(
    q1: ElectricCharge,
    q2: ElectricCharge,
    r: Length,
    k_e: f64,
    exponent: f64,
) -> Result<Force, ModelError> {
    if !(r.value() > 0.0 && k_e > 0.0 && exponent.is_finite()) {
        return Err(domain(
            "Coulomb force needs r > 0, k_e > 0 and finite exponent",
        ));
    }
    let f = k_e * q1.value() * q2.value() * r.value().powf(-exponent);
    Ok(Force::new(f))
}

/// Fine-structure constant `alpha = k_e e^2 / (hbar c)` from the constants.
///
/// Terms: PH-02-002
pub fn fine_structure_constant(k_e: f64, e: ElectricCharge, hbar: f64, c: f64) -> f64 {
    k_e * e.value() * e.value() / (hbar * c)
}

/// Range `hbar / (m c)` of a Yukawa mediator. `None` when the mediator is massless.
///
/// Terms: PH-02-007
pub fn mediator_range(mass: Mass, hbar: f64, c: f64) -> Result<Option<Length>, ModelError> {
    if mass.value() < 0.0 {
        return Err(domain("mediator mass must not be negative"));
    }
    if mass.value() == 0.0 {
        Ok(None)
    } else {
        Ok(Some(Length::new(hbar / (mass.value() * c))))
    }
}

/// Yukawa potential energy `V(r) = -g^2 hbar c exp(-r / lambda) / r` with
/// `lambda = hbar / (m c)`; a massless mediator (`m = 0`) gives the Coulomb
/// shape `V = -g^2 hbar c / r`.
///
/// Terms: PH-02-003, PH-02-007
pub fn yukawa_potential(
    g_squared: f64,
    r: Length,
    mediator_mass: Mass,
    hbar: f64,
    c: f64,
) -> Result<Energy, ModelError> {
    if !(r.value() > 0.0 && g_squared >= 0.0 && hbar > 0.0 && c > 0.0) {
        return Err(domain("Yukawa potential needs r > 0 and positive hbar, c"));
    }
    let suppression = if mediator_mass.value() == 0.0 {
        1.0
    } else if mediator_mass.value() < 0.0 {
        return Err(domain("mediator mass must not be negative"));
    } else {
        let lambda = hbar / (mediator_mass.value() * c);
        (-r.value() / lambda).exp()
    };
    Ok(Energy::new(-g_squared * hbar * c / r.value() * suppression))
}

/// Leading-order muon lifetime from the Fermi point interaction:
/// `tau = 192 pi^3 hbar / (G_F^2 m_mu^5)` (`G_F` in J^-2, `m_mu = E_mu / c^2`
/// passed as its rest energy `E_mu = m_mu c^2`).
///
/// Terms: PH-02-004
pub fn muon_decay_lifetime(g_f: f64, m_mu_energy: Energy, hbar: f64) -> Result<Time, ModelError> {
    if !(g_f > 0.0 && m_mu_energy.value() > 0.0 && hbar > 0.0) {
        return Err(domain("muon lifetime needs positive G_F, m_mu and hbar"));
    }
    let rate = g_f * g_f * m_mu_energy.value().powi(5) / (192.0 * PI.powi(3) * hbar);
    Ok(Time::new(1.0 / rate))
}

/// One-loop QED radiative correction factor of the muon lifetime,
/// `1 + (alpha / 2 pi) (25/4 - pi^2)` (card PH-02-004 T2).
///
/// Terms: PH-02-004
pub fn qed_radiative_correction(alpha: f64) -> f64 {
    1.0 + (alpha / (2.0 * PI)) * (25.0 / 4.0 - PI * PI)
}

/// Phase-space correction factor `1 - 8 (m_e / m_mu)^2` of the muon decay
/// (card PH-02-004 T1).
///
/// Terms: PH-02-004
pub fn muon_decay_phase_space(m_e_energy: Energy, m_mu_energy: Energy) -> Result<f64, ModelError> {
    if !(m_e_energy.value() > 0.0 && m_mu_energy.value() > m_e_energy.value()) {
        return Err(domain("muon phase space needs 0 < m_e < m_mu"));
    }
    let x = (m_e_energy.value() / m_mu_energy.value()).powi(2);
    Ok(1.0 - 8.0 * x)
}

/// Weak coupling from `G_F / sqrt(2) = g^2 / (8 M_W^2)`.
///
/// Terms: PH-02-004
pub fn weak_coupling_from_fermi(g_f: f64, m_w_energy: Energy) -> Result<f64, ModelError> {
    if !(g_f > 0.0 && m_w_energy.value() > 0.0) {
        return Err(domain("weak coupling needs positive G_F and M_W"));
    }
    Ok((4.0 * SQRT_2 * g_f * m_w_energy.value() * m_w_energy.value()).sqrt())
}

// ---------------------------------------------------------------------------
// Strong interaction, confinement and running coupling
// (PH-02-003, PH-02-022, PH-02-031, PH-02-032)
// ---------------------------------------------------------------------------

/// One-loop QCD beta-function coefficient `beta_0 = 11 - 2 n_f / 3`.
///
/// Terms: PH-02-032
pub fn qcd_beta0(n_f: u32) -> f64 {
    11.0 - 2.0 * f64::from(n_f) / 3.0
}

/// Two-loop QCD beta-function coefficient `beta_1 = 102 - 38 n_f / 3`.
///
/// Terms: PH-02-032
pub fn qcd_beta1(n_f: u32) -> f64 {
    102.0 - 38.0 * f64::from(n_f) / 3.0
}

/// One-loop asymptotic-freedom solution
/// `1 / alpha_s(Q) = 1 / alpha_s(Q_ref) + beta_0 / (4 pi) ln(Q^2 / Q_ref^2)`.
///
/// Terms: PH-02-032
pub fn alpha_s_one_loop(
    alpha_ref: f64,
    q_ref: Energy,
    q: Energy,
    n_f: u32,
) -> Result<f64, ModelError> {
    if !(alpha_ref > 0.0 && q_ref.value() > 0.0 && q.value() > 0.0) {
        return Err(domain("alpha_s needs positive alpha_ref and scales"));
    }
    let ratio_sq = (q.value() / q_ref.value()).powi(2);
    let inverse = 1.0 / alpha_ref + qcd_beta0(n_f) / (4.0 * PI) * ratio_sq.ln();
    if inverse <= 0.0 {
        return Err(domain(
            "Q is below the one-loop Landau pole (alpha_s diverges)",
        ));
    }
    Ok(1.0 / inverse)
}

/// Heavy-quark mass thresholds (c, b, t) for switching `n_f`, in energy units.
/// Values are the PDG quark masses (1.27, 4.18, 173.2 GeV; unverified edition).
///
/// Terms: PH-02-032
pub fn qcd_thresholds() -> [Energy; 3] {
    const GEV_J: f64 = 1.602_176_634e-10;
    [
        Energy::new(1.27 * GEV_J),
        Energy::new(4.18 * GEV_J),
        Energy::new(173.2 * GEV_J),
    ]
}

/// Number of active quark flavours: three light flavours plus every heavy
/// quark whose threshold lies below `q`.
///
/// Terms: PH-02-032
pub fn qcd_active_flavours(q: Energy, thresholds: &[Energy]) -> u32 {
    3 + thresholds.iter().filter(|t| q.value() > t.value()).count() as u32
}

/// Two-loop running coupling integrated with classical RK4 in `t = ln Q`.
///
/// `d alpha_s / dt = -(beta_0 / (2 pi)) alpha_s^2 - (beta_1 / (8 pi^2)) alpha_s^3`
/// with `n_f` switched at the thresholds. `steps` is the number of RK4 steps.
///
/// Terms: PH-02-032
pub fn alpha_s_two_loop(
    alpha_ref: f64,
    q_ref: Energy,
    q: Energy,
    thresholds: &[Energy],
    steps: u32,
) -> Result<f64, ModelError> {
    if !(alpha_ref > 0.0 && q_ref.value() > 0.0 && q.value() > 0.0 && steps > 0) {
        return Err(domain("two-loop alpha_s needs positive inputs and steps"));
    }
    let t0 = q_ref.value().ln();
    let t1 = q.value().ln();
    let span = (t1 - t0).abs();
    if span == 0.0 {
        return Ok(alpha_ref);
    }
    // Split at flavour thresholds so that n_f is constant inside each RK4 step.
    let mut knots = vec![t0, t1];
    for thr in thresholds {
        let t = thr.value().ln();
        if (t > t0.min(t1)) && (t < t0.max(t1)) {
            knots.push(t);
        }
    }
    knots.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
    let mut path = if t0 <= t1 {
        knots
    } else {
        let mut p = knots;
        p.reverse();
        p
    };
    // The starting point is the first element of the oriented path.
    if (path[0] - t0).abs() > 1.0e-15 {
        // Locate t0 in the path and rotate the visited range to start there.
        let idx = path
            .iter()
            .position(|v| (*v - t0).abs() <= 1.0e-15)
            .ok_or_else(|| domain("internal: start point not in integration path"))?;
        path = path.split_off(idx);
    }
    let derivative = |a: f64, n_f: u32| {
        let b0 = qcd_beta0(n_f);
        let b1 = qcd_beta1(n_f);
        -(b0 / (2.0 * PI)) * a * a - (b1 / (8.0 * PI * PI)) * a * a * a
    };
    let mut a = alpha_ref;
    let mut remaining_steps = steps;
    for pair in path.windows(2) {
        if remaining_steps == 0 {
            break;
        }
        let ta = pair[0];
        let tb = pair[1];
        let frac = (tb - ta).abs() / span;
        let local = ((f64::from(remaining_steps) * frac).round() as u32).clamp(1, remaining_steps);
        let h = (tb - ta) / f64::from(local);
        let mid_energy = Energy::new((0.5 * (ta + tb)).exp());
        let n_f = qcd_active_flavours(mid_energy, thresholds);
        for _ in 0..local {
            let k1 = derivative(a, n_f);
            let k2 = derivative(a + 0.5 * h * k1, n_f);
            let k3 = derivative(a + 0.5 * h * k2, n_f);
            let k4 = derivative(a + h * k3, n_f);
            a += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
            if !a.is_finite() || a <= 0.0 {
                return Err(domain("two-loop running reached the Landau pole"));
            }
        }
        remaining_steps -= local;
    }
    Ok(a)
}

/// Cornell potential `V(r) = -(4/3) alpha_s hbar c / r + sigma r`.
///
/// `sigma` is the string tension as a force (N). `hbar` and `c` are SI.
///
/// Terms: PH-02-031
pub fn cornell_potential(
    r: Length,
    alpha_s: f64,
    sigma: Force,
    hbar: f64,
    c: f64,
) -> Result<Energy, ModelError> {
    if !(r.value() > 0.0 && alpha_s >= 0.0 && sigma.value() >= 0.0) {
        return Err(domain(
            "Cornell potential needs r > 0 and non-negative couplings",
        ));
    }
    let v = -(4.0 / 3.0) * alpha_s * hbar * c / r.value() + sigma.value() * r.value();
    Ok(Energy::new(v))
}

/// Energy stored in a flux tube of separation `r`: `sigma r`.
///
/// Terms: PH-02-031
pub fn string_energy(r: Length, sigma: Force) -> Energy {
    Force::new(sigma.value()) * r
}

/// Binding energy of the deuteron from the mass difference
/// `B = (m_p + m_n - m_d) c^2`. `c` is in m s^-1.
///
/// Terms: PH-02-022
pub fn deuteron_binding(m_p: Mass, m_n: Mass, m_d: Mass, c: f64) -> Result<Energy, ModelError> {
    if !(m_p.value() > 0.0 && m_n.value() > 0.0 && m_d.value() > 0.0 && c > 0.0) {
        return Err(domain("deuteron binding needs positive masses and c"));
    }
    let delta = m_p.value() + m_n.value() - m_d.value();
    Ok(Energy::new(delta * c * c))
}

/// Coefficients of the semi-empirical mass formula (Bethe-Weizsacker),
/// as energies. Values follow the standard table in Krane, *Introductory
/// Nuclear Physics* (Wiley, 1988); edition and digits are unverified here.
///
/// Terms: PH-02-022
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SemiEmpirical {
    /// Volume coefficient a_V (MeV).
    pub volume: f64,
    /// Surface coefficient a_S (MeV).
    pub surface: f64,
    /// Coulomb coefficient a_C (MeV).
    pub coulomb: f64,
    /// Asymmetry coefficient a_A (MeV).
    pub asymmetry: f64,
    /// Pairing coefficient a_P (MeV).
    pub pairing: f64,
    /// Electron volt in joules (to interpret the coefficients above).
    pub ev: f64,
}

impl SemiEmpirical {
    /// Standard coefficients (Krane 1988, unverified): 15.75, 17.8, 0.711,
    /// 23.7, 11.18 MeV.
    ///
    /// Terms: PH-02-022
    pub fn standard(ev: f64) -> Self {
        Self {
            volume: 15.75,
            surface: 17.8,
            coulomb: 0.711,
            asymmetry: 23.7,
            pairing: 11.18,
            ev,
        }
    }

    fn mev(&self, value: f64) -> Energy {
        Energy::new(value * 1.0e6 * self.ev)
    }

    /// Semi-empirical binding energy of `Z` protons and `N` neutrons.
    ///
    /// Terms: PH-02-022
    pub fn binding(&self, z: u32, n: u32) -> Result<Energy, ModelError> {
        let a = z + n;
        if a == 0 {
            return Err(domain("semi-empirical formula needs A > 0"));
        }
        let af = f64::from(a);
        let zf = f64::from(z);
        let b = self.volume * af
            - self.surface * af.powf(2.0 / 3.0)
            - self.coulomb * zf * (zf - 1.0) / af.cbrt()
            - self.asymmetry * (af - 2.0 * zf).powi(2) / af;
        let even_z = z % 2 == 0;
        let even_n = n % 2 == 0;
        let pairing = if even_z && even_n {
            self.pairing / af.powf(0.75)
        } else if !even_z && !even_n {
            -self.pairing / af.powf(0.75)
        } else {
            0.0
        };
        Ok(self.mev(b + pairing))
    }
}

// ---------------------------------------------------------------------------
// Quarks, hadronization (Lund string) and QGP
// (PH-02-005, PH-02-033, PH-02-034)
// ---------------------------------------------------------------------------

/// The six quark flavours.
///
/// Terms: PH-02-005
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuarkFlavor {
    /// Up quark.
    Up,
    /// Down quark.
    Down,
    /// Strange quark.
    Strange,
    /// Charm quark.
    Charm,
    /// Bottom quark.
    Bottom,
    /// Top quark.
    Top,
}

impl QuarkFlavor {
    /// Electric charge in units of the elementary charge (quarks).
    ///
    /// Terms: PH-02-005
    pub fn charge_e(self) -> f64 {
        match self {
            Self::Up | Self::Charm | Self::Top => 2.0 / 3.0,
            Self::Down | Self::Strange | Self::Bottom => -1.0 / 3.0,
        }
    }

    /// Flavour name used in labels.
    ///
    /// Terms: PH-02-005
    pub fn name(self) -> &'static str {
        match self {
            Self::Up => "u",
            Self::Down => "d",
            Self::Strange => "s",
            Self::Charm => "c",
            Self::Bottom => "b",
            Self::Top => "t",
        }
    }
}

/// Electric charge in units of `e` of a quark or antiquark.
///
/// Terms: PH-02-005
pub fn quark_charge_e(flavor: QuarkFlavor, anti: bool) -> f64 {
    let q = flavor.charge_e();
    if anti { -q } else { q }
}

/// Electric charge in units of `e` of a hadron with the given quark content.
///
/// Terms: PH-02-005
pub fn hadron_charge_e(content: &[(QuarkFlavor, bool)]) -> f64 {
    content
        .iter()
        .map(|(flavor, anti)| quark_charge_e(*flavor, *anti))
        .sum()
}

/// Lund symmetric fragmentation function (unnormalised)
/// `f(z) = (1/z) (1 - z)^a exp(-b m_perp^2 / z)`.
///
/// `b` is in J^-2 and `m_perp` is the transverse mass energy in J, so
/// `b m_perp^2` is dimensionless.
///
/// Terms: PH-02-033
pub fn lund_pdf(z: f64, a: f64, b: f64, m_perp: Energy) -> f64 {
    if !(z > 0.0 && z < 1.0 && a.is_finite() && b >= 0.0) {
        return 0.0;
    }
    let c = b * m_perp.value() * m_perp.value();
    (1.0 / z) * (1.0 - z).powf(a) * (-c / z).exp()
}

/// Normalisation integral of the Lund fragmentation function over `(0, 1)`,
/// evaluated by composite Simpson's rule with 2048 intervals.
///
/// Terms: PH-02-033
pub fn lund_normalization(a: f64, b: f64, m_perp: Energy) -> Result<f64, ModelError> {
    if !(a.is_finite() && b >= 0.0 && m_perp.value() > 0.0) {
        return Err(domain(
            "Lund normalisation needs finite a, b >= 0, m_perp > 0",
        ));
    }
    const N: usize = 2048;
    let h = 1.0 / N as f64;
    let mut sum = 0.0;
    for i in 0..=N {
        let z = (i as f64) * h;
        let w = if i == 0 || i == N {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        sum += w * lund_pdf(z, a, b, m_perp);
    }
    let norm = sum * h / 3.0;
    if !(norm.is_finite() && norm > 0.0) {
        return Err(domain("Lund normalisation is not positive and finite"));
    }
    Ok(norm)
}

/// Fragments a string of total energy `total` into hadrons by repeated
/// sampling from the normalised Lund distribution, leaving the final rest as
/// the last fragment so that energy is conserved exactly.
///
/// `seed` feeds `echo_core::rng::Rng` (stream 7). `min_fragment` is the energy
/// below which the remainder becomes the last hadron.
///
/// Terms: PH-02-033
pub fn fragment_energies(
    total: Energy,
    m_perp: Energy,
    a: f64,
    b: f64,
    min_fragment: Energy,
    seed: u64,
) -> Result<Vec<Energy>, ModelError> {
    if !(total.value() > 0.0
        && min_fragment.value() > 0.0
        && min_fragment.value() * 2.0 < total.value())
    {
        return Err(domain("fragmentation needs 0 < 2 min_fragment < total"));
    }
    let norm = lund_normalization(a, b, m_perp)?;
    const BINS: usize = 512;
    let mut cdf = Vec::with_capacity(BINS + 1);
    let mut acc = 0.0;
    cdf.push(0.0);
    for i in 1..=BINS {
        let z = (i as f64) / BINS as f64;
        // Trapezoid of the normalised density, midpoint starts near 1/(2 BINS).
        let z0 = (i as f64 - 1.0) / BINS as f64;
        let area = 0.5 * (lund_pdf(z0, a, b, m_perp) + lund_pdf(z, a, b, m_perp)) / BINS as f64;
        acc += area / norm;
        cdf.push(acc);
    }
    let rng = Rng::new(seed, 7);
    let mut fragments = Vec::new();
    let mut remaining = total.value();
    let mut iteration = 0u32;
    while remaining > 2.0 * min_fragment.value() && fragments.len() < 64 {
        let u = rng.uniform_f64(iteration, 0, 0);
        let mut bin = 1usize;
        while bin < BINS && cdf[bin] < u {
            bin += 1;
        }
        let lo = cdf[bin - 1];
        let hi = cdf[bin];
        let frac = if hi > lo { (u - lo) / (hi - lo) } else { 0.0 };
        let z = ((bin - 1) as f64 + frac) / BINS as f64;
        let z = z.clamp(1.0e-4, 1.0 - 1.0e-4);
        let piece = remaining * z;
        fragments.push(Energy::new(piece));
        remaining -= piece;
        iteration += 1;
    }
    fragments.push(Energy::new(remaining));
    Ok(fragments)
}

/// Ideal-gas QGP energy density `epsilon = (pi^2 / 30) g (k_B T)^4 / (hbar c)^3`.
///
/// `g` is the effective number of degrees of freedom (47.5 for three quark
/// flavours and eight gluons).
///
/// Terms: PH-02-034
pub fn qgp_energy_density_ideal(
    temperature: Temperature,
    g: f64,
    k_b: f64,
    hbar: f64,
    c: f64,
) -> Result<Pressure, ModelError> {
    if !(temperature.value() > 0.0 && g > 0.0 && k_b > 0.0 && hbar > 0.0 && c > 0.0) {
        return Err(domain(
            "QGP energy density needs positive T, g and constants",
        ));
    }
    let eps = (PI * PI / 30.0) * g * (k_b * temperature.value()).powi(4) / (hbar * c).powi(3);
    Ok(Pressure::new(eps))
}

/// Conformal pressure of the ideal QGP, `p = epsilon / 3`.
///
/// Terms: PH-02-034
pub fn qgp_pressure_ideal(energy_density: Pressure) -> Pressure {
    Pressure::new(energy_density.value() / 3.0)
}

// ---------------------------------------------------------------------------
// Leptons and Higgs mechanism (PH-02-006, PH-02-008)
// ---------------------------------------------------------------------------

/// Reduced Compton wavelength `hbar / (m c)`.
///
/// Terms: PH-02-006
pub fn compton_wavelength(mass: Mass, hbar: f64, c: f64) -> Result<Length, ModelError> {
    if !(mass.value() > 0.0 && hbar > 0.0 && c > 0.0) {
        return Err(domain("Compton wavelength needs positive mass, hbar and c"));
    }
    Ok(Length::new(hbar / (mass.value() * c)))
}

/// Higgs vacuum expectation value `v = (sqrt(2) G_F)^(-1/2)` with `G_F` in J^-2.
///
/// Terms: PH-02-008
pub fn higgs_vacuum_expectation(g_f: f64) -> Result<Energy, ModelError> {
    if !g_f.is_finite() || g_f <= 0.0 {
        return Err(domain("Higgs vacuum expectation needs G_F > 0"));
    }
    Ok(Energy::new(1.0 / (SQRT_2 * g_f).sqrt()))
}

/// Higgs boson mass `m_H = v sqrt(2 lambda)` from the quartic coupling.
///
/// Terms: PH-02-008
pub fn higgs_boson_mass(v: Energy, lambda: f64) -> Result<Energy, ModelError> {
    if !(v.value() > 0.0 && lambda > 0.0) {
        return Err(domain("Higgs mass needs v > 0 and lambda > 0"));
    }
    Ok(Energy::new(v.value() * (2.0 * lambda).sqrt()))
}

/// Higgs potential `V(phi) = (lambda / 4) (phi^2 - v^2)^2` converted to an
/// energy density by `1 / (hbar c)^3` (natural-unit convention).
///
/// Terms: PH-02-008
pub fn higgs_potential(
    phi: Energy,
    v: Energy,
    lambda: f64,
    hbar: f64,
    c: f64,
) -> Result<Pressure, ModelError> {
    if !(v.value() > 0.0 && lambda > 0.0 && hbar > 0.0 && c > 0.0) {
        return Err(domain("Higgs potential needs v > 0, lambda > 0, hbar, c"));
    }
    let diff = phi.value() * phi.value() - v.value() * v.value();
    let energy_density = 0.25 * lambda * diff * diff / (hbar * c).powi(3);
    Ok(Pressure::new(energy_density))
}

/// Dirac hydrogen-like fine-structure energy
/// `E = -m c^2 (Z alpha)^2 / (2 n^2) [1 + (Z alpha)^2 / n^2 (n / (j + 1/2) - 3/4)]`.
///
/// The formula depends only on `n` and `j`, so `2S1/2` and `2P1/2` are
/// exactly degenerate (`l` does not enter); `j_half` is the total angular
/// momentum quantum number `j`.
///
/// Terms: PH-02-038
pub fn dirac_hydrogen_level(
    n: u32,
    j_half: f64,
    z: f64,
    mass_energy: Energy,
    alpha: f64,
) -> Result<Energy, ModelError> {
    if !(n > 0 && j_half > 0.0 && z > 0.0 && mass_energy.value() > 0.0 && alpha > 0.0) {
        return Err(domain("Dirac level needs positive n, j, Z, m c^2, alpha"));
    }
    let za = z * alpha;
    let nf = f64::from(n);
    let bracket = 1.0 + za * za / (nf * nf) * (nf / (j_half + 0.5) - 0.75);
    let e = -mass_energy.value() * za * za / (2.0 * nf * nf) * bracket;
    Ok(Energy::new(e))
}

/// Photon energy `E = h nu` (`h` in J s, `nu` in Hz).
///
/// Terms: PH-02-038
pub fn photon_energy(frequency: Frequency, h: f64) -> Energy {
    Energy::new(h * frequency.value())
}

/// Photon wavelength `lambda = c / nu`.
///
/// Terms: PH-02-038
pub fn photon_wavelength(frequency: Frequency, c: f64) -> Result<Length, ModelError> {
    if !(frequency.value() > 0.0 && c > 0.0) {
        return Err(domain("photon wavelength needs nu > 0 and c > 0"));
    }
    Ok(Length::new(c / frequency.value()))
}

// ---------------------------------------------------------------------------
// Antimatter, annihilation, pair production and CP violation
// (PH-02-009, PH-02-010, PH-02-011, PH-02-039)
// ---------------------------------------------------------------------------

/// A particle species with its rest energy and additive quantum numbers.
///
/// Terms: PH-02-009
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Particle {
    /// Rest energy `m c^2`.
    pub mass_energy: Energy,
    /// Electric charge in units of `e`.
    pub charge_e: f64,
    /// Lepton number.
    pub lepton_number: i32,
    /// Baryon number.
    pub baryon_number: i32,
}

/// Antiparticle by charge conjugation. All additive quantum numbers flip and
/// the mass stays equal; `mass_asymmetry` is a counterfactual fractional
/// splitting `(m_anti - m) / m` (zero under CPT).
///
/// Terms: PH-02-009
pub fn antiparticle(p: &Particle, mass_asymmetry: f64) -> Particle {
    Particle {
        mass_energy: Energy::new(p.mass_energy.value() * (1.0 + mass_asymmetry)),
        charge_e: -p.charge_e,
        lepton_number: -p.lepton_number,
        baryon_number: -p.baryon_number,
    }
}

/// Two-photon annihilation at rest `e+ e- -> 2 gamma`: returns the equal
/// photon energies `(m_+ c^2 + m_- c^2) / 2` in the centre-of-momentum frame.
///
/// Terms: PH-02-010
pub fn two_photon_annihilation_at_rest(
    m_pos: Energy,
    m_neg: Energy,
) -> Result<[Energy; 2], ModelError> {
    if !(m_pos.value() > 0.0 && m_neg.value() > 0.0) {
        return Err(domain("annihilation needs positive rest energies"));
    }
    let each = 0.5 * (m_pos.value() + m_neg.value());
    Ok([Energy::new(each), Energy::new(each)])
}

/// Classical electron radius `r_e = alpha hbar / (m_e c)`.
///
/// Terms: PH-02-010
pub fn classical_electron_radius(
    alpha: f64,
    hbar: f64,
    m_e: Mass,
    c: f64,
) -> Result<Length, ModelError> {
    if !(alpha > 0.0 && hbar > 0.0 && m_e.value() > 0.0 && c > 0.0) {
        return Err(domain("classical electron radius needs positive constants"));
    }
    Ok(Length::new(alpha * hbar / (m_e.value() * c)))
}

/// Low-velocity Dirac annihilation cross section `sigma = scale pi r_e^2 c / v`.
///
/// Terms: PH-02-010
pub fn annihilation_cross_section(
    relative_speed: Velocity,
    r_e: Length,
    c: f64,
    scale: f64,
) -> Result<Area, ModelError> {
    if !(relative_speed.value() > 0.0 && r_e.value() > 0.0 && c > 0.0 && scale > 0.0) {
        return Err(domain(
            "annihilation cross section needs positive v, r_e, c, scale",
        ));
    }
    let sigma = PI * r_e.value() * r_e.value() * c / relative_speed.value() * scale;
    Ok(Area::new(sigma))
}

/// Threshold photon energy of pair production in the field of a target of
/// rest energy `target`: `E_thr = E_pair (1 + E_pair / (2 E_target))`, where
/// `E_pair` is the summed rest energy of the pair (for an equal pair,
/// `E_pair = 2 m_e c^2` and the recoil correction `m_e c^2 / E_target`
/// appears inside the bracket; the exact invariant-mass threshold for a
/// target mass M and pair mass m_sum is `m_sum + m_sum^2 / (2 M)`).
///
/// Terms: PH-02-011
pub fn pair_production_threshold(
    pair_rest_energy: Energy,
    target_energy: Energy,
) -> Result<Energy, ModelError> {
    if !(pair_rest_energy.value() > 0.0 && target_energy.value() > 0.0) {
        return Err(domain("pair threshold needs positive rest energies"));
    }
    let m = pair_rest_energy.value();
    Ok(Energy::new(m * (1.0 + m / (2.0 * target_energy.value()))))
}

/// CKM entries used by the CP-violation lab (Wolfenstein parameters).
/// Values from the PDG CKM fit (lambda = 0.225, A = 0.81, rho_bar = 0.16,
/// eta_bar = 0.35); edition and digits are unverified here.
///
/// Terms: PH-02-039
pub const CKM_LAMBDA: f64 = 0.225;
/// Wolfenstein A.
///
/// Terms: PH-02-039
pub const CKM_A: f64 = 0.81;
/// Wolfenstein rho_bar.
///
/// Terms: PH-02-039
pub const CKM_RHO_BAR: f64 = 0.16;
/// Wolfenstein eta_bar.
///
/// Terms: PH-02-039
pub const CKM_ETA_BAR: f64 = 0.35;

/// Exact unitary CKM matrix in the standard parametrisation with
/// `s12 = lambda`, `s23 = A lambda^2` and `V_ub = A lambda^3 (rho_bar - i eta_bar)`.
///
/// Terms: PH-02-039
pub fn ckm_matrix(
    lambda: f64,
    a: f64,
    rho_bar: f64,
    eta_bar: f64,
) -> Result<[[Complex64; 3]; 3], ModelError> {
    if !(lambda > 0.0 && lambda < 1.0 && a > 0.0 && rho_bar.is_finite() && eta_bar.is_finite()) {
        return Err(domain(
            "CKM construction needs 0 < lambda < 1, A > 0, finite rho/eta",
        ));
    }
    let s12 = lambda;
    let c12 = (1.0 - s12 * s12).sqrt();
    let s23 = a * lambda * lambda;
    if s23 >= 1.0 {
        return Err(domain("A lambda^2 must be below 1"));
    }
    let c23 = (1.0 - s23 * s23).sqrt();
    let vub = Complex64::new(a * lambda.powi(3) * rho_bar, -a * lambda.powi(3) * eta_bar);
    let s13 = vub.abs();
    if s13 >= 1.0 {
        return Err(domain("|V_ub| must be below 1"));
    }
    let c13 = (1.0 - s13 * s13).sqrt();
    let vub_dag = vub.conj();
    let re = Complex64::real;
    Ok([
        [re(c12 * c13), re(s12 * c13), vub],
        [
            re(-s12 * c23) - re(c12 * s23) * vub_dag,
            re(c12 * c23) - re(s12 * s23) * vub_dag,
            re(s23 * c13),
        ],
        [
            re(s12 * s23) - re(c12 * c23) * vub_dag,
            re(-c12 * s23) - re(s12 * c23) * vub_dag,
            re(c23 * c13),
        ],
    ])
}

/// Jarlskog invariant `J = Im(V_us V_cb V_ub* V_cs*)` of a CKM matrix.
///
/// Terms: PH-02-039
pub fn jarlskog_invariant(m: &[[Complex64; 3]; 3]) -> f64 {
    let product = m[0][1] * m[1][2] * m[0][2].conj() * m[1][1];
    product.im
}

// ---------------------------------------------------------------------------
// Casimir effect and Lamb shift (PH-02-037, PH-02-038)
// ---------------------------------------------------------------------------

/// Casimir energy per unit area of ideal parallel plates,
/// `E/A = -pi^2 hbar c / (720 d^3)` (signed, in J m^-2). `scale` is the
/// counterfactual multiplier of the ideal-plate strength.
///
/// Terms: PH-02-037
pub fn casimir_energy_per_area(
    d: Length,
    hbar: f64,
    c: f64,
    scale: f64,
) -> Result<f64, ModelError> {
    if !(d.value() > 0.0 && hbar > 0.0 && c > 0.0) {
        return Err(domain("Casimir energy needs d, hbar, c > 0"));
    }
    Ok(-PI * PI * hbar * c / (720.0 * d.value().powi(3)) * scale)
}

/// Ideal-conductor Casimir pressure `F/A = -pi^2 hbar c / (240 d^4)`
/// (signed; negative is attraction).
///
/// Terms: PH-02-037
pub fn casimir_pressure(d: Length, hbar: f64, c: f64, scale: f64) -> Result<Pressure, ModelError> {
    if !(d.value() > 0.0 && hbar > 0.0 && c > 0.0) {
        return Err(domain("Casimir pressure needs d, hbar, c > 0"));
    }
    Ok(Pressure::new(
        -PI * PI * hbar * c / (240.0 * d.value().powi(4)) * scale,
    ))
}

/// Casimir pressure obtained by central numerical differentiation of
/// [`casimir_energy_per_area`], `P = -d(E/A)/dd` (an independent numerical
/// route to the analytic pressure).
///
/// Terms: PH-02-037
pub fn casimir_pressure_numeric(
    d: Length,
    hbar: f64,
    c: f64,
    scale: f64,
) -> Result<Pressure, ModelError> {
    if !d.value().is_finite() || d.value() <= 0.0 {
        return Err(domain("Casimir pressure needs d > 0"));
    }
    let h = 1.0e-3 * d.value();
    let plus = Length::new(d.value() + h);
    let minus = Length::new(d.value() - h);
    let ep = casimir_energy_per_area(plus, hbar, c, scale)?;
    let em = casimir_energy_per_area(minus, hbar, c, scale)?;
    Ok(Pressure::new(-(ep - em) / (2.0 * h)))
}
