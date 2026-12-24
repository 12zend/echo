//! Chemical separation models: diffusion reaction, ion exchange, extraction, distillation,
//! azeotrope, leaching and etching (§11).
//!
//! Models are the T0–T1 tiers of the PH-11 cards, kept small enough for the labs. Public
//! quantities use the typed SI units of `echo_core::units`; dimensionless ratios and empirical
//! coefficients are `f64` with their unit in the doc comment.
//!
//! Terms: PH-11-029, PH-11-040, PH-11-045, PH-11-046, PH-11-047, PH-11-048, PH-11-049

use core::f64::consts::PI;

use echo_core::units::{Dim, Length, Pressure, Quantity, Temperature, Time};
use typenum::consts::{N1, N2, N3, P1, P2, Z0};

/// Molar concentration, mol m^-3.
///
/// Terms: PH-11-029
pub type MolarConcentration<T = f64> = Quantity<Dim<N3, Z0, Z0, Z0, Z0, P1, Z0>, T>;

/// Diffusion coefficient, m^2 s^-1.
///
/// Terms: PH-11-029
pub type DiffusionCoefficient<T = f64> = Quantity<Dim<P2, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Molar flux, mol m^-2 s^-1.
///
/// Terms: PH-11-049
pub type MolarFlux<T = f64> = Quantity<Dim<N2, Z0, N1, Z0, Z0, P1, Z0>, T>;

/// Errors for invalid separation inputs or failed iterations.
///
/// Terms: PH-11-029
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeparationsError {
    /// A parameter is non-finite, out of its domain, or structurally invalid.
    InvalidInput(&'static str),
    /// An iteration did not converge.
    NotConverged(&'static str),
}

impl core::fmt::Display for SeparationsError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::NotConverged(msg) => write!(f, "not converged: {msg}"),
        }
    }
}

impl std::error::Error for SeparationsError {}

/// Result type of this module.
///
/// Terms: PH-11-029
pub type SeparationsResult<T> = core::result::Result<T, SeparationsError>;

fn positive(value: f64, name: &'static str) -> SeparationsResult<f64> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(SeparationsError::InvalidInput(name))
    }
}

fn nonnegative(value: f64, name: &'static str) -> SeparationsResult<f64> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(SeparationsError::InvalidInput(name))
    }
}

// ---------------------------------------------------------------------------
// PH-11-029: diffusion-controlled reaction and reaction–diffusion
// ---------------------------------------------------------------------------

/// Smoluchowski diffusion-controlled rate constant
/// `k_D = 4 pi (D_A + D_B) R N_A` in m^3 mol^-1 s^-1.
///
/// `contact_distance` is the encounter radius R in metres.
///
/// Terms: PH-11-029
pub fn smoluchowski_rate(
    d_a: DiffusionCoefficient,
    d_b: DiffusionCoefficient,
    contact_distance: Length,
    n_a: f64,
) -> SeparationsResult<f64> {
    nonnegative(d_a.value(), "diffusivity A")?;
    nonnegative(d_b.value(), "diffusivity B")?;
    positive(contact_distance.value(), "contact distance")?;
    positive(n_a, "Avogadro constant")?;
    Ok(4.0 * PI * (d_a.value() + d_b.value()) * contact_distance.value() * n_a)
}

/// Characteristic reaction–diffusion length `ell = sqrt(D / k)` in metres.
///
/// `k` is a first-order rate constant in s^-1.
///
/// Terms: PH-11-029
pub fn reaction_diffusion_length(
    diffusion: DiffusionCoefficient,
    k_first_order: f64,
) -> SeparationsResult<Length> {
    positive(diffusion.value(), "diffusion coefficient")?;
    positive(k_first_order, "first-order rate constant")?;
    Ok(Length::new((diffusion.value() / k_first_order).sqrt()))
}

/// Analytic steady profile `c(x) = c0 exp(-x / ell)` of first-order reaction–diffusion.
///
/// Terms: PH-11-029
pub fn reaction_diffusion_analytic(
    c0: MolarConcentration,
    diffusion: DiffusionCoefficient,
    k_first_order: f64,
    x: Length,
) -> SeparationsResult<MolarConcentration> {
    nonnegative(c0.value(), "boundary concentration")?;
    let ell = reaction_diffusion_length(diffusion, k_first_order)?.value();
    Ok(MolarConcentration::new(
        c0.value() * (-x.value() / ell).exp(),
    ))
}

/// Steady 1D reaction–diffusion `D c'' - k c = 0` with `c(0)=c0`, `c(L)=0`, solved by finite
/// differences and the Thomas tridiagonal algorithm.
///
/// Terms: PH-11-029
pub fn reaction_diffusion_steady(
    c0: MolarConcentration,
    diffusion: DiffusionCoefficient,
    k_first_order: f64,
    length: Length,
    intervals: usize,
) -> SeparationsResult<Vec<(Length, MolarConcentration)>> {
    nonnegative(c0.value(), "boundary concentration")?;
    positive(diffusion.value(), "diffusion coefficient")?;
    positive(k_first_order, "first-order rate constant")?;
    positive(length.value(), "domain length")?;
    if intervals < 2 {
        return Err(SeparationsError::InvalidInput("intervals >= 2"));
    }
    let n = intervals;
    let dx = length.value() / n as f64;
    let d = diffusion.value();
    let m = n - 1;
    let lower = -d;
    let diag = 2.0 * d + k_first_order * dx * dx;
    let upper = -d;
    let mut rhs = vec![0.0_f64; m];
    rhs[0] = d * c0.value();
    // Thomas algorithm.
    let mut c_prime = vec![0.0_f64; m];
    let mut d_prime = vec![0.0_f64; m];
    c_prime[0] = upper / diag;
    d_prime[0] = rhs[0] / diag;
    for i in 1..m {
        let denom = diag - lower * c_prime[i - 1];
        c_prime[i] = upper / denom;
        d_prime[i] = (rhs[i] - lower * d_prime[i - 1]) / denom;
    }
    let mut solution = vec![0.0_f64; m];
    solution[m - 1] = d_prime[m - 1];
    for i in (0..m - 1).rev() {
        solution[i] = d_prime[i] - c_prime[i] * solution[i + 1];
    }
    let mut out = Vec::with_capacity(n + 1);
    out.push((Length::new(0.0), c0));
    for (i, value) in solution.iter().enumerate() {
        out.push((
            Length::new((i + 1) as f64 * dx),
            MolarConcentration::new(*value),
        ));
    }
    out.push((length, MolarConcentration::new(0.0)));
    Ok(out)
}

// ---------------------------------------------------------------------------
// PH-11-048: leaching from a sphere
// ---------------------------------------------------------------------------

/// Spherical diffusion leaching fraction
/// `M_t/M_inf = 1 - (6/pi^2) sum_{n=1}^N (1/n^2) exp(-n^2 pi^2 D t / a^2)`.
///
/// `fo = D t / a^2` dimensionless, `terms` the number of series terms.
///
/// Terms: PH-11-048
pub fn leaching_fraction(fo: f64, terms: usize) -> SeparationsResult<f64> {
    nonnegative(fo, "Fourier number D t / a^2")?;
    if terms == 0 {
        return Err(SeparationsError::InvalidInput("series terms"));
    }
    let mut sum = 0.0_f64;
    for n in 1..=terms {
        let nf = n as f64;
        let exponent = nf * nf * PI * PI * fo;
        if exponent < 700.0 {
            sum += (-exponent).exp() / (nf * nf);
        }
    }
    Ok((1.0 - 6.0 / (PI * PI) * sum).clamp(0.0, 1.0))
}

/// Early-time leaching approximation `M_t/M_inf ≈ 6 sqrt(D t / a^2) / sqrt(pi)`.
///
/// Terms: PH-11-048
pub fn leaching_early_approximation(fo: f64) -> SeparationsResult<f64> {
    nonnegative(fo, "Fourier number")?;
    Ok(6.0 * fo.sqrt() / PI.sqrt())
}

/// Radial finite-difference solution of spherical leaching (surface c = 0, uniform c0), returning
/// `M_t/M_inf` at dimensionless time `fo_end = D t / a^2`.
///
/// Solves `d(r c)/dt = d^2(r c)/dr^2` explicitly in dimensionless radius.
///
/// Terms: PH-11-048
pub fn leaching_spherical_fd(fo_end: f64, radial_nodes: usize) -> SeparationsResult<f64> {
    nonnegative(fo_end, "Fourier number")?;
    if radial_nodes < 10 {
        return Err(SeparationsError::InvalidInput("radial nodes >= 10"));
    }
    let n = radial_nodes;
    let dr = 1.0 / n as f64;
    let dt_limit = 0.4 * dr * dr;
    let steps = ((fo_end / dt_limit).ceil() as usize).max(1);
    let dt = fo_end / steps as f64;
    let mut w = vec![0.0_f64; n + 1];
    for (i, value) in w.iter_mut().enumerate() {
        let r = i as f64 * dr;
        *value = r; // c0 = 1, w = r c
    }
    w[0] = 0.0;
    w[n] = 0.0;
    let mut next = w.clone();
    for _ in 0..steps {
        next[0] = 0.0;
        next[n] = 0.0;
        for i in 1..n {
            next[i] = w[i] + dt / (dr * dr) * (w[i + 1] - 2.0 * w[i] + w[i - 1]);
        }
        core::mem::swap(&mut w, &mut next);
    }
    // Remaining fraction = 3 * integral_0^1 (r c) r dr = 3 * integral w r dr.
    let mut integral = 0.0_f64;
    for (i, wi) in w.iter().enumerate() {
        let r = i as f64 * dr;
        let weight = if i == 0 || i == n { 0.5 } else { 1.0 };
        integral += weight * wi * r;
    }
    integral *= dr;
    Ok((1.0 - 3.0 * integral).clamp(0.0, 1.0))
}

// ---------------------------------------------------------------------------
// PH-11-049: etching
// ---------------------------------------------------------------------------

/// Etching molar flux through the series resistance of mass transfer and surface reaction:
/// `J = c_b / (1/k_m + 1/k_s)`, mol m^-2 s^-1.
///
/// `k_m` and `k_s` are in m s^-1.
///
/// Terms: PH-11-049
pub fn etch_flux(
    c_bulk: MolarConcentration,
    k_mass_transfer: f64,
    k_surface: f64,
) -> SeparationsResult<MolarFlux> {
    nonnegative(c_bulk.value(), "bulk reagent concentration")?;
    positive(k_mass_transfer, "mass transfer coefficient")?;
    positive(k_surface, "surface reaction coefficient")?;
    let k_eff = 1.0 / (1.0 / k_mass_transfer + 1.0 / k_surface);
    Ok(MolarFlux::new(c_bulk.value() * k_eff))
}

/// Surface recession velocity `v = J / c_solid`, m s^-1.
///
/// `c_solid` is the molar density of the solid in mol m^-3.
///
/// Terms: PH-11-049
pub fn etch_velocity(flux: MolarFlux, c_solid: f64) -> SeparationsResult<f64> {
    nonnegative(flux.value(), "etch flux")?;
    positive(c_solid, "solid molar density")?;
    Ok(flux.value() / c_solid)
}

/// Recession depth `h = v t`, m.
///
/// Terms: PH-11-049
pub fn etch_depth(velocity: f64, time: Time) -> SeparationsResult<Length> {
    nonnegative(velocity, "recession velocity")?;
    nonnegative(time.value(), "time")?;
    Ok(Length::new(velocity * time.value()))
}

// ---------------------------------------------------------------------------
// PH-11-040: ion exchange
// ---------------------------------------------------------------------------

/// Batch ion-exchange equilibrium state (per unit suspension volume), mol m^-3.
///
/// Terms: PH-11-040
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IonExchangeState {
    /// Resin-phase A equivalents, mol m^-3.
    pub resin_a: f64,
    /// Resin-phase B equivalents, mol m^-3.
    pub resin_b: f64,
    /// Solution-phase A, mol m^-3.
    pub solution_a: f64,
    /// Solution-phase B, mol m^-3.
    pub solution_b: f64,
}

/// Batch equilibrium of monovalent ion exchange `A_s + B_r <-> A_r + B_s`:
/// `K = ([A]_r [B]_s) / ([B]_r [A]_s)` with capacity `Q = [A]_r + [B]_r`.
///
/// `capacity`, `total_a` and `total_b` are mol m^-3 of suspension; `selectivity` is K.
///
/// Terms: PH-11-040
pub fn ion_exchange_equilibrium(
    capacity: f64,
    total_a: f64,
    total_b: f64,
    selectivity: f64,
) -> SeparationsResult<IonExchangeState> {
    positive(capacity, "exchange capacity")?;
    nonnegative(total_a, "total A")?;
    nonnegative(total_b, "total B")?;
    positive(selectivity, "selectivity coefficient")?;
    // qA in [low, high] from non-negativity of solution A/B and resin A/B.
    let low = (capacity - total_b).max(0.0);
    let high = capacity.min(total_a);
    if low > high + 1e-15 {
        return Err(SeparationsError::InvalidInput("infeasible totals"));
    }
    let g = |qa: f64| {
        let qb = capacity - qa;
        let sa = total_a - qa;
        let sb = total_b - qb;
        selectivity * qb * sa - qa * sb
    };
    let gl = g(low);
    let gh = g(high);
    let qa = if (low - high).abs() < 1e-15 || gl == 0.0 {
        low
    } else if gh == 0.0 {
        high
    } else if gl * gh > 0.0 {
        // Degenerate boundary: choose the endpoint with the smaller residual.
        if gl.abs() <= gh.abs() { low } else { high }
    } else {
        let (mut lo, mut hi) = (low, high);
        for _ in 0..120 {
            let mid = 0.5 * (lo + hi);
            let gm = g(mid);
            if (gl > 0.0 && gm > 0.0) || (gl < 0.0 && gm < 0.0) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    };
    Ok(IonExchangeState {
        resin_a: qa,
        resin_b: capacity - qa,
        solution_a: total_a - qa,
        solution_b: total_b - (capacity - qa),
    })
}

// ---------------------------------------------------------------------------
// PH-11-045: extraction
// ---------------------------------------------------------------------------

/// Fraction remaining in the aqueous phase after n batch extractions:
/// `q_n^n` with `q_n = V_a / (V_a + D V_o / n)`.
///
/// Terms: PH-11-045
pub fn extraction_remaining(
    v_aqueous: f64,
    v_organic_total: f64,
    distribution: f64,
    stages: usize,
) -> SeparationsResult<f64> {
    positive(v_aqueous, "aqueous volume")?;
    positive(v_organic_total, "organic volume")?;
    nonnegative(distribution, "distribution coefficient")?;
    if stages == 0 {
        return Err(SeparationsError::InvalidInput("stages >= 1"));
    }
    let v_o = v_organic_total / stages as f64;
    let q = v_aqueous / (v_aqueous + distribution * v_o);
    Ok(q.powi(stages as i32))
}

/// Amounts of solute in the aqueous and organic phases after extraction.
///
/// Terms: PH-11-045
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExtractionState {
    /// Amount remaining in the aqueous phase, mol.
    pub aqueous: f64,
    /// Amount in the organic phase, mol.
    pub organic: f64,
}

/// Mass balance of batch extraction from a total solute amount `total` in mol.
///
/// Terms: PH-11-045
pub fn extraction_state(
    total: f64,
    v_aqueous: f64,
    v_organic_total: f64,
    distribution: f64,
    stages: usize,
) -> SeparationsResult<ExtractionState> {
    nonnegative(total, "total solute")?;
    let remaining = extraction_remaining(v_aqueous, v_organic_total, distribution, stages)?;
    Ok(ExtractionState {
        aqueous: total * remaining,
        organic: total * (1.0 - remaining),
    })
}

// ---------------------------------------------------------------------------
// PH-11-046 / PH-11-047: distillation and azeotrope
// ---------------------------------------------------------------------------

/// Antoine vapour-pressure coefficients `log10(P/mmHg) = A - B / (C + T/°C)`.
///
/// Terms: PH-11-046
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Antoine {
    /// A coefficient, dimensionless.
    pub a: f64,
    /// B coefficient, °C.
    pub b: f64,
    /// C coefficient, °C.
    pub c: f64,
}

/// Ethanol Antoine coefficients (NIST Chemistry WebBook, version not checked / 未照合).
///
/// Terms: PH-11-046
pub const ANTOINE_ETHANOL: Antoine = Antoine {
    a: 8.20417,
    b: 1642.89,
    c: 230.300,
};

/// Water Antoine coefficients (NIST Chemistry WebBook, version not checked / 未照合).
///
/// Terms: PH-11-046
pub const ANTOINE_WATER: Antoine = Antoine {
    a: 8.07131,
    b: 1730.63,
    c: 233.426,
};

const MMHG_TO_PA: f64 = 133.322368;

/// Saturation vapour pressure from Antoine's equation, Pa, for `t_celsius` in °C.
///
/// Terms: PH-11-046
pub fn saturation_pressure(antoine: &Antoine, t_celsius: f64) -> SeparationsResult<Pressure> {
    if !t_celsius.is_finite() || t_celsius <= -antoine.c {
        return Err(SeparationsError::InvalidInput(
            "temperature in Antoine range",
        ));
    }
    if !(antoine.a.is_finite() && antoine.b.is_finite() && antoine.c.is_finite()) {
        return Err(SeparationsError::InvalidInput("Antoine coefficients"));
    }
    let log10_mmhg = antoine.a - antoine.b / (antoine.c + t_celsius);
    Ok(Pressure::new(10.0_f64.powf(log10_mmhg) * MMHG_TO_PA))
}

/// Fenske minimum number of theoretical stages (including reboiler):
/// `N_min = ln[(x_D/(1-x_D))((1-x_B)/x_B)] / ln(alpha)`.
///
/// Terms: PH-11-046
pub fn fenske_min_stages(
    relative_volatility: f64,
    distillate_fraction: f64,
    bottoms_fraction: f64,
) -> SeparationsResult<f64> {
    if !(relative_volatility.is_finite() && relative_volatility > 1.0) {
        return Err(SeparationsError::InvalidInput("relative volatility > 1"));
    }
    if !(0.0 < distillate_fraction && distillate_fraction < 1.0)
        || !(0.0 < bottoms_fraction && bottoms_fraction < 1.0)
    {
        return Err(SeparationsError::InvalidInput("mole fractions in (0,1)"));
    }
    let ratio = (distillate_fraction / (1.0 - distillate_fraction))
        * ((1.0 - bottoms_fraction) / bottoms_fraction);
    Ok(ratio.ln() / relative_volatility.ln())
}

/// Two-parameter Margules activity coefficients `(gamma_1, gamma_2)`.
///
/// `x1` is the liquid mole fraction of component 1.
///
/// Terms: PH-11-047
pub fn margules_gamma(x1: f64, a12: f64, a21: f64) -> SeparationsResult<(f64, f64)> {
    if !(x1.is_finite() && (0.0..=1.0).contains(&x1)) {
        return Err(SeparationsError::InvalidInput("liquid mole fraction"));
    }
    if !(a12.is_finite() && a21.is_finite()) {
        return Err(SeparationsError::InvalidInput("Margules parameters"));
    }
    let x2 = 1.0 - x1;
    let ln_g1 = x2 * x2 * (a12 + 2.0 * (a21 - a12) * x1);
    let ln_g2 = x1 * x1 * (a21 + 2.0 * (a12 - a21) * x2);
    Ok((ln_g1.exp(), ln_g2.exp()))
}

/// Modified Raoult bubble point for an ethanol(1)–water(2) mixture:
/// `P = x1 gamma1 P1sat + x2 gamma2 P2sat`, `y1 = x1 gamma1 P1sat / P`.
///
/// Set `a12 = a21 = 0` for the ideal solution.
///
/// Terms: PH-11-046, PH-11-047
pub fn modified_raoult(
    x1: f64,
    t_celsius: f64,
    a12: f64,
    a21: f64,
) -> SeparationsResult<(Pressure, f64)> {
    if !(x1.is_finite() && (0.0..=1.0).contains(&x1)) {
        return Err(SeparationsError::InvalidInput("liquid mole fraction"));
    }
    let (g1, g2) = margules_gamma(x1, a12, a21)?;
    let p1 = saturation_pressure(&ANTOINE_ETHANOL, t_celsius)?.value();
    let p2 = saturation_pressure(&ANTOINE_WATER, t_celsius)?.value();
    let x2 = 1.0 - x1;
    let partial1 = x1 * g1 * p1;
    let partial2 = x2 * g2 * p2;
    let total = partial1 + partial2;
    if total <= 0.0 {
        return Err(SeparationsError::InvalidInput("total pressure"));
    }
    Ok((Pressure::new(total), partial1 / total))
}

/// Azeotrope composition, temperature and pressure.
///
/// Terms: PH-11-047
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Azeotrope {
    /// Liquid composition x1 = y1, mole fraction ethanol.
    pub x1: f64,
    /// Boiling temperature, K.
    pub temperature: Temperature,
    /// Total pressure, Pa.
    pub pressure: Pressure,
}

/// Boiling temperature (K) at which `x1` boils at `pressure` under the modified Raoult model.
///
/// Terms: PH-11-047
pub fn bubble_temperature(
    x1: f64,
    pressure: Pressure,
    a12: f64,
    a21: f64,
) -> SeparationsResult<Temperature> {
    positive(pressure.value(), "pressure")?;
    let mut lo = 40.0_f64;
    let mut hi = 110.0_f64;
    let p_lo = modified_raoult(x1, lo, a12, a21)?.0.value();
    let p_hi = modified_raoult(x1, hi, a12, a21)?.0.value();
    if p_lo > pressure.value() || p_hi < pressure.value() {
        return Err(SeparationsError::InvalidInput(
            "pressure outside Antoine range",
        ));
    }
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        let p_mid = modified_raoult(x1, mid, a12, a21)?.0.value();
        if p_mid < pressure.value() {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(Temperature::new(0.5 * (lo + hi) + 273.15))
}

/// Finds the binary ethanol–water azeotrope at `pressure` by scanning `y1 - x1` and bisection.
///
/// Returns `Ok(None)` for an ideal solution (`a12 = a21 = 0`), which has no azeotrope.
///
/// Terms: PH-11-047
pub fn find_azeotrope(
    a12: f64,
    a21: f64,
    pressure: Pressure,
) -> SeparationsResult<Option<Azeotrope>> {
    positive(pressure.value(), "pressure")?;
    let y_minus_x = |x: f64| -> SeparationsResult<f64> {
        let t = bubble_temperature(x, pressure, a12, a21)?.value() - 273.15;
        let (_, y) = modified_raoult(x, t, a12, a21)?;
        Ok(y - x)
    };
    let points = 200usize;
    let mut prev_x = 0.005_f64;
    let mut prev_f = y_minus_x(prev_x)?;
    for i in 1..=points {
        let x = 0.005 + 0.99 * i as f64 / points as f64;
        let f = y_minus_x(x)?;
        if prev_f == 0.0 {
            let t = bubble_temperature(prev_x, pressure, a12, a21)?;
            return Ok(Some(Azeotrope {
                x1: prev_x,
                temperature: t,
                pressure,
            }));
        }
        if prev_f * f < 0.0 {
            let (mut lo, mut hi) = (prev_x, x);
            let mut flo = prev_f;
            for _ in 0..100 {
                let mid = 0.5 * (lo + hi);
                let fm = y_minus_x(mid)?;
                if flo * fm <= 0.0 {
                    hi = mid;
                } else {
                    lo = mid;
                    flo = fm;
                }
            }
            let root = 0.5 * (lo + hi);
            let t = bubble_temperature(root, pressure, a12, a21)?;
            return Ok(Some(Azeotrope {
                x1: root,
                temperature: t,
                pressure,
            }));
        }
        prev_x = x;
        prev_f = f;
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: f64, b: f64, rel: f64) {
        assert!((a - b).abs() <= rel * b.abs().max(1e-30), "{a} vs {b}");
    }

    #[test]
    fn smoluchowski_and_reaction_diffusion() {
        let k = smoluchowski_rate(
            DiffusionCoefficient::new(1.0e-9),
            DiffusionCoefficient::new(1.0e-9),
            Length::new(0.5e-9),
            6.02214076e23,
        )
        .expect("k");
        near(k * 1000.0, 7.6e9, 1e-2);
        let d = DiffusionCoefficient::new(1.0e-9);
        let k1 = 4.0e-4;
        let ell = reaction_diffusion_length(d, k1).expect("ell").value();
        let c0 = MolarConcentration::new(1.0);
        let profile =
            reaction_diffusion_steady(c0, d, k1, Length::new(6.0 * ell), 200).expect("steady");
        let idx = profile
            .iter()
            .enumerate()
            .min_by(|a, b| {
                (a.1.0.value() - ell)
                    .abs()
                    .partial_cmp(&(b.1.0.value() - ell).abs())
                    .unwrap_or(core::cmp::Ordering::Equal)
            })
            .map(|(i, _)| i)
            .unwrap_or(0);
        let x = profile[idx].0;
        let exact = reaction_diffusion_analytic(c0, d, k1, x).expect("analytic");
        near(profile[idx].1.value(), exact.value(), 2e-3);
    }

    #[test]
    fn leaching_series_and_card_examples() {
        let f = leaching_fraction(0.01, 200).expect("f");
        near(f, 0.309, 2e-3);
        let approx = leaching_early_approximation(0.01).expect("approx");
        near(approx, 0.339, 2e-3);
        let fd = leaching_spherical_fd(0.01, 80).expect("fd");
        near(fd, f, 2e-3);
    }

    #[test]
    fn etching_extraction_and_ion_exchange() {
        let cb = MolarConcentration::new(100.0);
        let flux = etch_flux(cb, 1.0e-4, 1.0e-6).expect("flux");
        near(flux.value() * 1.0e4, 100.0 / 101.0, 1e-12);
        let rem = extraction_remaining(100.0, 100.0, 5.0, 1).expect("q");
        near(rem, 1.0 / 6.0, 1e-12);
        let rem2 = extraction_remaining(100.0, 100.0, 5.0, 2).expect("q2");
        near(rem2, (100.0 / 350.0_f64).powi(2), 1e-12);
        let st = ion_exchange_equilibrium(1.0, 1.0, 1.0, 2.0).expect("st");
        near(st.resin_a + st.resin_b, 1.0, 1e-12);
        near(
            2.0 * st.resin_b * st.solution_a,
            st.resin_a * st.solution_b,
            1e-9,
        );
    }

    #[test]
    fn distillation_and_azeotrope() {
        let eth_bp = saturation_pressure(&ANTOINE_ETHANOL, 78.32)
            .expect("psat")
            .value();
        near(eth_bp / 101325.0, 1.0, 1e-3);
        let wat_bp = saturation_pressure(&ANTOINE_WATER, 100.0)
            .expect("psat")
            .value();
        near(wat_bp / 101325.0, 1.0, 1e-3);
        let nmin = fenske_min_stages(2.5, 0.9, 0.1).expect("n");
        near(nmin, 81.0_f64.ln() / 2.5_f64.ln(), 1e-12);
        let p = Pressure::new(101325.0);
        let ideal = find_azeotrope(0.0, 0.0, p).expect("idealscan");
        assert!(ideal.is_none());
        let aze = find_azeotrope(1.232, 1.002, p)
            .expect("scan")
            .expect("azeotrope");
        near(aze.x1, 0.895, 1e-2);
        near(aze.temperature.value(), 351.3, 0.5 / 351.3);
    }
}
