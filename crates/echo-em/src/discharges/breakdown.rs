//! Paschen/Townsend gas breakdown, Weibull solid breakdown, spark circuit and
//! glow positive column.
//!
//! Terms: PH-07-048, PH-07-051, PH-07-052

use echo_core::units::{ElectricCurrent, Energy, Length, Pressure, Time};

use super::{Capacitance, DischargeError, ElectricField, Inductance, Resistance, Voltage, err};

/// Townsend ionisation coefficient `alpha = A p exp(-B p / E)` in `m^-1`.
///
/// `a` is in `m^-1 Pa^-1`, `b` in `V m^-1 Pa^-1`, `p` in Pa and `e` in V m^-1.
///
/// Terms: PH-07-048
pub fn townsend_alpha(
    e: ElectricField,
    p: Pressure,
    a: f64,
    b: f64,
) -> Result<f64, DischargeError> {
    let (ev, pv) = (e.value(), p.value());
    if !(ev.is_finite() && ev > 0.0 && pv.is_finite() && pv > 0.0) {
        return Err(err(
            "electric field and pressure must be positive and finite",
        ));
    }
    if !(a.is_finite() && a > 0.0 && b.is_finite() && b > 0.0) {
        return Err(err("ionisation constants must be positive and finite"));
    }
    Ok(a * pv * (-b * pv / ev).exp())
}

/// Paschen breakdown voltage `V_b = B p d / [ln(A p d) - ln ln(1 + 1/gamma)]`.
///
/// Fails when `ln(1 + 1/gamma)` is not positive or `A p d <= ln(1 + 1/gamma)`,
/// which is outside the Paschen range.
///
/// Terms: PH-07-048, PH-07-051
pub fn paschen_voltage(
    p: Pressure,
    d: Length,
    a: f64,
    b: f64,
    gamma: f64,
) -> Result<Voltage, DischargeError> {
    let (pv, dv) = (p.value(), d.value());
    if !(pv.is_finite() && pv > 0.0 && dv.is_finite() && dv > 0.0) {
        return Err(err("pressure and gap must be positive and finite"));
    }
    if !(a.is_finite() && a > 0.0 && b.is_finite() && b > 0.0) {
        return Err(err("ionisation constants must be positive and finite"));
    }
    if !(gamma.is_finite() && gamma > 0.0) {
        return Err(err("secondary coefficient must be positive and finite"));
    }
    let k = (1.0 + 1.0 / gamma).ln();
    let pd = pv * dv;
    let denom = (a * pd).ln() - k.ln();
    if !(a * pd > 0.0 && denom > 0.0) {
        return Err(err("A p d must exceed ln(1 + 1/gamma)"));
    }
    Ok(Voltage::new(b * pd / denom))
}

/// Numerically minimises the Paschen curve over `p d` (golden-section search in
/// `ln(A p d / K)`). Returns `(p d in Pa m, V_b minimum)`.
///
/// Terms: PH-07-048, PH-07-051, PH-07-052
pub fn paschen_minimum_numeric(
    a: f64,
    b: f64,
    gamma: f64,
) -> Result<(f64, Voltage), DischargeError> {
    if !(a.is_finite() && a > 0.0 && b.is_finite() && b > 0.0) {
        return Err(err("ionisation constants must be positive and finite"));
    }
    if !(gamma.is_finite() && gamma > 0.0) {
        return Err(err("secondary coefficient must be positive and finite"));
    }
    let k = (1.0 + 1.0 / gamma).ln();
    // x = ln(A p d / K); physical branch is x > 0 and V = b K/A * e^x / x.
    // The analytic minimum is at x = 1; search the wider interval [0.05, 8.0].
    let f = |x: f64| (b * k / a) * x.exp() / x;
    let (mut lo, mut hi) = (0.05_f64, 8.0_f64);
    let invphi = (5.0_f64.sqrt() - 1.0) / 2.0;
    let mut c = hi - invphi * (hi - lo);
    let mut d = lo + invphi * (hi - lo);
    let mut fc = f(c);
    let mut fd = f(d);
    for _ in 0..120 {
        if fc < fd {
            hi = d;
            d = c;
            fd = fc;
            c = hi - invphi * (hi - lo);
            fc = f(c);
        } else {
            lo = c;
            c = d;
            fc = fd;
            d = lo + invphi * (hi - lo);
            fd = f(d);
        }
    }
    let x = 0.5 * (lo + hi);
    let pd = k / a * x.exp();
    Ok((pd, Voltage::new(f(x))))
}

/// Solves the Townsend criterion `gamma (exp(alpha(E) d) - 1) = 1` for `E` by
/// bisection and returns `V = E d`.
///
/// Terms: PH-07-048, PH-07-051
pub fn townsend_breakdown_voltage(
    p: Pressure,
    d: Length,
    a: f64,
    b: f64,
    gamma: f64,
) -> Result<Voltage, DischargeError> {
    let (pv, dv) = (p.value(), d.value());
    if !(pv.is_finite() && pv > 0.0 && dv.is_finite() && dv > 0.0) {
        return Err(err("pressure and gap must be positive and finite"));
    }
    if !(a.is_finite() && a > 0.0 && b.is_finite() && b > 0.0) {
        return Err(err("ionisation constants must be positive and finite"));
    }
    if !(gamma.is_finite() && gamma > 0.0) {
        return Err(err("secondary coefficient must be positive and finite"));
    }
    let k = (1.0 + 1.0 / gamma).ln();
    if !(a * pv * dv).is_finite() || a * pv * dv <= k {
        return Err(err("A p d must exceed ln(1 + 1/gamma)"));
    }
    let residual = |e: f64| -> f64 {
        let alpha = a * pv * (-b * pv / e).exp();
        alpha * dv - k
    };
    // alpha increases monotonically with E, so residual increases with E.
    let mut lo = 1.0e-3_f64;
    let mut hi = 1.0_f64;
    while residual(hi) < 0.0 {
        hi *= 4.0;
        if hi > 1.0e12 {
            return Err(err("no Townsend root bracketed"));
        }
    }
    while residual(lo) > 0.0 {
        lo *= 0.25;
        if lo < 1.0e-12 {
            return Err(err("no Townsend root bracketed"));
        }
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if residual(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(Voltage::new(0.5 * (lo + hi) * dv))
}

/// Weibull breakdown probability `P_f = 1 - exp[-(E/E0)^beta]`.
///
/// Terms: PH-07-048
pub fn weibull_probability(
    e: ElectricField,
    e0: ElectricField,
    beta: f64,
) -> Result<f64, DischargeError> {
    let (ev, e0v) = (e.value(), e0.value());
    if !(ev.is_finite() && ev >= 0.0 && e0v.is_finite() && e0v > 0.0) {
        return Err(err("field must be >= 0 and E0 must be positive"));
    }
    if !(beta.is_finite() && beta > 0.0) {
        return Err(err("Weibull shape must be positive"));
    }
    Ok(-(-(ev / e0v).powf(beta)).exp_m1())
}

/// Weibull probability density `f(E)` in `m V^-1` (per V m^-1).
///
/// Terms: PH-07-048
pub fn weibull_density(
    e: ElectricField,
    e0: ElectricField,
    beta: f64,
) -> Result<f64, DischargeError> {
    let (ev, e0v) = (e.value(), e0.value());
    if !(ev.is_finite() && ev >= 0.0 && e0v.is_finite() && e0v > 0.0) {
        return Err(err("field must be >= 0 and E0 must be positive"));
    }
    if !(beta.is_finite() && beta > 0.0) {
        return Err(err("Weibull shape must be positive"));
    }
    if ev == 0.0 {
        return Ok(if beta > 1.0 { 0.0 } else { f64::INFINITY });
    }
    let x = ev / e0v;
    Ok((beta / e0v) * x.powf(beta - 1.0) * (-x.powf(beta)).exp())
}

/// Trace of an ideal series RLC spark discharge.
///
/// Terms: PH-07-051
#[derive(Debug, Clone, PartialEq)]
pub struct SparkTrace {
    /// Sample times.
    pub time: Vec<Time>,
    /// Current in the spark channel.
    pub current: Vec<ElectricCurrent>,
    /// Remaining capacitor voltage.
    pub capacitor_voltage: Vec<Voltage>,
    /// Initial stored energy `1/2 C V0^2`.
    pub initial_energy: Energy,
    /// Energy still stored at the end.
    pub final_energy: Energy,
    /// Joule energy integrated over the channel resistance.
    pub dissipated_energy: Energy,
}

/// Integrates the series RLC spark discharge with RK4.
///
/// `dVc/dt = -I/C`, `dI/dt = (Vc - R I)/L`, `dE/dt = R I^2`. The time step is
/// `1/(steps_per_cycle * omega0)` and `cycles` periods are computed.
///
/// Terms: PH-07-051
pub fn spark_rlc_discharge(
    initial_voltage: Voltage,
    capacitance: Capacitance,
    resistance: Resistance,
    inductance: Inductance,
    steps_per_cycle: usize,
    cycles: usize,
) -> Result<SparkTrace, DischargeError> {
    let (v0, c, r, l) = (
        initial_voltage.value(),
        capacitance.value(),
        resistance.value(),
        inductance.value(),
    );
    if !(v0.is_finite() && v0 >= 0.0 && c > 0.0 && r > 0.0 && l > 0.0) {
        return Err(err("R, L, C must be positive and V0 non-negative"));
    }
    if steps_per_cycle == 0 || cycles == 0 {
        return Err(err("steps_per_cycle and cycles must be positive"));
    }
    let omega0 = 1.0 / (l * c).sqrt();
    let dt = std::f64::consts::TAU / (omega0 * steps_per_cycle as f64);
    let n = steps_per_cycle * cycles;
    let mut vc = v0;
    let mut i = 0.0_f64;
    let mut ediss = 0.0_f64;
    let mut time = Vec::with_capacity(n + 1);
    let mut current = Vec::with_capacity(n + 1);
    let mut voltage = Vec::with_capacity(n + 1);
    time.push(Time::new(0.0));
    current.push(ElectricCurrent::new(i));
    voltage.push(Voltage::new(vc));
    let rhs = |vc: f64, i: f64| -> (f64, f64, f64) { (-i / c, (vc - r * i) / l, r * i * i) };
    for k in 0..n {
        let (k1v, k1i, k1e) = rhs(vc, i);
        let (k2v, k2i, k2e) = rhs(vc + 0.5 * dt * k1v, i + 0.5 * dt * k1i);
        let (k3v, k3i, k3e) = rhs(vc + 0.5 * dt * k2v, i + 0.5 * dt * k2i);
        let (k4v, k4i, k4e) = rhs(vc + dt * k3v, i + dt * k3i);
        vc += dt / 6.0 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
        i += dt / 6.0 * (k1i + 2.0 * k2i + 2.0 * k3i + k4i);
        ediss += dt / 6.0 * (k1e + 2.0 * k2e + 2.0 * k3e + k4e);
        time.push(Time::new((k + 1) as f64 * dt));
        current.push(ElectricCurrent::new(i));
        voltage.push(Voltage::new(vc));
    }
    let initial_energy = 0.5 * c * v0 * v0;
    let final_energy = 0.5 * c * vc * vc + 0.5 * l * i * i;
    Ok(SparkTrace {
        time,
        current,
        capacitor_voltage: voltage,
        initial_energy: Energy::new(initial_energy),
        final_energy: Energy::new(final_energy),
        dissipated_energy: Energy::new(ediss),
    })
}

/// Lowest ambipolar diffusion mode of a positive column on `[-R, R]` with
/// absorbing walls at `x = ±R`.
///
/// Returns the ionisation frequency `D (pi / 2R)^2` and the normalised density
/// profile on the half line `0 <= x <= R`.
///
/// Terms: PH-07-052
#[derive(Debug, Clone, PartialEq)]
pub struct GlowMode {
    /// Required volumetric ionisation frequency in `s^-1`.
    pub ionization_rate: f64,
    /// Radial positions from the axis to the wall, m.
    pub radius: Vec<Length>,
    /// Normalised density, 1 at the axis.
    pub density: Vec<f64>,
}

/// Solves the discrete ambipolar diffusion eigenvalue problem
/// `-D d^2 n/dx^2 = lambda n` on `[-R, R]` with `n(±R) = 0`.
///
/// The smallest eigenvalue is found by bisection on the number of negative
/// LDL^T pivots of the tridiagonal matrix; the profile follows from the
/// three-term recurrence.
///
/// Terms: PH-07-052
pub fn ambipolar_diffusion_mode(
    diffusion: f64,
    radius: Length,
    cells: usize,
) -> Result<GlowMode, DischargeError> {
    let r = radius.value();
    if !(diffusion.is_finite() && diffusion > 0.0) {
        return Err(err("diffusion coefficient must be positive and finite"));
    }
    if !(r.is_finite() && r > 0.0) {
        return Err(err("radius must be positive and finite"));
    }
    if cells < 4 || cells % 2 != 0 {
        return Err(err("cells must be even and at least 4"));
    }
    let len = 2.0 * r;
    let h = len / cells as f64;
    let diag = 2.0 * diffusion / (h * h);
    let off = diffusion / (h * h);
    let interior = cells - 1;
    let count_below = |lambda: f64| -> usize {
        let mut negatives = 0usize;
        let mut previous = diag - lambda;
        if previous < 0.0 {
            negatives += 1;
        }
        for _ in 1..interior {
            let current = (diag - lambda) - off * off / previous;
            if current < 0.0 {
                negatives += 1;
            }
            previous = current;
        }
        negatives
    };
    let mut lo = 0.0_f64;
    let mut hi = 4.0 * diag;
    for _ in 0..120 {
        let mid = 0.5 * (lo + hi);
        if count_below(mid) == 0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let lambda = 0.5 * (lo + hi);

    // Three-term recurrence for the eigenvector on the full grid.
    let mut full = vec![0.0_f64; cells + 1];
    full[1] = 1.0;
    let q = (diag - lambda) / off;
    for i in 1..interior {
        full[i + 1] = q * full[i] - full[i - 1];
    }
    let mid = cells / 2;
    let peak = full[mid];
    if !(peak.is_finite() && peak.abs() > f64::MIN_POSITIVE) {
        return Err(err("eigenvector recurrence is singular"));
    }
    let mut radius_out = Vec::with_capacity(mid + 1);
    let mut density_out = Vec::with_capacity(mid + 1);
    for (i, value) in full.iter().enumerate().skip(mid) {
        let x = (i as f64 * h) - r;
        radius_out.push(Length::new(x));
        density_out.push(value / peak);
    }
    Ok(GlowMode {
        ionization_rate: lambda,
        radius: radius_out,
        density: density_out,
    })
}
