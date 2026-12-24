//! Population-level biology: immune response, inflammation, blood coagulation, evolution,
//! natural selection, morphogenesis, ageing, cancer growth, viral replication, bacterial
//! growth, biofilm, quorum sensing, horizontal gene transfer, drug resistance and
//! regeneration.
//!
//! Models are the T0–T1 tiers of the §14 terms, kept small and abstract. Rates and
//! densities are `f64` in the SI unit named in the doc comment of each function.
//!
//! Terms: PH-14-030, PH-14-031, PH-14-032, PH-14-039, PH-14-040, PH-14-048,
//! PH-14-050, PH-14-051, PH-14-052, PH-14-053, PH-14-054, PH-14-055, PH-14-056,
//! PH-14-057, PH-14-058

// ---------------------------------------------------------------------------
// PH-14-030: immune response
// ---------------------------------------------------------------------------

/// Rates of the antigen–effector–memory model.
///
/// Units: `growth_rate` and `proliferation_rate` and `clearance_rate` and
/// `memory_rate` and `memory_decay` in s^-1 (or day^-1, consistently); `kill_rate`
/// in inverse effector-density per unit time; `half_saturation` in antigen units.
///
/// Terms: PH-14-030
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImmuneParams {
    /// Antigen growth rate g (1/time).
    pub growth_rate: f64,
    /// Killing coefficient k (1/(time * effector density)).
    pub kill_rate: f64,
    /// Effector proliferation rate r (1/time).
    pub proliferation_rate: f64,
    /// Half-saturation constant K (antigen units).
    pub half_saturation: f64,
    /// Effector clearance rate d (1/time).
    pub clearance_rate: f64,
    /// Memory formation rate (1/time).
    pub memory_rate: f64,
    /// Memory decay rate (1/time).
    pub memory_decay: f64,
}

/// State `[antigen A, effector E, memory M]` of the immune response model.
///
/// `A` is a relative antigen amount, `E` and `M` are relative cell densities.
///
/// Terms: PH-14-030
pub type ImmuneState = [f64; 3];

/// Right-hand side of the immune response equations:
/// `dA/dt = g A - k E A`, `dE/dt = r E A/(A + K) - d E`,
/// `dM/dt = m E A/(A + K) - delta_M M`.
///
/// Terms: PH-14-030
pub fn immune_derivative(state: ImmuneState, p: &ImmuneParams) -> ImmuneState {
    let [a, e, m] = state;
    let sat = if a + p.half_saturation > 0.0 {
        a / (a + p.half_saturation)
    } else {
        0.0
    };
    [
        p.growth_rate * a - p.kill_rate * e * a,
        p.proliferation_rate * e * sat - p.clearance_rate * e,
        p.memory_rate * e * sat - p.memory_decay * m,
    ]
}

/// Non-trivial equilibrium `(A*, E*)` of antigen and effector, when `r > d` and `k > 0`.
///
/// Analytic solution of `g - k E* = 0` and `r A*/(A* + K) = d`:
/// `E* = g/k`, `A* = d K/(r - d)`.
///
/// Terms: PH-14-030
pub fn immune_equilibrium(p: &ImmuneParams) -> Option<(f64, f64)> {
    if p.proliferation_rate <= p.clearance_rate || p.kill_rate <= 0.0 {
        return None;
    }
    let a = p.clearance_rate * p.half_saturation / (p.proliferation_rate - p.clearance_rate);
    Some((a, p.growth_rate / p.kill_rate))
}

/// Angular frequency of small oscillations around the antigen–effector equilibrium, 1/time.
///
/// The Jacobian at `(A*, E*)` has pure imaginary eigenvalues `+/- i omega` with
/// `omega = sqrt(g d (r - d) / r)`.
///
/// Terms: PH-14-030
pub fn immune_linear_frequency(p: &ImmuneParams) -> f64 {
    if p.proliferation_rate <= p.clearance_rate {
        return 0.0;
    }
    (p.growth_rate * p.clearance_rate * (p.proliferation_rate - p.clearance_rate)
        / p.proliferation_rate)
        .max(0.0)
        .sqrt()
}

/// Integrates the immune response with classical RK4 and returns `(time, state)` samples.
///
/// `dt` is the step in the time unit of the rates. Returns the initial sample when `dt <= 0`
/// or `dt` is not finite.
///
/// Terms: PH-14-030
pub fn integrate_immune(
    p: &ImmuneParams,
    initial: ImmuneState,
    dt: f64,
    steps: usize,
) -> Vec<(f64, ImmuneState)> {
    let mut y = initial;
    let mut out = Vec::with_capacity(steps + 1);
    out.push((0.0, y));
    if !dt.is_finite() || dt <= 0.0 {
        return out;
    }
    for i in 1..=steps {
        let k1 = immune_derivative(y, p);
        let y2 = add_state(y, k1, 0.5 * dt);
        let k2 = immune_derivative(y2, p);
        let y3 = add_state(y, k2, 0.5 * dt);
        let k3 = immune_derivative(y3, p);
        let y4 = add_state(y, k3, dt);
        let k4 = immune_derivative(y4, p);
        for j in 0..3 {
            y[j] += dt / 6.0 * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j]);
        }
        out.push((i as f64 * dt, y));
    }
    out
}

fn add_state(y: ImmuneState, k: ImmuneState, h: f64) -> ImmuneState {
    [y[0] + h * k[0], y[1] + h * k[1], y[2] + h * k[2]]
}

// ---------------------------------------------------------------------------
// PH-14-031: inflammatory response
// ---------------------------------------------------------------------------

/// Starling transcapillary fluid flux `J_v` in m s^-1.
///
/// `J_v = K_f [(P_c - P_i) - sigma (pi_c - pi_i)]`; positive is filtration from
/// capillary to tissue. `kf` is in m s^-1 Pa^-1, pressures in Pa, `sigma` 0..1.
///
/// Terms: PH-14-031
pub fn starling_flux(kf: f64, p_c: f64, p_i: f64, sigma: f64, pi_c: f64, pi_i: f64) -> f64 {
    kf * ((p_c - p_i) - sigma * (pi_c - pi_i))
}

/// Integrates tissue fluid volume `V` (m^3) with `dV/dt = area * J_v - k_lymph V`.
///
/// Returns `(time, volume)` samples. `j_v` in m s^-1, `area` in m^2,
/// `clearance_rate` in s^-1.
///
/// Terms: PH-14-031
pub fn integrate_tissue_fluid(
    j_v: f64,
    area: f64,
    clearance_rate: f64,
    initial_volume: f64,
    dt: f64,
    steps: usize,
) -> Vec<(f64, f64)> {
    let derivative = |v: f64| area * j_v - clearance_rate * v;
    let mut v = initial_volume;
    let mut out = Vec::with_capacity(steps + 1);
    out.push((0.0, v));
    if !dt.is_finite() || dt <= 0.0 {
        return out;
    }
    for i in 1..=steps {
        let k1 = derivative(v);
        let k2 = derivative(v + 0.5 * dt * k1);
        let k3 = derivative(v + 0.5 * dt * k2);
        let k4 = derivative(v + dt * k3);
        v += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        out.push((i as f64 * dt, v));
    }
    out
}

// ---------------------------------------------------------------------------
// PH-14-032: blood coagulation
// ---------------------------------------------------------------------------

/// Reaction rates of the simplified thrombin–fibrin cascade.
///
/// `k1`: activation rate (1/time per unit input S); `k2`: thrombin clearance (1/time);
/// `k3`: fibrin formation rate (1/time). Input `s` is the activation strength (dimensionless).
///
/// Terms: PH-14-032
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoagulationParams {
    /// Thrombin generation coefficient k1 (1/time).
    pub k1: f64,
    /// Thrombin removal coefficient k2 (1/time).
    pub k2: f64,
    /// Fibrin formation coefficient k3 (1/time).
    pub k3: f64,
}

/// Steady-state thrombin concentration `T* = k1 S / k2`.
///
/// Terms: PH-14-032
pub fn coagulation_steady(p: &CoagulationParams, s: f64) -> f64 {
    if p.k2 <= 0.0 {
        return 0.0;
    }
    p.k1 * s / p.k2
}

/// Integrates `dT/dt = k1 S - k2 T`, `dF/dt = k3 T` with RK4, returning `(time, [T, F])`.
///
/// Terms: PH-14-032
pub fn integrate_coagulation(
    p: &CoagulationParams,
    s: f64,
    dt: f64,
    steps: usize,
) -> Vec<(f64, [f64; 2])> {
    let derivative = |y: [f64; 2]| [p.k1 * s - p.k2 * y[0], p.k3 * y[0]];
    let mut y = [0.0, 0.0];
    let mut out = Vec::with_capacity(steps + 1);
    out.push((0.0, y));
    if !dt.is_finite() || dt <= 0.0 {
        return out;
    }
    for i in 1..=steps {
        let k1 = derivative(y);
        let y2 = [y[0] + 0.5 * dt * k1[0], y[1] + 0.5 * dt * k1[1]];
        let k2 = derivative(y2);
        let y3 = [y[0] + 0.5 * dt * k2[0], y[1] + 0.5 * dt * k2[1]];
        let k3 = derivative(y3);
        let y4 = [y[0] + dt * k3[0], y[1] + dt * k3[1]];
        let k4 = derivative(y4);
        y[0] += dt / 6.0 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]);
        y[1] += dt / 6.0 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]);
        out.push((i as f64 * dt, y));
    }
    out
}

// ---------------------------------------------------------------------------
// PH-14-039: evolution
// ---------------------------------------------------------------------------

/// One generation of haploid selection with allele frequency `p` and selection coefficient `s`.
///
/// `p' = p (1 + s) / (1 + s p)`; `s > 0` favours the allele.
///
/// Terms: PH-14-039
pub fn haploid_selection(p: f64, s: f64) -> f64 {
    let denom = 1.0 + s * p;
    if denom <= 0.0 || !denom.is_finite() {
        return p;
    }
    p * (1.0 + s) / denom
}

/// Iterates [`haploid_selection`] from `p0` for `generations` generations.
///
/// Terms: PH-14-039
pub fn iterate_haploid_selection(p0: f64, s: f64, generations: usize) -> f64 {
    let mut p = p0;
    for _ in 0..generations {
        p = haploid_selection(p, s);
    }
    p
}

/// One generation of selection followed by symmetric mutation at rate `mu` (per generation).
///
/// `p_sel = p(1+s)/(1+sp)`, then `p' = p_sel (1 - mu) + (1 - p_sel) mu`.
///
/// Terms: PH-14-039
pub fn selection_with_mutation(p: f64, s: f64, mu: f64) -> f64 {
    let q = haploid_selection(p, s);
    q * (1.0 - mu) + (1.0 - q) * mu
}

/// Kimura's fixation probability of a beneficial allele in a diploid population of size `n`.
///
/// `u(p) = (1 - exp(-4 N s p)) / (1 - exp(-4 N s))`, continuous limit `u = p` at `s*N = 0`.
///
/// Terms: PH-14-039
pub fn kimura_fixation(p: f64, n: f64, s: f64) -> f64 {
    let a = 4.0 * n * s;
    if a.abs() < 1.0e-10 {
        return p;
    }
    // expm1 keeps relative accuracy for small a.
    (-a * p).exp_m1() / (-a).exp_m1()
}

/// Wright–Fisher sampling variance of the allele frequency per generation, `p(1-p)/(2N)`.
///
/// Terms: PH-14-039
pub fn wright_fisher_variance(p: f64, n: f64) -> f64 {
    if n <= 0.0 {
        return 0.0;
    }
    p * (1.0 - p) / (2.0 * n)
}

/// Numerical solution of the fixation probability boundary-value problem
/// `u''/(4N) + s u' = 0`, `u(0) = 0`, `u(1) = 1` on a uniform grid of `cells` intervals.
///
/// Used to check [`kimura_fixation`] by a finite-difference method independent of the
/// closed-form ratio. Returns `u(p)` interpolated linearly on the grid.
///
/// Terms: PH-14-039
pub fn fixation_probability_finite_difference(p: f64, n: f64, s: f64, cells: usize) -> f64 {
    let m = cells.max(2);
    let h = 1.0 / m as f64;
    // Tridiagonal system for interior points u_1..u_{m-1}: a u_{i-1} + b u_i + c u_{i+1} = 0
    // with a = 1/(4N h^2) - s/(2h), c = 1/(4N h^2) + s/(2h), b = -2/(4N h^2).
    let inv = 1.0 / (4.0 * n * h * h);
    let a = inv - s / (2.0 * h);
    let c = inv + s / (2.0 * h);
    let b = -2.0 * inv;
    let k = m - 1;
    let mut rhs = vec![0.0; k];
    if k > 0 {
        rhs[k - 1] = -c; // boundary u_m = 1
    }
    // Thomas algorithm.
    let mut cp = vec![0.0; k];
    let mut dp = vec![0.0; k];
    if k > 0 {
        cp[0] = c / b;
        dp[0] = rhs[0] / b;
        for i in 1..k {
            let denom = b - a * cp[i - 1];
            cp[i] = c / denom;
            dp[i] = (rhs[i] - a * dp[i - 1]) / denom;
        }
        for i in (0..k - 1).rev() {
            dp[i] -= cp[i] * dp[i + 1];
        }
    }
    let x = p.clamp(0.0, 1.0) * m as f64;
    let i = x.floor() as usize;
    if i == 0 {
        return x * dp.first().copied().unwrap_or(1.0);
    }
    if i >= m {
        return 1.0;
    }
    let u0 = dp[i - 1];
    let u1 = if i < k { dp[i] } else { 1.0 };
    u0 + (x - i as f64) * (u1 - u0)
}

// ---------------------------------------------------------------------------
// PH-14-040: natural selection
// ---------------------------------------------------------------------------

/// Mean, covariance `Cov(w, z)` and transmission term `E(w dz)` of the Price equation.
///
/// Returns `(delta_zbar, cov_wz, wbar)` for zero transmission bias `dz = 0`:
/// `delta = Cov(w, z) / wbar`. Inputs are equally weighted individuals.
///
/// Terms: PH-14-040
pub fn price_selection(z: &[f64], w: &[f64]) -> (f64, f64, f64) {
    let n = z.len().min(w.len());
    if n == 0 {
        return (0.0, 0.0, 0.0);
    }
    let nf = n as f64;
    let zbar = z[..n].iter().sum::<f64>() / nf;
    let wbar = w[..n].iter().sum::<f64>() / nf;
    let cov = z[..n]
        .iter()
        .zip(&w[..n])
        .map(|(zi, wi)| (zi - zbar) * (wi - wbar))
        .sum::<f64>()
        / nf;
    let delta = if wbar.abs() > 0.0 { cov / wbar } else { 0.0 };
    (delta, cov, wbar)
}

/// Price equation response with transmission bias `dz` (offspring trait minus parent trait):
/// `delta_zbar = Cov(w, z) / wbar + E(w dz) / wbar`.
///
/// Terms: PH-14-040
pub fn price_delta_with_bias(z: &[f64], w: &[f64], dz: &[f64]) -> f64 {
    let n = z.len().min(w.len()).min(dz.len());
    if n == 0 {
        return 0.0;
    }
    let nf = n as f64;
    let zbar = z[..n].iter().sum::<f64>() / nf;
    let wbar = w[..n].iter().sum::<f64>() / nf;
    if wbar.abs() == 0.0 {
        return 0.0;
    }
    let cov = z[..n]
        .iter()
        .zip(&w[..n])
        .map(|(zi, wi)| (zi - zbar) * (wi - wbar))
        .sum::<f64>()
        / nf;
    let bias = z[..n]
        .iter()
        .zip(&w[..n])
        .zip(&dz[..n])
        .map(|((_, wi), dzi)| wi * dzi)
        .sum::<f64>()
        / nf;
    (cov + bias) / wbar
}

/// Breeder's equation response `R = h^2 S`.
///
/// `heritability` in 0..=1 and selection differential `s` in trait units.
///
/// Terms: PH-14-040
pub fn breeder_response(heritability: f64, selection_differential: f64) -> f64 {
    heritability * selection_differential
}

/// Gaussian fitness landscape `w(z) = exp(-(z - theta)^2 / (2 omega^2))`.
///
/// Terms: PH-14-040
pub fn fitness_landscape(z: f64, theta: f64, omega: f64) -> f64 {
    if omega <= 0.0 {
        return 0.0;
    }
    (-(z - theta).powi(2) / (2.0 * omega * omega)).exp()
}

// ---------------------------------------------------------------------------
// PH-14-048: morphogenesis
// ---------------------------------------------------------------------------

/// Homogeneous fixed point `(u*, v*)` of the Schnakenberg reaction terms
/// `f = a - u + u^2 v`, `g = b - u^2 v`.
///
/// `u* = a + b`, `v* = b / (a + b)^2`.
///
/// Terms: PH-14-048
pub fn schnakenberg_fixed_point(a: f64, b: f64) -> (f64, f64) {
    let u = a + b;
    let v = if u.abs() > 0.0 { b / (u * u) } else { 0.0 };
    (u, v)
}

/// Jacobian `[[f_u, f_v], [g_u, g_v]]` of the Schnakenberg reaction terms at the fixed point.
///
/// Terms: PH-14-048
pub fn schnakenberg_jacobian(a: f64, b: f64) -> [[f64; 2]; 2] {
    let (u, v) = schnakenberg_fixed_point(a, b);
    let f_u = -1.0 + 2.0 * u * v;
    let f_v = u * u;
    let g_u = -2.0 * u * v;
    let g_v = -u * u;
    [[f_u, f_v], [g_u, g_v]]
}

/// Largest real growth rate `lambda` of a Fourier mode with squared wavenumber `k2`.
///
/// Sum of the two eigenvalues of `J - k2 * diag(du, dv)`. Returns `f64::NAN` when the
/// discriminant is negative (conjugate eigenvalues have the same real part).
///
/// Terms: PH-14-048
pub fn turing_growth_rate(k2: f64, jac: [[f64; 2]; 2], du: f64, dv: f64) -> f64 {
    let a = jac[0][0] - du * k2;
    let d = jac[1][1] - dv * k2;
    let trace = a + d;
    let det = a * d - jac[0][1] * jac[1][0];
    let disc = trace * trace / 4.0 - det;
    if disc < 0.0 {
        trace / 2.0
    } else {
        trace / 2.0 + disc.sqrt()
    }
}

/// Threshold squared wavenumbers `(k2_lo, k2_hi)` where the constant term of the dispersion
/// relation vanishes, i.e. roots of `du*dv x^2 - (du*g_v + dv*f_u) x + det J = 0`.
///
/// Returns `None` when the discriminant is negative.
///
/// Terms: PH-14-048
pub fn turing_band(jac: [[f64; 2]; 2], du: f64, dv: f64) -> Option<(f64, f64)> {
    let det = jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0];
    let b = du * jac[1][1] + dv * jac[0][0];
    let disc = b * b - 4.0 * du * dv * det;
    if disc < 0.0 {
        return None;
    }
    let r = disc.sqrt();
    let lo = (b - r) / (2.0 * du * dv);
    let hi = (b + r) / (2.0 * du * dv);
    Some((lo.min(hi), lo.max(hi)))
}

/// Wave number squared with the largest growth rate, for two species with `dv > du`.
///
/// Setting the derivative of the larger eigenvalue to zero gives
/// `k^2 = ((du + dv) sqrt(-f_v g_u / (du dv)) - f_u + g_v) / (dv - du)` (Murray, Mathematical
/// Biology II, 2.5). It is larger than the wave number at the minimum of the determinant, which
/// marks the onset of the instability only. Zero when no wave number above zero is favoured.
///
/// Terms: PH-14-048
pub fn turing_most_unstable_k2(jac: [[f64; 2]; 2], du: f64, dv: f64) -> f64 {
    let coupling = -jac[0][1] * jac[1][0];
    if du * dv <= 0.0 || dv <= du || coupling <= 0.0 {
        return 0.0;
    }
    let k2 = ((du + dv) * (coupling / (du * dv)).sqrt() - jac[0][0] + jac[1][1]) / (dv - du);
    k2.max(0.0)
}

/// 1D Schnakenberg reaction–diffusion on a periodic domain, explicit Euler.
///
/// Domain length `length` with `n` cells, diffusion coefficients `du`, `dv`, step `dt`
/// and `steps` steps; returns the final `u` field. The initial state is the fixed point
/// plus a small deterministic multi-mode perturbation.
///
/// Terms: PH-14-048
#[allow(clippy::too_many_arguments)]
pub fn schnakenberg_1d(
    a: f64,
    b: f64,
    du: f64,
    dv: f64,
    n: usize,
    length: f64,
    dt: f64,
    steps: usize,
) -> Vec<f64> {
    let (u0, v0) = schnakenberg_fixed_point(a, b);
    let dx = length / n as f64;
    let mut u = vec![0.0; n];
    let mut v = vec![0.0; n];
    for i in 0..n {
        let x = i as f64 * dx;
        let perturb = 0.02 * (std::f64::consts::TAU * x / length * 5.0).sin()
            + 0.01 * (std::f64::consts::TAU * x / length * 7.0 + 0.7).sin();
        u[i] = u0 + perturb;
        v[i] = v0 + 0.5 * perturb;
    }
    let inv_dx2 = 1.0 / (dx * dx);
    for _ in 0..steps {
        let mut next_u = u.clone();
        let mut next_v = v.clone();
        for i in 0..n {
            let im = (i + n - 1) % n;
            let ip = (i + 1) % n;
            let lap_u = (u[im] - 2.0 * u[i] + u[ip]) * inv_dx2;
            let lap_v = (v[im] - 2.0 * v[i] + v[ip]) * inv_dx2;
            let uu = u[i] * u[i];
            let f = a - u[i] + uu * v[i];
            let g = b - uu * v[i];
            next_u[i] = u[i] + dt * (du * lap_u + f);
            next_v[i] = v[i] + dt * (dv * lap_v + g);
        }
        u = next_u;
        v = next_v;
    }
    u
}

/// 2D Schnakenberg reaction–diffusion on a periodic `n x n` grid, explicit Euler.
///
/// Returns row-major `u` values. Same interpretation of `a, b, du, dv, dt, steps` as
/// [`schnakenberg_1d`].
///
/// Terms: PH-14-048
#[allow(clippy::too_many_arguments)]
pub fn schnakenberg_2d(
    a: f64,
    b: f64,
    du: f64,
    dv: f64,
    n: usize,
    length: f64,
    dt: f64,
    steps: usize,
) -> Vec<f64> {
    let (u0, v0) = schnakenberg_fixed_point(a, b);
    let dx = length / n as f64;
    let mut u = vec![0.0; n * n];
    let mut v = vec![0.0; n * n];
    for iy in 0..n {
        for ix in 0..n {
            let x = ix as f64 * dx;
            let y = iy as f64 * dx;
            let phase = std::f64::consts::TAU;
            let perturb = 0.02 * (phase * x / length * 5.0 + 0.3).sin()
                + 0.02 * (phase * y / length * 6.0 + 0.9).sin()
                + 0.01 * (phase * (x + y) / length * 9.0).sin();
            let idx = iy * n + ix;
            u[idx] = u0 + perturb;
            v[idx] = v0 + 0.5 * perturb;
        }
    }
    let inv_dx2 = 1.0 / (dx * dx);
    let mut next_u = u.clone();
    let mut next_v = v.clone();
    for _ in 0..steps {
        for iy in 0..n {
            let ym = (iy + n - 1) % n;
            let yp = (iy + 1) % n;
            for ix in 0..n {
                let xm = (ix + n - 1) % n;
                let xp = (ix + 1) % n;
                let idx = iy * n + ix;
                let lap_u = (u[iy * n + xm] + u[iy * n + xp] + u[ym * n + ix] + u[yp * n + ix]
                    - 4.0 * u[idx])
                    * inv_dx2;
                let lap_v = (v[iy * n + xm] + v[iy * n + xp] + v[ym * n + ix] + v[yp * n + ix]
                    - 4.0 * v[idx])
                    * inv_dx2;
                let uu = u[idx] * u[idx];
                next_u[idx] = u[idx] + dt * (du * lap_u + a - u[idx] + uu * v[idx]);
                next_v[idx] = v[idx] + dt * (dv * lap_v + b - uu * v[idx]);
            }
        }
        u.clone_from_slice(&next_u);
        v.clone_from_slice(&next_v);
    }
    u
}

// ---------------------------------------------------------------------------
// PH-14-050: ageing (Gompertz mortality)
// ---------------------------------------------------------------------------

/// Gompertz hazard (mortality rate) `mu(x) = a exp(b x)`, units 1/yr for `x` in years.
///
/// Terms: PH-14-050
pub fn gompertz_mortality(age_yr: f64, a: f64, b: f64) -> f64 {
    a * (b * age_yr).exp()
}

/// Gompertz survival `S(x) = exp(-(a/b)(e^{b x} - e^{b x0}))` from age `x0` to `x`.
///
/// Terms: PH-14-050
pub fn gompertz_survival(age_yr: f64, age0_yr: f64, a: f64, b: f64) -> f64 {
    if b.abs() < 1.0e-12 {
        return (-a * (age_yr - age0_yr)).exp();
    }
    (-(a / b) * ((b * age_yr).exp() - (b * age0_yr).exp())).exp()
}

/// Numerically integrates `dS/dt = -mu(t) S` with RK4 and returns survival at `steps` steps.
///
/// Terms: PH-14-050
pub fn integrate_gompertz_survival(
    age0_yr: f64,
    a: f64,
    b: f64,
    duration_yr: f64,
    steps: usize,
) -> f64 {
    if steps == 0 || !duration_yr.is_finite() || duration_yr <= 0.0 {
        return 1.0;
    }
    let h = duration_yr / steps as f64;
    let derivative = |t: f64, s: f64| -gompertz_mortality(t, a, b) * s;
    let mut t = age0_yr;
    let mut s = 1.0;
    for _ in 0..steps {
        let k1 = derivative(t, s);
        let k2 = derivative(t + 0.5 * h, s + 0.5 * h * k1);
        let k3 = derivative(t + 0.5 * h, s + 0.5 * h * k2);
        let k4 = derivative(t + h, s + h * k3);
        s += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        t += h;
    }
    s
}

// ---------------------------------------------------------------------------
// PH-14-051 / PH-14-052 / PH-14-053: cell and microbial growth
// ---------------------------------------------------------------------------

/// Logistic population `N(t) = K / (1 + ((K - N0)/N0) exp(-r t))`.
///
/// Rates in 1/time, densities in the unit of `k` and `n0`.
///
/// Terms: PH-14-051
pub fn logistic_analytic(n0: f64, k: f64, r: f64, t: f64) -> f64 {
    if n0 <= 0.0 || k <= 0.0 {
        return 0.0;
    }
    k / (1.0 + ((k - n0) / n0) * (-r * t).exp())
}

/// Integrates `dN/dt = r N (1 - N/K)` with RK4 and returns `(time, N)` samples.
///
/// Terms: PH-14-051
pub fn integrate_logistic(n0: f64, k: f64, r: f64, dt: f64, steps: usize) -> Vec<(f64, f64)> {
    let derivative = |n: f64| r * n * (1.0 - n / k);
    let mut n = n0;
    let mut out = Vec::with_capacity(steps + 1);
    out.push((0.0, n));
    if !dt.is_finite() || dt <= 0.0 {
        return out;
    }
    for i in 1..=steps {
        let k1 = derivative(n);
        let k2 = derivative(n + 0.5 * dt * k1);
        let k3 = derivative(n + 0.5 * dt * k2);
        let k4 = derivative(n + dt * k3);
        n += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        out.push((i as f64 * dt, n));
    }
    out
}

/// Result of a 2D cancer-cell logistic reaction–diffusion run.
///
/// Terms: PH-14-051
#[derive(Debug, Clone, PartialEq)]
pub struct CancerSpatial {
    /// Final cell density field, row-major.
    pub field: Vec<f64>,
    /// `(time, total cell number)` history at the start and every 10 steps.
    pub total_history: Vec<(f64, f64)>,
    /// Relative error of the discrete mass balance over the run.
    pub balance_error: f64,
}

/// 2D logistic reaction–diffusion `dN/dt = D lap(N) + r N (1 - N/K)` on a periodic grid.
///
/// `r` in 1/time, `d` in length^2/time, `k` the carrying capacity (cells per unit area),
/// `length` the domain side in metres. Starts from a small localised spot at 1 % of K.
///
/// Terms: PH-14-051
pub fn cancer_spatial_2d(
    k: f64,
    r: f64,
    d: f64,
    n: usize,
    length: f64,
    dt: f64,
    steps: usize,
) -> CancerSpatial {
    let dx = length / n as f64;
    let inv_dx2 = 1.0 / (dx * dx);
    let mut field = vec![0.0; n * n];
    let center = length / 2.0;
    let sigma = length / 12.0;
    for iy in 0..n {
        for ix in 0..n {
            let x = (ix as f64 + 0.5) * dx - center;
            let y = (iy as f64 + 0.5) * dx - center;
            let env = (-(x * x + y * y) / (2.0 * sigma * sigma)).exp();
            field[iy * n + ix] = 0.01 * k * env;
        }
    }
    let mut next = field.clone();
    let initial_total = field.iter().sum::<f64>() * dx * dx;
    let mut reaction_integral = 0.0;
    let mut total_history = vec![(0.0, initial_total)];
    for step in 1..=steps {
        let mut reaction_sum = 0.0;
        for iy in 0..n {
            let ym = (iy + n - 1) % n;
            let yp = (iy + 1) % n;
            for ix in 0..n {
                let xm = (ix + n - 1) % n;
                let xp = (ix + 1) % n;
                let idx = iy * n + ix;
                let c = field[idx];
                let lap = (field[iy * n + xm]
                    + field[iy * n + xp]
                    + field[ym * n + ix]
                    + field[yp * n + ix]
                    - 4.0 * c)
                    * inv_dx2;
                let reaction = r * c * (1.0 - c / k);
                reaction_sum += reaction;
                next[idx] = c + dt * (d * lap + reaction);
            }
        }
        field.clone_from_slice(&next);
        reaction_integral += reaction_sum * dx * dx * dt;
        if step % 10 == 0 {
            let total: f64 = field.iter().sum::<f64>() * dx * dx;
            total_history.push((step as f64 * dt, total));
        }
    }
    let final_total = field.iter().sum::<f64>() * dx * dx;
    let scale = final_total.abs().max(1.0e-300);
    let balance_error = ((final_total - initial_total) - reaction_integral).abs() / scale;
    CancerSpatial {
        field,
        total_history,
        balance_error,
    }
}

/// Exponential infected-cell count `I(t) = I0 exp((beta - delta) t)`.
///
/// `beta` and `delta` in 1/time.
///
/// Terms: PH-14-052
pub fn viral_exponential(i0: f64, beta: f64, delta: f64, t: f64) -> f64 {
    i0 * ((beta - delta) * t).exp()
}

/// Integrates `dI/dt = (beta - delta) I` with RK4 and returns `(time, I)` samples.
///
/// Terms: PH-14-052
pub fn integrate_viral(i0: f64, beta: f64, delta: f64, dt: f64, steps: usize) -> Vec<(f64, f64)> {
    let rate = beta - delta;
    let mut i = i0;
    let mut out = Vec::with_capacity(steps + 1);
    out.push((0.0, i));
    if !dt.is_finite() || dt <= 0.0 {
        return out;
    }
    for step in 1..=steps {
        let k1 = rate * i;
        let k2 = rate * (i + 0.5 * dt * k1);
        let k3 = rate * (i + 0.5 * dt * k2);
        let k4 = rate * (i + dt * k3);
        i += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        out.push((step as f64 * dt, i));
    }
    out
}

/// Bacterial exponential growth `N(t) = N0 * 2^(t / td)`, time in hours, `td` in hours.
///
/// Terms: PH-14-053
pub fn bacterial_number(n0: f64, doubling_time_h: f64, time_h: f64) -> f64 {
    if doubling_time_h <= 0.0 {
        return n0;
    }
    n0 * 2.0_f64.powf(time_h / doubling_time_h)
}

// ---------------------------------------------------------------------------
// PH-14-054: biofilm
// ---------------------------------------------------------------------------

/// Biofilm thickness `h(t) = h_max (1 - exp(-k_a t / h_max))`.
///
/// `k_a` is the initial surface growth rate in m/s, `h_max` in m, `t` in s.
///
/// Terms: PH-14-054
pub fn biofilm_thickness(time_s: f64, h_max: f64, k_a: f64) -> f64 {
    if h_max <= 0.0 {
        return 0.0;
    }
    h_max * (1.0 - (-k_a * time_s / h_max).exp())
}

/// Integrates `dh/dt = k_a (1 - h/h_max)` with RK4 and returns `(time, h)` samples.
///
/// Terms: PH-14-054
pub fn integrate_biofilm(h_max: f64, k_a: f64, dt: f64, steps: usize) -> Vec<(f64, f64)> {
    let derivative = |h: f64| k_a * (1.0 - h / h_max);
    let mut h = 0.0;
    let mut out = Vec::with_capacity(steps + 1);
    out.push((0.0, h));
    if !dt.is_finite() || dt <= 0.0 {
        return out;
    }
    for i in 1..=steps {
        let k1 = derivative(h);
        let k2 = derivative(h + 0.5 * dt * k1);
        let k3 = derivative(h + 0.5 * dt * k2);
        let k4 = derivative(h + dt * k3);
        h += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        out.push((i as f64 * dt, h));
    }
    out
}

/// Substrate amount `S(t)` produced at rate `gamma N` and lost at rate `delta S`.
///
/// `n` is the attached cell density (constant over the step), `s0` the initial
/// substrate amount per area, `gamma` in substrate per cell per time.
///
/// Terms: PH-14-054
pub fn biofilm_substrate(s0: f64, n: f64, gamma: f64, delta: f64, t: f64) -> f64 {
    if delta.abs() < 1.0e-12 {
        return s0 + gamma * n * t;
    }
    gamma * n / delta + (s0 - gamma * n / delta) * (-delta * t).exp()
}

// ---------------------------------------------------------------------------
// PH-14-055: quorum sensing
// ---------------------------------------------------------------------------

/// Hill response `f(c) = c^n / (K^n + c^n)` in 0..=1.
///
/// `c` and `k` in the same concentration unit, `hill_n >= 1`.
///
/// Terms: PH-14-055
pub fn hill_response(c: f64, k: f64, hill_n: f64) -> f64 {
    if c <= 0.0 || k <= 0.0 || hill_n <= 0.0 {
        return 0.0;
    }
    let cn = c.powf(hill_n);
    let kn = k.powf(hill_n);
    cn / (kn + cn)
}

/// Signal concentration `c(t) = (a N / d)(1 - exp(-d t))` from `dc/dt = a N - d c`.
///
/// `n_cells` is the cell density, `a` production per cell per time, `d` decay rate.
///
/// Terms: PH-14-055
pub fn quorum_signal(n_cells: f64, a: f64, d: f64, t: f64) -> f64 {
    if d <= 0.0 {
        return a * n_cells * t;
    }
    a * n_cells / d * (1.0 - (-d * t).exp())
}

// ---------------------------------------------------------------------------
// PH-14-056 / PH-14-057: horizontal gene transfer and drug resistance
// ---------------------------------------------------------------------------

/// Logistic frequency `p(t) = 1 / (1 + ((1 - p0)/p0) exp(-rate t))`.
///
/// `rate` in 1/time, `p0` in (0, 1).
///
/// Terms: PH-14-056
pub fn logistic_frequency(p0: f64, rate: f64, t: f64) -> f64 {
    if p0 <= 0.0 {
        return 0.0;
    }
    if p0 >= 1.0 {
        return 1.0;
    }
    let odds = (1.0 - p0) / p0;
    1.0 / (1.0 + odds * (-rate * t).exp())
}

/// Integrates `dp/dt = rate p (1 - p)` with RK4 and returns `(time, p)` samples.
///
/// Terms: PH-14-056
pub fn integrate_logistic_frequency(p0: f64, rate: f64, dt: f64, steps: usize) -> Vec<(f64, f64)> {
    let derivative = |p: f64| rate * p * (1.0 - p);
    let mut p = p0;
    let mut out = Vec::with_capacity(steps + 1);
    out.push((0.0, p));
    if !dt.is_finite() || dt <= 0.0 {
        return out;
    }
    for i in 1..=steps {
        let k1 = derivative(p);
        let k2 = derivative(p + 0.5 * dt * k1);
        let k3 = derivative(p + 0.5 * dt * k2);
        let k4 = derivative(p + dt * k3);
        p += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        out.push((i as f64 * dt, p));
    }
    out
}

/// Frequency of a resistance trait under a growth-rate advantage `s` (1/time):
/// same logistic form as [`logistic_frequency`], `dp/dt = s p (1 - p)`.
///
/// Terms: PH-14-057
pub fn resistance_frequency(q0: f64, s: f64, t: f64) -> f64 {
    logistic_frequency(q0, s, t)
}

// ---------------------------------------------------------------------------
// PH-14-058: regeneration
// ---------------------------------------------------------------------------

/// Regenerated volume fraction `V(t) = V0 + (V_target - V0)(1 - exp(-k t))`.
///
/// Volumes in m^3 (or fraction), `k` in 1/time.
///
/// Terms: PH-14-058
pub fn regeneration_volume(v0: f64, v_target: f64, k: f64, t: f64) -> f64 {
    v0 + (v_target - v0) * (1.0 - (-k * t).exp())
}

/// Steady decaying morphogen profile `c(x) = c0 exp(-x / lambda_m)`.
///
/// `x` and `lambda_m` in m.
///
/// Terms: PH-14-058
pub fn morphogen_profile(x: f64, c0: f64, lambda_m: f64) -> f64 {
    if lambda_m <= 0.0 {
        return 0.0;
    }
    c0 * (-x / lambda_m).exp()
}
