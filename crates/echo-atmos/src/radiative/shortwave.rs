//! Shortwave (solar) transfer in the Eddington two-stream approximation with
//! scattering.
//!
//! For azimuthally averaged diffuse radiance the Eddington closure
//! `K = J / 3` and phase function `p(cos Theta) = 1 + 3 g cos Theta` give, in
//! optical depth `tau` measured downward and with `q = 1 / mu_0`, the first
//! moment equations for the flux-scaled moments `j = pi J`, `h = pi H`, direct
//! beam `F_b`:
//!
//! ```text
//! dj/dtau = 3 (1 - omega g) h + (3 omega g / 4) F_b
//! dh/dtau = (1 - omega) j - (omega q / 4) F_b
//! dF_b/dtau = -q F_b
//! ```
//!
//! The diffuse fluxes are `F^+ = j + 2 h` and `F^- = j - 2 h`; the net upward
//! flux including the direct beam is `4 h - F_b`. Eddington boundary conditions
//! at the top (no incoming diffuse, `j = 2 h`) and a Lambertian surface of
//! albedo `A` (`F^+ = A (F^- + F_b)`) close the system. Each layer is solved
//! analytically from these linear equations and the layers are coupled in one
//! linear system, so the result is independent of how a homogeneous layer is
//! subdivided and conserves energy to round-off.
//!
//! For `|g| > 1/3` the Eddington phase function becomes negative; the
//! [`TwoStreamScheme::DeltaEddington`] option applies the delta-Eddington
//! scaling (Joseph, Wiscombe & Weinman 1976, J. Atmos. Sci. 33, 2452;
//! original paper not opened, unverified): `f = g^2`,
//! `tau' = (1 - f omega) tau`,
//! `omega' = (1 - f) omega / (1 - f omega)`, `g' = g / (1 + g)`, which preserves
//! the absorption optical depth and removes the forward delta peak. The plain
//! [`TwoStreamScheme::Eddington`] scheme rejects `|g| > 1/3` as outside its
//! domain.
//!
//! Terms: PH-09-035

use super::linalg::solve_linear;
use super::{
    Flux, OpticalDepth, RadiativeError, ensure_finite, ensure_nonnegative, ensure_unit_interval,
};
use echo_core::units::Dimensionless;

/// Two-stream closure used for shortwave transfer.
///
/// Terms: PH-09-035
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TwoStreamScheme {
    /// Eddington moment closure with `p = 1 + 3 g cos Theta`; requires
    /// `|g| <= 1/3`.
    Eddington,
    /// Delta-Eddington scaling for forward scattering; requires `0 <= g < 1`.
    DeltaEddington,
}

/// Result of a shortwave two-stream calculation.
///
/// All flux arrays have `N + 1` entries at the layer interfaces from the top
/// (index 0) to the surface (index `N`). Fluxes are positive magnitudes in
/// their stated direction, except `net_downward`, which is downward minus
/// upward (including the direct beam).
///
/// Terms: PH-09-035
#[derive(Debug, Clone, PartialEq)]
pub struct ShortwaveResult {
    /// Upward diffuse flux `F^+` at each interface.
    pub upward: Vec<Flux>,
    /// Downward diffuse flux `F^-` at each interface.
    pub downward: Vec<Flux>,
    /// Downward direct beam `F_b` at each interface.
    pub direct: Vec<Flux>,
    /// Net downward flux `F_b + F^- - F^+` at each interface.
    pub net_downward: Vec<Flux>,
    /// Shortwave flux absorbed in each atmospheric layer.
    pub layer_absorption: Vec<Flux>,
    /// Shortwave flux absorbed by the surface.
    pub surface_absorption: Flux,
    /// Shortwave flux reflected back to space at the top of the atmosphere.
    pub reflected: Flux,
}

/// Solves the shortwave two-stream transfer for a layered atmosphere.
///
/// `layer_taus[i]` is the extinction optical depth of layer `i` (top to
/// bottom), `layer_ssa[i]` its single-scattering albedo in `[0, 1]`,
/// `layer_asymmetry[i]` its asymmetry parameter, and `surface_albedo` the
/// Lambertian surface albedo in `[0, 1]`. `incident_flux` is the downward
/// direct solar flux normal to the horizontal at the top of the atmosphere.
/// `solar_zenith_cosine` is `mu_0 = cos(theta_0)` in `(0, 1]`.
///
/// # Errors
///
/// Returns [`RadiativeError::InvalidInput`] for mismatched slice lengths,
/// negative optical depths or flux, albedo or single-scattering albedo outside
/// `[0, 1]`, `mu_0` outside `(0, 1]`, non-finite inputs, or an asymmetry
/// parameter outside the domain of the selected [`TwoStreamScheme`].
///
/// Terms: PH-09-035
pub fn shortwave_two_stream(
    layer_taus: &[OpticalDepth],
    layer_ssa: &[Dimensionless],
    layer_asymmetry: &[Dimensionless],
    surface_albedo: Dimensionless,
    incident_flux: Flux,
    solar_zenith_cosine: Dimensionless,
    scheme: TwoStreamScheme,
) -> Result<ShortwaveResult, RadiativeError> {
    let n = layer_taus.len();
    if layer_ssa.len() != n || layer_asymmetry.len() != n {
        return Err(RadiativeError::InvalidInput(format!(
            "shortwave slice lengths differ: taus {n}, ssa {}, asymmetry {}",
            layer_ssa.len(),
            layer_asymmetry.len()
        )));
    }
    let mut taus = Vec::with_capacity(n);
    let mut ssa = Vec::with_capacity(n);
    let mut asym = Vec::with_capacity(n);
    for i in 0..n {
        let tv = layer_taus[i].value();
        ensure_nonnegative("layer_tau", tv)?;
        let sv = layer_ssa[i].value();
        ensure_unit_interval("single_scattering_albedo", sv)?;
        let gv = layer_asymmetry[i].value();
        ensure_finite("asymmetry", gv)?;
        match scheme {
            TwoStreamScheme::Eddington => {
                if gv.abs() > 1.0 / 3.0 + 1.0e-12 {
                    return Err(RadiativeError::InvalidInput(format!(
                        "Eddington scheme requires |g| <= 1/3, got {gv}"
                    )));
                }
            }
            TwoStreamScheme::DeltaEddington => {
                if !(0.0..1.0).contains(&gv) {
                    return Err(RadiativeError::InvalidInput(format!(
                        "delta-Eddington scheme requires 0 <= g < 1, got {gv}"
                    )));
                }
            }
        }
        taus.push(tv);
        ssa.push(sv);
        asym.push(gv);
    }
    let albedo = surface_albedo.value();
    ensure_unit_interval("surface_albedo", albedo)?;
    let incident = incident_flux.value();
    ensure_nonnegative("incident_flux", incident)?;
    let mu0 = solar_zenith_cosine.value();
    ensure_finite("solar_zenith_cosine", mu0)?;
    if mu0 <= 0.0 || mu0 > 1.0 {
        return Err(RadiativeError::InvalidInput(format!(
            "solar_zenith_cosine must be in (0, 1], got {mu0}"
        )));
    }

    // Apply the optional delta-Eddington scaling.
    let mut eff_tau = Vec::with_capacity(n);
    let mut eff_ssa = Vec::with_capacity(n);
    let mut eff_g = Vec::with_capacity(n);
    for i in 0..n {
        let tau = taus[i];
        let omega = ssa[i];
        let g = asym[i];
        match scheme {
            TwoStreamScheme::Eddington => {
                eff_tau.push(tau);
                eff_ssa.push(omega);
                eff_g.push(g);
            }
            TwoStreamScheme::DeltaEddington => {
                let f = g * g;
                let denom = 1.0 - f * omega;
                eff_tau.push((1.0 - f * omega) * tau);
                eff_ssa.push(((1.0 - f) * omega / denom).clamp(0.0, 1.0));
                eff_g.push(g / (1.0 + g));
            }
        }
    }

    let q = 1.0 / mu0;
    // Direct beam flux at every interface.
    let mut direct = vec![0.0; n + 1];
    direct[0] = incident;
    for i in 0..n {
        direct[i + 1] = direct[i] * (-q * eff_tau[i]).exp();
    }

    let nvar = 2 * (n + 1);
    let mut matrix = vec![vec![0.0; nvar]; nvar];
    let mut rhs = vec![0.0; nvar];

    // Top boundary: no incoming diffuse radiation, D = j - 2 h = 0.
    matrix[0][0] = 1.0;
    matrix[0][1] = -2.0;

    for i in 0..n {
        let delta = eff_tau[i];
        let omega = eff_ssa[i];
        let g = eff_g[i];
        let fb = direct[i];
        let jt = 2 * i;
        let ht = jt + 1;
        let jb = jt + 2;
        let hb = jt + 3;
        let r1 = 1 + 2 * i;
        let r2 = r1 + 1;
        let exp_q = (-q * delta).exp();
        let one_minus_exp_q = 1.0 - exp_q;
        let i_int = delta * one_minus_exp_over(q * delta);

        if 1.0 - omega <= 1.0e-12 {
            // Conservative scattering (a = 1 - omega = 0).
            let b = 3.0 * (1.0 - g);
            // h_bottom - h_top = -F_b (1 - exp(-q delta)) / 4
            matrix[r1][hb] = 1.0;
            matrix[r1][ht] = -1.0;
            rhs[r1] = -fb * one_minus_exp_q / 4.0;

            // j_bottom - j_top - b delta h_top = F_b[-b/4(delta - I) + 3g/4 I]
            matrix[r2][jb] = 1.0;
            matrix[r2][jt] = -1.0;
            matrix[r2][ht] = -b * delta;
            rhs[r2] = fb * (-b / 4.0 * (delta - i_int) + 0.75 * g * i_int);
        } else {
            let a = 1.0 - omega;
            let b = 3.0 * (1.0 - omega * g);
            let k = (a * b).sqrt();
            let r = (b / a).sqrt();
            let exp_k = (-k * delta).exp();
            let c_j = 0.75 * omega * g;
            let c_h = -omega * q / 4.0;
            let g_plus = c_j + r * c_h;
            let g_minus = c_j - r * c_h;

            // w+ = j + r h, scaled by exp(-k delta):
            // exp(-k delta)(j_b + r h_b) - (j_t + r h_t) = g+ F_b (1 - e^{-(k+q)delta})/(k+q)
            matrix[r1][jb] = exp_k;
            matrix[r1][hb] = exp_k * r;
            matrix[r1][jt] = -1.0;
            matrix[r1][ht] = -r;
            rhs[r1] = g_plus * fb * delta * one_minus_exp_over((k + q) * delta);

            // w- = j - r h:
            // (j_b - r h_b) - exp(-k delta)(j_t - r h_t)
            //   = g- F_b [e^{-k delta} - e^{-q delta}]/(q - k)
            matrix[r2][jb] = 1.0;
            matrix[r2][hb] = -r;
            matrix[r2][jt] = -exp_k;
            matrix[r2][ht] = exp_k * r;
            let enc = exp_difference_over(q, k, delta);
            rhs[r2] = g_minus * fb * enc;
        }
    }

    // Bottom boundary: U = albedo * (D + F_b).
    let r_bottom = 1 + 2 * n;
    let j_surface = 2 * n;
    let h_surface = j_surface + 1;
    matrix[r_bottom][j_surface] = 1.0 - albedo;
    matrix[r_bottom][h_surface] = 2.0 + 2.0 * albedo;
    rhs[r_bottom] = albedo * direct[n];

    let solution = solve_linear(&mut matrix, &mut rhs)?;

    let mut upward = Vec::with_capacity(n + 1);
    let mut downward = Vec::with_capacity(n + 1);
    let mut net_downward = Vec::with_capacity(n + 1);
    for k in 0..=n {
        let j = solution[2 * k];
        let h = solution[2 * k + 1];
        let u = j + 2.0 * h;
        let d = j - 2.0 * h;
        upward.push(Flux::new(u));
        downward.push(Flux::new(d));
        net_downward.push(Flux::new(direct[k] + d - u));
    }
    let mut layer_absorption = Vec::with_capacity(n);
    for k in 0..n {
        layer_absorption.push(net_downward[k] - net_downward[k + 1]);
    }
    let surface_absorption = net_downward[n];
    let reflected = upward[0];

    Ok(ShortwaveResult {
        upward,
        downward,
        direct: direct.into_iter().map(Flux::new).collect(),
        net_downward,
        layer_absorption,
        surface_absorption,
        reflected,
    })
}

/// `(1 - exp(-x)) / x` evaluated stably for `x >= 0`.
fn one_minus_exp_over(x: f64) -> f64 {
    if x.abs() < 1.0e-8 {
        1.0 - 0.5 * x + x * x / 6.0
    } else {
        -(-x).exp_m1() / x
    }
}

/// `(exp(-k d) - exp(-q d)) / (q - k)` evaluated stably.
fn exp_difference_over(q: f64, k: f64, d: f64) -> f64 {
    let x = (q - k) * d;
    let ratio = if x.abs() < 1.0e-8 {
        1.0 + 0.5 * x + x * x / 6.0
    } else {
        x.exp_m1() / x
    };
    d * (-q * d).exp() * ratio
}
