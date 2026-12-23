//! Tests for exponential integrals, longwave angular integration and the
//! shortwave scattering two-stream solver.
//!
//! Expected values are independent of the implementation: adaptive quadrature
//! of the defining integrals, an independent continuous-profile quadrature, an
//! independent RK4 integration of the two-stream ODE, analytic Beer-Lambert
//! limits, conservation laws and layer-splitting invariance.
//!
//! Terms: PH-09-034, PH-09-035

use echo_atmos::radiative::{
    Flux, LongwaveFluxes, OpticalDepth, RadiativeError, StefanBoltzmann, Temperature,
    TwoStreamScheme, exponential_integral, isothermal_emissivity, isothermal_transmittance,
    longwave_exact, shortwave_two_stream,
};
use echo_core::units::Dimensionless;
use std::f64::consts::PI;

// Stefan-Boltzmann constant from `params/core/constants.toml` (`const.sigma_SB`,
// CODATA 2022 derived value; original source not opened here, unverified).
const SIGMA: f64 = 5.670_374_419_184e-8;

fn sigma() -> StefanBoltzmann {
    StefanBoltzmann::new(SIGMA)
}

fn tau(v: f64) -> OpticalDepth {
    OpticalDepth::new(v)
}

fn dim(v: f64) -> Dimensionless {
    Dimensionless::new(v)
}

fn temp(v: f64) -> Temperature {
    Temperature::new(v)
}

fn flux(v: f64) -> Flux {
    Flux::new(v)
}

/// Adaptive Simpson quadrature (independent of the library code).
fn adaptive_simpson<F: Fn(f64) -> f64>(f: &F, a: f64, b: f64, tol: f64) -> f64 {
    #[allow(clippy::too_many_arguments)]
    fn rec<F: Fn(f64) -> f64>(
        f: &F,
        a: f64,
        b: f64,
        fa: f64,
        fb: f64,
        fm: f64,
        whole: f64,
        tol: f64,
        depth: u32,
    ) -> f64 {
        let m = 0.5 * (a + b);
        let lm = 0.5 * (a + m);
        let rm = 0.5 * (m + b);
        let flm = f(lm);
        let frm = f(rm);
        let left = (m - a) / 6.0 * (fa + 4.0 * flm + fm);
        let right = (b - m) / 6.0 * (fm + 4.0 * frm + fb);
        let delta = left + right - whole;
        if depth == 0 || delta.abs() <= 15.0 * tol {
            left + right + delta / 15.0
        } else {
            rec(f, a, m, fa, fm, flm, left, tol * 0.5, depth - 1)
                + rec(f, m, b, fm, fb, frm, right, tol * 0.5, depth - 1)
        }
    }
    let m = 0.5 * (a + b);
    let fa = f(a);
    let fb = f(b);
    let fm = f(m);
    let whole = (b - a) / 6.0 * (fa + 4.0 * fm + fb);
    rec(f, a, b, fa, fb, fm, whole, tol, 40)
}

fn gauss_legendre_01(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut nodes = vec![0.0; n];
    let mut weights = vec![0.0; n];
    for i in 0..n {
        let mut z = (PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
        let mut pp = 0.0;
        for _ in 0..100 {
            let mut p1 = 1.0;
            let mut p2 = 0.0;
            for j in 1..=n {
                let p3 = p2;
                p2 = p1;
                let jf = j as f64;
                p1 = ((2.0 * jf - 1.0) * z * p2 - (jf - 1.0) * p3) / jf;
            }
            pp = n as f64 * (z * p1 - p2) / (z * z - 1.0);
            let z_new = z - p1 / pp;
            if (z_new - z).abs() < 1.0e-15 {
                z = z_new;
                break;
            }
            z = z_new;
        }
        nodes[i] = 0.5 * (1.0 - z);
        weights[i] = 1.0 / ((1.0 - z * z) * pp * pp);
    }
    (nodes, weights)
}

#[test]
fn exponential_integrals_match_defining_quadrature_and_recurrence() {
    for &x in &[0.001_f64, 0.05, 0.5, 1.0, 2.0, 5.0, 12.0] {
        // E_n(x) = exp(-x) integral_0^inf exp(-t) x^(n-1)/(x+t)^n dt
        // (substitution mu = x/(x+t)), integrated with adaptive Simpson.
        let exp_mx = (-x).exp();
        let ref_e1 = exp_mx * adaptive_simpson(&|t: f64| (-t).exp() / (x + t), 0.0, 60.0, 1.0e-14);
        let ref_e2 = exp_mx
            * adaptive_simpson(
                &|t: f64| (-t).exp() * x / (x + t).powi(2),
                0.0,
                60.0,
                1.0e-14,
            );
        let ref_e3 = exp_mx
            * adaptive_simpson(
                &|t: f64| (-t).exp() * x * x / (x + t).powi(3),
                0.0,
                60.0,
                1.0e-14,
            );
        let e3 = exponential_integral(3, tau(x)).unwrap().value();
        let rel = ((e3 - ref_e3) / ref_e3).abs();
        assert!(rel < 2.0e-9, "E3({x}): code {e3}, ref {ref_e3}, rel {rel}");

        let e2 = exponential_integral(2, tau(x)).unwrap().value();
        let rel2 = ((e2 - ref_e2) / ref_e2).abs();
        assert!(
            rel2 < 2.0e-9,
            "E2({x}): code {e2}, ref {ref_e2}, rel {rel2}"
        );
        let e1_ref = exponential_integral(1, tau(x)).unwrap().value();
        let rel1 = ((e1_ref - ref_e1) / ref_e1).abs();
        assert!(
            rel1 < 2.0e-9,
            "E1({x}): code {e1_ref}, ref {ref_e1}, rel {rel1}"
        );

        // Recurrence n E_{n+1} = exp(-x) - x E_n.
        let e1 = exponential_integral(1, tau(x)).unwrap().value();
        let e4 = exponential_integral(4, tau(x)).unwrap().value();
        let rec1 = (-x).exp() - x * e1;
        let rec2 = (-x).exp() - x * e2;
        let rec3 = (-x).exp() - x * e3;
        assert!((e2 - rec1).abs() <= 1.0e-12 * e2.max(1.0e-12));
        assert!((2.0 * e3 - rec2).abs() <= 1.0e-12 * e3.max(1.0e-12));
        assert!((3.0 * e4 - rec3).abs() <= 1.0e-12 * e3.max(1.0e-12));
    }
    assert!((exponential_integral(2, tau(0.0)).unwrap().value() - 1.0).abs() < 1.0e-15);
    assert!((exponential_integral(3, tau(0.0)).unwrap().value() - 0.5).abs() < 1.0e-15);
    assert!((exponential_integral(4, tau(0.0)).unwrap().value() - 1.0 / 3.0).abs() < 1.0e-15);
    assert!(exponential_integral(1, tau(0.0)).is_err());
    assert!(exponential_integral(0, tau(1.0)).is_err());
    assert!(exponential_integral(5, tau(1.0)).is_err());
    assert!(exponential_integral(3, tau(-1.0)).is_err());
}

#[test]
fn isothermal_emissivity_matches_limits_and_exact_layer_fluxes() {
    // Thin limit: 1 - 2 E3(tau) ~ 2 tau (up to tau^2 log tau).
    let thin = 1.0e-6;
    let eps = isothermal_emissivity(tau(thin)).unwrap().value();
    let ratio = eps / (2.0 * thin);
    assert!((ratio - 1.0).abs() < 1.0e-4, "thin ratio {ratio}");
    // Thick limit.
    let trans_thick = isothermal_transmittance(tau(60.0)).unwrap().value();
    assert!(trans_thick < 1.0e-23, "thick trans {trans_thick}");
    let eps_thick = isothermal_emissivity(tau(60.0)).unwrap().value();
    assert!((eps_thick - 1.0).abs() < 1.0e-20);

    // Single layer at a different temperature compared with the emissivity formula.
    let t_s = 290.0;
    let t_a = 240.0;
    let optical_depth = 0.8;
    let layer_tau = tau(optical_depth);
    let e3 = exponential_integral(3, layer_tau).unwrap().value();
    let trans = 2.0 * e3;
    let em = 1.0 - 2.0 * e3;
    let fluxes = longwave_exact(&[layer_tau], &[temp(t_a)], temp(t_s), dim(1.0), sigma()).unwrap();
    let olr_expected = trans * SIGMA * t_s.powi(4) + em * SIGMA * t_a.powi(4);
    let down_expected = em * SIGMA * t_a.powi(4);
    assert!((fluxes.olr().value() - olr_expected).abs() < 1.0e-10 * olr_expected);
    assert!((fluxes.downward[1].value() - down_expected).abs() < 1.0e-10 * down_expected);
}

#[test]
fn longwave_height_varying_profile_converges_to_independent_quadrature() {
    let z_top = 16_000.0_f64;
    let h_scale = 7_000.0_f64;
    let kappa0 = 2.0e-4_f64;
    let t_surface = 300.0_f64;
    let tau_total = kappa0 * h_scale * (1.0 - (-z_top / h_scale).exp());

    let kappa = |z: f64| kappa0 * (-z / h_scale).exp();
    let temperature = |z: f64| 210.0 + 90.0 * (1.0 - z / z_top).powf(1.3);
    let tau_above = |z: f64| kappa0 * h_scale * ((-z / h_scale).exp() - (-z_top / h_scale).exp());

    // Independent continuous-profile reference: Gauss-Legendre in mu and
    // composite Simpson in height.
    let (mu_nodes, mu_weights) = gauss_legendre_01(40);
    let nz = 2_000usize;
    let dz = z_top / nz as f64;
    let mut upward_ref = 0.0;
    let mut downward_ref = 0.0;
    for (&mu, &w) in mu_nodes.iter().zip(&mu_weights) {
        let mut sum_up_z = 0.0;
        let mut sum_dn_z = 0.0;
        for i in 0..=nz {
            let z = i as f64 * dz;
            let weight = if i == 0 || i == nz {
                1.0
            } else if i % 2 == 0 {
                2.0
            } else {
                4.0
            };
            let t = temperature(z);
            let k = kappa(z);
            let tr = tau_above(z);
            let t4k = t.powi(4) * k;
            sum_up_z += weight * t4k * (-tr / mu).exp();
            sum_dn_z += weight * t4k * (-(tau_total - tr) / mu).exp();
        }
        let up_z = sum_up_z * dz / 3.0;
        let dn_z = sum_dn_z * dz / 3.0;
        upward_ref += w * 2.0 * SIGMA * up_z;
        downward_ref += w * 2.0 * SIGMA * dn_z;
    }
    upward_ref += 2.0
        * SIGMA
        * t_surface.powi(4)
        * mu_nodes
            .iter()
            .zip(&mu_weights)
            .map(|(&mu, &w)| w * mu * (-tau_total / mu).exp())
            .sum::<f64>();

    let mut errors_up = Vec::new();
    let mut errors_dn = Vec::new();
    for &n in &[10usize, 20, 40, 80] {
        let dz_layer = z_top / n as f64;
        let mut taus = Vec::with_capacity(n);
        let mut temps = Vec::with_capacity(n);
        for i in 0..n {
            let z_top_layer = z_top - i as f64 * dz_layer;
            let z_bottom_layer = z_top - (i + 1) as f64 * dz_layer;
            let layer_tau = kappa0
                * h_scale
                * ((-z_bottom_layer / h_scale).exp() - (-z_top_layer / h_scale).exp());
            let z_mid = z_top - (i as f64 + 0.5) * dz_layer;
            taus.push(tau(layer_tau));
            temps.push(temp(temperature(z_mid)));
        }
        let result = longwave_exact(&taus, &temps, temp(t_surface), dim(1.0), sigma()).unwrap();
        let err_up = ((result.olr().value() - upward_ref) / upward_ref).abs();
        let err_dn = ((result.downward[n].value() - downward_ref) / downward_ref).abs();
        errors_up.push(err_up);
        errors_dn.push(err_dn);
    }
    let last_up = errors_up[errors_up.len() - 1];
    let last_dn = errors_dn[errors_dn.len() - 1];
    assert!(last_up < 5.0e-3, "last upward error {last_up:?}");
    assert!(last_dn < 5.0e-3, "last downward error {last_dn:?}");
    // Second-order convergence of midpoint layers for the smooth profile.
    for w in errors_up.windows(2) {
        let order = (w[0] / w[1]).log2();
        assert!(
            order > 1.4,
            "upward convergence order {order}, errors {errors_up:?}"
        );
    }
    for w in errors_dn.windows(2) {
        let order = (w[0] / w[1]).log2();
        assert!(
            order > 1.4,
            "downward convergence order {order}, errors {errors_dn:?}"
        );
    }
}

#[test]
fn longwave_conservation_emissivity_and_thin_thick_limits() {
    let taus = [tau(0.05), tau(0.4), tau(1.1), tau(2.3)];
    let temps = [temp(235.0), temp(255.0), temp(275.0), temp(290.0)];
    let t_surface = temp(300.0);
    let eps = 0.9;
    let f = longwave_exact(&taus, &temps, t_surface, dim(eps), sigma()).unwrap();
    let heating = f.layer_heating();
    let total: f64 = heating.iter().map(|h| h.value()).sum::<f64>() + f.surface_heating().value();
    let expected = -f.olr().value();
    assert!(
        (total - expected).abs() < 1.0e-10 * f.olr().value().max(1.0),
        "total {total}, expected {expected}"
    );
    assert!(f.olr().value() > 0.0);
    assert!(f.upward.iter().all(|u| u.value() > 0.0));
    assert!(f.downward.iter().all(|d| d.value() >= 0.0));

    // Zero optical depth: transparent atmosphere, surface loses eps sigma Ts^4.
    let transparent = longwave_exact(
        &[tau(0.0), tau(0.0)],
        &[temp(200.0), temp(250.0)],
        t_surface,
        dim(eps),
        sigma(),
    )
    .unwrap();
    let expected_olr = eps * SIGMA * t_surface.value().powi(4);
    assert!((transparent.olr().value() - expected_olr).abs() < 1.0e-12 * expected_olr);
    assert!(
        transparent
            .downward
            .iter()
            .all(|d| d.value().abs() < 1.0e-15)
    );
    assert!((transparent.surface_heating().value() + expected_olr).abs() < 1.0e-10 * expected_olr);

    // Thick isothermal atmosphere: OLR and downward flux approach sigma Ta^4.
    let t_a = 250.0;
    let n = 6usize;
    let thick = longwave_exact(
        &vec![tau(40.0); n],
        &vec![temp(t_a); n],
        t_surface,
        dim(1.0),
        sigma(),
    )
    .unwrap();
    let bb_a = SIGMA * t_a.powi(4);
    assert!(((thick.olr().value() - bb_a) / bb_a).abs() < 1.0e-6);
    assert!(((thick.downward[n].value() - bb_a) / bb_a).abs() < 1.0e-6);

    // Semi-transparent black surface beneath a cold slab: compare to the
    // exact isothermal emissivity formula.
    let one = longwave_exact(&[tau(0.7)], &[temp(0.0)], t_surface, dim(0.5), sigma()).unwrap();
    let trans = isothermal_transmittance(tau(0.7)).unwrap().value();
    let expected = 0.5 * SIGMA * t_surface.value().powi(4) * trans;
    assert!((one.olr().value() - expected).abs() < 1.0e-12 * expected);
}

#[test]
fn shortwave_two_stream_conservation_limits_and_splitting() {
    let taus = vec![tau(0.05), tau(0.3), tau(1.2), tau(2.0)];
    let ssa = vec![dim(0.1), dim(0.6), dim(0.9), dim(0.3)];
    let g = vec![dim(-0.2), dim(0.15), dim(0.25), dim(0.0)];
    let albedo = dim(0.25);
    let incident = flux(300.0);
    let mu0 = dim(0.6);
    let result = shortwave_two_stream(
        &taus,
        &ssa,
        &g,
        albedo,
        incident,
        mu0,
        TwoStreamScheme::Eddington,
    )
    .unwrap();
    let absorbed_atm: f64 = result.layer_absorption.iter().map(|f| f.value()).sum();
    let total_out = result.reflected.value() + absorbed_atm + result.surface_absorption.value();
    assert!(
        (total_out - incident.value()).abs() < 1.0e-9 * incident.value(),
        "total {total_out}, incident {}",
        incident.value()
    );
    assert!(result.reflected.value() >= 0.0);
    assert!(result.surface_absorption.value() >= 0.0);
    assert!(result.layer_absorption.iter().all(|f| f.value() >= -1.0e-9));
    assert!(result.upward.iter().all(|f| f.value() >= -1.0e-9));
    assert!(result.downward.iter().all(|f| f.value() >= -1.0e-9));

    // Pure absorption, black surface: Beer-Lambert law for the direct beam.
    let taus_abs = vec![tau(0.2), tau(0.7), tau(1.0)];
    let n = taus_abs.len();
    let ssa0 = vec![dim(0.0); n];
    let g0 = vec![dim(0.0); n];
    let r = shortwave_two_stream(
        &taus_abs,
        &ssa0,
        &g0,
        dim(0.0),
        incident,
        dim(0.5),
        TwoStreamScheme::Eddington,
    )
    .unwrap();
    let total_tau: f64 = 1.9;
    let trans = (-total_tau / 0.5).exp();
    assert!(
        (r.surface_absorption.value() - incident.value() * trans).abs()
            < 1.0e-10 * incident.value()
    );
    assert!(r.reflected.value().abs() < 1.0e-10 * incident.value());
    let mut before = 0.0;
    for (i, (absorbed, &layer_tau)) in r.layer_absorption.iter().zip(&taus_abs).enumerate() {
        let after = before + layer_tau.value();
        let expected = incident.value() * ((-before / 0.5).exp() - (-after / 0.5).exp());
        assert!(
            (absorbed.value() - expected).abs() < 1.0e-9 * incident.value(),
            "layer {i}: {} vs {expected}",
            absorbed.value()
        );
        before = after;
    }

    // Transparent atmosphere with nonzero surface albedo.
    let r0 = shortwave_two_stream(
        &[tau(0.0), tau(0.0)],
        &[dim(0.5), dim(0.5)],
        &[dim(0.0), dim(0.0)],
        dim(0.3),
        incident,
        dim(0.8),
        TwoStreamScheme::Eddington,
    )
    .unwrap();
    assert!((r0.reflected.value() - 0.3 * incident.value()).abs() < 1.0e-10 * incident.value());
    assert!(
        (r0.surface_absorption.value() - 0.7 * incident.value()).abs() < 1.0e-10 * incident.value()
    );
    assert!(
        r0.layer_absorption
            .iter()
            .all(|f| f.value().abs() < 1.0e-10)
    );

    // Conservative scattering over a perfectly reflecting surface: everything
    // returns to space, nothing is absorbed anywhere.
    let taus_cons = vec![tau(0.4), tau(1.5), tau(3.0)];
    let ssa1 = vec![dim(1.0); 3];
    let g_cons = vec![dim(0.1), dim(0.2), dim(0.0)];
    let rc = shortwave_two_stream(
        &taus_cons,
        &ssa1,
        &g_cons,
        dim(1.0),
        incident,
        dim(0.7),
        TwoStreamScheme::Eddington,
    )
    .unwrap();
    assert!((rc.reflected.value() - incident.value()).abs() < 1.0e-9 * incident.value());
    assert!(rc.surface_absorption.value().abs() < 1.0e-9 * incident.value());
    assert!(
        rc.layer_absorption
            .iter()
            .all(|f| f.value().abs() < 1.0e-9 * incident.value())
    );

    // Thick conservative scattering over a black surface returns almost all
    // radiation to space; absorption stays zero.
    let rt = shortwave_two_stream(
        &[tau(80.0)],
        &[dim(1.0)],
        &[dim(0.0)],
        dim(0.0),
        incident,
        dim(1.0),
        TwoStreamScheme::Eddington,
    )
    .unwrap();
    let absorbed_atm: f64 = rt.layer_absorption.iter().map(|f| f.value()).sum();
    assert!(absorbed_atm.abs() < 1.0e-8 * incident.value());
    assert!(
        (rt.reflected.value() + rt.surface_absorption.value() - incident.value()).abs()
            < 1.0e-8 * incident.value()
    );
    assert!(
        rt.reflected.value() > 0.95 * incident.value(),
        "thick conservative reflected {}",
        rt.reflected.value()
    );

    // Splitting a homogeneous layer must not change the answer.
    let one = shortwave_two_stream(
        &[tau(1.2)],
        &[dim(0.7)],
        &[dim(0.1)],
        dim(0.2),
        incident,
        dim(0.65),
        TwoStreamScheme::Eddington,
    )
    .unwrap();
    let split = shortwave_two_stream(
        &[tau(0.4), tau(0.8)],
        &[dim(0.7), dim(0.7)],
        &[dim(0.1), dim(0.1)],
        dim(0.2),
        incident,
        dim(0.65),
        TwoStreamScheme::Eddington,
    )
    .unwrap();
    for (a, b) in [
        (one.upward[0].value(), split.upward[0].value()),
        (one.upward[1].value(), split.upward[2].value()),
    ] {
        assert!((a - b).abs() < 1.0e-9 * incident.value());
    }
    assert!((one.reflected.value() - split.reflected.value()).abs() < 1.0e-9 * incident.value());
    assert!(
        (one.surface_absorption.value() - split.surface_absorption.value()).abs()
            < 1.0e-9 * incident.value()
    );

    // Delta-Eddington with g = 0 reduces to Eddington.
    let ed = shortwave_two_stream(
        &taus,
        &ssa,
        &[dim(0.0); 4],
        albedo,
        incident,
        mu0,
        TwoStreamScheme::Eddington,
    )
    .unwrap();
    let de = shortwave_two_stream(
        &taus,
        &ssa,
        &[dim(0.0); 4],
        albedo,
        incident,
        mu0,
        TwoStreamScheme::DeltaEddington,
    )
    .unwrap();
    assert!((ed.reflected.value() - de.reflected.value()).abs() < 1.0e-11 * incident.value());
    assert!(
        (ed.surface_absorption.value() - de.surface_absorption.value()).abs()
            < 1.0e-11 * incident.value()
    );

    // Delta-Eddington for strong forward scattering conserves energy.
    let rd = shortwave_two_stream(
        &[tau(0.5), tau(2.0)],
        &[dim(0.99), dim(0.95)],
        &[dim(0.85), dim(0.85)],
        dim(0.1),
        incident,
        dim(0.5),
        TwoStreamScheme::DeltaEddington,
    )
    .unwrap();
    let absorbed_atm: f64 = rd.layer_absorption.iter().map(|f| f.value()).sum();
    let total = rd.reflected.value() + absorbed_atm + rd.surface_absorption.value();
    assert!((total - incident.value()).abs() < 1.0e-9 * incident.value());
}

#[test]
fn shortwave_closed_form_matches_independent_rk4_ode_integration() {
    // One homogeneous non-conservative layer. Solve the two-stream moment ODE
    // independently by RK4 shooting: integrate with h0 = 0 and h0 = 1, use
    // linearity to impose the bottom boundary.
    let delta = 1.3;
    let omega = 0.55;
    let g = 0.12;
    let mu0 = 0.7;
    let albedo = 0.2;
    let incident = 400.0;
    let q = 1.0 / mu0;
    let a = 1.0 - omega;
    let b = 3.0 * (1.0 - omega * g);
    let rhs_at = |h0: f64, n_steps: usize| -> (f64, f64) {
        let mut j = 2.0 * h0;
        let mut h = h0;
        let mut fb = incident;
        let dtau = delta / n_steps as f64;
        let deriv = |j: f64, h: f64, fb: f64| -> (f64, f64, f64) {
            (
                b * h + 0.75 * omega * g * fb,
                a * j - 0.25 * omega * q * fb,
                -q * fb,
            )
        };
        for _ in 0..n_steps {
            let (kj1, kh1, kf1) = deriv(j, h, fb);
            let (kj2, kh2, kf2) = deriv(
                j + 0.5 * dtau * kj1,
                h + 0.5 * dtau * kh1,
                fb + 0.5 * dtau * kf1,
            );
            let (kj3, kh3, kf3) = deriv(
                j + 0.5 * dtau * kj2,
                h + 0.5 * dtau * kh2,
                fb + 0.5 * dtau * kf2,
            );
            let (kj4, kh4, kf4) = deriv(j + dtau * kj3, h + dtau * kh3, fb + dtau * kf3);
            j += dtau / 6.0 * (kj1 + 2.0 * kj2 + 2.0 * kj3 + kj4);
            h += dtau / 6.0 * (kh1 + 2.0 * kh2 + 2.0 * kh3 + kh4);
            fb += dtau / 6.0 * (kf1 + 2.0 * kf2 + 2.0 * kf3 + kf4);
        }
        (j, h)
    };
    let (j0, h0) = rhs_at(0.0, 400);
    let (j1, h1) = rhs_at(1.0, 400);
    // Bottom BC: (1-A) j + 2(1+A) h = A F_b.
    let fb_bottom = incident * (-q * delta).exp();
    let bc = |j: f64, h: f64| (1.0 - albedo) * j + 2.0 * (1.0 + albedo) * h;
    let c0 = bc(j0, h0) - albedo * fb_bottom;
    let c1 = bc(j1, h1) - albedo * fb_bottom;
    let h_top = -c0 / (c1 - c0);
    let j_top = 2.0 * h_top;

    let result = shortwave_two_stream(
        &[tau(delta)],
        &[dim(omega)],
        &[dim(g)],
        dim(albedo),
        flux(incident),
        dim(mu0),
        TwoStreamScheme::Eddington,
    )
    .unwrap();
    let expected_reflected = j_top + 2.0 * h_top;
    assert!(
        (result.reflected.value() - expected_reflected).abs() < 3.0e-7 * incident,
        "reflected {} vs RK4 {expected_reflected}",
        result.reflected.value()
    );
    let h_bottom = h0 + h_top * (h1 - h0);
    let expected_surface_abs = fb_bottom - 4.0 * h_bottom;
    assert!(
        (result.surface_absorption.value() - expected_surface_abs).abs() < 3.0e-7 * incident,
        "surface abs {} vs RK4 {expected_surface_abs}",
        result.surface_absorption.value()
    );
}

#[test]
fn radiative_errors_are_returned_for_out_of_range_inputs() {
    let e: Result<LongwaveFluxes, RadiativeError> =
        longwave_exact(&[tau(-0.1)], &[temp(280.0)], temp(280.0), dim(1.0), sigma());
    assert!(e.is_err());
    let e = longwave_exact(&[tau(0.1)], &[], temp(280.0), dim(1.0), sigma());
    assert!(e.is_err());
    let e = longwave_exact(&[tau(0.1)], &[temp(-1.0)], temp(280.0), dim(1.0), sigma());
    assert!(e.is_err());
    let e = longwave_exact(&[tau(0.1)], &[temp(280.0)], temp(280.0), dim(1.1), sigma());
    assert!(e.is_err());
    let e = longwave_exact(
        &[tau(0.1)],
        &[temp(280.0)],
        temp(280.0),
        dim(1.0),
        StefanBoltzmann::new(0.0),
    );
    assert!(e.is_err());

    let base: Result<_, RadiativeError> = shortwave_two_stream(
        &[tau(0.5)],
        &[dim(0.5)],
        &[dim(0.5)],
        dim(0.2),
        flux(100.0),
        dim(0.5),
        TwoStreamScheme::Eddington,
    );
    assert!(base.is_err()); // Eddington |g| <= 1/3
    assert!(
        shortwave_two_stream(
            &[tau(0.5)],
            &[dim(0.5)],
            &[dim(0.5)],
            dim(0.2),
            flux(100.0),
            dim(0.5),
            TwoStreamScheme::DeltaEddington,
        )
        .is_ok()
    );
    assert!(
        shortwave_two_stream(
            &[tau(-0.1)],
            &[dim(0.5)],
            &[dim(0.1)],
            dim(0.2),
            flux(100.0),
            dim(0.5),
            TwoStreamScheme::Eddington,
        )
        .is_err()
    );
    assert!(
        shortwave_two_stream(
            &[tau(0.5)],
            &[dim(1.1)],
            &[dim(0.1)],
            dim(0.2),
            flux(100.0),
            dim(0.5),
            TwoStreamScheme::Eddington,
        )
        .is_err()
    );
    assert!(
        shortwave_two_stream(
            &[tau(0.5)],
            &[dim(0.5)],
            &[dim(0.1)],
            dim(0.2),
            flux(100.0),
            dim(0.0),
            TwoStreamScheme::Eddington,
        )
        .is_err()
    );
    assert!(
        shortwave_two_stream(
            &[tau(0.5)],
            &[dim(0.5)],
            &[dim(0.1)],
            dim(1.2),
            flux(100.0),
            dim(0.5),
            TwoStreamScheme::Eddington,
        )
        .is_err()
    );
    assert!(
        shortwave_two_stream(
            &[tau(0.5)],
            &[dim(0.5)],
            &[dim(-0.1)],
            dim(0.2),
            flux(100.0),
            dim(0.5),
            TwoStreamScheme::DeltaEddington,
        )
        .is_err()
    ); // delta requires g >= 0
}
