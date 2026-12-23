//! 弾塑性の梁（繊維モデル）の試験：モーメント・曲率と除荷後の残留応力。
//!
//! 期待値は弾完全塑性の長方形断面の解析解（M(κ) = (3/2) M_y − (1/2) M_y (κ_y/κ)²）、
//! 弾性の剛性 E I、残留応力の解析式（除荷が弾性で、逆降伏しない場合）、力と
//! モーメントの釣り合い。材料値はすべて「試験用（現実値ではない）」。
//!
//! Terms: PH-04-002 PH-04-029

use echo_continuum::inelastic::beam::FiberBeam;
use echo_continuum::inelastic::plasticity::{IsotropicHardening, J2Model};
use echo_core::units::{Dimensionless, InverseLength, Length, Pressure};

// 試験用の材料値（現実値ではない）。
const E_YOUNG: f64 = 200.0e9; // Pa
const NU: f64 = 0.3;
const SIGMA_Y0: f64 = 250.0e6; // Pa
const B: f64 = 0.02; // m
const H: f64 = 0.04; // m

fn beam(n: usize) -> FiberBeam {
    let m = J2Model::from_elastic_constants(
        Pressure::new(E_YOUNG),
        Dimensionless::new(NU),
        Pressure::new(SIGMA_Y0),
        IsotropicHardening::None,
        Pressure::new(0.0),
    )
    .expect("valid");
    FiberBeam::new(Length::new(B), Length::new(H), n, m).expect("valid")
}

/// Analytic moment of the elastic-perfectly plastic rectangle at curvature κ.
fn moment_analytic(kappa: f64) -> f64 {
    let my = SIGMA_Y0 * B * H * H / 6.0;
    let ky = 2.0 * SIGMA_Y0 / (E_YOUNG * H);
    if kappa <= ky {
        E_YOUNG * B * H.powi(3) / 12.0 * kappa
    } else {
        1.5 * my - 0.5 * my * (ky / kappa).powi(2)
    }
}

/// Moment at curvature κ from a fresh (virgin) beam.
fn moment_at(n: usize, kappa: f64) -> f64 {
    let b = beam(n);
    let mut st = b.initial_states();
    b.apply_curvature(&mut st, InverseLength::new(kappa))
        .expect("bending")
        .value()
}

/// Elastic stiffness: M = E I κ, with the continuous I = b h³ / 12.
/// The midpoint fiber rule has error O(1/n²); the error must shrink accordingly.
#[test]
fn elastic_stiffness_converges_as_inverse_square_of_fiber_count() {
    let ky = 2.0 * SIGMA_Y0 / (E_YOUNG * H);
    let kappa = 0.5 * ky;
    let exact = moment_analytic(kappa);
    let e = |n: usize| ((moment_at(n, kappa) - exact) / exact).abs();
    let (e1, e2, e3) = (e(25), e(50), e(100));
    let order = (e1 / e2).log2();
    println!("elastic relative errors n=25,50,100: {e1:.3e} {e2:.3e} {e3:.3e}, order {order:.3}");
    assert!(e3 < 1e-3, "error {e3}");
    assert!((order - 2.0).abs() < 0.3, "order {order}");
}

/// Full moment-curvature curve beyond first yield. The error with respect to the analytic
/// expression decreases with the number of fibers.
#[test]
fn moment_curvature_matches_elastic_perfectly_plastic_solution() {
    let ky = 2.0 * SIGMA_Y0 / (E_YOUNG * H);
    let my = SIGMA_Y0 * B * H * H / 6.0;
    for &ratio in &[1.0, 1.5, 3.0, 10.0] {
        let kappa = ratio * ky;
        let exact = moment_analytic(kappa);
        let num = moment_at(200, kappa);
        let rel = (num - exact).abs() / my;
        assert!(
            rel < 2e-3,
            "ratio {ratio}: M {num} vs {exact} (relative to M_y {rel})"
        );
    }
    // Yield moment and the full-plastic limit.
    let m_yield = moment_at(200, ky);
    assert!((m_yield - my).abs() / my < 2e-3, "M_y {m_yield} vs {my}");
    let m_full = moment_at(200, 200.0 * ky);
    assert!(
        (m_full / my - 1.5).abs() < 2e-2,
        "M_p / M_y = {}",
        m_full / my
    );
}

/// Residual stress after unloading from κ_max = 1.5 κ_y to zero bending moment.
///
/// The unloading is elastic (the outer fibers unload by 2·1.5σ_Y0 at most, which does not
/// reverse-yield), so it is a uniform curvature change Δκ = κ_r − κ_max with
/// κ_r = κ_max − M(κ_max) / (E I). The residual stress is
/// σ_res(y) = clamp(E κ_max y, −σ_Y0, σ_Y0) + E (κ_r − κ_max) y, and the residual must be
/// self-equilibrated: zero net force and zero net moment.
///
/// Terms: PH-04-029
#[test]
fn residual_stress_matches_analytic_and_is_self_equilibrated() {
    let n = 200;
    let ky = 2.0 * SIGMA_Y0 / (E_YOUNG * H);
    let kappa_max = 1.5 * ky;
    let b = beam(n);
    let mut st = b.initial_states();
    let m_load = b
        .apply_curvature(&mut st, InverseLength::new(kappa_max))
        .expect("load")
        .value();
    assert!(m_load > 0.0);

    // Affine in κ during elastic unloading: M(κ_r) = 0 gives κ_r.
    let mut probe = st.clone();
    let m_zero_curvature = b
        .apply_curvature(&mut probe, InverseLength::new(0.0))
        .expect("probe")
        .value();
    let kappa_r = kappa_max + m_load * kappa_max / (m_zero_curvature - m_load);
    let kappa_r_analytic =
        kappa_max - moment_analytic(kappa_max) / (E_YOUNG * B * H.powi(3) / 12.0);
    assert!(
        ((kappa_r - kappa_r_analytic) / kappa_max).abs() < 2e-3,
        "residual curvature {kappa_r} vs analytic {kappa_r_analytic}"
    );

    let m_after = b
        .apply_curvature(&mut st, InverseLength::new(kappa_r))
        .expect("unload")
        .value();
    assert!(
        m_after.abs() < 1e-9 * m_load,
        "moment after unloading {m_after}"
    );

    let residual = b.fiber_stresses(&st);
    let da = B * H / n as f64;
    let mut worst: f64 = 0.0;
    for (i, sig) in residual.iter().enumerate() {
        let y = b.position(i).value();
        let loaded = (E_YOUNG * kappa_max * y).clamp(-SIGMA_Y0, SIGMA_Y0);
        let analytic = loaded + E_YOUNG * (kappa_r - kappa_max) * y;
        worst = worst.max((sig.value() - analytic).abs());
    }
    assert!(worst < 1e-6 * SIGMA_Y0, "residual profile error {worst} Pa");

    let force: f64 = residual.iter().map(|s| s.value() * da).sum();
    let moment: f64 = residual
        .iter()
        .enumerate()
        .map(|(i, s)| s.value() * b.position(i).value() * da)
        .sum();
    assert!(force.abs() < 1e-9 * SIGMA_Y0 * B * H, "net force {force}");
    assert!(
        moment.abs() < 1e-9 * SIGMA_Y0 * B * H * H,
        "net moment {moment}"
    );
    // Outer fiber, continuum value: σ_Y0 − (M(κ_max) / I)(h/2) = σ_Y0 − 6 M / (b h²).
    // For κ_max = 1.5 κ_y this is σ_Y0 (1 − 1.2778) ≈ −0.278 σ_Y0 (not −σ_Y0/2, which holds
    // only for the full plastic moment). The discrete value differs by O(1/n).
    let top = residual.last().map(|s| s.value()).unwrap_or(f64::NAN);
    let top_analytic = SIGMA_Y0 - 6.0 * moment_analytic(kappa_max) / (B * H * H);
    assert!(
        (top - top_analytic).abs() < 2e-2 * SIGMA_Y0,
        "top residual {top} vs analytic {top_analytic}"
    );
}
