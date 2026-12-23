//! 円制限三体問題の試験（PH-18-036、PH-18-037 の T1）。
//!
//! 期待値の出所：
//! - 共線点の位置：力の式（二分法）と、Szebehely の五次多項式（二分法）の二経路の一致。
//! - 小さい μ の極限：Hill 近似 γ ≈ (μ/3)^{1/3}（誤差の次数 μ^{1/3} を見る）。
//! - μ_R：特性方程式の判別式（導出は restricted.rs の doc に書いた）。
//! - 安定性：線形化の固有値（実部 0 か正か）を、非線形の積分で確かめる。
//! - ヤコビ積分：運動の不変量。RK4 の大域誤差の次数（4 次）を見る。
//!
//! 試験用の質量比：μ = 0.01215（地球と月の質量比の概略値。出典の版は要確認）、μ = 0.3（縮退を避けるための一般の値）。

use echo_cosmos::celestial::restricted::{
    CollinearPoint, RestrictedProblem, routh_mass_ratio, triangular_points_linearly_stable,
};

const MU_EARTH_MOON_TRIAL: f64 = 0.01215; // 試験用
const MU_GENERIC_TRIAL: f64 = 0.3; // 試験用

fn max_gradient_norm(p: &RestrictedProblem, pt: [f64; 2]) -> f64 {
    let g = p.gradient(pt[0], pt[1]);
    g[0].hypot(g[1])
}

#[test]
fn collinear_points_from_force_match_quintic_roots() {
    for &mu in &[0.001, MU_EARTH_MOON_TRIAL, 0.1, MU_GENERIC_TRIAL] {
        let p = RestrictedProblem::new(mu).expect("valid mu");
        let lp = p.lagrange_points().expect("points");
        // 力の式の根は実際に釣り合っている。
        for pt in [lp.l1, lp.l2, lp.l3] {
            assert!(max_gradient_norm(&p, pt) < 1e-12, "residual at mu={mu}");
        }
        // 五次多項式の根（距離 γ）から作った位置と一致する。
        let g1 = p
            .collinear_distance_from_quintic(CollinearPoint::L1)
            .unwrap();
        let g2 = p
            .collinear_distance_from_quintic(CollinearPoint::L2)
            .unwrap();
        let g3 = p
            .collinear_distance_from_quintic(CollinearPoint::L3)
            .unwrap();
        assert!((lp.l1[0] - (1.0 - mu - g1)).abs() < 1e-12, "L1 mu={mu}");
        assert!((lp.l2[0] - (1.0 - mu + g2)).abs() < 1e-12, "L2 mu={mu}");
        assert!((lp.l3[0] - (-mu - g3)).abs() < 1e-12, "L3 mu={mu}");
    }
}

#[test]
fn l1_approaches_hill_limit_with_mu_one_third_order() {
    // γ / R_H = 1 − R_H/3 + O(R_H²) で R_H = (μ/3)^{1/3}。
    // 1 − γ/R_H は μ^{1/3} に比例するので、μ を 10⁻⁶ から 10⁻⁸ にすると約 100^{1/3} ≈ 4.64 倍になる。
    let deviation = |mu: f64| {
        let p = RestrictedProblem::new(mu).unwrap();
        let g1 = p
            .collinear_distance_from_quintic(CollinearPoint::L1)
            .unwrap();
        let r_h = (mu / 3.0).cbrt();
        1.0 - g1 / r_h
    };
    let d6 = deviation(1e-6);
    let d8 = deviation(1e-8);
    let ratio = d6 / d8;
    let expected = 100.0_f64.cbrt();
    assert!(
        (ratio / expected - 1.0).abs() < 0.03,
        "order mu^(1/3) violated: ratio {ratio} expected {expected}"
    );
    // 一次の係数 1/3 も確かめる（d ≈ R_H/3）。
    let r_h6 = (1e-6_f64 / 3.0).cbrt();
    assert!((d6 / (r_h6 / 3.0) - 1.0).abs() < 0.02);
}

#[test]
fn triangular_points_are_equilateral_and_stationary() {
    for &mu in &[MU_EARTH_MOON_TRIAL, MU_GENERIC_TRIAL] {
        let p = RestrictedProblem::new(mu).unwrap();
        let lp = p.lagrange_points().unwrap();
        // 主天体（-μ, 0）と (1−μ, 0) からの距離が 1 に等しい。
        for pt in [lp.l4, lp.l5] {
            let d1 = (pt[0] + mu).hypot(pt[1]);
            let d2 = (pt[0] - 1.0 + mu).hypot(pt[1]);
            assert!((d1 - 1.0).abs() < 1e-14 && (d2 - 1.0).abs() < 1e-14);
            assert!(max_gradient_norm(&p, pt) < 1e-14);
        }
        // Ω は L4 と L5 で同じ（y の符号に対して対称）。
        let o4 = p.pseudo_potential(lp.l4[0], lp.l4[1]);
        let o5 = p.pseudo_potential(lp.l5[0], lp.l5[1]);
        assert!((o4 - o5).abs() < 1e-14);
    }
}

#[test]
fn routh_limit_matches_closed_form_and_characteristic_discriminant() {
    let mu_r = routh_mass_ratio();
    assert!((mu_r - 0.0385209).abs() < 1e-7, "mu_R = {mu_r}");
    // 特性方程式の判別式 1 − 27μ(1−μ) が μ_R で 0 になる。
    let disc = 1.0 - 27.0 * mu_r * (1.0 - mu_r);
    assert!(disc.abs() < 1e-14);
    assert!(triangular_points_linearly_stable(0.0385));
    assert!(!triangular_points_linearly_stable(0.0386));
}

#[test]
fn triangular_point_stability_shows_in_nonlinear_orbits() {
    // 線形安定（μ = 0.01）では小さな擾乱が有界にとどまり、不安定（μ = 0.04）では増える。
    let perturbed_distance = |mu: f64| {
        let p = RestrictedProblem::new(mu).unwrap();
        let l4 = p.lagrange_points().unwrap().l4;
        let s0 = [l4[0] + 1e-7, l4[1], 0.0, 0.0];
        let s = p.propagate(s0, 200.0, 20000);
        (s[0] - l4[0]).hypot(s[1] - l4[1])
    };
    let stable = perturbed_distance(0.01);
    let unstable = perturbed_distance(0.04);
    assert!(stable < 1e-5, "stable case grew to {stable}");
    assert!(unstable > 1e-3, "unstable case did not grow: {unstable}");
}

#[test]
fn jacobi_constant_is_conserved_with_fourth_order_convergence() {
    // L4 の近傍から出発する有界な軌道（近接遭遇なし）で、刻みを半分にしながら誤差を見る。
    let p = RestrictedProblem::new(MU_EARTH_MOON_TRIAL).unwrap();
    let l4 = p.lagrange_points().unwrap().l4;
    let s0 = [l4[0] + 0.05, l4[1] + 0.02, 0.1, -0.05];
    let c0 = p.jacobi(s0);
    // 基準解は刻みを十分細かくした積分（16000 歩）。
    let reference = p.propagate(s0, 10.0, 16000);
    // 終端の状態の誤差は、刻みを半分にすると 2⁴ = 16 分の 1 になる（大域 4 次）。
    // 終端の C の誤差は位相に依って振動するので、順序の判定には状態の誤差を使う。
    let err = |steps: usize| {
        let s = p.propagate(s0, 10.0, steps);
        (0..4)
            .map(|k| (s[k] - reference[k]).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let e1 = err(200);
    let e2 = err(400);
    let e3 = err(800);
    assert!(e1 > 1e-10, "step too small to show the error: {e1}");
    assert!((12.0..20.0).contains(&(e1 / e2)), "e1/e2 = {}", e1 / e2);
    assert!((12.0..20.0).contains(&(e2 / e3)), "e2/e3 = {}", e2 / e3);
    // 運動量の保存量としての C は、800 歩で 1e-6 より小さい。
    let s = p.propagate(s0, 10.0, 800);
    assert!(
        (p.jacobi(s) - c0).abs() < 1e-6,
        "Jacobi drift {}",
        p.jacobi(s) - c0
    );
}

#[test]
fn trajectory_from_rest_on_zero_velocity_curve_obeys_jacobi_identity() {
    // L4 の近傍で静止から出発する。ヤコビ積分の恒等式 v² = 2Ω − C が時間を通して成り立つ。
    // 初期の C は静止点の 2Ω で与えるので、軌道は ZVC（v = 0 の曲線）の内側に留まる。
    let p = RestrictedProblem::new(MU_EARTH_MOON_TRIAL).unwrap();
    let l4 = p.lagrange_points().unwrap().l4;
    let start = [l4[0] + 0.03, l4[1] - 0.01];
    let c = 2.0 * p.pseudo_potential(start[0], start[1]);
    let s = p.propagate([start[0], start[1], 0.0, 0.0], 10.0, 4000);
    let v2 = s[2] * s[2] + s[3] * s[3];
    let omega_term = 2.0 * p.pseudo_potential(s[0], s[1]) - c;
    assert!((v2 - omega_term).abs() < 1e-7, "v2 {v2} vs {omega_term}");
    assert!(omega_term > -1e-7);
}

#[test]
fn coriolis_sign_is_checked_by_the_jacobi_test() {
    // 逆符号のコリオリ項では、ヤコビ積分が保存されないことを確かめる（試験の感度の確認）。
    let p = RestrictedProblem::new(MU_EARTH_MOON_TRIAL).unwrap();
    let s0 = [0.3, -0.2, 0.1, 0.4];
    let c0 = p.jacobi(s0);
    let wrong = |_t: f64, s: &[f64; 4]| {
        let g = p.gradient(s[0], s[1]);
        [s[2], s[3], g[0] - 2.0 * s[3], g[1] + 2.0 * s[2]]
    };
    let s = echo_cosmos::celestial::integrator::integrate_rk4(s0, 10.0, 400, &wrong);
    assert!((p.jacobi(s) - c0).abs() > 1e-3);
}
