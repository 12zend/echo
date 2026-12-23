//! J2 弾塑性の試験。
//!
//! 期待値は解析解（線形硬化の閉じた式、Voce 型は 1 次元の方程式をニ分法で解いた数値解、
//! 純粋なせん断の降伏 σ_Y0/√3、Prager の移動硬化のバウシンガー効果）による。
//! 材料値はすべて「試験用（現実値ではない）」。
//!
//! Terms: PH-04-002 PH-04-006 PH-04-007 PH-04-029

use echo_continuum::inelastic::SymTensor;
use echo_continuum::inelastic::plasticity::{IsotropicHardening, J2Model, J2State};
use echo_core::units::{Dimensionless, Pressure};

// 試験用の材料値（現実値ではない）。
const E_YOUNG: f64 = 200.0e9; // Pa
const NU: f64 = 0.3;
const SIGMA_Y0: f64 = 250.0e6; // Pa

fn d(x: f64) -> Dimensionless {
    Dimensionless::new(x)
}

fn model(iso: IsotropicHardening, c: f64) -> J2Model {
    J2Model::from_elastic_constants(
        Pressure::new(E_YOUNG),
        d(NU),
        Pressure::new(SIGMA_Y0),
        iso,
        Pressure::new(c),
    )
    .expect("test parameters are physical")
}

fn tensor(m: [[f64; 3]; 3]) -> SymTensor<Dimensionless> {
    SymTensor(std::array::from_fn(|i| std::array::from_fn(|j| d(m[i][j]))))
}

/// Linear isotropic hardening: exact uniaxial curve
/// σ(ε) = (E H ε + E σ_Y0) / (E + H), for ε beyond the yield strain.
#[test]
fn linear_hardening_uniaxial_matches_closed_form() {
    let h = 5.0e9; // Pa, 試験用
    let m = model(
        IsotropicHardening::Linear {
            modulus: Pressure::new(h),
        },
        0.0,
    );
    let mut st = m.initial_state();
    let n = 400;
    let eps_end = 0.02;
    let mut max_err: f64 = 0.0;
    for k in 1..=n {
        let eps = eps_end * k as f64 / n as f64;
        let s = m
            .uniaxial_stress_step(&mut st, d(eps))
            .expect("step")
            .value();
        let analytic = if eps <= SIGMA_Y0 / E_YOUNG {
            E_YOUNG * eps
        } else {
            (E_YOUNG * h * eps + E_YOUNG * SIGMA_Y0) / (E_YOUNG + h)
        };
        max_err = max_err.max((s - analytic).abs());
    }
    assert!(max_err / SIGMA_Y0 < 1e-9, "error {max_err} Pa");
}

/// Voce hardening: σ = E (ε − ε_p) and σ = σ_Y0 + Q (1 − e^{−b ε_p}) are solved for ε_p
/// by bisection (independent of the return map) and compared with the driver.
#[test]
fn voce_hardening_uniaxial_matches_one_dimensional_solution() {
    let q = 150.0e6; // Pa, 試験用
    let b = 20.0; // 試験用
    let m = model(
        IsotropicHardening::Voce {
            saturation_stress: Pressure::new(q),
            rate: d(b),
        },
        0.0,
    );
    let mut st = m.initial_state();
    let n = 300;
    let eps_end = 0.03;
    let mut max_err: f64 = 0.0;
    for k in 1..=n {
        let eps = eps_end * k as f64 / n as f64;
        let s = m
            .uniaxial_stress_step(&mut st, d(eps))
            .expect("step")
            .value();
        // Solve f(ε_p) = E(ε − ε_p) − σ_Y(ε_p) = 0 on [0, ε]; f decreases in ε_p.
        let f = |ep: f64| E_YOUNG * (eps - ep) - (SIGMA_Y0 + q * (1.0 - (-b * ep).exp()));
        // f is decreasing in ε_p, so the plastic root lies in (0, ε) when f(0) > 0.
        let ep = if f(0.0) > 0.0 {
            let (mut a, mut c) = (0.0_f64, eps);
            for _ in 0..200 {
                let mid = 0.5 * (a + c);
                if f(mid) > 0.0 { a = mid } else { c = mid }
            }
            0.5 * (a + c)
        } else {
            0.0
        };
        let analytic = E_YOUNG * (eps - ep);
        max_err = max_err.max((s - analytic).abs());
    }
    assert!(max_err / SIGMA_Y0 < 1e-8, "error {max_err} Pa");
    // Saturation: the final stress approaches σ_Y0 + Q at large plastic strain.
    assert!(st.equivalent_plastic_strain().value() > 0.0);
}

/// Unloading after yield is elastic with slope E, and leaves the residual strain
/// ε_res = ε_max − σ_max / E (the residual of PH-04-002 §2).
#[test]
fn unloading_residual_strain_matches_analytic() {
    let h = 5.0e9;
    let m = model(
        IsotropicHardening::Linear {
            modulus: Pressure::new(h),
        },
        0.0,
    );
    let mut st = m.initial_state();
    let eps_max = 0.01;
    let sigma_max = (E_YOUNG * h * eps_max + E_YOUNG * SIGMA_Y0) / (E_YOUNG + h);
    let _ = m
        .uniaxial_stress_step(&mut st, d(eps_max))
        .expect("loading");
    // Unload in small steps until the axial stress reaches zero.
    let n = 2000;
    let mut last = sigma_max;
    let mut eps_zero = f64::NAN;
    for k in 1..=n {
        let eps = eps_max - (eps_max * 0.8) * k as f64 / n as f64;
        let s = m
            .uniaxial_stress_step(&mut st, d(eps))
            .expect("unloading")
            .value();
        if s <= 0.0 && eps_zero.is_nan() {
            // Linear interpolation of the zero crossing.
            let frac = last / (last - s);
            let eps_prev = eps_max - (eps_max * 0.8) * (k as f64 - 1.0) / n as f64;
            eps_zero = eps_prev + frac * (eps - eps_prev);
        }
        last = s;
    }
    let residual_analytic = eps_max - sigma_max / E_YOUNG;
    assert!(
        (eps_zero - residual_analytic).abs() < 1e-7,
        "residual {eps_zero} vs analytic {residual_analytic}"
    );
    // Plastic strain is kept after unloading.
    assert!(st.equivalent_plastic_strain().value() > 0.0);
}

/// Bauschinger effect with Prager kinematic hardening (H = 0): after forward plastic
/// straining to ē, reverse yielding starts at σ = C ē − σ_Y0 (the compressive yield
/// magnitude is reduced to σ_Y0 − C ē). The uniaxial 1D back stress is C ē.
#[test]
fn bauschinger_reverse_yield_matches_kinematic_analytic() {
    let c = 20.0e9; // Pa, 試験用
    let m = model(IsotropicHardening::None, c);
    let mut st = m.initial_state();
    let eps_max = 0.01;
    let _ = m
        .uniaxial_stress_step(&mut st, d(eps_max))
        .expect("forward");
    let eq0 = st.equivalent_plastic_strain().value();
    assert!(eq0 > 0.0);
    // Uniaxial stress: σ − (3/2) α_11 = σ_Y0 with α_11 = (2/3) C ε̄_p, so the 1D back stress is C ε̄_p.
    let reverse_onset_analytic = c * eq0 - SIGMA_Y0;

    // Bisection on the strain: plasticity starts when ε̄_p increases during the reverse path.
    let plastic_at = |eps: f64| -> bool {
        let mut trial: J2State = st.clone();
        let _ = m.uniaxial_stress_step(&mut trial, d(eps)).expect("trial");
        trial.equivalent_plastic_strain().value() > eq0 + 1e-14
    };
    let (mut a, mut b) = (eps_max, eps_max - 0.02);
    assert!(!plastic_at(a) && plastic_at(b));
    for _ in 0..80 {
        let mid = 0.5 * (a + b);
        if plastic_at(mid) { b = mid } else { a = mid }
    }
    let mut trial = st.clone();
    let s_on = m
        .uniaxial_stress_step(&mut trial, d(a))
        .expect("onset")
        .value();
    assert!(
        (s_on - reverse_onset_analytic).abs() < 1e-6 * SIGMA_Y0,
        "onset {s_on} vs analytic {reverse_onset_analytic}"
    );
    // The magnitude of the compressive yield is reduced relative to σ_Y0.
    assert!(s_on.abs() < SIGMA_Y0);
}

/// Pure shear: the von Mises yield in shear occurs at τ = σ_Y0 / √3, also after a rotation
/// of the strain tensor (invariance). Bisection on the shear strain finds the onset.
#[test]
fn pure_shear_yield_is_sigma_over_sqrt3_and_rotation_invariant() {
    let m = model(IsotropicHardening::None, 0.0);
    let g = m.shear_modulus.value();
    let onset = |rot: &[[f64; 3]; 3]| -> (f64, [[f64; 3]; 3]) {
        let shear_at = |gamma: f64| -> [[f64; 3]; 3] {
            let e = [
                [0.0, 0.5 * gamma, 0.0],
                [0.5 * gamma, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ];
            // ε' = R ε Rᵀ
            let mut out = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    for k in 0..3 {
                        for l in 0..3 {
                            out[i][j] += rot[i][k] * e[k][l] * rot[j][l];
                        }
                    }
                }
            }
            out
        };
        let plastic = |gamma: f64| {
            let mut st = m.initial_state();
            m.step(&mut st, &tensor(shear_at(gamma)))
                .expect("step")
                .plastic
        };
        let (mut a, mut b) = (0.0_f64, 1.0_f64);
        assert!(!plastic(a) && plastic(b));
        for _ in 0..100 {
            let mid = 0.5 * (a + b);
            if plastic(mid) { b = mid } else { a = mid }
        }
        let mut st = m.initial_state();
        let resp = m.step(&mut st, &tensor(shear_at(b))).expect("onset");
        (
            b,
            std::array::from_fn(|i| std::array::from_fn(|j| resp.stress.0[i][j].value())),
        )
    };
    let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let (gamma_xy, s_xy) = onset(&identity);
    let tau_analytic = SIGMA_Y0 / 3.0_f64.sqrt();
    // Shear stress τ_xy = G γ at the onset.
    assert!(
        (g * gamma_xy - tau_analytic).abs() / tau_analytic < 1e-9,
        "tau {} vs {}",
        g * gamma_xy,
        tau_analytic
    );
    // Rotated shear: a rotation of 0.3 rad about z followed by 0.7 rad about x.
    let (c1, s1) = (0.3_f64.cos(), 0.3_f64.sin());
    let (c2, s2) = (0.7_f64.cos(), 0.7_f64.sin());
    let rz = [[c1, -s1, 0.0], [s1, c1, 0.0], [0.0, 0.0, 1.0]];
    let rx = [[1.0, 0.0, 0.0], [0.0, c2, -s2], [0.0, s2, c2]];
    let mut rot = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                rot[i][j] += rx[i][k] * rz[k][j];
            }
        }
    }
    let (gamma_rot, s_rot) = onset(&rot);
    assert!(
        (gamma_rot - gamma_xy).abs() / gamma_xy < 1e-9,
        "rotated onset differs"
    );
    // Von Mises stress of the response at the onset equals σ_Y0 for both orientations.
    let vm = |s: &[[f64; 3]; 3]| {
        let tr = s[0][0] + s[1][1] + s[2][2];
        let mut n2 = 0.0;
        for (i, row) in s.iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                let dv = v - if i == j { tr / 3.0 } else { 0.0 };
                n2 += dv * dv;
            }
        }
        (1.5 * n2).sqrt()
    };
    assert!((vm(&s_xy) - SIGMA_Y0).abs() / SIGMA_Y0 < 1e-8);
    assert!((vm(&s_rot) - SIGMA_Y0).abs() / SIGMA_Y0 < 1e-8);
}

/// Consistent tangent against central finite differences of the return map, at plastic
/// states with kinematic and Voce hardening, for all six symmetric basis directions.
#[test]
fn consistent_tangent_matches_finite_difference() {
    let m = model(
        IsotropicHardening::Voce {
            saturation_stress: Pressure::new(150.0e6),
            rate: d(20.0),
        },
        8.0e9,
    );
    let mut st = m.initial_state();
    // Load into the plastic range along a non-trivial path.
    for k in 1..=40 {
        let t = k as f64 / 40.0;
        let eps = tensor([
            [0.004 * t, 0.002 * t, 0.0],
            [0.002 * t, -0.003 * t, 0.0015 * t],
            [0.0, 0.0015 * t, -0.001 * t],
        ]);
        let _ = m.step(&mut st, &eps).expect("load");
    }
    let base = [
        [0.004 * 1.1, 0.002 * 1.1, 0.0],
        [0.002 * 1.1, -0.003 * 1.1, 0.0015 * 1.1],
        [0.0, 0.0015 * 1.1, -0.001 * 1.1],
    ];
    let resp = m.step(&mut st.clone(), &tensor(base)).expect("probe");
    assert!(resp.plastic, "probe state must be plastic");
    let dirs: [[[f64; 3]; 3]; 6] = [
        [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
    ];
    let h = 1e-8;
    let mut worst: f64 = 0.0;
    let mut scale: f64 = 0.0;
    for e in &dirs {
        let plus: [[f64; 3]; 3] =
            std::array::from_fn(|i| std::array::from_fn(|j| base[i][j] + h * e[i][j]));
        let minus: [[f64; 3]; 3] =
            std::array::from_fn(|i| std::array::from_fn(|j| base[i][j] - h * e[i][j]));
        let sp = m.step(&mut st.clone(), &tensor(plus)).expect("plus").stress;
        let sm = m
            .step(&mut st.clone(), &tensor(minus))
            .expect("minus")
            .stress;
        let fd: [[f64; 3]; 3] = std::array::from_fn(|i| {
            std::array::from_fn(|j| (sp.0[i][j].value() - sm.0[i][j].value()) / (2.0 * h))
        });
        let analytic = resp.tangent.apply(&tensor(*e));
        for (arow, frow) in analytic.0.iter().zip(fd.iter()) {
            for (av, fv) in arow.iter().zip(frow.iter()) {
                let a = av.value();
                worst = worst.max((a - fv).abs());
                scale = scale.max(a.abs());
            }
        }
    }
    assert!(worst / scale < 1e-6, "relative error {}", worst / scale);
}

/// The plastic work per step, σ : Δε_p, is never negative over a cyclic path.
#[test]
fn plastic_dissipation_is_nonnegative_over_cycles() {
    let m = model(
        IsotropicHardening::Linear {
            modulus: Pressure::new(2.0e9),
        },
        10.0e9,
    );
    let mut st: J2State = m.initial_state();
    let amp = 0.01;
    let n = 2000;
    let mut min_work = f64::INFINITY;
    let mut prev_ep = st.plastic_strain().0;
    for _ in 0..3 {
        for k in 0..n {
            let phase = 2.0 * std::f64::consts::PI * (k as f64 + 0.5) / n as f64;
            let eps = amp * phase.sin();
            let resp = m.uniaxial_stress_step(&mut st, d(eps)).expect("cycle");
            let ep = st.plastic_strain().0;
            // Work per unit volume with the axial components: σ11 Δε_p11 (uniaxial stress).
            let work = resp.value() * (ep[0][0].value() - prev_ep[0][0].value());
            min_work = min_work.min(work);
            prev_ep = ep;
        }
    }
    assert!(min_work >= -1e-9, "negative plastic work {min_work}");
}
