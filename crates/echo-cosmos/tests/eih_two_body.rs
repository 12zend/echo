//! EIH（1 次のポストニュートン、`echo_cosmos::ephemeris::eih_accelerations`）の二体の検査（T-0086）。
//!
//! 照合の値は実装と独立：
//! - 相対加速度：Blanchet, Living Rev. Relativ. 17 (2014) 2, 式 (203) の調和座標の二体の 1PN 式
//!   （重心系の相対座標 x = x₁ − x₂、ν = m₁m₂/m²）。
//! - 近日点移動：一般相対論の 6πGM/(c²a(1−e²)) / 周期（質量比によらない）。

use std::f64::consts::{PI, TAU};

use echo_cosmos::ephemeris::SPEED_OF_LIGHT;
use echo_cosmos::ephemeris::eih_accelerations;

fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Blanchet（2014）式 (203)：相対加速度（調和座標、1PN）。`gm1`、`gm2` は GM（m³ s⁻²）。
fn blanchet_relative(gm1: f64, gm2: f64, x: [f64; 3], v: [f64; 3], c: f64) -> [f64; 3] {
    let gm = gm1 + gm2;
    let nu = gm1 * gm2 / (gm * gm);
    let r = norm(x);
    let nn = [x[0] / r, x[1] / r, x[2] / r];
    let vv = dot(v, v);
    let rdot = dot(nn, v);
    let c2 = c * c;
    let a_coef = (-1.5 * rdot * rdot * nu + vv + 3.0 * nu * vv - (gm / r) * (4.0 + 2.0 * nu)) / c2;
    let b_coef = (-4.0 * rdot + 2.0 * rdot * nu) / c2;
    std::array::from_fn(|k| -(gm / (r * r)) * ((1.0 + a_coef) * nn[k] + b_coef * v[k]))
}

/// 重心系の二体の状態（x = x₁ − x₂、v = v₁ − v₂ を与えて、質量比で配分する）。
fn cm_state(gm1: f64, gm2: f64, x: [f64; 3], v: [f64; 3]) -> ([[f64; 3]; 2], [[f64; 3]; 2]) {
    let m = gm1 + gm2;
    let f1 = gm2 / m;
    let f2 = -gm1 / m;
    let pos = [
        std::array::from_fn(|k| f1 * x[k]),
        std::array::from_fn(|k| f2 * x[k]),
    ];
    let vel = [
        std::array::from_fn(|k| f1 * v[k]),
        std::array::from_fn(|k| f2 * v[k]),
    ];
    (pos, vel)
}

#[test]
fn eih_two_body_matches_blanchet_harmonic_relative_acceleration() {
    let c = SPEED_OF_LIGHT;
    // 三組の質量比と状態（SI）。
    let cases = [
        (
            1.0e20,
            1.0e20,
            [1.0e11, 2.0e10, -3.0e10],
            [1.0e4, 3.0e4, -2.0e4],
        ),
        (
            0.3e20,
            1.0e20,
            [-5.0e10, 4.0e10, 1.5e10],
            [-2.0e4, 1.0e4, 4.0e4],
        ),
        (1.3e20, 2.0e17, [3.0e10, 0.0, 5.0e10], [0.0, 4.5e4, 1.0e3]),
    ];
    for (gm1, gm2, x, v) in cases {
        let (pos, vel) = cm_state(gm1, gm2, x, v);
        let acc = eih_accelerations(&pos, &vel, &[gm1, gm2], c);
        let rel_code: [f64; 3] = std::array::from_fn(|k| acc[0][k] - acc[1][k]);
        let rel_bl = blanchet_relative(gm1, gm2, x, v, c);
        // 1PN の部分（Newton の部分との差）と比べる。
        let newton: [f64; 3] = {
            let r = norm(x);
            let gm = gm1 + gm2;
            std::array::from_fn(|k| -(gm / (r * r)) * x[k] / r)
        };
        let diff: [f64; 3] = std::array::from_fn(|k| rel_code[k] - rel_bl[k]);
        let onepn: [f64; 3] = std::array::from_fn(|k| rel_bl[k] - newton[k]);
        let ratio = norm(diff) / norm(onepn);
        eprintln!(
            "m1/m2 = {:.3}: mismatch relative to the 1PN part {ratio:.3e}",
            gm1 / gm2
        );
        assert!(
            ratio < 1e-6,
            "EIH relative acceleration differs from Blanchet's by {ratio}"
        );
    }
}

/// 二体（重心系）の相対軌道の近日点移動（1 周あたり、3 次元の単位ベクトルで測る）。
///
/// `gm1`、`gm2`：GM、`a`、`e`：軌道の長半径と離心率、`orbits`：周回数、`with_eih`：EIH の有無。
fn perihelion_advance_per_orbit(
    gm1: f64,
    gm2: f64,
    a: f64,
    e: f64,
    orbits: usize,
    with_eih: bool,
) -> f64 {
    let m = gm1 + gm2;
    let c = if with_eih {
        SPEED_OF_LIGHT
    } else {
        f64::INFINITY
    };
    // 近日点の状態（傾いた軌道で、2 次元への投影を避けるため z 成分を入れる）。
    let rp = a * (1.0 - e);
    let vp = (m * (1.0 + e) / rp).sqrt();
    let tilt = 20.0_f64.to_radians();
    let x = [rp, 0.0, 0.0];
    let v = [0.0, vp * tilt.cos(), vp * tilt.sin()];
    let (mut pos, mut vel) = cm_state(gm1, gm2, x, v);
    let gm = [gm1, gm2];
    let period = TAU * (a.powi(3) / m).sqrt();
    let steps_per_orbit = 20_000usize;
    let h = period / steps_per_orbit as f64;
    let hvec = cross(x, v);
    let hhat = [
        hvec[0] / norm(hvec),
        hvec[1] / norm(hvec),
        hvec[2] / norm(hvec),
    ];
    let accel = |p: &[[f64; 3]; 2], vv: &[[f64; 3]; 2]| -> [[f64; 3]; 2] {
        let acc = eih_accelerations(p, vv, &gm, c);
        [acc[0], acc[1]]
    };
    let add = |base: &[[f64; 3]; 2], kk: &[[f64; 3]; 2], f: f64| {
        let mut o = *base;
        for i in 0..2 {
            for j in 0..3 {
                o[i][j] += f * kk[i][j];
            }
        }
        o
    };
    let mut peris: Vec<[f64; 3]> = Vec::new();
    let mut prev_rdot = f64::NAN;
    let mut prev_rel = [0.0; 3];
    let n = orbits * steps_per_orbit;
    for step in 0..=n {
        let rel: [f64; 3] = std::array::from_fn(|k| pos[1][k] - pos[0][k]);
        let rv: [f64; 3] = std::array::from_fn(|k| vel[1][k] - vel[0][k]);
        let rn = norm(rel);
        let rdot = dot(rel, rv) / rn;
        if prev_rdot < 0.0 && rdot >= 0.0 {
            let f = prev_rdot / (prev_rdot - rdot);
            let xi: [f64; 3] = std::array::from_fn(|k| prev_rel[k] + f * (rel[k] - prev_rel[k]));
            let xn = norm(xi);
            peris.push([xi[0] / xn, xi[1] / xn, xi[2] / xn]);
        }
        prev_rdot = rdot;
        prev_rel = rel;
        if step == n {
            break;
        }
        let a1 = accel(&pos, &vel);
        let p1 = add(&pos, &vel, 0.5 * h);
        let v1 = add(&vel, &a1, 0.5 * h);
        let a2 = accel(&p1, &v1);
        let p2 = add(&pos, &v1, 0.5 * h);
        let v2 = add(&vel, &a2, 0.5 * h);
        let a3 = accel(&p2, &v2);
        let p3 = add(&pos, &v2, h);
        let v3 = add(&vel, &a3, h);
        let a4 = accel(&p3, &v3);
        for i in 0..2 {
            for j in 0..3 {
                pos[i][j] += h / 6.0 * (vel[i][j] + 2.0 * v1[i][j] + 2.0 * v2[i][j] + v3[i][j]);
                vel[i][j] += h / 6.0 * (a1[i][j] + 2.0 * a2[i][j] + 2.0 * a3[i][j] + a4[i][j]);
            }
        }
    }
    let mut total = 0.0;
    for k in 1..peris.len() {
        let (u, w) = (peris[k - 1], peris[k]);
        let ang = dot(u, w).clamp(-1.0, 1.0).acos();
        let sign = if dot(cross(u, w), hhat) >= 0.0 {
            1.0
        } else {
            -1.0
        };
        total += sign * ang;
    }
    total / (peris.len() - 1) as f64
}

#[test]
fn eih_two_body_perihelion_advance_is_gr_for_comparable_masses() {
    // GR の近日点移動は全質量だけで決まり、質量比によらない。等質量の二体で EIH の質量依存の項を検査する。
    let big = 1.327e20;
    let a = 5.79e10;
    let e = 0.3;
    let gr = 6.0 * PI * big / (SPEED_OF_LIGHT * SPEED_OF_LIGHT * a * (1.0 - e * e));
    for (label, gm1, gm2) in [
        ("equal masses", big / 2.0, big / 2.0),
        ("1:3", big / 4.0, 3.0 * big / 4.0),
    ] {
        let with = perihelion_advance_per_orbit(gm1, gm2, a, e, 8, true);
        let ratio = with / gr;
        eprintln!("{label}: per orbit {with:.5e} rad, GR {gr:.5e} rad, ratio {ratio:.5}");
        assert!(
            (ratio - 1.0).abs() < 0.01,
            "{label}: perihelion advance ratio {ratio}"
        );
        let newton = perihelion_advance_per_orbit(gm1, gm2, a, e, 8, false);
        assert!(
            newton.abs() < 5e-3 * gr,
            "{label}: Newton should not precess ({newton})"
        );
    }
}

/// 三体の 1PN の補正（EIH − Newton）を、別の形の式で計算した値と比べる。
///
/// 照合の値は Moyer (2003), "Formulation for Observed and Computed Values of Deep Space Network Data Types",
/// 式 (4-26) の形（β = γ = 1。天体 j の加速度 a_j を含む形）を mpmath 40 桁で計算したもの。
/// 二体の試験では r_ab = r_bd なので、三体の項 −(7/2c²) Σ_b (GM_b/r_ab) Σ_d (GM_d/r_bd²) n_bd の
/// 距離のべきを取り違えても合ってしまう（2026-12-23 に月の計算で見つかった誤り）。
#[test]
fn eih_three_body_correction_matches_the_moyer_form() {
    use echo_cosmos::ephemeris::n_body_accelerations;
    let gm = [1.3e20, 4e17, 5e18];
    let pos = [
        [0.0, 0.0, 0.0],
        [1.5e11, 2e10, -1e10],
        [1.52e11, 2.1e10, -0.8e10],
    ];
    let vel = [
        [10.0, -20.0, 5.0],
        [-4000.0, 29000.0, 1000.0],
        [-5000.0, 30000.0, -300.0],
    ];
    let expected = [
        [
            -6.576_348_392_604_21e-12,
            -5.656_362_929_154_11e-13,
            7.998_226_039_159_26e-13,
        ],
        [
            -5.146_081_385_721_17e-8,
            -2.571_416_232_659_26e-8,
            -5.173_399_601_826_25e-8,
        ],
        [
            4.813_639_989_660_95e-9,
            2.343_496_040_900_83e-9,
            4.641_226_367_567_66e-9,
        ],
    ];
    let newton = n_body_accelerations(&pos, &vel, &gm, None);
    let eih = eih_accelerations(&pos, &vel, &gm, SPEED_OF_LIGHT);
    for i in 0..3 {
        let diff: [f64; 3] = std::array::from_fn(|k| eih[i][k] - newton[i][k] - expected[i][k]);
        let rel = norm(diff) / norm(expected[i]);
        // 補正は Newton の約 1e-7 倍なので、差し引きの丸めで 1e-9 程度が残る。
        assert!(rel < 1e-8, "body {i}: relative error {rel:e}");
    }
}
