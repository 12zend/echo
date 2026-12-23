//! N 体の表（`echo_cosmos::ephemeris`）の検証（T-0086）。
//!
//! 照合の値はすべて実装と独立：
//! - 初期値の GM と月・太陽の地心方向：JPL Horizons（DE441）の取得結果（`data/cosmos/`）。
//! - GM の照合：`params/astro/*.toml`（IAU 2015 の公称値、JPL の DE440 の値）。
//! - 朔望月：平均朔望月 29.530589 日（Meeus, Astronomical Algorithms の値）。
//! - 太陽の方向：T-0073 の地球の軌道モデル（`EarthModel`、JPL 近似位置）。
//! - 1PN の検査：水星の近日点移動の一般相対論の値 6πGM/(c² a (1−e²)) / 周期（解析式）。
//!
//! 時刻は J2000.0 TDB からの秒（TDB と TT の差 1.7 ms は無視する）。

use std::f64::consts::{PI, TAU};
use std::sync::OnceLock;

use echo_core::units::{Length, Time};
use echo_cosmos::earth::EarthModel;
use echo_cosmos::eclipse::{OBLIQUITY_J2000_RAD, ecliptic_longitude_latitude};
use echo_cosmos::ephemeris::SPEED_OF_LIGHT;
use echo_cosmos::ephemeris::{
    Body, Ephemeris, ForceModel, InitialState, eih_accelerations, j2000_initial_states,
};

const DAY: f64 = 86_400.0;
const JULIAN_YEAR_DAYS: f64 = 365.25;
const J2000_JD: f64 = 2_451_545.0;

/// 既定の表：元期の 1 年前から 28 年後まで（Newton + J2 + EIH、既定の刻み）。
fn default_ephemeris() -> &'static Ephemeris {
    static E: OnceLock<Ephemeris> = OnceLock::new();
    E.get_or_init(|| {
        let states = j2000_initial_states().expect("initial states");
        Ephemeris::integrate(
            &states,
            Time::new(-JULIAN_YEAR_DAYS * DAY),
            Time::new(28.0 * JULIAN_YEAR_DAYS * DAY),
        )
        .expect("integrate")
    })
}

/// Newton + J2 のみの表（エネルギーの保存の試験用）。
fn newton_j2_ephemeris() -> &'static Ephemeris {
    static E: OnceLock<Ephemeris> = OnceLock::new();
    E.get_or_init(|| {
        let states = j2000_initial_states().expect("initial states");
        Ephemeris::integrate_with_model(
            &states,
            Time::new(-JULIAN_YEAR_DAYS * DAY),
            Time::new(28.0 * JULIAN_YEAR_DAYS * DAY),
            2_160.0,
            20,
            ForceModel::newton_j2(),
        )
        .expect("integrate")
    })
}

fn param_default(text: &str, table: &str) -> f64 {
    let value: toml::Value = toml::from_str(text).expect("toml");
    let mut node = &value;
    for key in table.split('.') {
        node = node
            .get(key)
            .unwrap_or_else(|| panic!("missing key {key} in {table}"));
    }
    node.get("default")
        .and_then(|d| d.as_float())
        .unwrap_or_else(|| panic!("no default for {table}"))
}

fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    norm([a[0] - b[0], a[1] - b[1], a[2] - b[2]])
}

fn angle_rad(a: [f64; 3], b: [f64; 3]) -> f64 {
    let c = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    let cn = norm(c);
    let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    cn.atan2(d)
}

fn jd_tdb_to_t(jd: f64) -> f64 {
    (jd - J2000_JD) * DAY
}

/// 太陽と月の黄経差（月 − 太陽）を [0, 2π) で返す。
fn lambda_difference(e: &Ephemeris, t: f64) -> f64 {
    let s = e.geocentric_si(Body::Sun, Time::new(t)).expect("sun");
    let m = e.geocentric_si(Body::Moon, Time::new(t)).expect("moon");
    let (ls, _) = ecliptic_longitude_latitude(s.map(Length::new));
    let (lm, _) = ecliptic_longitude_latitude(m.map(Length::new));
    (lm - ls).rem_euclid(TAU)
}

/// 黄経差を (−π, π] に写す。新月（差が 0 を通過）で符号が負から正に変わる。
fn signed_lambda_difference(e: &Ephemeris, t: f64) -> f64 {
    let d = lambda_difference(e, t);
    if d > PI { d - TAU } else { d }
}

/// Horizons の地心の状態（ICRF、幾何学的）を、指定した天体（"Sun" または "Moon"）について読む。
/// 各要素は (JD TDB, 位置（m）)。
fn load_horizons(body_name: &str) -> Vec<(f64, [f64; 3])> {
    // 各行：jd_tdb, date, body, target, x, y, z（km）。
    let text = include_str!("../../../data/cosmos/horizons_geocentric_check.csv");
    text.lines()
        .skip(1)
        .filter_map(|line| {
            let cols: Vec<&str> = line.split(',').collect();
            if cols[2] != body_name {
                return None;
            }
            let jd: f64 = cols[0].parse().expect("jd");
            Some((
                jd,
                [
                    cols[4].parse::<f64>().expect("x") * 1.0e3,
                    cols[5].parse::<f64>().expect("y") * 1.0e3,
                    cols[6].parse::<f64>().expect("z") * 1.0e3,
                ],
            ))
        })
        .collect()
}

#[test]
fn initial_gm_agrees_with_params() {
    let states = j2000_initial_states().expect("states");
    let sun_params = param_default(
        include_str!("../../../params/astro/sun.toml"),
        "astro.sun.gm",
    );
    let earth_params = param_default(
        include_str!("../../../params/astro/earth.toml"),
        "astro.earth.gm",
    );
    let moon_params = param_default(
        include_str!("../../../params/astro/moon.toml"),
        "astro.moon.gm",
    );
    let get = |b: Body| {
        states
            .iter()
            .find(|s: &&InitialState| s.body == b)
            .expect("body")
            .gm
            .m3_per_s2()
    };
    // 相対差を報告する。DE441（Horizons）と DE440（params）の違いを含む。
    for (name, params, horizons, tol) in [
        ("sun", sun_params, get(Body::Sun), 1e-9),
        ("earth", earth_params, get(Body::Earth), 1e-9),
        ("moon", moon_params, get(Body::Moon), 1e-7),
    ] {
        let rel = (horizons - params).abs() / params;
        eprintln!("GM {name}: params {params:e}, horizons {horizons:e}, rel {rel:e}");
        assert!(rel < tol, "{name}: rel {rel} >= {tol}");
    }
}

#[test]
fn geocentric_moon_and_sun_agree_with_horizons_at_13_epochs() {
    let e = default_ephemeris();
    let moon_rows = load_horizons("Moon");
    let sun_rows = load_horizons("Sun");
    assert!(moon_rows.len() >= 10, "need 10 or more epochs");
    assert_eq!(moon_rows.len(), sun_rows.len());
    eprintln!("epoch(JD TDB)  moon_dir_err_deg  moon_dist_km  sun_dir_err_deg");
    let mut worst_moon: f64 = 0.0;
    let mut worst_km: f64 = 0.0;
    let mut worst_sun: f64 = 0.0;
    for ((jd, horizons_moon), (jd_sun, horizons_sun)) in moon_rows.iter().zip(sun_rows.iter()) {
        assert_eq!(jd, jd_sun, "epochs must match");
        let t = Time::new(jd_tdb_to_t(*jd));
        let ours_moon = e.geocentric_si(Body::Moon, t).expect("moon");
        let ours_sun = e.geocentric_si(Body::Sun, t).expect("sun");
        let dm = angle_rad(ours_moon, *horizons_moon).to_degrees();
        let dk = dist(ours_moon, *horizons_moon) / 1.0e3;
        let ds = angle_rad(ours_sun, *horizons_sun).to_degrees();
        eprintln!("{jd:.3}  {dm:.6}  {dk:.3}  {ds:.6}");
        worst_moon = worst_moon.max(dm);
        worst_km = worst_km.max(dk);
        worst_sun = worst_sun.max(ds);
    }
    eprintln!(
        "worst moon direction error {worst_moon} deg, worst sun direction error {worst_sun} deg"
    );
    // 26 年で 20.5 km（2026-12-23 の実測）。EIH の三体の項を誤ると 94 km になる。
    assert!(worst_km < 30.0, "moon position error {worst_km} km");
    assert!(
        worst_moon < 0.05,
        "moon direction error {worst_moon} deg >= 0.05"
    );
    assert!(
        worst_sun < 0.01,
        "sun direction error {worst_sun} deg >= 0.01"
    );
}

#[test]
fn energy_and_angular_momentum_are_conserved_newton_j2() {
    // 1PN の項を入れると Newton のエネルギーは保存しないので、Newton + J2 の設定で検査する。
    let e = newton_j2_ephemeris();
    let (e0, l0) = e
        .energy_and_angular_momentum(Time::new(0.0))
        .expect("state");
    let l0n = norm(l0);
    let mut worst_e: f64 = 0.0;
    let mut worst_l: f64 = 0.0;
    let mut t = -JULIAN_YEAR_DAYS * DAY;
    while t <= 27.0 * JULIAN_YEAR_DAYS * DAY {
        let (en, ln) = e.energy_and_angular_momentum(Time::new(t)).expect("state");
        worst_e = worst_e.max(((en - e0) / e0).abs());
        worst_l = worst_l.max(dist(ln, l0) / l0n);
        t += JULIAN_YEAR_DAYS * DAY;
    }
    eprintln!("Newton + J2: relative energy error (max over 28 yr): {worst_e:e}");
    eprintln!("Newton + J2: relative angular momentum error: {worst_l:e}");
    assert!(worst_e < 1e-8, "energy drift {worst_e}");
    assert!(worst_l < 1e-9, "angular momentum drift {worst_l}");
}

#[test]
fn halving_the_step_changes_the_moon_by_less_than_1_km_in_26_years() {
    // 既定の力（Newton + J2 + EIH）で、既定の刻み（0.025 日）と半分（0.0125 日）の月の位置の差を
    // 元期から 1〜26 年の各年で比べる。
    let states = j2000_initial_states().expect("states");
    let build = |step_s: f64, stride: usize| {
        Ephemeris::integrate_with_model(
            &states,
            Time::new(0.0),
            Time::new(27.0 * JULIAN_YEAR_DAYS * DAY),
            step_s,
            stride,
            ForceModel::default(),
        )
        .expect("integrate")
    };
    let coarse = build(2_160.0, 20); // 0.025 日、節点 0.5 日
    let fine = build(1_080.0, 40); // 0.0125 日、節点 0.5 日
    let mut worst: f64 = 0.0;
    let mut last = 0.0;
    for year in 1..=26 {
        let t = Time::new(year as f64 * JULIAN_YEAR_DAYS * DAY);
        let a = coarse
            .position(Body::Moon, t)
            .expect("moon")
            .map(|x| x.value());
        let b = fine
            .position(Body::Moon, t)
            .expect("moon")
            .map(|x| x.value());
        let d = dist(a, b);
        worst = worst.max(d);
        last = d;
    }
    eprintln!(
        "moon position change on halving the step: 26 yr {last:.4} m, worst over 1-26 yr {worst:.4} m"
    );
    assert!(worst < 1000.0, "step change {worst} m >= 1 km");
}

/// 太陽と水星の二体（EIH の 1PN）について、近日点移動を解析式と比べる。
///
/// 近日点の方向は三次元の単位ベクトルで測り、連続する近日点の間の角（符号は軌道面の法線で定める）を足す。
/// x-y 平面への投影の角で測ると、傾いた軌道（水星は約 7°）で約 9% の見かけの誤差が出るため採らない。
#[test]
fn mercury_perihelion_advance_matches_gr_with_eih() {
    let states = j2000_initial_states().expect("states");
    let sun = states.iter().find(|s| s.body == Body::Sun).expect("sun");
    let mer = states
        .iter()
        .find(|s| s.body == Body::Mercury)
        .expect("mercury");
    let gm_s = sun.gm.m3_per_s2();
    let gm_m = mer.gm.m3_per_s2();
    let big_gm = gm_s + gm_m;
    let rel_r: [f64; 3] =
        std::array::from_fn(|k| mer.position[k].value() - sun.position[k].value());
    let rel_v: [f64; 3] =
        std::array::from_fn(|k| mer.velocity[k].value() - sun.velocity[k].value());
    // 二体の重心系の位置と速度（質量比による）。
    let ms = gm_s / big_gm;
    let mm = gm_m / big_gm;
    let mut pos = [[0.0; 3]; 2];
    let mut vel = [[0.0; 3]; 2];
    for k in 0..3 {
        pos[0][k] = -mm * rel_r[k];
        pos[1][k] = ms * rel_r[k];
        vel[0][k] = -mm * rel_v[k];
        vel[1][k] = ms * rel_v[k];
    }
    let gm = [gm_s, gm_m];
    // 軌道の要素（a, e）。
    let r = norm(rel_r);
    let v2 = rel_v[0] * rel_v[0] + rel_v[1] * rel_v[1] + rel_v[2] * rel_v[2];
    let energy = 0.5 * v2 - big_gm / r;
    let a = -big_gm / (2.0 * energy);
    let h = [
        rel_r[1] * rel_v[2] - rel_r[2] * rel_v[1],
        rel_r[2] * rel_v[0] - rel_r[0] * rel_v[2],
        rel_r[0] * rel_v[1] - rel_r[1] * rel_v[0],
    ];
    let hn = norm(h);
    let e_mag = (1.0 + 2.0 * energy * hn * hn / (big_gm * big_gm)).sqrt();
    let period = TAU * (a.powi(3) / big_gm).sqrt();
    let c = SPEED_OF_LIGHT;
    let gr_per_orbit = 6.0 * PI * big_gm / (c * c * a * (1.0 - e_mag * e_mag));
    eprintln!(
        "a = {a:.6e} m, e = {e_mag:.6}, period = {:.3} d",
        period / DAY
    );
    let hhat = [h[0] / hn, h[1] / hn, h[2] / hn];

    // RK4（二体の検査用、既定とは独立の積分器）で、近日点の通過ごとに単位ベクトルを記録する。
    let run = |with_eih: bool, orbits: usize| -> f64 {
        let steps_per_orbit = 20_000usize;
        let h_step = period / steps_per_orbit as f64;
        let n = orbits * steps_per_orbit;
        let accel = |p: &[[f64; 3]; 2], v: &[[f64; 3]; 2]| -> [[f64; 3]; 2] {
            let cc = if with_eih { c } else { f64::INFINITY };
            let acc = eih_accelerations(p, v, &gm, cc);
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
        let mut p = pos;
        let mut v = vel;
        let mut prev_rdot = f64::NAN;
        let mut prev_rel = [0.0; 3];
        let mut peris: Vec<[f64; 3]> = Vec::new();
        for step in 0..=n {
            let rel: [f64; 3] = std::array::from_fn(|k| p[1][k] - p[0][k]);
            let rv: [f64; 3] = std::array::from_fn(|k| v[1][k] - v[0][k]);
            let rn = norm(rel);
            let rdot = (rel[0] * rv[0] + rel[1] * rv[1] + rel[2] * rv[2]) / rn;
            if prev_rdot < 0.0 && rdot >= 0.0 {
                // 近日点付近の線形補間で位置を求め、単位ベクトルを記録する。
                let f = prev_rdot / (prev_rdot - rdot);
                let x: [f64; 3] = std::array::from_fn(|k| prev_rel[k] + f * (rel[k] - prev_rel[k]));
                let xn = norm(x);
                peris.push([x[0] / xn, x[1] / xn, x[2] / xn]);
            }
            prev_rdot = rdot;
            prev_rel = rel;
            if step == n {
                break;
            }
            // RK4
            let a1 = accel(&p, &v);
            let p1 = add(&p, &v, 0.5 * h_step);
            let v1 = add(&v, &a1, 0.5 * h_step);
            let a2 = accel(&p1, &v1);
            let p2 = add(&p, &v1, 0.5 * h_step);
            let v2b = add(&v, &a2, 0.5 * h_step);
            let a3 = accel(&p2, &v2b);
            let p3 = add(&p, &v2b, h_step);
            let v3 = add(&v, &a3, h_step);
            let a4 = accel(&p3, &v3);
            for i in 0..2 {
                for j in 0..3 {
                    p[i][j] +=
                        h_step / 6.0 * (v[i][j] + 2.0 * v1[i][j] + 2.0 * v2b[i][j] + v3[i][j]);
                    v[i][j] +=
                        h_step / 6.0 * (a1[i][j] + 2.0 * a2[i][j] + 2.0 * a3[i][j] + a4[i][j]);
                }
            }
        }
        // 連続する近日点の間の角を、軌道面の法線の向きに正の符号で足す。
        let mut total = 0.0;
        for k in 1..peris.len() {
            let (u, w) = (peris[k - 1], peris[k]);
            let ang = dot3(u, w).clamp(-1.0, 1.0).acos();
            let cr = cross3(u, w);
            let sign = if dot3(cr, hhat) >= 0.0 { 1.0 } else { -1.0 };
            total += sign * ang;
        }
        total / (peris.len() - 1) as f64
    };
    let orbits = 10;
    let per_orbit_eih = run(true, orbits);
    let per_orbit_newton = run(false, orbits);
    eprintln!(
        "per orbit: Newton {per_orbit_newton:.3e} rad, EIH {per_orbit_eih:.6e} rad, GR {gr_per_orbit:.6e} rad"
    );
    let ratio = per_orbit_eih / gr_per_orbit;
    eprintln!("ratio measured/analytic = {ratio:.6}");
    // Newton の制御では近日点は動かない。残りは積分の打ち切りと近日点の補間の誤差（GR の約 0.1%）。
    assert!(
        per_orbit_newton.abs() < 5e-3 * gr_per_orbit,
        "Newton should not precess"
    );
    assert!(
        (ratio - 1.0).abs() < 0.01,
        "perihelion advance ratio {ratio}"
    );
    let _ = period;
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[test]
fn convergence_with_step_size_is_fourth_order() {
    let states = j2000_initial_states().expect("states");
    // 節点の間隔は 0.4 日に固定し、歩の大きさだけを変える（Newton + J2 + EIH）。
    let build = |step_days: f64, stride: usize| {
        Ephemeris::integrate_with_model(
            &states,
            Time::new(0.0),
            Time::new(27.0 * JULIAN_YEAR_DAYS * DAY),
            step_days * DAY,
            stride,
            ForceModel::default(),
        )
        .expect("integrate")
    };
    // 節点（0.4 日の整数倍）上の時刻で比べる。歩の大きさは 0.2、0.1、0.05 日（漸近域に入れるため細かく取る）。
    let t_check = Time::new(9_496.4 * DAY);
    let e02 = build(0.2, 2);
    let e01 = build(0.1, 4);
    let e005 = build(0.05, 8);
    let p = |e: &Ephemeris| {
        let (pos, _) = e.state(Body::Moon, t_check).expect("state");
        pos.map(|x| x.value())
    };
    let (p02, p01, p005) = (p(&e02), p(&e01), p(&e005));
    let d_coarse = dist(p02, p01);
    let d_fine = dist(p01, p005);
    let ratio = d_coarse / d_fine;
    eprintln!("moon position difference, step 0.2 vs 0.1 d: {d_coarse:.3e} m");
    eprintln!("moon position difference, step 0.1 vs 0.05 d: {d_fine:.3e} m");
    eprintln!("ratio {ratio:.2} (4th order expects 16)");
    // 有効な次数は 3.5〜5.5（比 11〜45）の範囲に入ることを確かめる（RK4 の理論値は 4、比 16）。
    assert!(
        ratio > 11.0 && ratio < 45.0,
        "order check failed, ratio {ratio}"
    );
}

#[test]
fn synodic_month_mean_over_26_years() {
    let e = default_ephemeris();
    let t0 = jd_tdb_to_t(2_451_910.5); // 2001-01-01
    let t1 = jd_tdb_to_t(2_461_395.5); // 2026-12-21
    // 黄経差が 0 を負から正へ通過する時刻（合）を、0.5 日刻みの符号変化から二分法で求める。
    let mut conj = Vec::new();
    let mut t = t0;
    let mut prev = signed_lambda_difference(e, t);
    while t < t1 {
        let next_t = t + 0.5 * DAY;
        let next = signed_lambda_difference(e, next_t);
        if prev < 0.0 && next >= 0.0 && (next - prev).abs() < PI {
            let (mut lo, mut hi) = (t, next_t);
            for _ in 0..60 {
                let mid = 0.5 * (lo + hi);
                if signed_lambda_difference(e, mid) < 0.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            conj.push(0.5 * (lo + hi));
        }
        prev = next;
        t = next_t;
    }
    assert!(conj.len() >= 300, "too few conjunctions: {}", conj.len());
    let n = conj.len() - 1;
    let mean_days = (conj[n] - conj[0]) / DAY / n as f64;
    let reference = 29.530_588_861; // Meeus, Astronomical Algorithms, 平均朔望月（日）
    eprintln!(
        "conjunctions: {}, mean synodic month (endpoints) {mean_days:.8} d",
        conj.len()
    );
    // 最小二乗の傾き（周期項の残りが入る。参考値）。
    let k: Vec<f64> = (0..=n).map(|i| i as f64).collect();
    let y: Vec<f64> = conj.iter().map(|t| t / DAY).collect();
    let km = k.iter().sum::<f64>() / k.len() as f64;
    let ym = y.iter().sum::<f64>() / y.len() as f64;
    let slope = k
        .iter()
        .zip(&y)
        .map(|(a, b)| (a - km) * (b - ym))
        .sum::<f64>()
        / k.iter().map(|a| (a - km) * (a - km)).sum::<f64>();
    eprintln!("least-squares slope {slope:.8} d (reference, not the criterion)");
    // 周期項の残りを消すため、223 朔望月（サロス周期、約 6585.3 日。239 近点月 ≈ 6585.5 日）の窓で平均する。
    let window = 223;
    let est: Vec<f64> = (0..conj.len() - window)
        .map(|i| (conj[i + window] - conj[i]) / DAY / window as f64)
        .collect();
    let window_mean = est.iter().sum::<f64>() / est.len() as f64;
    let window_diff = (window_mean - reference).abs();
    eprintln!("saros-window (223) mean {window_mean:.8} d, diff {window_diff:.2e} d");
    assert!(
        window_diff < 1e-4,
        "synodic month differs by {window_diff} d"
    );
}

#[test]
fn sun_direction_agrees_with_t0073_earth_model() {
    let e = default_ephemeris();
    let model = EarthModel::new().expect("earth model");
    eprintln!("epoch (JD TDB)  dlon_arcsec  dlat_arcsec");
    let mut worst: f64 = 0.0;
    for jd in [
        2_451_910.5,
        2_455_013.5,
        2_458_243.5,
        2_461_119.5,
        2_461_395.5,
    ] {
        let t = jd_tdb_to_t(jd);
        let (emb, _) = model.heliocentric_state_si(Time::new(t)).expect("emb");
        // T-0073 の値は黄道 J2000 の座標（地球・月重心の日心位置）。太陽の地心方向はその逆向き。
        let sun_model = [-emb[0], -emb[1], -emb[2]];
        let lm = sun_model[1].atan2(sun_model[0]).rem_euclid(TAU);
        let bm = sun_model[2].atan2((sun_model[0].powi(2) + sun_model[1].powi(2)).sqrt());
        let ours = e.geocentric_si(Body::Sun, Time::new(t)).expect("sun");
        let (lo, bo) = ecliptic_longitude_latitude(ours.map(Length::new));
        let dlon = wrap(lo - lm).to_degrees() * 3600.0;
        let dlat = (bo - bm).to_degrees() * 3600.0;
        eprintln!("{jd:.1}  {dlon:.2}  {dlat:.2}");
        worst = worst.max(dlon.abs()).max(dlat.abs());
    }
    eprintln!("obliquity check: {OBLIQUITY_J2000_RAD}");
    eprintln!("worst difference vs T-0073 model {worst:.2} arcsec");
    // 地球・月重心と地球中心の差（約 4670 km、太陽方向で約 0.0018°）と JPL 近似の名目 20″ の範囲。
    assert!(worst < 60.0, "sun direction differs by {worst} arcsec");
}

fn wrap(a: f64) -> f64 {
    let x = a.rem_euclid(TAU);
    if x > PI { x - TAU } else { x }
}

#[test]
fn obliquity_constant_agrees_with_params() {
    let p = param_default(
        include_str!("../../../params/astro/earth.toml"),
        "astro.earth.obliquity",
    );
    assert!(
        (p - OBLIQUITY_J2000_RAD).abs() < 1e-15,
        "{p} vs {OBLIQUITY_J2000_RAD}"
    );
}

#[test]
fn earth_radius_constant_matches_params() {
    let p = param_default(
        include_str!("../../../params/astro/earth.toml"),
        "astro.earth.equatorial_radius",
    );
    assert!(
        (p - echo_cosmos::ephemeris::EARTH_EQUATORIAL_RADIUS_M).abs() < 1e-6,
        "{p}"
    );
}

#[test]
fn state_outside_range_is_an_error() {
    let e = default_ephemeris();
    assert!(
        e.state(Body::Moon, Time::new(40.0 * JULIAN_YEAR_DAYS * DAY))
            .is_err()
    );
}
