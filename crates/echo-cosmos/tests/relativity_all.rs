//! 相対論・重力の受け入れ条件の検査（T-0218）。
//!
//! 期待値は解析解（Schwarzschild の弱場展開、解析的な軌道半径、EdS/de Sitter の距離）、
//! 公表値（太陽縁の偏向 1.751″、水星の近日点移動 42.98″/世紀、GPS の時計差約 38.5 μs/日、
//! GP-B の歳差約 40.8 mas/yr）、または独立な数値解（別の式形の数値積分・二分法）を使う。
//! 一部の文献値は本文を開いていないため、コメントに「未確認」と明記する。
//!
//! Terms: PH-18-005, PH-18-006, PH-18-008, PH-18-009, PH-18-010, PH-18-011, PH-18-012,
//! PH-18-021, PH-18-047

use std::f64::consts::{PI, TAU};

use echo_core::units::{AngularMomentum, Frequency, Length, Time, Velocity};
use echo_cosmos::GravitationalParameter;
use echo_cosmos::relativity::RelativityError;
use echo_cosmos::relativity::cosmology::{FlatCosmology, MPC_IN_METERS, h0_from_km_s_mpc};
use echo_cosmos::relativity::gravity::{
    circular_orbit_clock_rate, gravitational_radius, gravitational_redshift,
    gravitational_redshift_weak, schiff_gyroscope_precession, schiff_polar_orbit_average,
    schwarzschild_radius, static_clock_rate, weak_field_clock_rate,
};
use echo_cosmos::relativity::kerr::{
    KerrBlackHole, KerrGeodesicState, kerr_frame_dragging_omega, kerr_integrate,
    kerr_inverse_metric, kerr_isco_radius_norm, kerr_metric, kerr_photon_orbit_radius_norm,
    kerr_step,
};
use echo_cosmos::relativity::lensing::{
    PointLensImages, einstein_radius, lens_equation, magnification_pair, point_lens_images,
    point_lens_total_magnification,
};
use echo_cosmos::relativity::lorentz::{
    SpacetimeEvent, SpecificIntensity, aberrate_direction, doppler_factor,
    doppler_redshift_from_source, gamma, length_contraction, lorentz_boost, time_dilation_rate,
    transform_frequency, transform_photon, transform_specific_intensity,
};
use echo_cosmos::relativity::schwarzschild::{
    DeflectionOutcome, GeodesicOptions, NullRayOutcome, apsidal_precession_per_orbit,
    critical_impact_parameter, null_deflection_from_infinity, photon_sphere_radius,
    shadow_impact_parameter, timelike_precession_per_orbit, trace_null_ray,
    weak_field_deflection_angle, weak_field_deflection_second_order,
};

const C: f64 = 299_792_458.0;
const G: f64 = 6.674_30e-11;
const SUN_GM: f64 = 1.327_124_4e20;
const SUN_RADIUS: f64 = 6.957e8;
const ARCSEC_PER_RAD: f64 = 206_264.806_247_096_36;
const MAS_PER_RAD: f64 = ARCSEC_PER_RAD * 1000.0;
const SECONDS_PER_YEAR: f64 = 365.25 * 86_400.0;

fn velocity(v: f64) -> Velocity {
    Velocity::new(v)
}

fn vec3_velocity(v: [f64; 3]) -> [Velocity; 3] {
    [
        Velocity::new(v[0]),
        Velocity::new(v[1]),
        Velocity::new(v[2]),
    ]
}

fn vec3_length(v: [f64; 3]) -> [Length; 3] {
    [Length::new(v[0]), Length::new(v[1]), Length::new(v[2])]
}

fn norm3(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

// ---------------------------------------------------------------------------
// 特殊相対論（PH-18-008, 009, 010, 011）
// ---------------------------------------------------------------------------

#[test]
fn lorentz_boost_inverse_and_interval_invariance() {
    let boost = vec3_velocity([0.3 * C, -0.4 * C, 0.2 * C]);
    let inverse = vec3_velocity([-0.3 * C, 0.4 * C, -0.2 * C]);
    let origin = SpacetimeEvent {
        time: Time::new(0.0),
        position: vec3_length([0.0, 0.0, 0.0]),
    };
    let event = SpacetimeEvent {
        time: Time::new(1.0e-3),
        position: vec3_length([2.0e5, -1.0e5, 5.0e4]),
    };
    let boosted = lorentz_boost(event, boost, velocity(C)).expect("boost");
    let back = lorentz_boost(boosted, inverse, velocity(C)).expect("inverse boost");
    assert!(
        (back.time.value() - event.time.value()).abs() < 1e-15,
        "time round trip {}",
        back.time.value()
    );
    for i in 0..3 {
        let diff = (back.position[i].value() - event.position[i].value()).abs();
        assert!(diff < 1e-8, "position[{i}] round trip diff {diff}");
    }

    let interval = |e: &SpacetimeEvent| {
        let dt = e.time.value();
        let p = [
            e.position[0].value(),
            e.position[1].value(),
            e.position[2].value(),
        ];
        let d = [
            p[0] - origin.position[0].value(),
            p[1] - origin.position[1].value(),
            p[2] - origin.position[2].value(),
        ];
        C * C * dt * dt - (d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
    };
    let s0 = interval(&event);
    let s1 = interval(&boosted);
    assert!(s0 > 0.0);
    assert!(
        ((s1 - s0) / s0).abs() < 1e-9,
        "interval changed: {s0} -> {s1}"
    );

    // 速度 0 の変換は恒等。
    let same = lorentz_boost(event, vec3_velocity([0.0; 3]), velocity(C)).expect("zero boost");
    assert_eq!(same, event);

    // 光速以上はエラー。
    assert!(matches!(
        lorentz_boost(event, vec3_velocity([C, 0.0, 0.0]), velocity(C)),
        Err(RelativityError::VelocityOutOfRange { .. })
    ));
}

#[test]
fn time_dilation_and_length_contraction_known_values() {
    // v = 0.5 c：γ = 1/sqrt(0.75) = 1.1547005383792517、進み率 = sqrt(0.75)。
    let g = gamma(velocity(0.5 * C), velocity(C)).expect("gamma");
    let expected_g = 1.0 / (0.75_f64).sqrt();
    assert!((g - expected_g).abs() / expected_g < 1e-14);
    assert!((g - 1.154_700_538_379_251_7).abs() < 1e-12);

    let rate = time_dilation_rate(velocity(0.5 * C), velocity(C)).expect("rate");
    assert!((rate - 0.75_f64.sqrt()).abs() < 1e-14);
    assert!((rate - 0.866_025_403_784_438_6).abs() < 1e-12);

    let contracted =
        length_contraction(Length::new(100.0), velocity(0.5 * C), velocity(C)).expect("length");
    assert!((contracted.value() - 86.602_540_378_443_86).abs() < 1e-10);

    // v = 0 は γ = 1、収縮なし。
    assert!((gamma(velocity(0.0), velocity(C)).expect("g0") - 1.0).abs() < 1e-15);
    assert!(
        (length_contraction(Length::new(12.0), velocity(0.0), velocity(C))
            .expect("l0")
            .value()
            - 12.0)
            .abs()
            < 1e-15
    );
    // v >= c はエラー。
    assert!(gamma(velocity(C), velocity(C)).is_err());
    assert!(time_dilation_rate(velocity(1.01 * C), velocity(C)).is_err());
}

#[test]
fn doppler_cardinal_directions_and_transverse() {
    let beta = 0.3;
    let n = [0.0, 0.0, 1.0];

    // 光源が観測者へ直進（θ = 0）：1 + z = sqrt((1−β)/(1+β)) = sqrt(0.7/1.3)。
    let approaching =
        doppler_redshift_from_source(n, vec3_velocity([0.0, 0.0, beta * C]), velocity(C))
            .expect("approaching");
    let expected_approach = ((1.0 - beta) / (1.0 + beta)).sqrt();
    assert!(
        (approaching - expected_approach).abs() < 1e-14,
        "1+z approaching {approaching} vs {expected_approach}"
    );
    assert!(approaching < 1.0);

    // 遠ざかる（θ = π）：1 + z = sqrt((1+β)/(1−β))。
    let receding =
        doppler_redshift_from_source(n, vec3_velocity([0.0, 0.0, -beta * C]), velocity(C))
            .expect("receding");
    let expected_recede = ((1.0 + beta) / (1.0 - beta)).sqrt();
    assert!((receding - expected_recede).abs() < 1e-14);
    assert!(receding > 1.0);

    // 横方向（θ = π/2）：1 + z = γ（赤方偏移）。
    let transverse =
        doppler_redshift_from_source(n, vec3_velocity([beta * C, 0.0, 0.0]), velocity(C))
            .expect("transverse");
    let expected_transverse = 1.0 / (1.0 - beta * beta).sqrt();
    assert!((transverse - expected_transverse).abs() < 1e-14);
    assert!((transverse - 1.048_284_836_721_918).abs() < 1e-12);

    // 非相対論極限：β = 1e-3 では z ≈ β、差は O(β²)。
    let small_beta = 1.0e-3;
    let one_plus_z =
        doppler_redshift_from_source(n, vec3_velocity([0.0, 0.0, small_beta * C]), velocity(C))
            .expect("small beta");
    let z = one_plus_z - 1.0;
    let diff = z - (-small_beta);
    assert!(diff > 0.0);
    assert!(
        (diff - 0.5 * small_beta * small_beta).abs() < 0.01 * 0.5 * small_beta * small_beta,
        "O(beta^2) term {diff}"
    );
}

#[test]
fn aberration_inverse_and_known_longitudinal_perpendicular() {
    // 縦方向：+z へ進む光を +z へ β = 0.3 で進む観測者が見ると方向は変わらない。
    let n_parallel = [0.0, 0.0, 1.0];
    let v = vec3_velocity([0.0, 0.0, 0.3 * C]);
    let out_parallel = aberrate_direction(n_parallel, v, velocity(C)).expect("parallel");
    assert!((norm3(out_parallel) - 1.0).abs() < 1e-15);
    assert!((out_parallel[2] - 1.0).abs() < 1e-14);

    // 横方向：+x へ進む光を +z へ β = 0.3 で進む観測者が見ると
    // n'_x = 1/γ、n'_z = −β（ローレンツ変換の直接の結果）。
    let n_perp = [1.0, 0.0, 0.0];
    let out_perp = aberrate_direction(n_perp, v, velocity(C)).expect("perp");
    let expected_x = (1.0 - 0.3_f64 * 0.3).sqrt();
    assert!((out_perp[0] - expected_x).abs() < 1e-14);
    assert!((out_perp[1]).abs() < 1e-15);
    assert!((out_perp[2] + 0.3).abs() < 1e-14);

    // 一般の向き：ノルムが保たれ、逆変換で元に戻る。
    let n = [0.6, -0.3, 0.741_619_685];
    let n_unit = {
        let r = norm3(n);
        [n[0] / r, n[1] / r, n[2] / r]
    };
    let boost = vec3_velocity([0.4 * C, 0.2 * C, -0.1 * C]);
    let inverse = vec3_velocity([-0.4 * C, -0.2 * C, 0.1 * C]);
    let aberrated = aberrate_direction(n_unit, boost, velocity(C)).expect("aberrate");
    assert!((norm3(aberrated) - 1.0).abs() < 1e-14);
    let restored = aberrate_direction(aberrated, inverse, velocity(C)).expect("restore");
    for i in 0..3 {
        assert!(
            (restored[i] - n_unit[i]).abs() < 1e-13,
            "component {i}: {} vs {}",
            restored[i],
            n_unit[i]
        );
    }
}

#[test]
fn doppler_reciprocity_and_consistency_with_photon_transform() {
    let n_em = {
        let raw = [0.3, 0.5, 0.812_403_937_5];
        let r = norm3(raw);
        [raw[0] / r, raw[1] / r, raw[2] / r]
    };
    let observer_velocity = vec3_velocity([0.25 * C, -0.35 * C, 0.1 * C]);
    let inverse_velocity = vec3_velocity([-0.25 * C, 0.35 * C, -0.1 * C]);

    let result = transform_photon(n_em, observer_velocity, velocity(C)).expect("transform");
    assert!(result.frequency_ratio > 0.0);
    assert!((result.redshift - (1.0 / result.frequency_ratio - 1.0)).abs() < 1e-14);

    // 同じ光子を元の系へ戻すと周波数比は逆数（ドップラーの相反）。
    let back_ratio =
        doppler_factor(result.observed_direction, inverse_velocity, velocity(C)).expect("back");
    assert!(
        (result.frequency_ratio * back_ratio - 1.0).abs() < 1e-13,
        "D * D_back = {}",
        result.frequency_ratio * back_ratio
    );

    // 観測者系での光源の速度（-observer_velocity）と光子の方向からの式と一致する。
    let one_plus_z =
        doppler_redshift_from_source(result.observed_direction, inverse_velocity, velocity(C))
            .expect("redshift from source");
    assert!(
        (one_plus_z - (result.redshift + 1.0)).abs() < 1e-13,
        "1+z {} vs {}",
        one_plus_z,
        result.redshift + 1.0
    );

    // 周波数の変換は比と整合する。
    let nu_em = Frequency::new(5.0e14);
    let nu_obs = transform_frequency(nu_em, result.frequency_ratio);
    assert!((nu_obs.value() / nu_em.value() - result.frequency_ratio).abs() < 1e-15);
}

#[test]
fn specific_intensity_over_frequency_cubed_is_invariant() {
    let emitted = SpecificIntensity::from_w_per_m2_sr_hz(2.5);
    let ratio = 1.7;
    let observed = transform_specific_intensity(emitted, ratio);
    assert!((observed.w_per_m2_sr_hz() - emitted.w_per_m2_sr_hz() * ratio.powi(3)).abs() < 1e-12);
    let nu_emit = 5.0e14;
    let nu_obs = nu_emit * ratio;
    let invariant_emit = emitted.w_per_m2_sr_hz() / nu_emit.powi(3);
    let invariant_obs = observed.w_per_m2_sr_hz() / nu_obs.powi(3);
    assert!(
        ((invariant_obs - invariant_emit) / invariant_emit).abs() < 1e-12,
        "I_nu/nu^3 changed: {invariant_emit} -> {invariant_obs}"
    );
}

// ---------------------------------------------------------------------------
// 重力による時間の遅れ・赤方偏移・フレームドラッギング（PH-18-008, 010, 011, 047）
// ---------------------------------------------------------------------------

#[test]
fn gps_clock_rates_match_known_microseconds_per_day() {
    let gm_earth = GravitationalParameter::from_m3_per_s2(3.986_004_418e14);
    let earth_radius = Length::new(6.371e6);
    let gps_radius = Length::new(2.657_1e7);

    let sat = circular_orbit_clock_rate(gm_earth, gps_radius, velocity(C)).expect("sat");
    let ground = static_clock_rate(gm_earth, earth_radius, velocity(C)).expect("ground");
    let diff_us_per_day = (sat / ground - 1.0) * 86_400.0 * 1.0e6;

    // 公表の検算値：総合 +38.5 μs/日（未確認：Ashby 2003 の値と整合する目安）。
    assert!(
        (diff_us_per_day - 38.5).abs() < 0.1,
        "GPS clock difference {diff_us_per_day} us/day"
    );

    // 内訳：重力 +45.7 μs/日、速度 −7.2 μs/日。
    let rg = gravitational_radius(gm_earth, velocity(C))
        .expect("rg")
        .value();
    let grav_part = rg * (1.0 / earth_radius.value() - 1.0 / gps_radius.value()) * 86_400.0 * 1.0e6;
    let velocity_part = -rg / (2.0 * gps_radius.value()) * 86_400.0 * 1.0e6;
    assert!((grav_part - 45.7).abs() < 0.1, "grav part {grav_part}");
    assert!(
        (velocity_part + 7.2).abs() < 0.05,
        "velocity part {velocity_part}"
    );
    assert!((grav_part + velocity_part - diff_us_per_day).abs() < 0.02);

    // 弱場の時計進み率と厳密式は r ≫ r_s で一致する。
    let weak = weak_field_clock_rate(gm_earth, earth_radius, velocity(C)).expect("weak");
    assert!((ground - weak).abs() < 1e-9);
}

#[test]
fn solar_gravitational_redshift_is_twopm_and_matches_weak_limit() {
    let gm_sun = GravitationalParameter::from_m3_per_s2(SUN_GM);
    let r_emit = Length::new(SUN_RADIUS);
    let r_obs = Length::new(1.0e30);
    let exact = gravitational_redshift(gm_sun, r_emit, r_obs, velocity(C)).expect("exact");
    let weak = gravitational_redshift_weak(gm_sun, r_emit, r_obs, velocity(C)).expect("weak");
    let x = SUN_GM / (SUN_RADIUS * C * C);
    assert!((weak - x).abs() / x < 1e-12);
    assert!(
        (exact - 2.122_509_3e-6).abs() < 1e-12,
        "solar redshift {exact}"
    );
    assert!((exact - weak).abs() < 1e-11);
    // 相対差は (3/2) x の弱場展開。
    let rel = (exact - weak) / weak;
    assert!(
        ((rel - 1.5 * x) / (1.5 * x)).abs() < 1e-2,
        "rel correction {rel} vs {}",
        1.5 * x
    );

    // 放出点が観測点より浅ければ青方偏移（z < 0）。
    let blue = gravitational_redshift(gm_sun, r_obs, r_emit, velocity(C)).expect("blue");
    assert!(blue < 0.0);
    // 地平面の内側はエラー。
    assert!(gravitational_redshift(gm_sun, Length::new(1000.0), r_obs, velocity(C)).is_err());
}

#[test]
fn schiff_precession_gp_b_and_geometry() {
    let gm_earth_mass = 5.972e24;
    let earth_radius = 6.378_137e6;
    let omega_earth = 7.292_115e-5;
    let inertia_factor = 0.3307;
    let c_moment = inertia_factor * gm_earth_mass * earth_radius * earth_radius;
    let j_magnitude = c_moment * omega_earth;
    let orbit_radius = 7.027e6;

    // 極軌道平均 G J / (2 c² r³) → mas/yr。
    let omega = schiff_polar_orbit_average(
        AngularMomentum::new(j_magnitude),
        Length::new(orbit_radius),
        G,
        velocity(C),
    )
    .expect("average");
    let mas_per_year = omega.value() * SECONDS_PER_YEAR * MAS_PER_RAD;
    // GP-B の理想値は約 40.8 mas/yr（未確認：Gravity Probe B の公表値の検算）。
    assert!(
        (mas_per_year - 40.8).abs() < 0.1,
        "GP-B precession {mas_per_year} mas/yr"
    );

    // ベクトル式：極軌道（軌道面が J を含む）を一周平均すると J/2 になる。
    let j_vec = [
        AngularMomentum::new(0.0),
        AngularMomentum::new(0.0),
        AngularMomentum::new(j_magnitude),
    ];
    let n_samples = 720;
    let mut avg = [Frequency::new(0.0); 3];
    for i in 0..n_samples {
        let psi = TAU * i as f64 / n_samples as f64;
        // x-z 平面内の極軌道（r̂ は cosψ x + sinψ z）。
        let position = vec3_length([orbit_radius * psi.cos(), 0.0, orbit_radius * psi.sin()]);
        let instant = schiff_gyroscope_precession(j_vec, position, G, velocity(C)).expect("vector");
        for k in 0..3 {
            avg[k] += instant[k];
        }
    }
    let mean_z = avg[2].value() / n_samples as f64;
    assert!(
        ((mean_z - omega.value()) / omega.value()).abs() < 1e-4,
        "orbit average {mean_z} vs {omega}",
        omega = omega.value()
    );
    let mean_x = avg[0].value() / n_samples as f64;
    assert!(mean_x.abs() < 1e-18);

    // 赤道面（r̂ ⊥ J）では Ω = −G J/(c² r³) J 方向。
    let eq_pos = vec3_length([orbit_radius, 0.0, 0.0]);
    let eq = schiff_gyroscope_precession(j_vec, eq_pos, G, velocity(C)).expect("eq");
    let expected_eq = -G * j_magnitude / (C * C * orbit_radius.powi(3));
    assert!((eq[2].value() - expected_eq).abs() / expected_eq.abs() < 1e-12);
    assert!(eq[0].value().abs() < 1e-18 && eq[1].value().abs() < 1e-18);

    // 極（r̂ ∥ J）では Ω = +2 G J/(c² r³)。
    let pole_pos = vec3_length([0.0, 0.0, orbit_radius]);
    let pole = schiff_gyroscope_precession(j_vec, pole_pos, G, velocity(C)).expect("pole");
    let expected_pole = 2.0 * G * j_magnitude / (C * C * orbit_radius.powi(3));
    assert!((pole[2].value() - expected_pole).abs() / expected_pole < 1e-12);

    // J を反転すると歳差も反転。
    let j_neg = vec3_length_ang([0.0, 0.0, -j_magnitude]);
    let pole_neg = schiff_gyroscope_precession(j_neg, pole_pos, G, velocity(C)).expect("neg");
    assert!((pole_neg[2].value() + expected_pole).abs() / expected_pole < 1e-12);
}

fn vec3_length_ang(v: [f64; 3]) -> [AngularMomentum; 3] {
    [
        AngularMomentum::new(v[0]),
        AngularMomentum::new(v[1]),
        AngularMomentum::new(v[2]),
    ]
}

// ---------------------------------------------------------------------------
// Schwarzschild（PH-18-005, 006, 021）
// ---------------------------------------------------------------------------

#[test]
fn schwarzschild_radii_and_weak_field_deflection() {
    let gm_sun = GravitationalParameter::from_m3_per_s2(SUN_GM);
    let c = velocity(C);
    let rg = gravitational_radius(gm_sun, c).expect("rg").value();
    let rs = schwarzschild_radius(gm_sun, c).expect("rs").value();
    let rph = photon_sphere_radius(gm_sun, c).expect("rph").value();
    let bc = shadow_impact_parameter(gm_sun, c).expect("bc").value();
    let bc2 = critical_impact_parameter(gm_sun, c).expect("bc2").value();
    assert!((rs - 2.0 * rg).abs() / rs < 1e-14);
    assert!((rph - 3.0 * rg).abs() / rph < 1e-14);
    assert!((bc - (27.0_f64).sqrt() * rg).abs() / bc < 1e-14);
    assert_eq!(bc, bc2);
    assert!((rg - 1_476.625_038_05).abs() < 1e-5);
    assert!((rph - 4_429.875_114_15).abs() < 1e-5);

    // 太陽縁を通る光の偏向：4GM/(c² R☉) ≈ 1.751 秒角。
    let defl =
        weak_field_deflection_angle(gm_sun, Length::new(SUN_RADIUS), c).expect("weak deflection");
    let arcsec = defl * ARCSEC_PER_RAD;
    assert!(
        (arcsec - 1.751).abs() < 0.002,
        "solar limb deflection {arcsec} arcsec"
    );
    let defl2 = weak_field_deflection_second_order(gm_sun, Length::new(SUN_RADIUS), c)
        .expect("second order");
    let expected_second = 0.25 * 15.0 * PI * (rg / SUN_RADIUS).powi(2);
    assert!((defl2 - defl - expected_second).abs() < 1e-17);
    // 相対補正 (15π/64)(4GM/(c²b)) ≈ 6.25e-6。
    let rel = (defl2 - defl) / defl;
    assert!((rel - 6.25e-6).abs() < 2e-8, "relative correction {rel}");
}

#[test]
fn null_deflection_matches_weak_field_series_and_second_term() {
    let gm_sun = GravitationalParameter::from_m3_per_s2(SUN_GM);
    let c = velocity(C);
    let rg = gravitational_radius(gm_sun, c).expect("rg").value();
    let options = GeodesicOptions::default();

    // b = 1000 r_g：0.004 rad 程度。1 次・2 次項と比較し、残差は 3 次（(r_g/b)³）で落ちる。
    let big_b = 1000.0;
    let outcome = null_deflection_from_infinity(gm_sun, c, Length::new(big_b * rg), &options)
        .expect("deflection");
    let alpha = match outcome {
        DeflectionOutcome::Escaped { deflection_rad, .. } => deflection_rad,
        DeflectionOutcome::Captured { .. } => panic!("b=1000 r_g should escape"),
    };
    let x = 1.0 / big_b;
    let first = 4.0 * x;
    let second = 0.25 * 15.0 * PI * x * x;
    assert!(
        (alpha - (first + second)).abs() < 5.0e-8,
        "alpha {alpha} vs first+second {}",
        first + second
    );
    // 数値の残差 r2 = alpha - first - second は 3 次でスケールする。
    let big_b2 = 2000.0;
    let outcome2 = null_deflection_from_infinity(gm_sun, c, Length::new(big_b2 * rg), &options)
        .expect("deflection2");
    let alpha2 = match outcome2 {
        DeflectionOutcome::Escaped { deflection_rad, .. } => deflection_rad,
        DeflectionOutcome::Captured { .. } => panic!("b=2000 r_g should escape"),
    };
    let r2_1 = alpha - (4.0 * x + 0.25 * 15.0 * PI * x * x);
    let x2 = 1.0 / big_b2;
    let r2_2 = alpha2 - (4.0 * x2 + 0.25 * 15.0 * PI * x2 * x2);
    assert!(
        r2_1 > 0.0 && r2_2 > 0.0,
        "third order residuals {r2_1}, {r2_2}"
    );
    let ratio = r2_1 / r2_2;
    assert!(
        (ratio - 8.0).abs() < 0.2,
        "third-order residual ratio {ratio}"
    );

    // 捕捉：b = 0.9 b_c は地平面へ落ちる。
    let bc = shadow_impact_parameter(gm_sun, c).expect("bc").value();
    let captured =
        null_deflection_from_infinity(gm_sun, c, Length::new(0.9 * bc), &options).expect("capture");
    assert!(matches!(captured, DeflectionOutcome::Captured { .. }));

    // 適応刻みの既定値と固定刻みの細かい値が一致する。
    let fine = GeodesicOptions {
        step_rad: 0.002,
        tolerance: 0.0,
        max_steps: 200_000,
    };
    let outcome_fine =
        null_deflection_from_infinity(gm_sun, c, Length::new(big_b * rg), &fine).expect("fine");
    let alpha_fine = match outcome_fine {
        DeflectionOutcome::Escaped { deflection_rad, .. } => deflection_rad,
        DeflectionOutcome::Captured { .. } => panic!("fine ray should escape"),
    };
    assert!(
        (alpha - alpha_fine).abs() < 1e-9,
        "adaptive {alpha} vs fixed fine {alpha_fine}"
    );
}

#[test]
fn null_deflection_has_fourth_order_convergence() {
    let gm_sun = GravitationalParameter::from_m3_per_s2(SUN_GM);
    let c = velocity(C);
    let rg = gravitational_radius(gm_sun, c).expect("rg").value();
    let big_b = 10.0;
    let b = Length::new(big_b * rg);
    let fixed = |step: f64| -> f64 {
        let opts = GeodesicOptions {
            step_rad: step,
            tolerance: 0.0,
            max_steps: 1_000_000,
        };
        match null_deflection_from_infinity(gm_sun, c, b, &opts).expect("integrate") {
            DeflectionOutcome::Escaped { deflection_rad, .. } => deflection_rad,
            DeflectionOutcome::Captured { .. } => panic!("b=10 r_g should escape"),
        }
    };
    let reference = fixed(0.000_625);
    let steps = [0.04, 0.02, 0.01, 0.005];
    let errors: Vec<f64> = steps
        .iter()
        .map(|&h| (fixed(h) - reference).abs())
        .collect();
    for i in 0..errors.len() - 1 {
        let order = (errors[i] / errors[i + 1]).log2();
        assert!(
            order > 3.7 && order < 4.3,
            "convergence order at h={} -> {}: {order} (errors {:?})",
            steps[i],
            steps[i + 1],
            errors
        );
    }
}

fn bisect_capture_boundary(
    gm: GravitationalParameter,
    c: Velocity,
    lo: Length,
    hi: Length,
    options: &GeodesicOptions,
) -> f64 {
    let mut lo_v = lo.value();
    let mut hi_v = hi.value();
    for _ in 0..50 {
        let mid = 0.5 * (lo_v + hi_v);
        let outcome = null_deflection_from_infinity(gm, c, Length::new(mid), options)
            .expect("bisection geodesic");
        match outcome {
            DeflectionOutcome::Captured { .. } => lo_v = mid,
            DeflectionOutcome::Escaped { .. } => hi_v = mid,
        }
        if (hi_v - lo_v) / mid < 1e-7 {
            break;
        }
    }
    0.5 * (lo_v + hi_v)
}

#[test]
fn photon_sphere_shadow_camera_ray_and_capture_boundary() {
    let gm_sun = GravitationalParameter::from_m3_per_s2(SUN_GM);
    let c = velocity(C);
    let rg = gravitational_radius(gm_sun, c).expect("rg").value();
    let bc = shadow_impact_parameter(gm_sun, c).expect("bc").value();

    // 数値の捕捉境界が √27 r_g に一致する。
    let options = GeodesicOptions {
        step_rad: 0.02,
        tolerance: 1.0e-10,
        max_steps: 200_000,
    };
    let boundary = bisect_capture_boundary(
        gm_sun,
        c,
        Length::new(4.5 * rg),
        Length::new(6.0 * rg),
        &options,
    );
    assert!(
        (boundary - bc).abs() / bc < 1e-5,
        "capture boundary {boundary} vs bc {bc}"
    );

    // 観測点 r0 = 100 r_g から内向きに出す光線：臨界角は
    // sin α_c = b_c sqrt(1 − r_s/r0) / r0。
    let r0 = 100.0 * rg;
    let observer_position = vec3_length([r0, 0.0, 0.0]);
    let f0 = 1.0 - 2.0 * rg / r0;
    let sin_alpha_c = bc * f0.sqrt() / r0;
    let alpha_c = sin_alpha_c.asin();
    let mut alpha_lo: f64 = 0.0;
    let mut alpha_hi: f64 = 0.2;
    for _ in 0..50 {
        let mid = 0.5 * (alpha_lo + alpha_hi);
        let dir = [-(mid.cos()), mid.sin(), 0.0];
        let outcome = trace_null_ray(gm_sun, c, observer_position, dir, &options).expect("trace");
        match outcome {
            NullRayOutcome::Captured { .. } => alpha_lo = mid,
            NullRayOutcome::Escaped { .. } => alpha_hi = mid,
        }
        if (alpha_hi - alpha_lo) / mid.max(1e-12) < 1e-7 {
            break;
        }
    }
    let alpha_num = 0.5 * (alpha_lo + alpha_hi);
    assert!(
        (alpha_num - alpha_c).abs() / alpha_c < 1e-5,
        "shadow angle {alpha_num} vs analytic {alpha_c}"
    );

    // 真っ直ぐ内向きの光線は捕獲、真っ直ぐ外向きは方向を保って無限遠へ。
    let inward =
        trace_null_ray(gm_sun, c, observer_position, [-1.0, 0.0, 0.0], &options).expect("inward");
    assert!(matches!(inward, NullRayOutcome::Captured { steps: 0 }));
    let outward =
        trace_null_ray(gm_sun, c, observer_position, [1.0, 0.0, 0.0], &options).expect("outward");
    match outward {
        NullRayOutcome::Escaped { direction, steps } => {
            assert_eq!(steps, 0);
            assert!((direction[0] - 1.0).abs() < 1e-15);
            assert!(direction[1].abs() < 1e-15 && direction[2].abs() < 1e-15);
        }
        NullRayOutcome::Captured { .. } => panic!("outward ray was captured"),
    }

    // 地平面の内側の観測点はエラー。
    assert!(
        trace_null_ray(
            gm_sun,
            c,
            vec3_length([1.5 * rg, 0.0, 0.0]),
            [-1.0, 0.0, 0.0],
            &options
        )
        .is_err()
    );
}

#[test]
fn mercury_precession_analytic_and_numerical_timelike_orbit() {
    let gm_sun = GravitationalParameter::from_m3_per_s2(SUN_GM);
    let c = velocity(C);
    let a = Length::new(5.790_905e10);
    let e = 0.205_630;
    let per_orbit = apsidal_precession_per_orbit(gm_sun, a, e, c).expect("analytic");
    let period_days = 87.969;
    let orbits_per_century = 36_525.0 / period_days;
    let arcsec_per_century = per_orbit * orbits_per_century * ARCSEC_PER_RAD;
    // 公表の観測値 42.98 秒角/世紀（Clemence 1947、未確認）と一致。
    assert!(
        (arcsec_per_century - 42.98).abs() / 42.98 < 1e-3,
        "Mercury precession {arcsec_per_century} arcsec/century"
    );
    assert!(arcsec_per_century > 42.0 && arcsec_per_century < 44.0);

    // 数値積分した時間的測地線（U'' + U = r_g/(a(1−e²)) + 3U²）と比較。
    let options = GeodesicOptions {
        step_rad: TAU / 20_000.0,
        tolerance: 0.0,
        max_steps: 200_000,
    };
    let numeric = timelike_precession_per_orbit(gm_sun, c, a, e, &options).expect("numeric");
    assert!(
        ((numeric - per_orbit) / per_orbit).abs() < 1e-4,
        "numeric {numeric} vs analytic {per_orbit}"
    );

    // 離心率の定義域の外はエラー。
    assert!(apsidal_precession_per_orbit(gm_sun, a, 1.0, c).is_err());
    assert!(timelike_precession_per_orbit(gm_sun, c, a, -0.1, &options).is_err());
}

// ---------------------------------------------------------------------------
// Kerr（PH-18-021, PH-18-047）
// ---------------------------------------------------------------------------

#[test]
fn kerr_general_inclined_orbit_conserves_energy_lz_carter_and_null_condition() {
    let spin = 0.8;
    let energy = 1.0;
    let l_z = 2.0;
    let q = 3.0;
    let initial =
        KerrGeodesicState::from_constants(spin, 5.0, 1.1, 0.0, 0.0, energy, l_z, q, 1.0, 1.0)
            .expect("kerr state");
    let h0 = initial.hamiltonian(spin).expect("H0");
    assert!(h0.abs() < 1e-11, "initial Hamiltonian {h0}");
    let q0 = initial.carter_constant(spin).expect("Q0");
    assert!((q0 - q).abs() < 1e-10, "Q0 {q0} vs {q}");
    assert!((initial.energy() - energy).abs() < 1e-15);
    assert!((initial.axial_angular_momentum() - l_z).abs() < 1e-15);

    let states = kerr_integrate(&initial, spin, 0.002, 400).expect("integrate");
    let mut max_q_rel = 0.0_f64;
    let mut max_h_rel = 0.0_f64;
    let mut min_r = f64::INFINITY;
    let mut max_r = f64::NEG_INFINITY;
    let mut min_theta = f64::INFINITY;
    let mut max_theta = f64::NEG_INFINITY;
    for state in &states {
        let q_cur = state.carter_constant(spin).expect("Q");
        let h_cur = state.hamiltonian(spin).expect("H");
        max_q_rel = max_q_rel.max((q_cur - q0).abs() / q0.abs().max(1.0));
        max_h_rel = max_h_rel.max(h_cur.abs() / (energy * energy));
        assert!((state.energy() - energy).abs() < 1e-13);
        assert!((state.axial_angular_momentum() - l_z).abs() < 1e-13);
        min_r = min_r.min(state.r);
        max_r = max_r.max(state.r);
        min_theta = min_theta.min(state.theta);
        max_theta = max_theta.max(state.theta);
    }
    assert!(max_q_rel < 1e-10, "Carter constant drift {max_q_rel}");
    assert!(max_h_rel < 1e-10, "null condition drift {max_h_rel}");
    // 赤道面だけでなく一般の向きで運動していること（r と θ の両方が変化）。
    assert!(max_r - min_r > 1e-3, "r range {}..{min_r}", max_r);
    assert!(
        max_theta - min_theta > 1e-4,
        "theta range {}..{min_theta}",
        max_theta
    );
    assert!((max_theta - PI / 2.0).abs() > 1e-3 || (min_theta - PI / 2.0).abs() > 1e-3);
}

fn schwarzschild_sweep_finite(b: f64, r0: f64, h: f64) -> f64 {
    let u0 = 1.0 / r0;
    let mut u = u0;
    let mut v = (1.0 / (b * b) - u0 * u0 * (1.0 - 2.0 * u0)).sqrt();
    let mut phi = 0.0;
    let mut seen_above = false;
    for _ in 0..2_000_000 {
        let (k1u, k1v) = (v, 3.0 * u * u - u);
        let (k2u, k2v) = (
            v + 0.5 * h * k1v,
            3.0 * (u + 0.5 * h * k1u).powi(2) - (u + 0.5 * h * k1u),
        );
        let (k3u, k3v) = (
            v + 0.5 * h * k2v,
            3.0 * (u + 0.5 * h * k2u).powi(2) - (u + 0.5 * h * k2u),
        );
        let (k4u, k4v) = (v + h * k3v, 3.0 * (u + h * k3u).powi(2) - (u + h * k3u));
        let u_prev = u;
        let v_prev = v;
        u += h / 6.0 * (k1u + 2.0 * k2u + 2.0 * k3u + k4u);
        v += h / 6.0 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
        phi += h;
        if u > u0 {
            seen_above = true;
        }
        if seen_above && u <= u0 && v < 0.0 {
            // 終点の Newton 補正で u = u0 になる角度を求める。
            let dt = (u0 - u) / v;
            let _ = v_prev;
            return phi + dt;
        }
        let _ = u_prev;
    }
    panic!("Schwarzschild u(phi) did not return");
}

#[test]
fn kerr_zero_spin_reduces_to_schwarzschild() {
    let r = 10.0;
    let theta = 1.0_f64;
    let m = kerr_metric(0.0, r, theta).expect("metric");
    let inv = kerr_inverse_metric(0.0, r, theta).expect("inverse");
    let f = 1.0 - 2.0 / r;
    assert!((m.g_tt - (-f)).abs() < 1e-15);
    assert!(m.g_tphi.abs() < 1e-15);
    assert!((m.g_rr - 1.0 / f).abs() < 1e-14);
    assert!((m.g_thetatheta - r * r).abs() < 1e-13);
    assert!((m.g_phiphi - r * r * theta.sin().powi(2)).abs() < 1e-13);
    assert!((inv.g_tt + 1.0 / f).abs() < 1e-15);
    assert!((inv.g_rr - f).abs() < 1e-15);
    assert!((inv.g_thetatheta - 1.0 / (r * r)).abs() < 1e-15);
    assert!(inv.g_tphi.abs() < 1e-15);
    assert!(
        kerr_frame_dragging_omega(0.0, r, theta)
            .expect("omega")
            .abs()
            < 1e-15
    );

    // a* = 0 の光子円軌道・ISCO は Schwarzschild の 3M・6M。
    assert!((kerr_photon_orbit_radius_norm(0.0, true).expect("pro") - 3.0).abs() < 1e-14);
    assert!((kerr_photon_orbit_radius_norm(0.0, false).expect("retro") - 3.0).abs() < 1e-14);
    assert!((kerr_isco_radius_norm(0.0, true).expect("isco pro") - 6.0).abs() < 1e-14);
    assert!((kerr_isco_radius_norm(0.0, false).expect("isco retro") - 6.0).abs() < 1e-14);

    // a* = 0 の赤道面零測地線の軌道が Schwarzschild の u(φ) 方程式と一致する。
    let b = 6.0;
    let r0 = 20.0;
    let initial =
        KerrGeodesicState::from_constants(0.0, r0, PI / 2.0, 0.0, 0.0, 1.0, b, 0.0, -1.0, 1.0)
            .expect("initial");
    let d_lambda = 0.01;
    let mut state = initial;
    let mut prev = state;
    let mut seen_inner = false;
    let mut phi_cross = None;
    for _ in 0..200_000 {
        state = kerr_step(&state, 0.0, d_lambda).expect("step");
        if state.r < r0 - 1.0 {
            seen_inner = true;
        }
        if seen_inner && state.r >= r0 {
            let frac = (r0 - prev.r) / (state.r - prev.r);
            phi_cross = Some(prev.phi + frac * (state.phi - prev.phi));
            break;
        }
        prev = state;
    }
    let kerr_sweep = phi_cross.expect("Kerr orbit did not return to r0");
    let schw_sweep = schwarzschild_sweep_finite(b, r0, 0.001);
    assert!(
        ((kerr_sweep - schw_sweep) / schw_sweep).abs() < 1e-4,
        "Kerr a=0 sweep {kerr_sweep} vs Schwarzschild {schw_sweep}"
    );
}

fn solve_circular_photon_radius(spin: f64, prograde: bool) -> f64 {
    let horizon = 1.0 + (1.0 - spin * spin).sqrt();
    let f = |r: f64| -> f64 {
        r.powf(1.5) - 3.0 * r.sqrt() + if prograde { 2.0 * spin } else { -2.0 * spin }
    };
    let (lo_bound, hi_bound) = if prograde {
        (horizon + 1.0e-8, 3.5)
    } else {
        (3.0, 12.0)
    };
    let n = 4000;
    let mut lo = lo_bound;
    let mut hi = hi_bound;
    let mut flo = f(lo);
    let mut found = false;
    for i in 1..=n {
        let x = lo_bound + (hi_bound - lo_bound) * i as f64 / n as f64;
        let fx = f(x);
        if flo == 0.0 {
            found = true;
            hi = lo;
            break;
        }
        if (flo < 0.0) != (fx < 0.0) {
            hi = x;
            found = true;
            break;
        }
        lo = x;
        flo = fx;
    }
    assert!(found, "no bracket for spin {spin} prograde {prograde}");
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let fm = f(mid);
        if (f(lo) < 0.0) == (fm < 0.0) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[test]
fn kerr_circular_photon_orbits_match_numeric_roots_and_frame_dragging_limit() {
    for &spin in &[0.0, 0.3, 0.5, 0.8, 0.95] {
        for &prograde in &[true, false] {
            let analytic = kerr_photon_orbit_radius_norm(spin, prograde).expect("analytic");
            let numeric = solve_circular_photon_radius(spin, prograde);
            assert!(
                (analytic - numeric).abs() < 1e-8,
                "spin {spin} prograde {prograde}: analytic {analytic} vs numeric {numeric}"
            );
        }
        let pro = kerr_photon_orbit_radius_norm(spin, true).expect("pro");
        let retro = kerr_photon_orbit_radius_norm(spin, false).expect("retro");
        assert!(pro <= retro + 1e-14);
        assert!(pro >= 1.0 && retro <= 4.0 + 1e-12);
    }
    // 極限 a* → 1：順行は M、逆行は 4M に近づく。
    let near_extremal = 0.999_999;
    let pro = kerr_photon_orbit_radius_norm(near_extremal, true).expect("pro");
    let retro = kerr_photon_orbit_radius_norm(near_extremal, false).expect("retro");
    assert!(pro > 1.0 && pro < 1.01);
    assert!(retro > 3.99 && retro < 4.0);

    // ISCO の性質と極限。
    let isco_pro = kerr_isco_radius_norm(0.9, true).expect("isco pro");
    let isco_retro = kerr_isco_radius_norm(0.9, false).expect("isco retro");
    assert!(isco_pro < 6.0 && isco_retro > 6.0);
    assert!(isco_pro < isco_retro);
    let isco_near = kerr_isco_radius_norm(0.999_9, true).expect("isco near");
    assert!(isco_near > 1.0 && isco_near < 1.1);
    // スピンの範囲外はエラー。
    assert!(kerr_photon_orbit_radius_norm(1.0, true).is_err());
    assert!(kerr_photon_orbit_radius_norm(-0.1, true).is_err());

    // フレーム・ドラッギングの r → ∞ 漸近形 ω → 2 a* / r³（G = c = 1 単位）。
    let spin = 0.8;
    let theta = 1.2;
    for &r in &[1.0e4_f64, 1.0e5] {
        let omega = kerr_frame_dragging_omega(spin, r, theta).expect("omega");
        let expected = 2.0 * spin / r.powi(3);
        assert!(
            ((omega - expected) / expected).abs() < 1e-4,
            "r={r}: omega {omega} vs {expected}"
        );
    }
    // 物理単位の KerrBlackHole のメソッドでも同じ漸近形。
    let gm_sun = GravitationalParameter::from_m3_per_s2(SUN_GM);
    let bh = KerrBlackHole::new(gm_sun, velocity(C), 0.5).expect("bh");
    let rg = bh.gravitational_radius().expect("rg").value();
    let r_phys = 1.0e5 * rg;
    let omega_phys = bh
        .frame_dragging_angular_velocity(Length::new(r_phys), theta)
        .expect("omega phys");
    let expected_phys = 2.0 * 0.5 * C * rg * rg / r_phys.powi(3);
    assert!(
        ((omega_phys.value() - expected_phys) / expected_phys).abs() < 1e-4,
        "physical omega {} vs {expected_phys}",
        omega_phys.value()
    );
    let horizon = bh.horizon_radius().expect("horizon").value();
    assert!((horizon - rg * (1.0 + 0.75_f64.sqrt())).abs() / horizon < 1e-14);
}

// ---------------------------------------------------------------------------
// 薄い重力レンズ（PH-18-006）
// ---------------------------------------------------------------------------

#[test]
fn point_lens_einstein_radius_images_and_magnification() {
    let gm_sun = GravitationalParameter::from_m3_per_s2(SUN_GM);
    let kpc = MPC_IN_METERS / 1000.0;
    let d_l = Length::new(kpc);
    let d_s = Length::new(2.0 * kpc);
    let d_ls = Length::new(kpc);
    let theta_e = einstein_radius(gm_sun, velocity(C), d_l, d_s, d_ls).expect("theta_e");
    let theta_e_mas = theta_e * MAS_PER_RAD;
    // 太陽質量、D_l = D_ls = 1 kpc、D_s = 2 kpc で約 2.02 ミリ秒角。
    assert!(
        (theta_e_mas - 2.02).abs() < 0.03,
        "Einstein radius {theta_e_mas} mas"
    );
    assert!(
        (theta_e_mas - 2.017_901_543).abs() < 0.005,
        "Einstein radius {theta_e_mas} mas"
    );
    // D_s <= D_l はエラー。
    assert!(einstein_radius(gm_sun, velocity(C), d_s, d_l, d_ls).is_err());

    // u = 1（β = θ_E）の像：θ± = (1 ± √5)/2 θ_E、μ± = 1/2 ± 3/(2√5)。
    let source = [0.6 * theta_e, 0.8 * theta_e];
    let result = point_lens_images(source, theta_e).expect("images");
    let images = match result {
        PointLensImages::TwoImages { images } => images,
        PointLensImages::EinsteinRing { .. } => panic!("u = 1 should give two images"),
    };
    let root5 = 5.0_f64.sqrt();
    let scale_plus = 0.5 * (1.0 + root5);
    let scale_minus = 0.5 * (1.0 - root5);
    let dir = [0.6, 0.8];
    for (img, scale) in images.iter().zip([scale_plus, scale_minus]) {
        let expected = [dir[0] * scale * theta_e, dir[1] * scale * theta_e];
        for (k, expected_component) in expected.iter().enumerate() {
            assert!(
                (img.position_rad[k] - expected_component).abs() < 1e-15,
                "image component {k}: {} vs {}",
                img.position_rad[k],
                expected_component
            );
        }
    }
    assert!(images[0].signed_magnification > 0.0);
    assert!(images[1].signed_magnification < 0.0);
    assert!((images[0].signed_magnification + images[1].signed_magnification - 1.0).abs() < 1e-12);
    let total = point_lens_total_magnification(1.0).expect("total");
    assert!((total - 1.341_640_786_499_873_8).abs() < 1e-12);
    assert!(
        (images[0].signed_magnification + images[1].signed_magnification.abs() - total).abs()
            < 1e-12
    );
    // 像は光源と反対側に非対称に現れる。
    assert!(norm2(images[0].position_rad) > norm2(images[1].position_rad));
    assert!(images[1].position_rad[0] < 0.0 && images[1].position_rad[1] < 0.0);

    // レンズ方程式を両像で満たす。
    for img in &images {
        let beta = lens_equation(img.position_rad, theta_e).expect("lens eq");
        assert!((beta[0] - source[0]).abs() < 1e-18);
        assert!((beta[1] - source[1]).abs() < 1e-18);
    }

    // 完全な整列はアインシュタイン環。
    match point_lens_images([0.0, 0.0], theta_e).expect("aligned") {
        PointLensImages::EinsteinRing { radius_rad } => {
            assert!((radius_rad - theta_e).abs() < 1e-18);
        }
        PointLensImages::TwoImages { .. } => panic!("aligned source should give ring"),
    }

    // u → ∞ で増光率 → 1、u → 0 で発散。
    assert!((point_lens_total_magnification(1000.0).expect("large u") - 1.0).abs() < 1e-10);
    assert!(
        point_lens_total_magnification(0.0)
            .expect("zero")
            .is_infinite()
    );
    let (mu_plus, mu_minus) = magnification_pair(0.5).expect("pair");
    assert!((mu_plus + mu_minus - 1.0).abs() < 1e-14);
    assert!(point_lens_total_magnification(-1.0).is_err());
}

fn norm2(v: [f64; 2]) -> f64 {
    (v[0] * v[0] + v[1] * v[1]).sqrt()
}

// ---------------------------------------------------------------------------
// 宇宙膨張（PH-18-012）
// ---------------------------------------------------------------------------

fn lcdm() -> FlatCosmology {
    let h0 = h0_from_km_s_mpc(67.4).expect("H0");
    FlatCosmology::new(h0, velocity(C), 0.315, 0.685).expect("lcdm")
}

#[test]
fn flat_cosmology_matter_only_and_lambda_only_analytic_limits() {
    let c = velocity(C);
    let h0 = h0_from_km_s_mpc(67.4).expect("H0");
    let hubble_time_gyr = 1.0 / h0.value() / (1.0e9 * SECONDS_PER_YEAR);
    assert!((hubble_time_gyr - 14.5).abs() < 0.1);

    // 物質だけ（EdS、Ω_m = 1）：D_C(z) = (2c/H0)(1 − (1+z)^(−1/2))。
    let eds = FlatCosmology::new(h0, c, 1.0, 0.0).expect("eds");
    let z = 1.0;
    let dc = eds.comoving_distance(z).expect("dc");
    let hubble_length = C / h0.value();
    let expected_dc = 2.0 * hubble_length * (1.0 - 1.0 / (1.0 + z).sqrt());
    assert!(
        ((dc.value() - expected_dc) / expected_dc).abs() < 1e-8,
        "EdS D_C {} vs {expected_dc}",
        dc.value()
    );
    let da = eds.angular_diameter_distance(z).expect("da");
    let dl = eds.luminosity_distance(z).expect("dl");
    assert!(((da.value() - expected_dc / (1.0 + z)) / da.value()).abs() < 1e-8);
    assert!(((dl.value() - expected_dc * (1.0 + z)) / dl.value()).abs() < 1e-8);
    // 距離の双対関係 D_L = (1+z)² D_A。
    assert!((dl.value() - (1.0 + z) * (1.0 + z) * da.value()).abs() / dl.value() < 1e-12);

    // EdS の宇宙年齢 t0 = 2/(3H0) ≈ 9.7 Gyr。
    let age = eds.age_today().expect("age");
    let age_gyr = age.value() / (1.0e9 * SECONDS_PER_YEAR);
    let expected_age = 2.0 / (3.0 * h0.value()) / (1.0e9 * SECONDS_PER_YEAR);
    assert!(
        ((age_gyr - expected_age) / expected_age).abs() < 1e-6,
        "EdS age {age_gyr} vs {expected_age}"
    );
    assert!((age_gyr - 9.7).abs() < 0.1);

    // 宇宙項だけ（de Sitter、Ω_Λ = 1）：E(z) = 1、D_C = c z/H0。
    let desitter = FlatCosmology::new(h0, c, 0.0, 1.0).expect("de sitter");
    let dc_ds = desitter.comoving_distance(1.5).expect("dc ds");
    let expected_ds = hubble_length * 1.5;
    assert!(
        ((dc_ds.value() - expected_ds) / expected_ds).abs() < 1e-10,
        "de Sitter D_C {} vs {expected_ds}",
        dc_ds.value()
    );
    assert!(desitter.age_today().is_err());
}

#[test]
fn flat_cosmology_low_z_expansion_lcdm_age_and_simpson_order() {
    let c = velocity(C);
    let h0 = h0_from_km_s_mpc(67.4).expect("H0");
    let model = lcdm();
    let hubble_length = C / h0.value();

    // 低い z：D_C ≈ (c/H0)[z − (1+q0) z²/2]、平坦 ΛCDM で 1+q0 = 3Ω_m/2。
    let z = 1.0e-4;
    let q = model.comoving_distance(z).expect("dc lowz").value() / hubble_length;
    let coefficient = (q - z) / (z * z);
    let expected_coeff = -0.5 * (1.5 * 0.315);
    assert!(
        ((coefficient - expected_coeff) / expected_coeff).abs() < 1e-3,
        "low-z coefficient {coefficient} vs {expected_coeff}"
    );

    // ΛCDM（Ω_m = 0.315、H0 = 67.4）の宇宙年齢 ≈ 13.8 Gyr。
    let age_gyr = model.age_today().expect("age").value() / (1.0e9 * SECONDS_PER_YEAR);
    // Planck 2018 の 13.787 ± 0.020 Gyr（未確認）と 1 % 以内。
    assert!(
        (age_gyr - 13.787).abs() / 13.787 < 0.01,
        "LCDM age {age_gyr} Gyr"
    );

    // Simpson 則の収束次数 4（EdS の解析解と比較）。
    let eds = FlatCosmology::new(h0, c, 1.0, 0.0).expect("eds");
    let expected = 2.0 * hubble_length * (1.0 - 0.5_f64.sqrt());
    let mut errors = Vec::new();
    for &n in &[4usize, 8, 16, 32] {
        let dc = eds
            .comoving_distance_with_intervals(1.0, n)
            .expect("dc")
            .value();
        errors.push((dc - expected).abs() / expected);
    }
    for i in 0..errors.len() - 1 {
        let order = (errors[i] / errors[i + 1]).log2();
        assert!(
            order > 3.7 && order < 4.3,
            "Simpson order at n={}: {order} (errors {:?})",
            4usize << i,
            errors
        );
    }

    // 入力検査：平坦でない、負の赤方偏移、奇数の区間数、H0 <= 0。
    assert!(FlatCosmology::new(h0, c, 0.3, 0.6).is_err());
    assert!(model.comoving_distance(-0.1).is_err());
    assert!(model.comoving_distance_with_intervals(1.0, 3).is_err());
    assert!(h0_from_km_s_mpc(0.0).is_err());
}

/// Large redshifts (the cosmic microwave background is at z near 1100): matter-only closed form
/// `D_C = 2 c / H0 (1 − 1/√(1+z))` with the default resolution.
#[test]
fn comoving_distance_is_accurate_at_large_redshift() {
    let h0 = h0_from_km_s_mpc(70.0).unwrap();
    let c = velocity(299_792_458.0);
    let eds = FlatCosmology::new(h0, c, 1.0, 0.0).unwrap();
    for z in [0.1, 3.0, 50.0, 1100.0] {
        let exact = 2.0 * 299_792_458.0 / h0.value() * (1.0 - 1.0 / (1.0_f64 + z).sqrt());
        let rel = eds.comoving_distance(z).unwrap().value() / exact - 1.0;
        println!("z = {z}: relative error {rel:.2e}");
        assert!(rel.abs() < 1e-9, "z = {z}: {rel}");
    }
}
