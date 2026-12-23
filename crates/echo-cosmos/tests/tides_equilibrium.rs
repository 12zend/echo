//! 平衡潮汐（PH-18-004）の検査。
//!
//! 比較対象：W₂ の解析式と数値勾配（一次潮汐力との一致）、剛体地球の月・太陽の
//! 振幅 0.36 m / 0.16 m、調和分解の直接計算、球面上の独立な標本による極値、
//! 日周不等、赤道傾斜（sin δ = sin ε sin L）、日周・半日周の周期 12.42 h / 12 h。

use echo_core::units::{Acceleration, Length};
use echo_cosmos::GravitationalParameter;
use echo_cosmos::tides::TideError;
use echo_cosmos::tides::equilibrium::{
    LoveNumbers, SpecificEnergy, TideSource, combined_tide_extremes, constituent_periods,
    declination_from_obliquity, equilibrium_ocean_height, equilibrium_tide_amplitude,
    equilibrium_tide_height_at_point, tidal_harmonics, tide_generating_potential,
    vertical_displacement,
};
use echo_cosmos::tides::force::tidal_acceleration_linear;

const GM_EARTH: f64 = 3.986_004_418e14;
const GM_MOON: f64 = 4.902_800_1e12;
const GM_SUN: f64 = 1.327_124_4e20;
const EARTH_RADIUS: f64 = 6.371e6;
const MOON_DISTANCE: f64 = 3.844e8;
const SUN_DISTANCE: f64 = 1.496e11;
const DEG: f64 = std::f64::consts::PI / 180.0;

fn gm(value: f64) -> GravitationalParameter {
    GravitationalParameter::from_m3_per_s2(value)
}

fn pos(x: f64, y: f64, z: f64) -> [Length; 3] {
    [Length::new(x), Length::new(y), Length::new(z)]
}

fn earth_gravity() -> Acceleration {
    Acceleration::new(GM_EARTH / (EARTH_RADIUS * EARTH_RADIUS))
}

#[test]
fn potential_gradient_equals_linear_tidal_acceleration() {
    // W₂ を数値微分したものが一次近似の潮汐加速度に一致することを確かめる。
    let body_gm = gm(GM_MOON);
    let body = pos(1.2e8, -2.4e8, 3.0e8);
    let point = pos(2.0e6, 3.0e6, -1.0e6);
    let linear =
        tidal_acceleration_linear(body_gm, body, pos(0.0, 0.0, 0.0), point).expect("field");
    let step = 1.0;
    let mut grad = [0.0; 3];
    for k in 0..3 {
        let mut plus = point;
        let mut minus = point;
        plus[k] = Length::new(point[k].value() + step);
        minus[k] = Length::new(point[k].value() - step);
        let wp = tide_generating_potential(body_gm, body, plus).expect("W+");
        let wm = tide_generating_potential(body_gm, body, minus).expect("W-");
        grad[k] = (wp.value() - wm.value()) / (2.0 * step);
    }
    let scale =
        (linear[0].value().powi(2) + linear[1].value().powi(2) + linear[2].value().powi(2)).sqrt();
    for k in 0..3 {
        assert!(
            (grad[k] - linear[k].value()).abs() < 1e-9 * scale,
            "component {k}: gradient {} vs linear {}",
            grad[k],
            linear[k].value()
        );
    }
}

#[test]
fn potential_has_positive_axis_and_negative_equator_minus_half() {
    let body_gm = gm(GM_MOON);
    let body = pos(MOON_DISTANCE, 0.0, 0.0);
    let r = EARTH_RADIUS;
    let sub = tide_generating_potential(body_gm, body, pos(r, 0.0, 0.0)).expect("sub");
    let anti = tide_generating_potential(body_gm, body, pos(-r, 0.0, 0.0)).expect("anti");
    let equator = tide_generating_potential(body_gm, body, pos(0.0, r, 0.0)).expect("equator");
    let max = SpecificEnergy::new(GM_MOON * r * r / MOON_DISTANCE.powi(3));
    assert!((sub.value() / max.value() - 1.0).abs() < 1e-14);
    assert!((anti.value() / max.value() - 1.0).abs() < 1e-14);
    assert!((equator.value() / max.value() + 0.5).abs() < 1e-14);
    // 極軸方向（天体方向に垂直な第 3 の方向）も -1/2。
    let polar = tide_generating_potential(body_gm, body, pos(0.0, 0.0, r)).expect("polar");
    assert!((polar.value() / max.value() + 0.5).abs() < 1e-14);
}

#[test]
fn rigid_earth_amplitudes_match_moon_036_m_and_sun_016_m() {
    let gravity = earth_gravity();
    let g = gravity.value();
    // g = GM/R² ≈ 9.82 m s⁻²（カード PH-18-004 §4）。
    assert!((g - 9.82).abs() < 0.01, "surface gravity {g}");

    let rigid = LoveNumbers::rigid();
    let moon = equilibrium_tide_amplitude(
        gm(GM_MOON),
        Length::new(MOON_DISTANCE),
        gm(GM_EARTH),
        Length::new(EARTH_RADIUS),
        rigid,
    )
    .expect("moon amplitude");
    let sun = equilibrium_tide_amplitude(
        gm(GM_SUN),
        Length::new(SUN_DISTANCE),
        gm(GM_EARTH),
        Length::new(EARTH_RADIUS),
        rigid,
    )
    .expect("sun amplitude");

    // 式：A = (GM_body/GM_planet) R⁴/d³（剛体、h₂ = k₂ = 0）。
    let moon_formula = (GM_MOON / GM_EARTH) * EARTH_RADIUS.powi(4) / MOON_DISTANCE.powi(3);
    let sun_formula = (GM_SUN / GM_EARTH) * EARTH_RADIUS.powi(4) / SUN_DISTANCE.powi(3);
    assert!((moon.value() - moon_formula).abs() < 1e-14 * moon_formula);
    assert!((sun.value() - sun_formula).abs() < 1e-14 * sun_formula);
    assert!(
        (0.34..0.38).contains(&moon.value()),
        "moon amplitude {}",
        moon.value()
    );
    assert!(
        (0.15..0.17).contains(&sun.value()),
        "sun amplitude {}",
        sun.value()
    );
    assert!((moon.value() - 0.36).abs() < 0.01, "moon {}", moon.value());
    assert!((sun.value() - 0.16).abs() < 0.01, "sun {}", sun.value());

    // W₂/g の直接値（軸上の点）と最大振幅が一致する。
    let max_w = tide_generating_potential(
        gm(GM_MOON),
        pos(MOON_DISTANCE, 0.0, 0.0),
        pos(EARTH_RADIUS, 0.0, 0.0),
    )
    .expect("W");
    let height_at_sub = equilibrium_ocean_height(max_w, gravity, rigid).expect("height");
    assert!((height_at_sub.value() - moon.value()).abs() < 1e-14 * moon.value());

    // h₂・k₂ の効果：剛体 → (1 + k₂ − h₂) 倍、流体の平衡形（h₂ = 1 + k₂）で海面潮位は 0。
    let deform = LoveNumbers { h2: 0.6, k2: 0.3 };
    let moon_deform = equilibrium_tide_amplitude(
        gm(GM_MOON),
        Length::new(MOON_DISTANCE),
        gm(GM_EARTH),
        Length::new(EARTH_RADIUS),
        deform,
    )
    .expect("deform amplitude");
    assert!((moon_deform.value() - 0.7 * moon.value()).abs() < 1e-14 * moon.value());
    let solid = vertical_displacement(max_w, gravity, deform).expect("solid");
    assert!((solid.value() - 0.6 * height_at_sub.value()).abs() < 1e-14 * height_at_sub.value());
    let fluid_height = equilibrium_ocean_height(max_w, gravity, LoveNumbers { h2: 1.3, k2: 0.3 })
        .expect("fluid height");
    assert!(fluid_height.value().abs() < 1e-15 * height_at_sub.value());
}

#[test]
fn invalid_inputs_return_errors() {
    assert_eq!(
        equilibrium_tide_amplitude(
            gm(GM_MOON),
            Length::new(0.0),
            gm(GM_EARTH),
            Length::new(EARTH_RADIUS),
            LoveNumbers::rigid()
        ),
        Err(TideError::InvalidParameter(
            "distance, radius and planet GM must be positive and finite"
        ))
    );
    let w = tide_generating_potential(
        gm(GM_MOON),
        pos(MOON_DISTANCE, 0.0, 0.0),
        pos(1.0, 0.0, 0.0),
    )
    .expect("W");
    assert!(matches!(
        equilibrium_ocean_height(w, Acceleration::new(-1.0), LoveNumbers::rigid()),
        Err(TideError::InvalidParameter(_))
    ));
    assert_eq!(
        tide_generating_potential(gm(GM_MOON), pos(0.0, 0.0, 0.0), pos(1.0, 0.0, 0.0)),
        Err(TideError::ZeroDistance)
    );
    assert!(matches!(
        declination_from_obliquity(2.0, 0.0),
        Err(TideError::InvalidParameter(_))
    ));
}

#[test]
fn spring_and_neap_extremes_match_aligned_and_quadrature_formulas() {
    let gravity = earth_gravity();
    let rigid = LoveNumbers::rigid();
    let moon_source = TideSource {
        gm: gm(GM_MOON),
        position: pos(MOON_DISTANCE, 0.0, 0.0),
    };
    let am = (GM_MOON / GM_EARTH) * EARTH_RADIUS.powi(4) / MOON_DISTANCE.powi(3);
    let asun = (GM_SUN / GM_EARTH) * EARTH_RADIUS.powi(4) / SUN_DISTANCE.powi(3);

    // 大潮：月と太陽が同じ方向（朔望）。新月・満月では向きが逆でも P₂ は同じ。
    let spring_sources = [
        moon_source,
        TideSource {
            gm: gm(GM_SUN),
            position: pos(SUN_DISTANCE, 0.0, 0.0),
        },
    ];
    let spring = combined_tide_extremes(&spring_sources, Length::new(EARTH_RADIUS), gravity, rigid)
        .expect("spring");
    let spring_amp = am + asun;
    assert!((spring.high.value() - spring_amp).abs() < 1e-13 * spring_amp);
    assert!((spring.low.value() + 0.5 * spring_amp).abs() < 1e-13 * spring_amp);
    assert!((spring.range.value() - 1.5 * spring_amp).abs() < 1e-13 * spring_amp);

    // 満月（反対方向）でも P₂ は同じなので同じ極値。
    let full_moon_sources = [
        moon_source,
        TideSource {
            gm: gm(GM_SUN),
            position: pos(-SUN_DISTANCE, 0.0, 0.0),
        },
    ];
    let full = combined_tide_extremes(
        &full_moon_sources,
        Length::new(EARTH_RADIUS),
        gravity,
        rigid,
    )
    .expect("full moon");
    assert!((full.high.value() - spring.high.value()).abs() < 1e-13 * spring_amp);
    assert!((full.low.value() - spring.low.value()).abs() < 1e-13 * spring_amp);

    // 小潮：月と太陽が直交（上弦・下弦）。直交では月の軸が最大、z 軸が最小。
    let neap_sources = [
        moon_source,
        TideSource {
            gm: gm(GM_SUN),
            position: pos(0.0, SUN_DISTANCE, 0.0),
        },
    ];
    let neap = combined_tide_extremes(&neap_sources, Length::new(EARTH_RADIUS), gravity, rigid)
        .expect("neap");
    let expected_high = am - 0.5 * asun;
    let expected_low = -0.5 * (am + asun);
    assert!((neap.high.value() - expected_high).abs() < 1e-13 * spring_amp);
    assert!((neap.low.value() - expected_low).abs() < 1e-13 * spring_amp);
    assert!((neap.range.value() - 1.5 * am).abs() < 1e-13 * spring_amp);

    // 大潮の振幅は小潮より大きい（振幅比 1 + A_s/A_m ≈ 1.46、range 比も同じ）。
    assert!(spring.high.value() > neap.high.value());
    assert!(spring.range.value() > neap.range.value());
    let ratio = spring.range.value() / neap.range.value();
    assert!((ratio - (1.0 + asun / am)).abs() < 1e-12);
    assert!((1.4..1.5).contains(&ratio), "spring/neap ratio {ratio}");

    // Love 数はすべての高さを一様に (1 + k₂ − h₂) 倍する。
    let love = LoveNumbers { h2: 0.5, k2: 0.2 };
    let scaled = combined_tide_extremes(&spring_sources, Length::new(EARTH_RADIUS), gravity, love)
        .expect("scaled");
    assert!((scaled.high.value() - 0.7 * spring.high.value()).abs() < 1e-13 * spring_amp);
    assert!((scaled.low.value() - 0.7 * spring.low.value()).abs() < 1e-13 * spring_amp);
}

#[test]
fn combined_extremes_match_sampled_surface_for_arbitrary_directions() {
    let sources = [
        TideSource {
            gm: gm(GM_MOON),
            position: pos(
                0.3 * MOON_DISTANCE,
                0.4 * MOON_DISTANCE,
                0.866 * MOON_DISTANCE,
            ),
        },
        TideSource {
            gm: gm(GM_SUN),
            position: pos(-0.5 * SUN_DISTANCE, 0.7 * SUN_DISTANCE, 0.51 * SUN_DISTANCE),
        },
    ];
    let gravity = earth_gravity();
    let love = LoveNumbers { h2: 0.2, k2: 0.1 };
    let extremes = combined_tide_extremes(&sources, Length::new(EARTH_RADIUS), gravity, love)
        .expect("extremes");

    // 球面上の決定的な標本（黄金角のらせん）で標本最大・最小を求める。
    let n = 20_000usize;
    let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let mut sample_high = f64::NEG_INFINITY;
    let mut sample_low = f64::INFINITY;
    for i in 0..n {
        let z = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
        let r = (1.0 - z * z).max(0.0).sqrt();
        let phi = golden * i as f64;
        let point = pos(
            EARTH_RADIUS * r * phi.cos(),
            EARTH_RADIUS * r * phi.sin(),
            EARTH_RADIUS * z,
        );
        let mut height = 0.0;
        for source in &sources {
            let w = tide_generating_potential(source.gm, source.position, point).expect("W");
            height += equilibrium_ocean_height(w, gravity, love)
                .expect("h")
                .value();
        }
        sample_high = sample_high.max(height);
        sample_low = sample_low.min(height);
    }
    let amplitude = extremes.high.value() - extremes.low.value();
    // 標本は解析極値を超えない。密な標本は解析極値に近づく。
    assert!(sample_high <= extremes.high.value() + 1e-12 * amplitude);
    assert!(
        sample_low >= extremes.low.value() - 1e-12 * amplitude,
        "sample low {sample_low} vs analytic {} (high sample {sample_high}, analytic {})",
        extremes.low.value(),
        extremes.high.value()
    );
    assert!(
        (extremes.high.value() - sample_high).abs() < 2e-4 * amplitude,
        "sample high {} vs analytic {}",
        sample_high,
        extremes.high.value()
    );
    assert!(
        (sample_low - extremes.low.value()).abs() < 2e-4 * amplitude,
        "sample low {} vs analytic {}",
        sample_low,
        extremes.low.value()
    );
}

#[test]
fn harmonic_decomposition_matches_direct_p2_for_non_degenerate_angles() {
    let latitudes = [0.0, 23.44 * DEG, 45.0 * DEG, -60.0 * DEG, 80.0 * DEG];
    let declinations = [0.0, 23.44 * DEG, -15.0 * DEG, 10.0 * DEG];
    let hours = [
        0.0,
        0.3,
        1.1,
        std::f64::consts::FRAC_PI_2,
        2.7,
        std::f64::consts::PI,
    ];
    let mut max_err = 0.0_f64;
    for &lat in &latitudes {
        for &decl in &declinations {
            let h = tidal_harmonics(lat, decl);
            for &hour in &hours {
                let cos_psi = lat.sin() * decl.sin() + lat.cos() * decl.cos() * hour.cos();
                let direct = 0.5 * (3.0 * cos_psi * cos_psi - 1.0);
                let got = h.value_at(hour);
                max_err = max_err.max((got - direct).abs());
                assert!(
                    (got - direct).abs() < 1e-13,
                    "lat={lat} decl={decl} H={hour}: got {got} direct {direct}"
                );
            }
            // 係数の独立な三角関数表現。
            assert!((h.diurnal - 0.75 * (2.0 * lat).sin() * (2.0 * decl).sin()).abs() < 1e-15);
            assert!((h.semidiurnal - 0.75 * lat.cos().powi(2) * decl.cos().powi(2)).abs() < 1e-15);
        }
    }
    assert!(max_err < 1e-13);
}

#[test]
fn diurnal_inequality_is_zero_at_declination_zero_and_nonzero_with_declination() {
    let hour = 0.0;
    let anti = std::f64::consts::PI;
    let lat = 45.0 * DEG;
    let h0 = tidal_harmonics(lat, 0.0);
    assert!(h0.diurnal.abs() < 1e-15);
    assert!(h0.diurnal_inequality().abs() < 1e-15);
    assert!((h0.value_at(hour) - h0.value_at(anti)).abs() < 1e-15);

    let decl = 23.44 * DEG;
    let h = tidal_harmonics(lat, decl);
    let diff = h.value_at(hour) - h.value_at(anti);
    assert!(diff.abs() > 0.5, "diurnal inequality {diff}");
    assert!((diff - h.diurnal_inequality()).abs() < 1e-14);
    assert!((diff - 1.5 * (2.0 * lat).sin() * (2.0 * decl).sin()).abs() < 1e-13);
    // 赤道では P₂ の日周項は sin 2φ = 0 で消える。
    let equator = tidal_harmonics(0.0, decl);
    assert!(equator.diurnal.abs() < 1e-15);
}

#[test]
fn axial_tilt_creates_seasonal_declination_and_diurnal_inequality() {
    let tilt = 23.44 * DEG;
    let expected = [
        (0.0, 0.0),
        (std::f64::consts::FRAC_PI_2, tilt),
        (std::f64::consts::PI, 0.0),
        (1.5 * std::f64::consts::PI, -tilt),
        (std::f64::consts::TAU, 0.0),
    ];
    for &(lon, decl) in &expected {
        let got = declination_from_obliquity(tilt, lon).expect("declination");
        assert!(
            (got - decl).abs() < 1e-14,
            "L={lon}: got {got} expected {decl}"
        );
        let identity = tilt.sin() * lon.sin();
        assert!((got.sin() - identity).abs() < 1e-14);
    }
    // 任意の公転黄経でも sin δ = sin ε sin L。
    for &lon in &[0.4, 1.3, 2.6, 4.0, 5.5] {
        let decl = declination_from_obliquity(tilt, lon).expect("declination");
        assert!((decl.sin() - tilt.sin() * lon.sin()).abs() < 1e-14);
    }

    // 春分（δ = 0）では日周不等が消え、夏至（δ = ε）では現れる。
    let lat = 45.0 * DEG;
    let equinox = tidal_harmonics(
        lat,
        declination_from_obliquity(tilt, 0.0).expect("equinox declination"),
    );
    let solstice = tidal_harmonics(
        lat,
        declination_from_obliquity(tilt, std::f64::consts::FRAC_PI_2)
            .expect("solstice declination"),
    );
    assert!(equinox.diurnal_inequality().abs() < 1e-15);
    assert!(solstice.diurnal_inequality().abs() > 0.5);

    // 実際の平衡潮位でも、太陽の子午線通過と反対側の高さの差が調和係数と一致する。
    let rigid = LoveNumbers::rigid();
    let source_gm = gm(GM_SUN);
    let gravity = earth_gravity();
    let sun_amp = (GM_SUN / GM_EARTH) * EARTH_RADIUS.powi(4) / SUN_DISTANCE.powi(3);
    let point = pos(EARTH_RADIUS * lat.cos(), 0.0, EARTH_RADIUS * lat.sin());
    let body_at_hour = |hour: f64, decl: f64| {
        let dir = [
            decl.cos() * hour.cos() * SUN_DISTANCE,
            decl.cos() * hour.sin() * SUN_DISTANCE,
            decl.sin() * SUN_DISTANCE,
        ];
        equilibrium_tide_height_at_point(
            source_gm,
            pos(dir[0], dir[1], dir[2]),
            point,
            gravity,
            rigid,
        )
        .expect("sun tide")
        .value()
    };
    let decl = declination_from_obliquity(tilt, std::f64::consts::FRAC_PI_2)
        .expect("solstice declination");
    let diff = body_at_hour(0.0, decl) - body_at_hour(std::f64::consts::PI, decl);
    let expected_diff = sun_amp * solstice.diurnal_inequality();
    assert!(
        (diff - expected_diff).abs() < 1e-12 * expected_diff.abs(),
        "tide height difference {diff} vs {expected_diff}"
    );
    assert!(diff.abs() > 0.01, "solar diurnal inequality {diff} m");
    let equinox_diff = body_at_hour(0.0, 0.0) - body_at_hour(std::f64::consts::PI, 0.0);
    assert!(equinox_diff.abs() < 1e-15);
}

#[test]
fn constituent_periods_match_lunar_1242h_and_solar_12h() {
    let sidereal_day = 86_164.090_5_f64;
    let omega = std::f64::consts::TAU / sidereal_day;
    let n_moon = ((GM_EARTH + GM_MOON) / MOON_DISTANCE.powi(3)).sqrt();
    let n_sun = ((GM_EARTH + GM_SUN) / SUN_DISTANCE.powi(3)).sqrt();
    let moon = constituent_periods(omega, n_moon).expect("lunar periods");
    let sun = constituent_periods(omega, n_sun).expect("solar periods");
    let moon_semidiurnal_h = moon.semidiurnal.value() / 3600.0;
    let sun_semidiurnal_h = sun.semidiurnal.value() / 3600.0;
    assert!(
        (12.35..12.50).contains(&moon_semidiurnal_h),
        "lunar semidiurnal period {moon_semidiurnal_h} h"
    );
    assert!(
        (11.95..12.05).contains(&sun_semidiurnal_h),
        "solar semidiurnal period {sun_semidiurnal_h} h"
    );
    assert!((moon_semidiurnal_h - 12.42).abs() < 0.05);
    assert!((sun_semidiurnal_h - 12.0).abs() < 0.05);
    // 日周は半日周の 2 倍。独立に 2π/(ω − n) と比較。
    assert!((moon.diurnal.value() / moon.semidiurnal.value() - 2.0).abs() < 1e-14);
    let expected_moon_day = 2.0 * std::f64::consts::PI / (omega - n_moon);
    assert!((moon.diurnal.value() - expected_moon_day).abs() < 1e-8 * expected_moon_day);
    // 月の潮汐日は太陽の潮汐日より長い（約 24.84 h 対 24 h）。
    assert!(moon.diurnal.value() > sun.diurnal.value());
    assert!(moon_semidiurnal_h > sun_semidiurnal_h);

    // 同期では周期が定義できない。
    assert!(matches!(
        constituent_periods(omega, omega),
        Err(TideError::InvalidParameter(_))
    ));
    assert!(matches!(
        constituent_periods(f64::NAN, omega),
        Err(TideError::InvalidParameter(_))
    ));
}
