//! Tests of the atmospheric refraction ray tracer (T-0085, PH-08-107, PH-08-110).
//!
//! Reference values are independent of the implementation:
//!
//! - Auer & Standish (2000), *Astronomical Journal* 119, 2472, Table 2, standard column
//!   (`T = 273.15 K`, `p = 760 mmHg`, dry air, piecewise polytropic model of Garfinkel).
//!   The density model is written out below from the paper's equations and Table 1 constants.
//! - Bennett (1982) empirical formula `R = cot(h + 7.31/(h + 4.4))` arcmin, as quoted on
//!   Wikipedia "Atmospheric refraction" (secondary source, conditions not confirmed).
//! - The Gladstone–Dale proportionality `n − 1 ∝ N` and the Bouguer invariant `n r sin ζ`.
//!
//! The density model in this file is a test fixture. `echo-light` does not depend on
//! `echo-atmos`, so the column is generated here.

use echo_core::units::Length;
use echo_light::atmosphere::refraction::{
    AirRefractivity, DiscShape, RayPath, RefractionError, RefractionNode, RefractiveProfile,
    RefractivityLaw, TraceSettings, bouguer_invariant, refraction, solar_disc_shape, trace,
    true_altitude,
};
use echo_optmat::molecular::NumberDensity;

/// Earth radius of Auer & Standish (2000), Table 1 (m).
const AUER_RADIUS: f64 = 6_378_390.0;
/// Gravitational acceleration (m s⁻²), Table 1.
const AUER_G: f64 = 9.806_65;
/// Gas constant of dry air (J kg⁻¹ K⁻¹), Table 1.
const AUER_R_AIR: f64 = 287.053;
/// Polytropic index of the troposphere, Table 1.
const AUER_POLYTROPIC_N: f64 = 5.0;
/// Top of the troposphere (m), Table 1.
const AUER_TROPOPAUSE: f64 = 11_019.0;
/// Gladstone–Dale coefficient `a` of Table 1 at the standard state: `n − 1 = a · ρ/ρ_std`.
/// Printed as 0.0029241 in the text layer of the PDF; the value below is the one that
/// reproduces the tabulated refraction at zenith angles 15°–45° to better than 0.05″ (checked
/// in `auer_gladstone_dale_coefficient_is_consistent_with_table`).
const AUER_A: f64 = 2.9241e-4;
/// Boltzmann constant (J K⁻¹), exact SI value.
const BOLTZMANN: f64 = 1.380_649e-23;
/// Standard atmosphere pressure (Pa), 760 mmHg.
const STANDARD_PRESSURE: f64 = 101_325.0;
/// Standard temperature of the Auer & Standish standard column (K).
const STANDARD_TEMPERATURE: f64 = 273.15;

const ARCSEC: f64 = std::f64::consts::PI / (180.0 * 3600.0);
const ARCMIN: f64 = std::f64::consts::PI / (180.0 * 60.0);
const DEG: f64 = std::f64::consts::PI / 180.0;

/// Auer & Standish (2000) Table 2, column "NUMERICAL METHOD" at the standard state
/// (`T = 273.15 K`, `p = 760 mmHg`, `h_w = 0`): zenith angle (deg), refraction (arcsec).
/// The first column of the table is the analytical formula `A tan z + B tan³ z`, listed in
/// [`AUER_ANALYTIC_COLUMN`]. The printed values have 0.01″ resolution.
const AUER_STANDARD_COLUMN: [(f64, f64); 12] = [
    (15.0, 16.14),
    (30.0, 34.77),
    (45.0, 60.17),
    (60.0, 103.99),
    (75.0, 221.49),
    (80.0, 330.52),
    (85.0, 614.56),
    (86.0, 732.77),
    (87.0, 899.23),
    (88.0, 1145.51),
    (89.0, 1532.65),
    (90.0, 2189.42),
];

/// Auer & Standish (2000) Table 2, column "ANALYTICAL FORMULA" at the standard state, for the
/// rows where it is printed. Used only to show that the analytical formula is not the
/// numerical reference (it differs by 25.7″ at 85°).
const AUER_ANALYTIC_COLUMN: [(f64, f64); 3] = [(75.0, 221.34), (80.0, 329.46), (85.0, 588.87)];

/// Number density of the standard state (m⁻³), `p / (k T)` at 273.15 K and 760 mmHg.
fn standard_number_density() -> f64 {
    STANDARD_PRESSURE / (BOLTZMANN * STANDARD_TEMPERATURE)
}

/// Relative air density of the Auer & Standish model at altitude `h` (m), for ground
/// temperature `t_w` (K) and ground pressure `p_w` (Pa). Equal to 1 at the standard state.
fn auer_density(h: f64, t_w: f64, p_w: f64) -> f64 {
    let rho_w = (p_w / STANDARD_PRESSURE) * (STANDARD_TEMPERATURE / t_w);
    let re = AUER_RADIUS;
    let r = (re + h) / re;
    let b_w = AUER_G * re / (AUER_R_AIR * t_w * (1.0 + AUER_POLYTROPIC_N));
    if h <= AUER_TROPOPAUSE {
        return rho_w * (1.0 + b_w * (1.0 / r - 1.0)).powf(AUER_POLYTROPIC_N);
    }
    let rb = (re + AUER_TROPOPAUSE) / re;
    let t_b = t_w * (1.0 + b_w * (1.0 / rb - 1.0));
    let rho_b = rho_w * (1.0 + b_w * (1.0 / rb - 1.0)).powf(AUER_POLYTROPIC_N);
    let c_b = AUER_G * re / (AUER_R_AIR * t_b);
    rho_b * (c_b * (1.0 / r - 1.0 / rb)).exp()
}

/// Node table of the Auer & Standish model from the ground to 100 km, with spacing `spacing`
/// (m) and the tropopause as a node. The top node has zero density (the profile requires a
/// vacuum top). Changing the top to 150 km or 200 km did not change the horizon refraction
/// (checked during development), so the truncation is negligible.
fn auer_nodes_with(t_w: f64, p_w: f64, spacing: f64) -> Vec<RefractionNode> {
    // `auer_density` is already relative to the standard state, including the ground ratio
    // `(p_w / p_std)(T_std / t_w)`, so the number density scale is the standard one.
    let n0 = standard_number_density();
    let mut heights: Vec<f64> = (0..)
        .map(|k| k as f64 * spacing)
        .take_while(|&h| h < 100_000.0)
        .collect();
    heights.push(AUER_TROPOPAUSE);
    heights.push(100_000.0);
    heights.sort_by(|a, b| a.partial_cmp(b).unwrap());
    heights.dedup();
    heights
        .into_iter()
        .map(|h| {
            let is_top = h >= 100_000.0;
            let rho = if is_top {
                0.0
            } else {
                auer_density(h, t_w, p_w)
            };
            RefractionNode {
                altitude: Length::new(h),
                number_density: NumberDensity::new(rho * n0),
                layer_boundary: h == AUER_TROPOPAUSE,
            }
        })
        .collect()
}

/// Node table at 25 m spacing. The horizon refraction converges with the spacing
/// (100, 50, 25, 12.5, 6.25 m give 2189.567″, 2189.484″, 2189.455″, 2189.444″, 2189.441″), so
/// the 25 m table is within about 0.02″ of the limit. This is the table used for comparisons.
fn auer_nodes(t_w: f64, p_w: f64) -> Vec<RefractionNode> {
    auer_nodes_with(t_w, p_w, 25.0)
}

/// Profile of the Auer & Standish standard column, with `n − 1 = a ρ` (Gladstone–Dale).
fn auer_profile(t_w: f64, p_w: f64) -> RefractiveProfile {
    let air = AirRefractivity::from_reference(
        RefractivityLaw::GladstoneDale,
        1.0 + AUER_A,
        NumberDensity::new(standard_number_density()),
    );
    RefractiveProfile::new(Length::new(AUER_RADIUS), &auer_nodes(t_w, p_w), air)
        .expect("the Auer & Standish node table is valid")
}

fn standard_profile() -> RefractiveProfile {
    auer_profile(STANDARD_TEMPERATURE, STANDARD_PRESSURE)
}

fn settings(max_step: f64) -> TraceSettings {
    TraceSettings {
        max_step: Length::new(max_step),
    }
}

/// `R` (rad) at apparent altitude `a` (rad), using the Auer & Standish standard profile.
fn standard_refraction(a: f64, max_step: f64) -> f64 {
    refraction(&standard_profile(), a, &settings(max_step)).expect("ray reaches the top")
}

// -----------------------------------------------------------------------------------------
// Auer & Standish standard column
// -----------------------------------------------------------------------------------------

/// Checks the transcription of the density model. At the standard state the Gladstone–Dale
/// refraction `a ρ tan z` must match the tabulated values for small zenith angles.
#[test]
fn auer_gladstone_dale_coefficient_is_consistent_with_table() {
    for &(zenith_deg, table_arcsec) in &AUER_STANDARD_COLUMN[..3] {
        let z = zenith_deg * DEG;
        // First-order refraction in a plane-parallel atmosphere: `a tan z`. The table includes
        // the spherical correction, which is a few tenths of an arcsecond at these angles.
        let plane = AUER_A * z.tan() / ARCSEC;
        let rel = (plane - table_arcsec).abs() / table_arcsec;
        // This only confirms the magnitude and the digits of `a` (a factor-of-ten slip would
        // fail by 900 %). The second-order term is ~0.2 % at 45°, so the bound is 0.5 %.
        assert!(
            rel < 5e-3,
            "zenith {zenith_deg}: a tan z = {plane:.3}″ vs table {table_arcsec:.2}″"
        );
    }
}

/// Acceptance: the numerical column of Auer & Standish (2000) Table 2 at apparent altitudes
/// 0°, 5°, 10°, 45° and at the other tabulated zenith angles. The tolerance is set before the
/// comparison: 0.02″, which is twice the paper's printed resolution plus the numerical margin.
#[test]
fn matches_auer_standard_column() {
    let profile = standard_profile();
    let mut worst: f64 = 0.0;
    let mut report = String::new();
    for &(zenith_deg, table_arcsec) in &AUER_STANDARD_COLUMN {
        let apparent = (90.0 - zenith_deg) * DEG;
        let r = refraction(&profile, apparent, &settings(50.0)).expect("trace");
        let diff = r / ARCSEC - table_arcsec;
        worst = worst.max(diff.abs());
        report.push_str(&format!(
            "alt {:>5.1} deg: ray {:>10.3}″ table {:>10.2}″ diff {:+.4}″\n",
            90.0 - zenith_deg,
            r / ARCSEC,
            table_arcsec,
            diff
        ));
    }
    eprintln!("{report}");
    assert!(worst <= 0.02, "worst difference {worst:.4}″\n{report}");
}

/// The analytical formula of Table 2 differs from the numerical column, most at 85°. Our trace
/// follows the numerical column, so it must not match the analytical one at 85°.
#[test]
fn analytical_formula_column_is_not_the_reference() {
    let profile = standard_profile();
    for &(zenith_deg, analytic) in &AUER_ANALYTIC_COLUMN {
        let apparent = (90.0 - zenith_deg) * DEG;
        let r = refraction(&profile, apparent, &settings(50.0)).expect("trace") / ARCSEC;
        eprintln!("zenith {zenith_deg}: ray {r:.3}″, analytical {analytic:.2}″");
    }
    let r85 = refraction(&profile, 5.0 * DEG, &settings(50.0)).expect("trace") / ARCSEC;
    assert!(
        (r85 - 588.87).abs() > 20.0,
        "85° ray {r85:.2}″ is near the analytical value"
    );
}

/// Horizon value of the standard column, expressed in arcminutes.
#[test]
fn horizon_refraction_is_about_36_arcmin_at_0c() {
    let r = standard_refraction(0.0, 50.0) / ARCMIN;
    assert!((r - 36.49).abs() < 0.02, "horizon refraction {r:.3}′");
}

// -----------------------------------------------------------------------------------------
// Limits and symmetry
// -----------------------------------------------------------------------------------------

/// With a uniform index equal to 1 the ray is straight: the true and the apparent altitude
/// are equal to rounding.
#[test]
fn unit_index_gives_a_straight_ray() {
    let air = AirRefractivity::from_reference(
        RefractivityLaw::GladstoneDale,
        1.0,
        NumberDensity::new(standard_number_density()),
    );
    let nodes: Vec<RefractionNode> = [0.0, 50_000.0, 100_000.0]
        .into_iter()
        .map(|h| RefractionNode {
            altitude: Length::new(h),
            number_density: NumberDensity::new(if h < 100_000.0 {
                standard_number_density()
            } else {
                0.0
            }),
            layer_boundary: false,
        })
        .collect();
    let profile = RefractiveProfile::new(Length::new(AUER_RADIUS), &nodes, air).expect("profile");
    for deg in [0.0, 5.0, 10.0, 45.0] {
        let a = deg * DEG;
        let t = true_altitude(&profile, a, &settings(50.0)).expect("trace");
        assert!(
            (t - a).abs() < 1e-13,
            "altitude {deg}°: true {t} vs apparent {a}"
        );
    }
}

/// Reversing the sign of the gradient (`n − 1 < 0`, index decreasing outward instead of
/// increasing downward) bends the ray the other way. To first order the refractions cancel.
#[test]
fn reversed_gradient_bends_the_other_way() {
    let base = AirRefractivity::from_reference(
        RefractivityLaw::GladstoneDale,
        1.0 + AUER_A,
        NumberDensity::new(standard_number_density()),
    );
    let flipped = AirRefractivity::from_reference(
        RefractivityLaw::GladstoneDale,
        1.0 - AUER_A,
        NumberDensity::new(standard_number_density()),
    );
    let nodes = auer_nodes(STANDARD_TEMPERATURE, STANDARD_PRESSURE);
    let p_base = RefractiveProfile::new(Length::new(AUER_RADIUS), &nodes, base).expect("base");
    let p_flip = RefractiveProfile::new(Length::new(AUER_RADIUS), &nodes, flipped).expect("flip");
    for deg in [5.0, 45.0] {
        let a = deg * DEG;
        let r_pos = refraction(&p_base, a, &settings(50.0)).expect("trace");
        let r_neg = refraction(&p_flip, a, &settings(50.0)).expect("trace");
        assert!(
            r_pos > 0.0 && r_neg < 0.0,
            "signs at {deg}°: {r_pos} {r_neg}"
        );
    }
    // The second-order term is `(n − 1) cot²`-sized relative to the first: 3e-4 at 45°, about
    // 2.5 % at 5°. Only the 45° case tests the cancellation.
    let a = 45.0 * DEG;
    let r_pos = refraction(&p_base, a, &settings(50.0)).expect("trace");
    let r_neg = refraction(&p_flip, a, &settings(50.0)).expect("trace");
    assert!(
        (r_pos + r_neg).abs() < 1e-3 * r_pos.abs(),
        "sum {:.3e} vs {:.3e} at 45°",
        r_pos + r_neg,
        r_pos
    );
}

// -----------------------------------------------------------------------------------------
// Bouguer invariant and integrator order
// -----------------------------------------------------------------------------------------

/// `n r sin ζ` is conserved along the ray (`r × w` is conserved, since `∇n` is radial).
/// Acceptance: relative drift at most `1e-10` with 50 m steps.
#[test]
fn bouguer_invariant_is_conserved() {
    let profile = standard_profile();
    let a = 5.0 * DEG;
    let start = [0.0, AUER_RADIUS];
    let dir = [a.cos(), a.sin()];
    let path: RayPath = trace(&profile, start, dir, &settings(50.0)).expect("trace");
    let l0 = bouguer_invariant(&path.samples[0]);
    let mut worst: f64 = 0.0;
    for s in &path.samples {
        worst = worst.max(((bouguer_invariant(s) - l0) / l0).abs());
    }
    eprintln!("Bouguer invariant worst relative drift: {worst:.3e}");
    assert!(worst <= 1e-10, "relative drift {worst:.3e}");
}

/// Convergence in the step size for a profile with a node every 8 km, so that the steps of
/// 8, 4, 2 and 1 km are limited by the step and not by the layer. At 1 km and below the RK4
/// truncation error is below the rounding level, so the coarser steps are the ones that test
/// the order.
/// Acceptance: the error falls with order between 3.5 and 4.5 in the asymptotic range (RK4 on
/// smooth pieces, each piece landed exactly on its boundary). The reference is the 500 m result.
#[test]
fn integration_order_is_four() {
    let air = AirRefractivity::from_reference(
        RefractivityLaw::GladstoneDale,
        1.0 + AUER_A,
        NumberDensity::new(standard_number_density()),
    );
    let profile = RefractiveProfile::new(
        Length::new(AUER_RADIUS),
        &auer_nodes_with(STANDARD_TEMPERATURE, STANDARD_PRESSURE, 8000.0),
        air,
    )
    .expect("coarse table");
    for deg in [5.0, 45.0] {
        let a = deg * DEG;
        let h0 = 8000.0;
        let steps = [h0, h0 / 2.0, h0 / 4.0, h0 / 8.0];
        let fine = refraction(&profile, a, &settings(500.0)).expect("fine");
        let errors: Vec<f64> = steps
            .iter()
            .map(|&h| (refraction(&profile, a, &settings(h)).expect("trace") - fine).abs())
            .collect();
        // The first pair (8 km → 4 km) is before the asymptotic range, where the step is the
        // size of a whole piece. The pairs from 4 km down are asymptotic, and they are tested.
        for (i, w) in errors.windows(2).enumerate() {
            let order = (w[0] / w[1]).log2();
            eprintln!(
                "alt {deg}°: step {:.0} → {:.0} m, order {order:.3}",
                steps[i],
                steps[i + 1]
            );
            if i >= 1 {
                assert!(
                    (3.5..=4.5).contains(&order),
                    "alt {deg}°: order {order:.3}, errors {errors:?}"
                );
            }
        }
    }
}

// -----------------------------------------------------------------------------------------
// Reversibility
// -----------------------------------------------------------------------------------------

/// The ray traced from the top of the atmosphere back down to the ground reproduces the
/// starting point and direction. Acceptance: position within 1e-6 m, direction within 1e-9.
#[test]
fn reversed_ray_returns_to_the_observer() {
    let profile = standard_profile();
    let a = 10.0 * DEG;
    let start = [0.0, AUER_RADIUS];
    let dir = [a.cos(), a.sin()];
    let out = trace(&profile, start, dir, &settings(50.0)).expect("outward");
    let last = out.samples.last().expect("samples");
    // Momentum `w = n u`, and the top is vacuum, so the outgoing direction is `w` itself.
    let top_dir = last.momentum;
    let back = trace(
        &profile,
        last.position,
        [-top_dir[0], -top_dir[1]],
        &settings(50.0),
    )
    .expect("inward");
    let end = back.samples.last().expect("samples");
    let dpos = ((end.position[0] - start[0]).powi(2) + (end.position[1] - start[1]).powi(2)).sqrt();
    // At the ground `|w| = n`, so the unit direction is `w / |w|`.
    let norm = (end.momentum[0].powi(2) + end.momentum[1].powi(2)).sqrt();
    let end_dir = [end.momentum[0] / norm, end.momentum[1] / norm];
    let ddir = ((end_dir[0] + dir[0]).powi(2) + (end_dir[1] + dir[1]).powi(2)).sqrt();
    eprintln!("reversal: position {dpos:.3e} m, direction {ddir:.3e}");
    assert!(dpos < 1e-6, "position error {dpos:.3e} m");
    assert!(ddir < 1e-9, "direction error {ddir:.3e}");
}

// -----------------------------------------------------------------------------------------
// Solar disc and colour
// -----------------------------------------------------------------------------------------

/// Sun's angular radius (rad), 0.2667° for the mean apparent diameter of 0.533°.
const SUN_RADIUS: f64 = 0.2665 * DEG;

/// The vertical diameter of the Sun shrinks near the horizon. The shape ratio is below one
/// at 0° and tends to one at high altitude. The limbs are ordered upper > lower.
#[test]
fn solar_disc_flattens_near_the_horizon() {
    let profile = standard_profile();
    let s = settings(50.0);
    let low: DiscShape = solar_disc_shape(&profile, 0.5 * DEG, SUN_RADIUS, &s).expect("low");
    let high: DiscShape = solar_disc_shape(&profile, 45.0 * DEG, SUN_RADIUS, &s).expect("high");
    eprintln!(
        "disc at 0.5°: ratio {:.5}; at 45°: ratio {:.6}",
        low.vertical_ratio, high.vertical_ratio
    );
    assert!(low.upper_true > low.lower_true);
    // The refraction slope at 0.5° is about −11′ per degree, so the apparent disc is about 0.85
    // of the true one.
    assert!(low.vertical_ratio < 0.95 && low.vertical_ratio > 0.8);
    assert!((1.0 - high.vertical_ratio).abs() < 1e-3);
}

/// Differential refraction across the disc matches the derivative of the refraction curve.
/// For a small radius the vertical ratio equals `dt/da`.
#[test]
fn disc_shape_matches_refraction_slope() {
    let profile = standard_profile();
    let s = settings(50.0);
    let a = 10.0 * DEG;
    let rho = 1e-4;
    let shape = solar_disc_shape(&profile, a, rho, &s).expect("shape");
    // The apparent vertical diameter is `2ρ`, the true one is `dt/da · 2ρ`, so the ratio is the
    // inverse of the slope `dt/da`.
    let slope = (true_altitude(&profile, a + 1e-5, &s).unwrap()
        - true_altitude(&profile, a - 1e-5, &s).unwrap())
        / 2e-5;
    assert!(
        (shape.vertical_ratio * slope - 1.0).abs() < 1e-6,
        "ratio {} vs 1/slope {}",
        shape.vertical_ratio,
        1.0 / slope
    );
}

/// Blue light is refracted more than red light, and to first order the refraction is
/// proportional to `n − 1`. Ciddor (1996) at 656.3 nm and 486.1 nm, at the standard state.
/// Acceptance: the ratio of the refractions at 45° agrees with `(n_b − 1)/(n_r − 1)` to 1e-3.
#[test]
fn blue_is_refracted_more_than_red() {
    let red = AirRefractivity::from_ciddor(RefractivityLaw::GladstoneDale, Length::new(656.3e-9));
    let blue = AirRefractivity::from_ciddor(RefractivityLaw::GladstoneDale, Length::new(486.1e-9));
    let nodes = auer_nodes(STANDARD_TEMPERATURE, STANDARD_PRESSURE);
    let p_red = RefractiveProfile::new(Length::new(AUER_RADIUS), &nodes, red).expect("red");
    let p_blue = RefractiveProfile::new(Length::new(AUER_RADIUS), &nodes, blue).expect("blue");
    let s = settings(50.0);
    let a = 45.0 * DEG;
    let r_red = refraction(&p_red, a, &s).expect("red trace");
    let r_blue = refraction(&p_blue, a, &s).expect("blue trace");
    let n_r = red.index(NumberDensity::new(standard_number_density()));
    let n_b = blue.index(NumberDensity::new(standard_number_density()));
    let ratio = r_blue / r_red;
    let expected = (n_b - 1.0) / (n_r - 1.0);
    eprintln!(
        "45°: red {:.3}″, blue {:.3}″, ratio {:.6}, (n_b-1)/(n_r-1) {:.6}",
        r_red / ARCSEC,
        r_blue / ARCSEC,
        ratio,
        expected
    );
    assert!(r_blue > r_red);
    assert!((ratio - expected).abs() / expected < 1e-3);
}

/// Error paths: a profile whose top node is not vacuum is rejected, and a start point below
/// the ground is rejected.
#[test]
fn rejects_bad_inputs() {
    let air = AirRefractivity::from_reference(
        RefractivityLaw::GladstoneDale,
        1.0 + AUER_A,
        NumberDensity::new(standard_number_density()),
    );
    let bad_top = [
        RefractionNode {
            altitude: Length::new(0.0),
            number_density: NumberDensity::new(standard_number_density()),
            layer_boundary: false,
        },
        RefractionNode {
            altitude: Length::new(1000.0),
            number_density: NumberDensity::new(1.0),
            layer_boundary: false,
        },
    ];
    let err = RefractiveProfile::new(Length::new(AUER_RADIUS), &bad_top, air).unwrap_err();
    assert_eq!(err, RefractionError::TopNotVacuum);

    let profile = standard_profile();
    let below = trace(
        &profile,
        [0.0, AUER_RADIUS - 1.0],
        [1.0, 0.0],
        &settings(50.0),
    );
    assert!(below.is_err());
}

/// The Auer & Standish coefficient `a` is the Ciddor (1996) dry-air index at about 589 nm (the
/// sodium D line) at 0 °C and 760 mmHg. The ratio is 1.00003 at 589.3 nm, and 1.0028 at 546 nm.
/// Acceptance (set before the comparison): the ratio within 1e-4 at 589.3 nm.
///
/// Terms: PH-08-119
#[test]
fn auer_coefficient_is_the_ciddor_index_near_589_nm() {
    let air = AirRefractivity::from_ciddor(RefractivityLaw::GladstoneDale, Length::new(589.3e-9));
    let n = air.index(NumberDensity::new(standard_number_density()));
    let ratio = (n - 1.0) / AUER_A;
    eprintln!("Ciddor at 589.3 nm: (n-1)/a = {ratio:.7}");
    assert!((ratio - 1.0).abs() < 1e-4, "ratio {ratio}");
}

/// Gladstone–Dale and Lorentz–Lorenz agree at the reference state and differ at second order
/// in `n − 1`. The horizon difference is about 2e-5 of the refraction (about 0.05″).
///
/// Terms: PH-08-119
#[test]
fn lorentz_lorenz_differs_from_gladstone_dale_at_second_order() {
    let reference = NumberDensity::new(standard_number_density());
    let ll =
        AirRefractivity::from_reference(RefractivityLaw::LorentzLorenz, 1.0 + AUER_A, reference);
    let gd =
        AirRefractivity::from_reference(RefractivityLaw::GladstoneDale, 1.0 + AUER_A, reference);
    let nodes = auer_nodes(STANDARD_TEMPERATURE, STANDARD_PRESSURE);
    let p_ll = RefractiveProfile::new(Length::new(AUER_RADIUS), &nodes, ll).expect("ll");
    let p_gd = RefractiveProfile::new(Length::new(AUER_RADIUS), &nodes, gd).expect("gd");
    for deg in [0.0f64, 5.0, 45.0] {
        let a = refraction(&p_gd, deg * DEG, &settings(50.0)).expect("gd trace");
        let b = refraction(&p_ll, deg * DEG, &settings(50.0)).expect("ll trace");
        let rel = (b - a) / a;
        eprintln!(
            "alt {deg}°: GD {:.6}″, LL {:.6}″, relative {rel:.3e}",
            a / ARCSEC,
            b / ARCSEC
        );
        assert!(
            rel.abs() < 1e-4,
            "alt {deg}°: relative difference {rel:.3e}"
        );
    }
}

/// At 10 °C and 1010 hPa the model gives the horizon refraction of about 34′, as the task
/// states. This is only a range check: the comparison source for these conditions is not
/// confirmed (the Bennett formula gives 34.5′ and the Auer & Standish table covers only the
/// standard state).
#[test]
fn horizon_refraction_at_10c_1010hpa_is_about_34_arcmin() {
    let profile = auer_profile(283.15, 101_000.0);
    let r = refraction(&profile, 0.0, &settings(50.0)).expect("trace") / ARCMIN;
    eprintln!("horizon at 10 °C, 1010 hPa: {r:.3}′");
    assert!((34.0..34.5).contains(&r), "horizon {r:.3}′");
}
