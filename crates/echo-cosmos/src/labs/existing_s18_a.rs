//! Labs of T-0444: existing models of gravity, orbits, tides, relativity, black holes
//! and cosmic expansion (ADR-0008).
//!
//! Terms: PH-18-001, PH-18-002, PH-18-003, PH-18-004, PH-18-005, PH-18-006,
//! PH-18-008, PH-18-009, PH-18-010, PH-18-011, PH-18-012, PH-18-021

use std::f64::consts::{PI, TAU};

use echo_core::units::{Acceleration, Frequency, Length, Time, Velocity};
use echo_lab::{Check, Evidence, Lab, LabError, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::GravitationalParameter;
use crate::kepler::{KeplerElements, solve_kepler};
use crate::nbody::{Body, energy_and_angular_momentum, leapfrog};
use crate::relativity::cosmology::{FlatCosmology, MPC_IN_METERS};
use crate::relativity::gravity::{
    circular_orbit_clock_rate, gravitational_radius, gravitational_redshift, static_clock_rate,
};
use crate::relativity::kerr::KerrBlackHole;
use crate::relativity::lensing::{
    PointLensImages, einstein_radius, lens_equation, point_lens_images,
};
use crate::relativity::lorentz::{
    doppler_redshift_from_source, length_contraction, time_dilation_rate,
};
use crate::relativity::schwarzschild::{
    DeflectionOutcome, GeodesicOptions, null_deflection_from_infinity,
    timelike_precession_per_orbit,
};
use crate::tides::equilibrium::{
    LoveNumbers, equilibrium_tide_amplitude, equilibrium_tide_height_at_point,
};
use crate::tides::force::{tidal_acceleration_exact, tidal_acceleration_linear};

const NEWTON_G: f64 = 6.674_30e-11;
const C_LIGHT: f64 = 299_792_458.0;
const SUN_GM: f64 = 1.327_124_4e20;
const SECONDS_PER_YEAR: f64 = 365.25 * 86_400.0;
const KPC_M: f64 = MPC_IN_METERS / 1000.0;

const ORBIT_A: &str = "cosmos.existing_s18_a.orbit_semi_major_axis";
const ORBIT_E: &str = "cosmos.existing_s18_a.orbit_eccentricity";
const ORBIT_I: &str = "cosmos.existing_s18_a.orbit_inclination";
const TIDE_D: &str = "cosmos.existing_s18_a.tide_source_distance";
const TIDE_GM: &str = "cosmos.existing_s18_a.tide_source_gm";
const BH_MASS: &str = "cosmos.existing_s18_a.black_hole_mass";
const BH_SPIN: &str = "cosmos.existing_s18_a.black_hole_spin";
const BETA: &str = "cosmos.existing_s18_a.relativity_beta";
const CLOCK_R: &str = "cosmos.existing_s18_a.clock_orbit_radius";
const H0: &str = "cosmos.existing_s18_a.hubble_constant";
const OMEGA_M: &str = "cosmos.existing_s18_a.omega_m";
const MAX_Z: &str = "cosmos.existing_s18_a.max_redshift";

/// Shared parameter list: gravity, Kepler orbits and the two-body numerical reference.
const ORBIT_PARAMS: &[&str] = &[ORBIT_A, ORBIT_E, ORBIT_I];
const ORBIT_TERMS: &[&str] = &["PH-18-001", "PH-18-002", "PH-18-003"];
const TIDE_PARAMS: &[&str] = &[TIDE_D, TIDE_GM];
const TIDE_TERMS: &[&str] = &["PH-18-004"];
const REL_GEOM_PARAMS: &[&str] = &[BH_MASS, BH_SPIN];
const REL_GEOM_TERMS: &[&str] = &["PH-18-005", "PH-18-006", "PH-18-021"];
const REL_KIN_PARAMS: &[&str] = &[BETA, CLOCK_R];
const REL_KIN_TERMS: &[&str] = &["PH-18-008", "PH-18-009", "PH-18-010", "PH-18-011"];
const EXPANSION_PARAMS: &[&str] = &[H0, OMEGA_M, MAX_Z];
const EXPANSION_TERMS: &[&str] = &["PH-18-012"];

/// All labs of T-0444.
///
/// Terms: PH-18-001, PH-18-002, PH-18-003, PH-18-004, PH-18-005, PH-18-006,
/// PH-18-008, PH-18-009, PH-18-010, PH-18-011, PH-18-012, PH-18-021
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "cosmos.existing_s18_a.gravity_kepler",
            title: "万有引力・ケプラー軌道・二体の数値積分",
            terms: ORBIT_TERMS,
            params: ORBIT_PARAMS,
            run: gravity_kepler_lab,
        },
        Lab {
            id: "cosmos.existing_s18_a.tides",
            title: "月による地球の潮汐変形",
            terms: TIDE_TERMS,
            params: TIDE_PARAMS,
            run: tide_lab,
        },
        Lab {
            id: "cosmos.existing_s18_a.relativity_geometry",
            title: "Schwarzschild 測地線・点レンズ・Kerr ブラックホール",
            terms: REL_GEOM_TERMS,
            params: REL_GEOM_PARAMS,
            run: relativity_geometry_lab,
        },
        Lab {
            id: "cosmos.existing_s18_a.relativity_kinematics",
            title: "時間の遅れ・長さの収縮・ドップラー偏移",
            terms: REL_KIN_TERMS,
            params: REL_KIN_PARAMS,
            run: relativity_kinematics_lab,
        },
        Lab {
            id: "cosmos.existing_s18_a.expansion",
            title: "平坦 ΛCDM の距離と年齢",
            terms: EXPANSION_TERMS,
            params: EXPANSION_PARAMS,
            run: expansion_lab,
        },
    ]
}

fn gravity_kepler_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let a = p.si_value(ORBIT_A)?;
    let e = p.get_f64(ORBIT_E)?;
    let inc = p.get_f64(ORBIT_I)?;
    let gm = GravitationalParameter::from_m3_per_s2(SUN_GM);
    let orbit = KeplerElements {
        semi_major_axis: Length::new(a),
        eccentricity: e,
        inclination_rad: inc,
        node_rad: 0.7,
        arg_periapsis_rad: 1.1,
        mean_anomaly_epoch_rad: 0.3,
        epoch: Time::new(0.0),
    };

    let period = orbit.period(gm).value();
    let mut xy = Vec::with_capacity(160);
    let mut radius_curve = Vec::with_capacity(160);
    for i in 0..=159 {
        let frac = i as f64 / 159.0;
        let state = orbit
            .state_at(gm, Time::new(period * frac))
            .map_err(lab_err)?;
        let r = (state.position[0].value().powi(2)
            + state.position[1].value().powi(2)
            + state.position[2].value().powi(2))
        .sqrt();
        xy.push((state.position[0].value(), state.position[1].value()));
        radius_curve.push((frac, r));
    }

    // Numerical two-body reference with the same total GM, split into two masses.
    let frac = 0.001_f64;
    let gm1 = GravitationalParameter::from_m3_per_s2(gm.m3_per_s2() * (1.0 - frac));
    let gm2 = GravitationalParameter::from_m3_per_s2(gm.m3_per_s2() * frac);
    let s0 = orbit.state_at(gm, Time::new(0.0)).map_err(lab_err)?;
    let r_rel = s0.position.map(|v| v.value());
    let v_rel = s0.velocity.map(|v| v.value());
    let mut bodies = [
        Body {
            gm: gm1,
            position: r_rel.map(|x| Length::new(-frac * x)),
            velocity: v_rel.map(|x| Velocity::new(-frac * x)),
        },
        Body {
            gm: gm2,
            position: r_rel.map(|x| Length::new((1.0 - frac) * x)),
            velocity: v_rel.map(|x| Velocity::new((1.0 - frac) * x)),
        },
    ];
    let (energy0, l0) = energy_and_angular_momentum(&bodies);
    let m1 = gm1.m3_per_s2() / NEWTON_G;
    let m2 = gm2.m3_per_s2() / NEWTON_G;
    let mu = m1 * m2 / (m1 + m2);

    // Independent closed-form energy and angular momentum of the ellipse.
    let energy_expected = -NEWTON_G * m1 * m2 / (2.0 * a);
    let l_expected = mu * (gm.m3_per_s2() * a * (1.0 - e * e)).sqrt();

    let steps = 20_000_usize;
    let dt = Time::new(period / steps as f64);
    leapfrog(&mut bodies, dt, steps);
    let (energy1, _) = energy_and_angular_momentum(&bodies);
    let rel_err = ((bodies[1].position[0].value() - bodies[0].position[0].value()) - r_rel[0])
        .hypot((bodies[1].position[1].value() - bodies[0].position[1].value()) - r_rel[1])
        .hypot((bodies[1].position[2].value() - bodies[0].position[2].value()) - r_rel[2]);
    let l_norm = (l0[0] * l0[0] + l0[1] * l0[1] + l0[2] * l0[2]).sqrt();
    let drift = (energy1 - energy0).abs() / energy0.abs();

    // Kepler equation residual at a non-symmetric mean anomaly.
    let mean_anomaly = 1.234_f64;
    let ecc_anomaly = solve_kepler(mean_anomaly, e).map_err(lab_err)?;
    let kepler_residual = (ecc_anomaly - e * ecc_anomaly.sin() - mean_anomaly).abs();

    Ok(LabOutput {
        series: vec![
            Series::new("orbit_xy", "x (m)", "y (m)", xy),
            Series::new("orbit_radius", "time / period (1)", "r (m)", radius_curve),
        ],
        checks: vec![
            Check::relative(
                "two-body initial energy vs vis-viva -G m1 m2 / (2a) (J)",
                &["PH-18-001", "PH-18-002"],
                (
                    Evidence::Analytic,
                    "elliptical two-body energy E = -G m1 m2 / (2a)",
                ),
                energy0,
                energy_expected,
                1.0e-9,
            ),
            Check::relative(
                "total angular momentum magnitude vs mu sqrt(GM a (1-e^2)) (kg m^2 s^-1)",
                &["PH-18-001", "PH-18-002"],
                (
                    Evidence::Analytic,
                    "two-body angular momentum L = mu sqrt(G M a (1-e^2))",
                ),
                l_norm,
                l_expected,
                1.0e-9,
            ),
            Check::absolute(
                "energy relative drift over one orbit (1)",
                &["PH-18-001"],
                (
                    Evidence::Invariant,
                    "leapfrog conserves energy of a bound two-body orbit",
                ),
                drift,
                0.0,
                1.0e-7,
            ),
            Check::absolute(
                "numerical position error after one analytic period / a (1)",
                &["PH-18-002", "PH-18-003"],
                (
                    Evidence::Convergence,
                    "relative coordinate after T = 2 pi sqrt(a^3/GM) returns to the start; leapfrog is second order",
                ),
                rel_err / a,
                0.0,
                2.0e-5,
            ),
            Check::absolute(
                "Kepler equation residual |E - e sin E - M| (rad)",
                &["PH-18-003"],
                (
                    Evidence::Analytic,
                    "Kepler equation M = E - e sin E is the definition of the eccentric anomaly",
                ),
                kepler_residual,
                0.0,
                1.0e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

fn tide_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let gm_moon = GravitationalParameter::from_m3_per_s2(p.si_value(TIDE_GM)?);
    let distance = p.si_value(TIDE_D)?;
    let gm_earth = GravitationalParameter::from_m3_per_s2(p.si_value("astro.earth.gm")?);
    let radius = p.si_value("astro.earth.mean_radius")?;
    let gravity = Acceleration::new(gm_earth.m3_per_s2() / (radius * radius));
    let source = [Length::new(distance), Length::new(0.0), Length::new(0.0)];
    let center = [Length::new(0.0), Length::new(0.0), Length::new(0.0)];
    let love = LoveNumbers::rigid();

    let mut profile = Vec::with_capacity(73);
    for i in 0..=72 {
        let psi = TAU * i as f64 / 72.0;
        let point = [
            Length::new(radius * psi.cos()),
            Length::new(radius * psi.sin()),
            Length::new(0.0),
        ];
        let h = equilibrium_tide_height_at_point(gm_moon, source, point, gravity, love)
            .map_err(lab_err)?
            .value();
        profile.push((psi.to_degrees(), h));
    }

    let point_axis = [Length::new(radius), Length::new(0.0), Length::new(0.0)];
    let point_perp = [Length::new(0.0), Length::new(radius), Length::new(0.0)];
    let h_axis = equilibrium_tide_height_at_point(gm_moon, source, point_axis, gravity, love)
        .map_err(lab_err)?
        .value();
    let h_perp = equilibrium_tide_height_at_point(gm_moon, source, point_perp, gravity, love)
        .map_err(lab_err)?
        .value();
    let amplitude = equilibrium_tide_amplitude(
        gm_moon,
        Length::new(distance),
        gm_earth,
        Length::new(radius),
        love,
    )
    .map_err(lab_err)?
    .value();
    let analytic = (gm_moon.m3_per_s2() / gm_earth.m3_per_s2()) * radius.powi(4) / distance.powi(3);

    let lin = tidal_acceleration_linear(gm_moon, source, center, point_axis).map_err(lab_err)?;
    let exact = tidal_acceleration_exact(gm_moon, source, center, point_axis).map_err(lab_err)?;
    let lin_x = lin[0].value();
    let exact_x = exact[0].value();
    let relative_difference = (exact_x - lin_x) / lin_x;
    let leading = 1.5 * radius / distance;

    Ok(LabOutput {
        series: vec![Series::new(
            "tide_height_vs_angle",
            "angle from the Moon direction (deg)",
            "ocean height (m)",
            profile,
        )],
        checks: vec![
            Check::relative(
                "rigid-Earth equilibrium tide amplitude at the sub-lunar point (m)",
                &["PH-18-004"],
                (
                    Evidence::Analytic,
                    "W2(max) = GM_body R^2 / d^3; eta = W2 / g = (GM_body / GM_planet) R^4 / d^3",
                ),
                h_axis,
                analytic,
                1.0e-12,
            ),
            Check::relative(
                "tide amplitude helper vs sub-lunar height (m)",
                &["PH-18-004"],
                (
                    Evidence::Analytic,
                    "equilibrium amplitude is the maximum W2/g at the sub-lunar point",
                ),
                amplitude,
                analytic,
                1.0e-12,
            ),
            Check::relative(
                "perpendicular tide height / axial tide height (1)",
                &["PH-18-004"],
                (
                    Evidence::Analytic,
                    "P2(cos 90 deg) = -1/2, so the perpendicular height is -1/2 of the axial height",
                ),
                h_perp,
                -0.5 * h_axis,
                1.0e-12,
            ),
            Check::relative(
                "exact minus linear tidal acceleration / linear at the surface (1)",
                &["PH-18-004"],
                (
                    Evidence::Analytic,
                    "leading difference between the exact gravity difference and 2GM R/d^3 is (3/2) R/d",
                ),
                relative_difference,
                leading,
                0.05,
            ),
        ],
        ..LabOutput::default()
    })
}

fn checked_deflection(
    gm: GravitationalParameter,
    c: Velocity,
    impact: Length,
    options: &GeodesicOptions,
) -> Result<f64, LabError> {
    match null_deflection_from_infinity(gm, c, impact, options).map_err(lab_err)? {
        DeflectionOutcome::Escaped { deflection_rad, .. } => Ok(deflection_rad),
        DeflectionOutcome::Captured { .. } => Err(LabError(
            "expected escaping null geodesic was captured".into(),
        )),
    }
}

fn relativity_geometry_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let mass_msun = p.get_f64(BH_MASS)?;
    let spin = p.get_f64(BH_SPIN)?;
    let c = Velocity::new(C_LIGHT);
    let gm = GravitationalParameter::from_m3_per_s2(mass_msun * SUN_GM);
    let rg = gravitational_radius(gm, c).map_err(lab_err)?.value();

    let geom_options = GeodesicOptions {
        step_rad: 0.02,
        tolerance: 1.0e-10,
        max_steps: 200_000,
    };

    let mut deflection_curve = Vec::with_capacity(9);
    for &big_b in &[
        10.0_f64, 20.0, 40.0, 80.0, 160.0, 320.0, 640.0, 1000.0, 1500.0,
    ] {
        let defl = checked_deflection(gm, c, Length::new(big_b * rg), &geom_options)?;
        deflection_curve.push((big_b * rg, defl));
    }

    let mut lensing_curve = Vec::with_capacity(50);
    for i in 0..=49 {
        let u = 0.05 + i as f64 * 0.1;
        let mu = crate::relativity::lensing::point_lens_total_magnification(u).map_err(lab_err)?;
        lensing_curve.push((u, mu));
    }

    let spin = spin.clamp(0.0, 0.999_999);
    let kerr = KerrBlackHole::new(gm, c, spin).map_err(lab_err)?;
    let mut frame_curve = Vec::with_capacity(32);
    for i in 0..32 {
        let rr = 2.5_f64 + 5.5 * i as f64 / 31.0;
        let omega = kerr
            .frame_dragging_angular_velocity(Length::new(rr * rg), PI / 2.0)
            .map_err(lab_err)?
            .value();
        frame_curve.push((rr, omega));
    }

    // Checks: weak-field null deflection at b = 1000 r_g.
    let b_big = 1000.0_f64 * rg;
    let defl = checked_deflection(gm, c, Length::new(b_big), &geom_options)?;
    let expected_defl = 4.0 / 1000.0 + 0.25 * 15.0 * PI / 1.0e6;
    // Mercury-like timelike orbit precession.
    let a_mercury = 5.790_905e10_f64;
    let e_mercury = 0.205_630_f64;
    let orbit_options = GeodesicOptions {
        step_rad: TAU / 20_000.0,
        tolerance: 0.0,
        max_steps: 200_000,
    };
    let numeric_precession =
        timelike_precession_per_orbit(gm, c, Length::new(a_mercury), e_mercury, &orbit_options)
            .map_err(lab_err)?;
    let expected_precession = 6.0 * PI * rg / (a_mercury * (1.0 - e_mercury * e_mercury));

    // Checks: point lens magnification conservation and lens equation.
    let dl = Length::new(KPC_M);
    let dls = Length::new(KPC_M);
    let ds = Length::new(2.0 * KPC_M);
    let theta_e = einstein_radius(gm, c, dl, ds, dls).map_err(lab_err)?;
    let source_angle = [0.7 * theta_e * 0.6, 0.7 * theta_e * 0.8];
    let images = point_lens_images(source_angle, theta_e).map_err(lab_err)?;
    let (mu_sum, lens_residual) = match images {
        PointLensImages::TwoImages { images } => {
            let sum = images[0].signed_magnification + images[1].signed_magnification;
            let mut max_res = 0.0_f64;
            for img in images {
                let beta = lens_equation(img.position_rad, theta_e).map_err(lab_err)?;
                let dx = beta[0] - source_angle[0];
                let dy = beta[1] - source_angle[1];
                max_res = max_res.max(dx.hypot(dy) / theta_e);
            }
            (sum, max_res)
        }
        PointLensImages::EinsteinRing { .. } => {
            return Err(LabError(
                "non-zero source should give two lens images".into(),
            ));
        }
    };

    // Checks: numerical capture boundary of Schwarzschild null geodesics.
    let mut lo = 4.5 * rg;
    let mut hi = 6.0 * rg;
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        match null_deflection_from_infinity(gm, c, Length::new(mid), &geom_options)
            .map_err(lab_err)?
        {
            DeflectionOutcome::Captured { .. } => lo = mid,
            DeflectionOutcome::Escaped { .. } => hi = mid,
        }
    }
    let capture_boundary = 0.5 * (lo + hi);
    let expected_shadow = (27.0_f64).sqrt() * rg;
    let horizon = kerr.horizon_radius().map_err(lab_err)?.value();
    let expected_horizon = rg * (1.0 + (1.0 - spin * spin).sqrt());

    Ok(LabOutput {
        series: vec![
            Series::new(
                "null_deflection_vs_impact_parameter",
                "impact parameter b (m)",
                "deflection angle (rad)",
                deflection_curve,
            ),
            Series::new(
                "point_lens_microlensing_curve",
                "source separation u = beta / theta_E (1)",
                "total magnification (1)",
                lensing_curve,
            ),
            Series::new(
                "kerr_frame_dragging",
                "radius r / r_g (1)",
                "frame dragging angular velocity (rad s^-1)",
                frame_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "numerical null deflection at b = 1000 r_g vs 4 r_g/b + (15 pi/4)(r_g/b)^2 (rad)",
                &["PH-18-005"],
                (
                    Evidence::Analytic,
                    "Schwarzschild weak-field expansion alpha = 4 r_g/b + (15 pi/4)(r_g/b)^2 + O((r_g/b)^3)",
                ),
                defl,
                expected_defl,
                2.0e-5,
            ),
            Check::relative(
                "timelike geodesic precession per orbit vs 6 pi r_g / (a (1-e^2)) (rad)",
                &["PH-18-005"],
                (
                    Evidence::Analytic,
                    "weak-field timelike precession Delta phi = 6 pi GM / (c^2 a (1-e^2))",
                ),
                numeric_precession,
                expected_precession,
                2.0e-4,
            ),
            Check::absolute(
                "point-lens signed magnification sum mu_+ + mu_- (1)",
                &["PH-18-006"],
                (
                    Evidence::Invariant,
                    "surface brightness conservation requires the signed magnifications of a point lens to sum to 1",
                ),
                mu_sum,
                1.0,
                1.0e-9,
            ),
            Check::absolute(
                "point-lens equation residual max |theta - theta_E^2 theta/|theta|^2 - beta| / theta_E (1)",
                &["PH-18-006"],
                (
                    Evidence::Analytic,
                    "both point-lens images satisfy the lens equation beta = theta - theta_E^2 theta / |theta|^2",
                ),
                lens_residual,
                0.0,
                1.0e-12,
            ),
            Check::relative(
                "numerical Schwarzschild capture boundary vs 3 sqrt(3) r_g (m)",
                &["PH-18-021"],
                (
                    Evidence::Analytic,
                    "critical impact parameter b_c = 3 sqrt(3) GM/c^2 (Synge 1966; unverified)",
                ),
                capture_boundary,
                expected_shadow,
                1.0e-4,
            ),
            Check::relative(
                "Kerr horizon radius r_+ = r_g (1 + sqrt(1 - a*^2)) (m)",
                &["PH-18-021"],
                (
                    Evidence::Analytic,
                    "Kerr horizon r_+ = GM/c^2 (1 + sqrt(1 - a*^2))",
                ),
                horizon,
                expected_horizon,
                1.0e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

fn relativity_kinematics_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let beta = p.get_f64(BETA)?;
    let orbit_radius = p.si_value(CLOCK_R)?;
    let c = Velocity::new(C_LIGHT);
    let speed = Velocity::new(beta * C_LIGHT);
    let gm_earth = GravitationalParameter::from_m3_per_s2(p.si_value("astro.earth.gm")?);
    let earth_radius = p.si_value("astro.earth.mean_radius")?;

    let mut doppler_curve = Vec::with_capacity(73);
    for i in 0..=72 {
        let alpha = TAU * i as f64 / 72.0;
        let velocity = [
            Velocity::new(beta * C_LIGHT * alpha.cos()),
            Velocity::new(beta * C_LIGHT * alpha.sin()),
            Velocity::new(0.0),
        ];
        let one_plus_z =
            doppler_redshift_from_source([1.0, 0.0, 0.0], velocity, c).map_err(lab_err)?;
        doppler_curve.push((alpha.to_degrees(), one_plus_z - 1.0));
    }

    let mut grav_curve = Vec::with_capacity(64);
    let r_max = 4.0 * orbit_radius;
    let r_obs = Length::new(1.0e15);
    for i in 0..64 {
        let t = i as f64 / 63.0;
        let r = earth_radius * 1.05 + (r_max - earth_radius * 1.05) * t;
        let z = gravitational_redshift(gm_earth, Length::new(r), r_obs, c).map_err(lab_err)?;
        grav_curve.push((r / earth_radius, z));
    }

    let mut clock_curve = Vec::with_capacity(64);
    for i in 0..64 {
        let t = i as f64 / 63.0;
        let r = earth_radius + (r_max - earth_radius) * t;
        let rate = static_clock_rate(gm_earth, Length::new(r), c).map_err(lab_err)?;
        clock_curve.push((r / earth_radius, rate));
    }

    let gamma_rate = time_dilation_rate(speed, c).map_err(lab_err)?;
    let expected_rate = (1.0 - beta * beta).sqrt();

    let rs_earth = 2.0 * gm_earth.m3_per_s2() / (C_LIGHT * C_LIGHT);
    let clock_rate = static_clock_rate(gm_earth, Length::new(orbit_radius), c).map_err(lab_err)?;
    let expected_clock_rate = (1.0 - rs_earth / orbit_radius).sqrt();
    let surface_rate =
        static_clock_rate(gm_earth, Length::new(earth_radius), c).map_err(lab_err)?;
    let orbit_rate =
        circular_orbit_clock_rate(gm_earth, Length::new(orbit_radius), c).map_err(lab_err)?;
    let gps_net_us_day = (orbit_rate / surface_rate - 1.0) * 86_400.0e6;

    let contracted = length_contraction(Length::new(1.0), speed, c)
        .map_err(lab_err)?
        .value();
    let expected_contracted = expected_rate;

    let receding = doppler_redshift_from_source(
        [1.0, 0.0, 0.0],
        [
            Velocity::new(-beta * C_LIGHT),
            Velocity::new(0.0),
            Velocity::new(0.0),
        ],
        c,
    )
    .map_err(lab_err)?;
    let expected_receding = ((1.0 + beta) / (1.0 - beta)).sqrt();
    let approaching = doppler_redshift_from_source(
        [1.0, 0.0, 0.0],
        [
            Velocity::new(beta * C_LIGHT),
            Velocity::new(0.0),
            Velocity::new(0.0),
        ],
        c,
    )
    .map_err(lab_err)?;
    let expected_approaching = ((1.0 - beta) / (1.0 + beta)).sqrt();

    Ok(LabOutput {
        series: vec![
            Series::new(
                "doppler_shift_vs_angle",
                "velocity direction relative to photon (deg)",
                "redshift z = delta lambda / lambda (1)",
                doppler_curve,
            ),
            Series::new(
                "gravitational_redshift_vs_radius",
                "r / R_earth (1)",
                "redshift z (1)",
                grav_curve,
            ),
            Series::new(
                "static_clock_rate_vs_radius",
                "r / R_earth (1)",
                "d tau / dt (1)",
                clock_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "moving-clock rate d tau / dt vs sqrt(1 - beta^2) (1)",
                &["PH-18-008"],
                (
                    Evidence::Analytic,
                    "special-relativistic time dilation d tau / dt = sqrt(1 - v^2/c^2)",
                ),
                gamma_rate,
                expected_rate,
                1.0e-12,
            ),
            Check::relative(
                "static clock rate at the orbit vs sqrt(1 - r_s/r) (1)",
                &["PH-18-008"],
                (
                    Evidence::Analytic,
                    "Schwarzschild static clock d tau / dt = sqrt(1 - r_s/r)",
                ),
                clock_rate,
                expected_clock_rate,
                1.0e-12,
            ),
            Check::absolute(
                "circular-orbit clock minus surface clock (microseconds/day)",
                &["PH-18-008"],
                (
                    Evidence::Measured,
                    "GPS net clock advance about +38.5 us/day (Ashby 2003, Living Reviews in Relativity 6, 1; unverified)",
                ),
                gps_net_us_day,
                38.5,
                0.5,
            ),
            Check::relative(
                "length contraction at beta vs L0 sqrt(1 - beta^2) (m)",
                &["PH-18-009"],
                (
                    Evidence::Analytic,
                    "Lorentz contraction L = L0 sqrt(1 - v^2/c^2)",
                ),
                contracted,
                expected_contracted,
                1.0e-12,
            ),
            Check::relative(
                "receding-source 1 + z vs sqrt((1 + beta)/(1 - beta)) (1)",
                &["PH-18-010"],
                (
                    Evidence::Analytic,
                    "relativistic longitudinal Doppler shift 1 + z = sqrt((1 + beta)/(1 - beta))",
                ),
                receding,
                expected_receding,
                1.0e-12,
            ),
            Check::relative(
                "approaching-source 1 + z vs sqrt((1 - beta)/(1 + beta)) (1)",
                &["PH-18-011"],
                (
                    Evidence::Analytic,
                    "relativistic longitudinal blue shift 1 + z = sqrt((1 - beta)/(1 + beta)) < 1",
                ),
                approaching,
                expected_approaching,
                1.0e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

fn expansion_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let h0_si = p.si_value(H0)?;
    let omega_m = p.get_f64(OMEGA_M)?;
    let max_z = p.get_f64(MAX_Z)?;
    let c = Velocity::new(C_LIGHT);
    let h0 = Frequency::new(h0_si);
    let omega_lambda = 1.0 - omega_m;
    let model = FlatCosmology::new(h0, c, omega_m, omega_lambda).map_err(lab_err)?;

    let mut dl_curve = Vec::with_capacity(65);
    let mut dc_curve = Vec::with_capacity(65);
    for i in 0..=64 {
        let z = max_z * i as f64 / 64.0;
        let dl = model.luminosity_distance(z).map_err(lab_err)?.value() / (MPC_IN_METERS * 1.0e3);
        let dc = model.comoving_distance(z).map_err(lab_err)?.value() / (MPC_IN_METERS * 1.0e3);
        dl_curve.push((z, dl));
        dc_curve.push((z, dc));
    }

    let eds = FlatCosmology::new(h0, c, 1.0, 0.0).map_err(lab_err)?;
    let z_test = 1.0;
    let eds_numeric = eds.comoving_distance(z_test).map_err(lab_err)?.value();
    let hubble_length = C_LIGHT / h0.value();
    let eds_expected = 2.0 * hubble_length * (1.0 - 1.0 / (1.0 + z_test).sqrt());
    let age_gyr = model.age_today().map_err(lab_err)?.value() / (1.0e9 * SECONDS_PER_YEAR);

    Ok(LabOutput {
        series: vec![
            Series::new(
                "luminosity_distance_vs_redshift",
                "redshift z (1)",
                "luminosity distance D_L (Gpc)",
                dl_curve,
            ),
            Series::new(
                "comoving_distance_vs_redshift",
                "redshift z (1)",
                "comoving distance D_C (Gpc)",
                dc_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "EdS comoving distance D_C(z=1) vs (2c/H0)(1 - (1+z)^(-1/2)) (m)",
                &["PH-18-012"],
                (
                    Evidence::Analytic,
                    "matter-only flat universe: D_C(z) = (2c/H0)(1 - (1+z)^(-1/2))",
                ),
                eds_numeric,
                eds_expected,
                1.0e-9,
            ),
            Check::relative(
                "LambdaCDM age today vs Planck 2018 13.787 Gyr (Gyr)",
                &["PH-18-012"],
                (
                    Evidence::Measured,
                    "Planck 2018 LambdaCDM age 13.787 +/- 0.020 Gyr (unverified)",
                ),
                age_gyr,
                13.787,
                0.01,
            ),
        ],
        ..LabOutput::default()
    })
}
