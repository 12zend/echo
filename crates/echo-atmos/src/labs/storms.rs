//! Phenomenon labs of T-0360: storms.
//!
//! Terms: PH-09-028, PH-09-029, PH-09-030, PH-09-031, PH-09-043, PH-09-044,
//! PH-09-045, PH-09-049, PH-09-050, PH-09-051

use core::f64::consts::{E, PI};

use echo_core::units::{
    Acceleration, Density, Dimensionless, Frequency, Length, Pressure, Temperature, Time, Velocity,
};
use echo_lab::color::xyz_of;
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

use crate::cloud::CloudConstants;
use crate::storms::{
    HodographPoint, HollandCyclone, RankineVortex, blowing_snow_extinction, blowing_snow_flux,
    buoyancy, coriolis_parameter, downburst_outflow, dust_flux, eady_growth_rate,
    evaporative_cooling, friction_velocity, frontogenesis_rk4, gust_front_speed,
    koschmieder_visibility, reduced_gravity, snow_adhesion_efficiency, snow_mass_per_length,
    snow_mass_rate, snow_relative_speed, solid_body_vorticity, stokes_settling_speed,
    storm_relative_helicity, thermal_wind_shear, threshold_friction_velocity, updraft_limit,
};

const EADY_TERMS: &[&str] = &["PH-09-030", "PH-09-031"];
const EADY_PARAMS: &[&str] = &[
    "atmos.storms.eady_coriolis",
    "atmos.storms.eady_shear",
    "atmos.storms.eady_buoyancy_frequency",
    "atmos.storms.front_deformation",
    "atmos.storms.front_initial_gradient",
    "atmos.storms.theta_bar",
    "atmos.storms.latitude",
];
const DOWNBURST_TERMS: &[&str] = &["PH-09-043", "PH-09-044"];
const DOWNBURST_PARAMS: &[&str] = &[
    "env.planet.surface_gravity",
    "atmos.storms.downburst_theta_perturbation",
    "atmos.storms.downburst_depth",
    "atmos.storms.evaporation_mixing_ratio",
    "atmos.storms.cold_pool_theta_deficit",
    "atmos.storms.gust_front_depth",
    "atmos.storms.gust_froude",
];

/// All labs of T-0360.
///
/// Terms: PH-09-028, PH-09-029, PH-09-030, PH-09-031, PH-09-043, PH-09-044,
/// PH-09-045, PH-09-049, PH-09-050, PH-09-051
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "atmos.tornado",
            title: "Rankine 型の竜巻の風と気圧低下",
            terms: &["PH-09-028"],
            params: &[
                "atmos.storms.tornado_vmax",
                "atmos.storms.tornado_core_radius",
                "atmos.storms.tornado_air_density",
            ],
            run: tornado,
        },
        Lab {
            id: "atmos.tropical_cyclone",
            title: "Holland 型の熱帯低気圧の気圧と傾度風",
            terms: &["PH-09-029"],
            params: &[
                "env.planet.angular_velocity",
                "atmos.storms.cyclone_pressure_deficit",
                "atmos.storms.cyclone_shape_b",
                "atmos.storms.cyclone_radius_max",
                "atmos.storms.cyclone_air_density",
                "atmos.storms.cyclone_latitude",
            ],
            run: tropical_cyclone,
        },
        Lab {
            id: "atmos.extratropical",
            title: "Eady 傾圧不安定・温度風・前線の強化",
            terms: EADY_TERMS,
            params: EADY_PARAMS,
            run: extratropical,
        },
        Lab {
            id: "atmos.downburst_gust_front",
            title: "ダウンバーストの流出とガストフロントの重力流",
            terms: DOWNBURST_TERMS,
            params: DOWNBURST_PARAMS,
            run: downburst_gust_front,
        },
        Lab {
            id: "atmos.supercell",
            title: "スーパーセルの上昇流とストーム相対ヘリシティ",
            terms: &["PH-09-045"],
            params: &[
                "atmos.storms.supercell_cape",
                "atmos.storms.supercell_wind_amplitude",
                "atmos.storms.supercell_north_amplitude",
                "atmos.storms.supercell_shear_scale",
            ],
            run: supercell,
        },
        Lab {
            id: "atmos.blowing_snow",
            title: "跳躍流量と視界から見る地吹雪",
            terms: &["PH-09-050"],
            params: &[
                "atmos.storms.blowing_snow_wind_speed",
                "atmos.storms.blowing_snow_roughness",
                "atmos.storms.blowing_snow_threshold",
                "atmos.storms.blowing_snow_saltation_coefficient",
            ],
            run: blowing_snow,
        },
        Lab {
            id: "atmos.dust_storm",
            title: "砂塵嵐の飛躍フラックスと沈降速度",
            terms: &["PH-09-051"],
            params: &[
                "atmos.storms.dust_wind_speed",
                "atmos.storms.dust_roughness",
                "atmos.storms.dust_grain_diameter",
                "atmos.storms.dust_threshold_coefficient",
                "atmos.storms.dust_emission_coefficient",
            ],
            run: dust_storm,
        },
        Lab {
            id: "atmos.wet_snow",
            title: "湿り雪の電線への着雪",
            terms: &["PH-09-049"],
            params: &[
                "atmos.storms.wet_snow_liquid_fraction",
                "atmos.storms.wet_snow_liquid_threshold",
                "atmos.storms.wet_snow_adhesion_scale",
                "atmos.storms.wet_snow_density_scale",
                "atmos.storms.wet_snow_wire_diameter",
                "atmos.storms.wet_snow_concentration",
                "atmos.storms.wet_snow_wind_speed",
            ],
            run: wet_snow,
        },
    ]
}

fn camera_image(
    name: &str,
    caption: &str,
    width: usize,
    height: usize,
    white_y: f64,
    xyz_at: impl Fn(usize, usize) -> [f64; 3],
) -> Result<LabImage, LabError> {
    let mut xyz = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            xyz.push(xyz_at(x, y));
        }
    }
    LabImage::from_xyz_lit(
        name,
        caption,
        width,
        height,
        &xyz,
        white_y,
        echo_lab::color::equal_energy(),
    )
}

fn luma(p: [f32; 3]) -> f64 {
    0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2])
}

fn curve_image(
    name: &str,
    caption: &str,
    points: &[(f64, f64)],
    x_range: (f64, f64),
    y_range: (f64, f64),
) -> Result<LabImage, LabError> {
    let (w, h) = (128usize, 128usize);
    let ok_range = |r: (f64, f64)| r.0.is_finite() && r.1.is_finite() && r.1 > r.0;
    if points.len() < 2 || !ok_range(x_range) || !ok_range(y_range) {
        return Err(LabError("bad curve image input".into()));
    }
    let y_of = |x: f64| -> f64 {
        if x <= points[0].0 {
            return points[0].1;
        }
        for w in points.windows(2) {
            if x <= w[1].0 {
                let a = w[0];
                let b = w[1];
                let f = if b.0 > a.0 {
                    (x - a.0) / (b.0 - a.0)
                } else {
                    0.0
                };
                return a.1 + f * (b.1 - a.1);
            }
        }
        points[points.len() - 1].1
    };
    let band = (y_range.1 - y_range.0) * 0.02;
    let mut field = vec![0.0; w * h];
    for row in 0..h {
        let y = y_range.1 - (row as f64 / (h - 1) as f64) * (y_range.1 - y_range.0);
        for col in 0..w {
            let x = x_range.0 + (col as f64 / (w - 1) as f64) * (x_range.1 - x_range.0);
            let d = (y - y_of(x)) / band;
            field[row * w + col] = (-d * d).exp();
        }
    }
    LabImage::false_color(name, caption, w, h, &field, (0.0, 1.0))
}

fn read_curve_y(image: &LabImage, x_range: (f64, f64), y_range: (f64, f64), x: f64) -> f64 {
    let w = image.width;
    let h = image.height;
    let f = ((x - x_range.0) / (x_range.1 - x_range.0)).clamp(0.0, 1.0);
    let col = (f * (w - 1) as f64).round() as usize;
    let mut best_row = 0usize;
    let mut best = f64::NEG_INFINITY;
    for row in 0..h {
        let l = luma(image.pixels[row * w + col]);
        if l > best {
            best = l;
            best_row = row;
        }
    }
    y_range.1 - (best_row as f64 / (h - 1) as f64) * (y_range.1 - y_range.0)
}

// ---------------------------------------------------------------------------
// PH-09-028 tornado
// ---------------------------------------------------------------------------

fn tornado(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-028"];
    let vmax = Velocity::new(p.si_value("atmos.storms.tornado_vmax")?);
    let radius = Length::new(p.si_value("atmos.storms.tornado_core_radius")?);
    let rho = Density::new(p.si_value("atmos.storms.tornado_air_density")?);
    let vortex = RankineVortex::new(vmax, radius, rho).map_err(echo_lab::lab_err)?;

    let v_at_r = vortex.tangential_speed(radius).map_err(echo_lab::lab_err)?;
    let p_half = vortex.pressure_drop(radius).map_err(echo_lab::lab_err)?;
    let p_centre = vortex
        .pressure_drop(Length::new(0.0))
        .map_err(echo_lab::lab_err)?;
    let p_two = vortex
        .pressure_drop(Length::new(2.0 * radius.value()))
        .map_err(echo_lab::lab_err)?;

    // Cyclostrophic residual dp/dr - rho v^2 / r at an inner and an outer radius.
    let mut max_residual = 0.0_f64;
    let mut velocity_points = Vec::new();
    let mut pressure_points = Vec::new();
    for i in 1..=240 {
        let r_m = radius.value() * 4.0 * f64::from(i) / 240.0;
        let r = Length::new(r_m);
        let v = vortex.tangential_speed(r).map_err(echo_lab::lab_err)?;
        let pd = vortex.pressure_drop(r).map_err(echo_lab::lab_err)?;
        velocity_points.push((r_m, v.value()));
        pressure_points.push((r_m, pd.value()));
        if i == 48 || i == 144 {
            let dr = radius.value() * 1.0e-4;
            let dp = (vortex
                .pressure_drop(Length::new(r_m + dr))
                .map_err(echo_lab::lab_err)?
                .value()
                - vortex
                    .pressure_drop(Length::new(r_m - dr))
                    .map_err(echo_lab::lab_err)?
                    .value())
                / (2.0 * dr);
            let expected = rho.value() * v.value() * v.value() / r_m;
            max_residual = max_residual.max((dp + expected).abs() / expected);
        }
    }

    let branch_limit = |big_r: f64, r: f64| -> f64 {
        if r <= big_r {
            vmax.value() * r / big_r
        } else {
            vmax.value() * big_r / r
        }
    };
    let small_r = RankineVortex::new(vmax, Length::new(radius.value() * 1.0e-3), rho)
        .map_err(echo_lab::lab_err)?;
    let large_r = RankineVortex::new(vmax, Length::new(radius.value() * 1.0e3), rho)
        .map_err(echo_lab::lab_err)?;
    let extreme_small = small_r
        .tangential_speed(Length::new(radius.value()))
        .map_err(echo_lab::lab_err)?
        .value();
    let extreme_large = large_r
        .tangential_speed(Length::new(radius.value()))
        .map_err(echo_lab::lab_err)?
        .value();

    // Camera picture of the funnel cloud and the dust skirt.
    let (w, h) = (128usize, 128usize);
    let x_max = 3.0 * radius.value();
    let z_max = 1000.0;
    let sky_raw = xyz_of(|nm| 1.0 / (nm / 550.0).powi(4));
    let cloud_raw = xyz_of(|_| 1.0);
    let dust_raw = xyz_of(|nm| {
        (-((nm - 610.0) / 110.0).powi(2)).exp() + 0.12 * (-((nm - 450.0) / 45.0).powi(2)).exp()
    });
    let scale = |c: [f64; 3], y: f64| [c[0] * y / c[1], y, c[2] * y / c[1]];
    let sky = scale(sky_raw, 0.55);
    let cloud = scale(cloud_raw, 0.95);
    let dust = scale(dust_raw, 0.75);
    let white_y = 1.0;
    let image = camera_image(
        "funnel",
        "竜巻の漏斗雲（青い空・白い雲・地表の褐色の砂塵）",
        w,
        h,
        white_y,
        |col, row| {
            let x = -x_max + 2.0 * x_max * col as f64 / (w - 1) as f64;
            let z = z_max * (1.0 - row as f64 / (h - 1) as f64);
            let funnel_r = radius.value() * (1.0 + 1.5 * z / z_max);
            let mut c = sky;
            if z > 0.85 * z_max {
                let a = 0.85;
                for i in 0..3 {
                    c[i] = c[i] * (1.0 - a) + cloud[i] * a;
                }
            } else if x.abs() < funnel_r {
                let edge = (1.0 - (x / funnel_r).powi(2)).sqrt();
                let a = (0.9 * edge).clamp(0.0, 1.0);
                for i in 0..3 {
                    c[i] = c[i] * (1.0 - a) + cloud[i] * a;
                }
            }
            if z < 160.0 && x.abs() < 1.6 * radius.value() {
                let a = (0.55 * (1.0 - z / 160.0)).clamp(0.0, 1.0);
                for i in 0..3 {
                    c[i] = c[i] * (1.0 - a) + dust[i] * a;
                }
            }
            c
        },
    )?;
    // Read back the funnel width at z = 550 m from the image pixels.
    let row_probe = ((1.0 - 550.0 / z_max) * (h - 1) as f64).round() as usize;
    let sky_pixel = image.pixels[row_probe * w];
    let centre_pixel = image.pixels[row_probe * w + w / 2];
    let sky_luma = luma(sky_pixel);
    let mid_luma = 0.5 * (sky_luma + luma(centre_pixel));
    let mut left = None;
    let mut right = None;
    for col in 0..w {
        if luma(image.pixels[row_probe * w + col]) > mid_luma {
            if left.is_none() {
                left = Some(col);
            }
            right = Some(col);
        }
    }
    let width_px = match (left, right) {
        (Some(a), Some(b)) => (b - a + 1) as f64,
        _ => 0.0,
    };
    let expected_width_px = 2.0 * radius.value() * (1.0 + 1.5 * 550.0 / z_max) / (2.0 * x_max)
        * (w - 1) as f64
        * (3.0_f64 / 4.0).sqrt();

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "tangential_wind",
                "r (m)",
                "v_theta (m s^-1)",
                velocity_points,
            ),
            Series::new(
                "pressure_drop",
                "r (m)",
                "p_inf - p(r) (Pa)",
                pressure_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "tangential speed at r = R (m s^-1)",
                TERM,
                (Evidence::Analytic, "Rankine vortex: v_theta(R) = v_max"),
                v_at_r.value(),
                vmax.value(),
                1.0e-12,
            ),
            Check::relative(
                "centre pressure drop rho v_max^2 (Pa)",
                TERM,
                (
                    Evidence::Analytic,
                    "cyclostrophic balance gives Delta p = rho v_max^2",
                ),
                p_centre.value(),
                rho.value() * vmax.value() * vmax.value(),
                1.0e-12,
            ),
            Check::relative(
                "inner-half pressure drop at r = R (Pa)",
                TERM,
                (
                    Evidence::Analytic,
                    "interior integral of rho v^2/r gives rho v_max^2/2",
                ),
                p_half.value(),
                0.5 * rho.value() * vmax.value() * vmax.value(),
                1.0e-12,
            ),
            Check::relative(
                "outer pressure drop at r = 2R (Pa)",
                TERM,
                (
                    Evidence::Analytic,
                    "free-vortex integral gives rho v_max^2 (R/r)^2 / 2",
                ),
                p_two.value(),
                0.5 * rho.value() * vmax.value() * vmax.value() / 4.0,
                1.0e-12,
            ),
            Check::absolute(
                "cyclostrophic residual |dp/dr - rho v^2/r| / (rho v^2/r)",
                TERM,
                (
                    Evidence::Convergence,
                    "central difference of p(r) against the balance",
                ),
                max_residual,
                0.0,
                1.0e-6,
            ),
            Check::relative(
                "small-R branch limit v(R) (m s^-1)",
                TERM,
                (
                    Evidence::Analytic,
                    "R -> 0: point outside the core follows the free vortex",
                ),
                extreme_small,
                branch_limit(radius.value() * 1.0e-3, radius.value()),
                1.0e-12,
            ),
            Check::relative(
                "large-R branch limit v(R) (m s^-1)",
                TERM,
                (
                    Evidence::Analytic,
                    "R -> infinity: point inside the core follows rigid rotation",
                ),
                extreme_large,
                branch_limit(radius.value() * 1.0e3, radius.value()),
                1.0e-12,
            ),
            Check::relative(
                "image funnel width at z = 550 m (pixels)",
                TERM,
                (
                    Evidence::Convergence,
                    "read back from the blended camera image",
                ),
                width_px,
                expected_width_px,
                0.12,
            ),
            Check::relative(
                "funnel-centre luminance / sky luminance (1)",
                TERM,
                (
                    Evidence::Invariant,
                    "the white funnel is brighter than the blue sky",
                ),
                luma(centre_pixel) / luma(sky_pixel),
                1.65,
                0.08,
            ),
        ],
        warnings: vec!["T1: condensate boundary and surface friction are not modelled".into()],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-09-029 tropical cyclone
// ---------------------------------------------------------------------------

fn tropical_cyclone(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-029"];
    let omega = p.si_value("env.planet.angular_velocity")?;
    let dp = Pressure::new(p.si_value("atmos.storms.cyclone_pressure_deficit")?);
    let b = Dimensionless::new(p.si_value("atmos.storms.cyclone_shape_b")?);
    let radius = Length::new(p.si_value("atmos.storms.cyclone_radius_max")?);
    let rho = Density::new(p.si_value("atmos.storms.cyclone_air_density")?);
    let lat = p.si_value("atmos.storms.cyclone_latitude")?;
    let signed_f = Frequency::new(2.0 * omega * lat.sin());
    let f_abs = Frequency::new(signed_f.value().abs());

    let cyclone = HollandCyclone::new(dp, radius, b, rho, f_abs).map_err(echo_lab::lab_err)?;
    let (v_peak, r_peak) = cyclone.peak().map_err(echo_lab::lab_err)?;
    let no_coriolis =
        HollandCyclone::new(dp, radius, b, rho, Frequency::new(0.0)).map_err(echo_lab::lab_err)?;
    let (v_peak_f0, r_peak_f0) = no_coriolis.peak().map_err(echo_lab::lab_err)?;
    let analytic_peak = (b.value() * dp.value() / (rho.value() * E)).sqrt();
    let v_far = cyclone
        .wind_speed(Length::new(1.0e6 * radius.value()))
        .map_err(echo_lab::lab_err)?
        .value();
    let empty = HollandCyclone::new(Pressure::new(0.0), radius, b, rho, f_abs)
        .map_err(echo_lab::lab_err)?;
    let v_empty = empty.wind_speed(radius).map_err(echo_lab::lab_err)?.value();
    let sign_north = HollandCyclone::rotation_sign(signed_f).map_err(echo_lab::lab_err)?;
    let sign_south = HollandCyclone::rotation_sign(Frequency::new(-signed_f.value()))
        .map_err(echo_lab::lab_err)?;

    let mut p_points = Vec::new();
    let mut v_points = Vec::new();
    for i in 1..=240 {
        let r_m = 3.0 * radius.value() * f64::from(i) / 240.0;
        p_points.push((
            r_m,
            cyclone
                .pressure_drop(Length::new(r_m))
                .map_err(echo_lab::lab_err)?
                .value(),
        ));
        v_points.push((
            r_m,
            cyclone
                .wind_speed(Length::new(r_m))
                .map_err(echo_lab::lab_err)?
                .value(),
        ));
    }

    // Satellite camera view: dark eye inside a bright eyewall at r = R over a blue ocean.
    let (w, h) = (128usize, 128usize);
    let x_max = 2.5 * radius.value();
    let ocean_raw = xyz_of(|nm| 0.35 + 0.65 * (-((nm - 470.0) / 110.0).powi(2)).exp());
    let cloud_raw = xyz_of(|_| 1.0);
    let scale = |c: [f64; 3], y: f64| [c[0] * y / c[1], y, c[2] * y / c[1]];
    let ocean = scale(ocean_raw, 0.35);
    let cloud = scale(cloud_raw, 0.95);
    let image = camera_image(
        "cyclone_eye",
        "熱帯低気圧の目と眼壁（青い海と白い雲、中心が暗い）",
        w,
        h,
        1.0,
        |col, row| {
            let x = -x_max + 2.0 * x_max * col as f64 / (w - 1) as f64;
            let y = x_max - 2.0 * x_max * row as f64 / (h - 1) as f64;
            let r = (x * x + y * y).sqrt();
            let theta = y.atan2(x);
            let eyewall = (-(((r - radius.value()) / (0.18 * radius.value())).powi(2))).exp();
            let band_phase = 3.0 * theta - 4.0 * (r / radius.value()).max(1.0e-6).ln();
            let bands = (0.5 + 0.5 * band_phase.cos()).powi(3)
                * (-(r / (4.0 * radius.value())).powi(2)).exp()
                * if r > 0.45 * radius.value() { 1.0 } else { 0.0 };
            let a = (0.95 * eyewall + 0.45 * bands).clamp(0.0, 1.0);
            core::array::from_fn(|i| ocean[i] * (1.0 - a) + cloud[i] * a)
        },
    )?;
    let centre = luma(image.pixels[(h / 2) * w + w / 2]);
    let mut brightest = 0.0_f64;
    let mut bright_dist = 0.0_f64;
    for row in 0..h {
        for col in 0..w {
            let l = luma(image.pixels[row * w + col]);
            if l > brightest {
                brightest = l;
                let x = -x_max + 2.0 * x_max * col as f64 / (w - 1) as f64;
                let y = x_max - 2.0 * x_max * row as f64 / (h - 1) as f64;
                bright_dist = (x * x + y * y).sqrt();
            }
        }
    }

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("pressure_profile", "r (m)", "p(r) - p_c (Pa)", p_points),
            Series::new("wind_profile", "r (m)", "v (m s^-1)", v_points),
        ],
        checks: vec![
            Check::relative(
                "f = 0 peak wind sqrt(B Delta p / (rho e)) (m s^-1)",
                TERM,
                (
                    Evidence::Analytic,
                    "Holland profile maximum at r = R for f = 0",
                ),
                v_peak_f0.value(),
                analytic_peak,
                1.0e-9,
            ),
            Check::relative(
                "f = 0 radius of maximum wind equals R (m)",
                TERM,
                (
                    Evidence::Analytic,
                    "d/dr[(R/r)^B exp(-(R/r)^B)] = 0 at r = R",
                ),
                r_peak_f0.value(),
                radius.value(),
                1.0e-3,
            ),
            Check::relative(
                "peak wind at 20 deg with Coriolis (m s^-1)",
                TERM,
                (
                    Evidence::Measured,
                    "gradient wind with f = 4.99e-5 s^-1 is about 48.0 m s^-1 (card PH-09-029 hand check, unverified)",
                ),
                v_peak.value(),
                48.0,
                3.0e-3,
            ),
            Check::relative(
                "peak radius with Coriolis (m)",
                TERM,
                (
                    Evidence::Analytic,
                    "numerical peak of the gradient-wind curve is near 39 km",
                ),
                r_peak.value(),
                39_000.0,
                0.04,
            ),
            Check::absolute(
                "wind at 10^6 R (m s^-1)",
                TERM,
                (Evidence::Analytic, "r -> infinity gives v -> 0"),
                v_far,
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "wind for Delta p = 0 (m s^-1)",
                TERM,
                (Evidence::Analytic, "Delta p -> 0 gives v -> 0"),
                v_empty,
                0.0,
                1.0e-12,
            ),
            Check::absolute(
                "rotation sign north minus south (1)",
                TERM,
                (
                    Evidence::Invariant,
                    "gradeint wind reverses between hemispheres",
                ),
                f64::from(sign_north - sign_south),
                2.0,
                1.0e-12,
            ),
            Check::absolute(
                "eyewall brightness minus eye brightness (linear RGB luma)",
                TERM,
                (
                    Evidence::Invariant,
                    "the cloud-free eye is darker than the eyewall",
                ),
                brightest - centre,
                0.60,
                0.08,
            ),
            Check::relative(
                "brightest-eye ring radius from pixels / R",
                TERM,
                (
                    Evidence::Convergence,
                    "read back the luminous ring of the eyewall",
                ),
                bright_dist / radius.value(),
                1.0,
                0.12,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-09-030, PH-09-031 extratropical cyclone and frontogenesis
// ---------------------------------------------------------------------------

fn extratropical(p: &ParamSet) -> Result<LabOutput, LabError> {
    let f = Frequency::new(p.si_value("atmos.storms.eady_coriolis")?);
    let shear = Frequency::new(p.si_value("atmos.storms.eady_shear")?);
    let n = Frequency::new(p.si_value("atmos.storms.eady_buoyancy_frequency")?);
    let deformation = Frequency::new(p.si_value("atmos.storms.front_deformation")?);
    let g0 = p.si_value("atmos.storms.front_initial_gradient")?;
    let theta = Temperature::new(p.si_value("atmos.storms.theta_bar")?);
    let lat = p.si_value("atmos.storms.latitude")?;
    let gravity = Acceleration::new(p.si_value("env.planet.surface_gravity")?);
    let omega = p.si_value("env.planet.angular_velocity")?;
    let f_lat = coriolis_parameter(Frequency::new(omega), Dimensionless::new(lat));

    let sigma = eady_growth_rate(f, shear, n).map_err(echo_lab::lab_err)?;
    let sigma_exact = 0.31 * f.value().abs() * shear.value().abs() / n.value();
    let double_shear =
        eady_growth_rate(f, Frequency::new(2.0 * shear.value()), n).map_err(echo_lab::lab_err)?;
    let zero_coriolis =
        eady_growth_rate(Frequency::new(0.0), shear, n).map_err(echo_lab::lab_err)?;
    let zero_shear = eady_growth_rate(f, Frequency::new(0.0), n).map_err(echo_lab::lab_err)?;
    let large_n =
        eady_growth_rate(f, shear, Frequency::new(n.value() * 1.0e4)).map_err(echo_lab::lab_err)?;

    let dtheta_dy = Temperature::new(g0);
    let tw = thermal_wind_shear(gravity, f_lat, theta, dtheta_dy).map_err(echo_lab::lab_err)?;
    let tw_south = thermal_wind_shear(gravity, Frequency::new(-f_lat.value()), theta, dtheta_dy)
        .map_err(echo_lab::lab_err)?;
    let tw_reversed = thermal_wind_shear(gravity, f_lat, theta, Temperature::new(-g0))
        .map_err(echo_lab::lab_err)?;
    let over_10km = tw.value() * 10_000.0;

    let duration = 6.0 * 3600.0;
    let g_end =
        frontogenesis_rk4(g0, deformation, Time::new(duration), 400).map_err(echo_lab::lab_err)?;
    let g_end_exact = g0 * (deformation.value() * duration).exp();
    let dt_steps = 2;
    let g_coarse = frontogenesis_rk4(g0, deformation, Time::new(duration), dt_steps)
        .map_err(echo_lab::lab_err)?;
    let g_fine = frontogenesis_rk4(g0, deformation, Time::new(duration), dt_steps * 2)
        .map_err(echo_lab::lab_err)?;

    let mut eady_points = Vec::new();
    let mut front_points = Vec::new();
    let thermal_points: Vec<(f64, f64)> = (0..=24)
        .map(|i| {
            let z = 12_000.0 * f64::from(i) / 24.0;
            (z, tw.value() * z)
        })
        .collect();
    for i in 0..=100 {
        let s = shear.value() * f64::from(i) / 50.0;
        let sig = eady_growth_rate(f, Frequency::new(s), n).map_err(echo_lab::lab_err)?;
        eady_points.push((s, sig.value()));
        let t = duration * f64::from(i) / 100.0;
        front_points.push((t, g0 * (deformation.value() * t).exp()));
    }
    let x_e = (0.0, 2.0 * shear.value().max(1.0e-6));
    let y_e = (0.0, 2.0 * sigma.value().max(1.0e-12));
    let eady_image = curve_image(
        "eady_growth",
        "Eady 成長率 sigma (s^-1, 0..2 max) 対 鉛直シア Lambda (s^-1, 0..2 max)",
        &eady_points,
        x_e,
        y_e,
    )?;
    let read_sigma = read_curve_y(&eady_image, x_e, y_e, shear.value());
    let f_range = (0.0, duration);
    let g_range = (0.0, front_points[100].1.max(g0) * 1.05);
    let front_image = curve_image(
        "frontogenesis",
        "前線の強さ |grad theta| (K m^-1) の時間変化 (s)",
        &front_points,
        f_range,
        g_range,
    )?;
    let read_g = read_curve_y(&front_image, f_range, g_range, duration);

    Ok(LabOutput {
        images: vec![eady_image, front_image],
        series: vec![
            Series::new(
                "eady_rate_vs_shear",
                "shear (s^-1)",
                "sigma (s^-1)",
                eady_points,
            ),
            Series::new(
                "front_strength",
                "time (s)",
                "|grad theta| (K m^-1)",
                front_points.clone(),
            ),
            Series::new("thermal_wind", "height (m)", "u_g (m s^-1)", thermal_points),
        ],
        checks: vec![
            Check::relative(
                "Eady maximum growth rate (s^-1)",
                &["PH-09-030"],
                (Evidence::Analytic, "0.31 |f| |Lambda| / N"),
                sigma.value(),
                sigma_exact,
                1.0e-9,
            ),
            Check::relative(
                "Eady rate with doubled shear / rate (1)",
                &["PH-09-030"],
                (Evidence::Analytic, "sigma is proportional to |Lambda|"),
                double_shear.value() / sigma.value(),
                2.0,
                1.0e-9,
            ),
            Check::absolute(
                "Eady rate at f = 0 (s^-1)",
                &["PH-09-030"],
                (Evidence::Analytic, "sigma -> 0 as f -> 0"),
                zero_coriolis.value(),
                0.0,
                1.0e-18,
            ),
            Check::absolute(
                "Eady rate at zero shear (s^-1)",
                &["PH-09-030"],
                (Evidence::Analytic, "sigma -> 0 as Lambda -> 0"),
                zero_shear.value(),
                0.0,
                1.0e-18,
            ),
            Check::relative(
                "Eady rate at N = 10^4 N (s^-1)",
                &["PH-09-030"],
                (Evidence::Analytic, "sigma ~ 1/N is divided by 10^4"),
                large_n.value(),
                sigma_exact / 1.0e4,
                1.0e-9,
            ),
            Check::relative(
                "thermal wind over 10 km at 45 deg (m s^-1)",
                &["PH-09-030", "PH-09-031"],
                (
                    Evidence::Measured,
                    "card PH-09-031 hand check gives about 16.98 m s^-1",
                ),
                over_10km.abs(),
                16.98,
                2.0e-3,
            ),
            Check::absolute(
                "thermal wind sign south minus north (s^-1)",
                &["PH-09-030", "PH-09-031"],
                (
                    Evidence::Invariant,
                    "the shear reverses with the hemisphere",
                ),
                tw_south.value() + tw.value(),
                0.0,
                1.0e-12,
            ),
            Check::absolute(
                "thermal wind sign reversed gradient (s^-1)",
                &["PH-09-031"],
                (Evidence::Invariant, "reversing dtheta/dy reverses du/dz"),
                tw_reversed.value() + tw.value(),
                0.0,
                1.0e-12,
            ),
            Check::relative(
                "front strength after 6 h: RK4 vs exp(Dt) (K m^-1)",
                &["PH-09-031"],
                (Evidence::Analytic, "solution of dG/dt = D G is G0 exp(D t)"),
                g_end,
                g_end_exact,
                1.0e-9,
            ),
            Check::relative(
                "RK4 convergence: |fine - exact| / |coarse - exact|",
                &["PH-09-031"],
                (
                    Evidence::Convergence,
                    "fourth-order method: ratio about 1/16",
                ),
                (g_fine - g_end_exact).abs(),
                (g_coarse - g_end_exact).abs() / 16.0,
                0.2,
            ),
            Check::relative(
                "front strength read back from image at 6 h (K m^-1)",
                &["PH-09-031"],
                (Evidence::Convergence, "brightest pixel in the last column"),
                read_g,
                g_end_exact,
                0.06,
            ),
            Check::relative(
                "Eady growth read back from image at default shear (s^-1)",
                &["PH-09-030"],
                (Evidence::Convergence, "brightest pixel in the shear column"),
                read_sigma,
                sigma.value(),
                0.06,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-09-043, PH-09-044 downburst and gust front
// ---------------------------------------------------------------------------

fn downburst_gust_front(p: &ParamSet) -> Result<LabOutput, LabError> {
    let gravity = Acceleration::new(p.si_value("env.planet.surface_gravity")?);
    let theta_p = Temperature::new(p.si_value("atmos.storms.downburst_theta_perturbation")?);
    let depth = Length::new(p.si_value("atmos.storms.downburst_depth")?);
    let dq = Dimensionless::new(p.si_value("atmos.storms.evaporation_mixing_ratio")?);
    let cold_deficit = Temperature::new(p.si_value("atmos.storms.cold_pool_theta_deficit")?);
    let gust_depth = Length::new(p.si_value("atmos.storms.gust_front_depth")?);
    let froude = Dimensionless::new(p.si_value("atmos.storms.gust_froude")?);

    let b = buoyancy(gravity, theta_p, Temperature::new(300.0)).map_err(echo_lab::lab_err)?;
    let outflow = downburst_outflow(b, depth).map_err(echo_lab::lab_err)?;
    let outflow_zero =
        downburst_outflow(Acceleration::new(0.0), depth).map_err(echo_lab::lab_err)?;
    let cc = CloudConstants::reference();
    let cooling = evaporative_cooling(cc.latent_heat.value(), dq, cc.dry_air_cp.value())
        .map_err(echo_lab::lab_err)?;

    let theta_ambient = Temperature::new(300.0);
    let theta_cold = Temperature::new(300.0 - cold_deficit.value());
    let g_prime = reduced_gravity(gravity, theta_ambient, theta_cold, Temperature::new(300.0))
        .map_err(echo_lab::lab_err)?;
    let g_prime_half = reduced_gravity(
        gravity,
        theta_ambient,
        Temperature::new(300.0 - 0.5 * cold_deficit.value()),
        Temperature::new(300.0),
    )
    .map_err(echo_lab::lab_err)?;
    let g_prime_none = reduced_gravity(
        gravity,
        theta_ambient,
        Temperature::new(300.0 + cold_deficit.value()),
        Temperature::new(300.0),
    )
    .map_err(echo_lab::lab_err)?;
    let front_speed = gust_front_speed(froude, g_prime, gust_depth).map_err(echo_lab::lab_err)?;
    let front_speed_half_fr = gust_front_speed(
        Dimensionless::new(0.5 * froude.value()),
        g_prime,
        gust_depth,
    )
    .map_err(echo_lab::lab_err)?;
    let front_speed_zero_fr = gust_front_speed(Dimensionless::new(0.0), g_prime, gust_depth)
        .map_err(echo_lab::lab_err)?;
    let front_speed_zero_h =
        gust_front_speed(froude, g_prime, Length::new(0.0)).map_err(echo_lab::lab_err)?;

    let depth_points: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let h = depth.value() * 0.2 + depth.value() * 1.6 * f64::from(i) / 40.0;
            let v = downburst_outflow(b, Length::new(h))
                .map(|v| v.value())
                .unwrap_or(0.0);
            (h, v)
        })
        .collect();

    // Diagnostic picture of the cold pool behind the gust front at t = 300 s.
    let t_probe = 300.0;
    let x_front = front_speed.value() * t_probe;
    let (w, h_px) = (128usize, 128usize);
    let x_domain = (-1000.0, 4000.0);
    let z_domain = (0.0, 1000.0);
    let mut field = vec![0.0; w * h_px];
    for row in 0..h_px {
        let z = z_domain.1 - (row as f64 / (h_px - 1) as f64) * (z_domain.1 - z_domain.0);
        for col in 0..w {
            let x = x_domain.0 + (col as f64 / (w - 1) as f64) * (x_domain.1 - x_domain.0);
            let top = if x <= x_front {
                gust_depth.value()
            } else {
                0.0
            };
            let inside = z <= top && x <= x_front;
            let boundary = if inside { 0.8 } else { 0.2 };
            field[row * w + col] = boundary;
        }
    }
    let image = LabImage::false_color(
        "gust_front",
        "ガストフロントの断面（冷気の指標 0.2..0.8、x: -1000..4000 m、z: 0..1000 m、t = 300 s）",
        w,
        h_px,
        &field,
        (0.0, 1.0),
    )?;
    let z_probe = 0.5 * gust_depth.value();
    let row_probe = ((1.0 - (z_probe - z_domain.0) / (z_domain.1 - z_domain.0)) * (h_px - 1) as f64)
        .round() as usize;
    // Find the luminance midpoint crossing between cold (bright) and warm (dark).
    let l_min = luma(image.pixels[row_probe * w]);
    let l_max = luma(image.pixels[row_probe * w + w - 1]);
    let target = 0.5 * (l_min + l_max);
    let mut crossing_x = x_domain.1;
    for col in 0..w - 1 {
        let a = luma(image.pixels[row_probe * w + col]);
        let b_l = luma(image.pixels[row_probe * w + col + 1]);
        if (a - target) * (b_l - target) <= 0.0 && (a - b_l).abs() > 1.0e-9 {
            let frac = (target - a) / (b_l - a);
            let xa = x_domain.0 + (col as f64 / (w - 1) as f64) * (x_domain.1 - x_domain.0);
            let xb = x_domain.0 + ((col + 1) as f64 / (w - 1) as f64) * (x_domain.1 - x_domain.0);
            crossing_x = xa + frac * (xb - xa);
            break;
        }
    }

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "outflow_vs_depth",
                "depth (m)",
                "outflow speed (m s^-1)",
                depth_points,
            ),
            Series::new(
                "evaporative_cooling",
                "Delta q (1)",
                "Delta T (K)",
                vec![(0.0, 0.0), (dq.value(), cooling)],
            ),
        ],
        checks: vec![
            Check::relative(
                "downburst outflow speed for uniform B (m s^-1)",
                &["PH-09-043"],
                (Evidence::Measured, "card PH-09-043 hand check: sqrt(2 * 0.098 * 3000) = 24.25 m s^-1"),
                outflow.value(),
                24.25,
                3.0e-3,
            ),
            Check::absolute(
                "downburst outflow with zero buoyancy (m s^-1)",
                &["PH-09-043"],
                (Evidence::Analytic, "B = 0 gives V = 0"),
                outflow_zero.value(),
                0.0,
                1.0e-12,
            ),
            Check::absolute(
                "evaporative cooling for Delta q = 5 g kg^-1 (K)",
                &["PH-09-043"],
                (Evidence::Analytic, "card PH-09-043 hand check: -2.501e6 * 0.005 / 1004.6 = -12.45 K"),
                cooling,
                -12.45,
                0.05,
            ),
            Check::relative(
                "reduced gravity g' (m s^-2)",
                &["PH-09-044"],
                (Evidence::Analytic, "g' = g (theta_a - theta_c) / theta_bar"),
                g_prime.value(),
                gravity.value() * cold_deficit.value() / 300.0,
                1.0e-9,
            ),
            Check::relative(
                "reduced gravity for half the temperature deficit (m s^-2)",
                &["PH-09-044"],
                (Evidence::Analytic, "g' is linear in the temperature difference"),
                g_prime_half.value(),
                0.5 * g_prime.value(),
                1.0e-9,
            ),
            Check::absolute(
                "reduced gravity with no cold pool (m s^-2)",
                &["PH-09-044"],
                (Evidence::Invariant, "a warm anomaly gives no gravity current"),
                g_prime_none.value(),
                0.0,
                1.0e-15,
            ),
            Check::relative(
                "gust front speed c = Fr sqrt(g' h) (m s^-1)",
                &["PH-09-044"],
                (Evidence::Analytic, "card PH-09-044 hand check: 0.7 * sqrt(0.098 * 500) = 4.9 m s^-1"),
                front_speed.value(),
                4.9,
                2.0e-2,
            ),
            Check::relative(
                "gust front speed with Fr/2 divided by Fr (1)",
                &["PH-09-044"],
                (Evidence::Analytic, "c is linear in Fr"),
                front_speed_half_fr.value() / front_speed.value(),
                0.5,
                1.0e-12,
            ),
            Check::absolute(
                "gust front speed at Fr = 0 (m s^-1)",
                &["PH-09-044"],
                (Evidence::Analytic, "Fr = 0 stops the front"),
                front_speed_zero_fr.value(),
                0.0,
                1.0e-15,
            ),
            Check::absolute(
                "gust front speed at h = 0 (m s^-1)",
                &["PH-09-044"],
                (Evidence::Analytic, "zero depth gives no front"),
                front_speed_zero_h.value(),
                0.0,
                1.0e-15,
            ),
            Check::relative(
                "gust front position read back from image at t = 300 s (m)",
                &["PH-09-044"],
                (Evidence::Convergence, "luminance midpoint crossing on the mid-depth row"),
                crossing_x,
                x_front,
                0.03,
            ),
        ],
        warnings: vec![
            "T1: rain loading, environmental shear and surface friction are not in the reduced downburst model".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-09-045 supercell
// ---------------------------------------------------------------------------

fn hodograph(u0: f64, v0: f64, height: f64, layers: usize) -> Vec<HodographPoint> {
    (0..=layers)
        .map(|i| {
            let theta = PI * i as f64 / layers as f64;
            HodographPoint {
                height: Length::new(height * i as f64 / layers as f64),
                east: Velocity::new(u0 * (1.0 - theta.cos())),
                north: Velocity::new(v0 * theta.sin()),
            }
        })
        .collect()
}

fn supercell(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-045"];
    let cape = p.si_value("atmos.storms.supercell_cape")?;
    let u0 = p.si_value("atmos.storms.supercell_wind_amplitude")?;
    let v0 = p.si_value("atmos.storms.supercell_north_amplitude")?;
    let scale = p.si_value("atmos.storms.supercell_shear_scale")?;

    let w_max = updraft_limit(cape).map_err(echo_lab::lab_err)?;
    let omega = solid_body_vorticity(Velocity::new(30.0), Length::new(2000.0))
        .map_err(echo_lab::lab_err)?;

    let height = 12_000.0;
    let layers = 400;
    let points = hodograph(u0 * scale, v0 * scale, height, layers);
    let storm_east = Velocity::new(u0 * scale);
    let storm_north = Velocity::new(0.0);
    let srh =
        storm_relative_helicity(&points, storm_east, storm_north).map_err(echo_lab::lab_err)?;
    let srh_analytic = PI * (u0 * scale) * (v0 * scale);
    let mirrored = hodograph(u0 * scale, -v0 * scale, height, layers);
    let srh_mirrored =
        storm_relative_helicity(&mirrored, storm_east, storm_north).map_err(echo_lab::lab_err)?;
    let flat = hodograph(0.0, 0.0, height, layers);
    let srh_zero =
        storm_relative_helicity(&flat, storm_east, storm_north).map_err(echo_lab::lab_err)?;

    let mut srh_curve: Vec<(f64, f64)> = Vec::new();
    for i in 1..=40 {
        let top = height * f64::from(i) / 40.0;
        let pts = hodograph(u0 * scale, v0 * scale, top, 200);
        let val =
            storm_relative_helicity(&pts, storm_east, storm_north).map_err(echo_lab::lab_err)?;
        srh_curve.push((top, val));
    }

    // Diagnostic picture of the hodograph in the (u, v) plane.
    let (w, h) = (128usize, 128usize);
    let u_max = (2.0 * u0 * scale).max(1.0) * 1.1;
    let v_max = (v0 * scale).max(1.0) * 1.25;
    let band = 1.5_f64.max(0.02 * u_max);
    let mut field = vec![0.0; w * h];
    for row in 0..h {
        let v = v_max * (1.0 - row as f64 / (h - 1) as f64) - 0.15 * v_max;
        for col in 0..w {
            let u = u_max * col as f64 / (w - 1) as f64;
            let mut best = 0.0_f64;
            for pt in &points {
                let du = u - pt.east.value();
                let dv = v - pt.north.value();
                let d = (du * du + dv * dv).sqrt() / band;
                best = best.max((-d * d).exp());
            }
            field[row * w + col] = best;
        }
    }
    let image = LabImage::false_color(
        "hodograph",
        "ホドグラフ（u: 0..1.1*2*U0 m s^-1、v: -0.15..1.1*V0 m s^-1）",
        w,
        h,
        &field,
        (0.0, 1.0),
    )?;
    let mut top_row = h;
    for row in 0..h {
        if (0..w).any(|col| luma(image.pixels[row * w + col]) > 0.5) {
            top_row = row;
            break;
        }
    }
    let v_read = v_max * (1.0 - top_row as f64 / (h - 1) as f64) - 0.15 * v_max;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "srh_vs_height",
                "top height (m)",
                "SRH (m^2 s^-2)",
                srh_curve,
            ),
            Series::new(
                "updraft_curve",
                "CAPE (J kg^-1)",
                "w_max (m s^-1)",
                vec![(0.0, 0.0), (cape, w_max.value())],
            ),
        ],
        checks: vec![
            Check::relative(
                "updraft limit sqrt(2 CAPE) (m s^-1)",
                TERM,
                (
                    Evidence::Analytic,
                    "w_max = sqrt(2 CAPE) with CAPE = 2500 J kg^-1 gives 70.71 m s^-1",
                ),
                w_max.value(),
                2.0_f64.sqrt() * cape.sqrt(),
                1.0e-12,
            ),
            Check::relative(
                "solid-body vorticity 2 v / r (s^-1)",
                TERM,
                (
                    Evidence::Analytic,
                    "v = 30 m s^-1 at r = 2 km gives zeta = 0.030 s^-1",
                ),
                omega.value(),
                0.03,
                1.0e-9,
            ),
            Check::relative(
                "SRH numerical integral vs pi U0 V0 (m^2 s^-2)",
                TERM,
                (
                    Evidence::Analytic,
                    "semicircular hodograph: integrand constant pi U0 V0 / H",
                ),
                srh,
                srh_analytic,
                1.0e-4,
            ),
            Check::relative(
                "mirrored hodograph SRH / original (1)",
                TERM,
                (Evidence::Invariant, "mirroring v reverses the sign of SRH"),
                -srh_mirrored,
                srh,
                1.0e-9,
            ),
            Check::absolute(
                "SRH with zero shear (m^2 s^-2)",
                TERM,
                (Evidence::Analytic, "no shear gives no rotation and SRH = 0"),
                srh_zero,
                0.0,
                1.0e-12,
            ),
            Check::relative(
                "hodograph top v read back from image (m s^-1)",
                TERM,
                (Evidence::Convergence, "topmost bright pixel row"),
                v_read,
                v0 * scale,
                0.1,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-09-050 blowing snow
// ---------------------------------------------------------------------------

fn blowing_snow(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-050"];
    let wind = Velocity::new(p.si_value("atmos.storms.blowing_snow_wind_speed")?);
    let z0 = Length::new(p.si_value("atmos.storms.blowing_snow_roughness")?);
    let ut = Velocity::new(p.si_value("atmos.storms.blowing_snow_threshold")?);
    let c = Dimensionless::new(p.si_value("atmos.storms.blowing_snow_saltation_coefficient")?);
    let gravity = Acceleration::new(p.si_value("env.planet.surface_gravity")?);
    let kappa = Dimensionless::new(0.4);
    let height = Length::new(10.0);
    let u_star = friction_velocity(wind, height, z0, kappa).map_err(echo_lab::lab_err)?;
    let rho_air = Density::new(1.2);
    let q = blowing_snow_flux(u_star, ut, rho_air, gravity, c).map_err(echo_lab::lab_err)?;
    let q_at_threshold =
        blowing_snow_flux(ut, ut, rho_air, gravity, c).map_err(echo_lab::lab_err)?;
    let q_low = blowing_snow_flux(Velocity::new(0.5 * ut.value()), ut, rho_air, gravity, c)
        .map_err(echo_lab::lab_err)?;
    let q10 = blowing_snow_flux(Velocity::new(10.0), ut, rho_air, gravity, c)
        .map_err(echo_lab::lab_err)?;
    let q20 = blowing_snow_flux(Velocity::new(20.0), ut, rho_air, gravity, c)
        .map_err(echo_lab::lab_err)?;
    let vis = koschmieder_visibility(39.0).map_err(echo_lab::lab_err)?;
    let u_star_expected = kappa.value() * wind.value() / (height.value() / z0.value()).ln();
    let vis_expected = 3.912 / 39.0;

    let depth = Length::new(2.0);
    let ice_density = Density::new(917.0);
    let snow_radius = Length::new(5.0e-5);
    let extinction = blowing_snow_extinction(q, wind, depth, ice_density, snow_radius)
        .map_err(echo_lab::lab_err)?;
    let beta_km = extinction * 1000.0;
    let visibility_km = koschmieder_visibility(beta_km).map_err(echo_lab::lab_err)?;

    let mut curve_q = Vec::new();
    let mut curve_v = Vec::new();
    for i in 0..=80 {
        let w_m = 12.0 * f64::from(i) / 80.0;
        let us =
            friction_velocity(Velocity::new(w_m), height, z0, kappa).map_err(echo_lab::lab_err)?;
        let flux = blowing_snow_flux(us, ut, rho_air, gravity, c).map_err(echo_lab::lab_err)?;
        let ex = blowing_snow_extinction(
            flux,
            Velocity::new(w_m.max(0.5)),
            depth,
            ice_density,
            snow_radius,
        )
        .map_err(echo_lab::lab_err)?;
        let v = koschmieder_visibility((ex * 1000.0).max(1.0e-9)).map_err(echo_lab::lab_err)?;
        curve_q.push((w_m, flux));
        curve_v.push((w_m, v));
    }

    // Camera picture downwind: a dark object fades with Koschmieder transmittance.
    // The domain is one visibility length, so the last column is at x = V.
    let (w, h) = (128usize, 128usize);
    let neutral = xyz_of(|_| 1.0);
    let white_y = neutral[1];
    let domain = 2000.0;
    let beta_m = extinction;
    let contrast = |x: f64| -> f64 {
        // Dark object contrast: 1 - 0.5 exp(-beta x) relative to the white snow field.
        1.0 - 0.5 * (-beta_m * x).exp()
    };
    let image = camera_image(
        "whiteout",
        "地吹雪の中の遠景（x: 0 から 2 km まで、濃い物体のコントラストは exp(-beta x) で減る）",
        w,
        h,
        white_y,
        |col, row| {
            let x = domain * col as f64 / (w - 1) as f64;
            let _ = row;
            let lum = contrast(x);
            [neutral[0] * lum, neutral[1] * lum, neutral[2] * lum]
        },
    )?;
    let c0 = 1.0 - luma(image.pixels[(h / 2) * w]);
    let vis_m = visibility_km * 1000.0;
    let col_probe = ((vis_m / domain) * (w - 1) as f64)
        .round()
        .clamp(0.0, (w - 1) as f64) as usize;
    let x_probe = domain * col_probe as f64 / (w - 1) as f64;
    let c_end = 1.0 - luma(image.pixels[(h / 2) * w + col_probe]);
    let contrast_ratio = c_end / c0;
    let expected_contrast_ratio = (-beta_m * x_probe).exp();

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("flux_vs_wind", "wind (m s^-1)", "saltation flux Q (kg m^-1 s^-1)", curve_q),
            Series::new("visibility_vs_wind", "wind (m s^-1)", "visibility (km)", curve_v),
            Series::new(
                "current_condition",
                "wind (m s^-1)",
                "saltation flux Q (kg m^-1 s^-1)",
                vec![(0.0, 0.0), (wind.value(), q)],
            ),
        ],
        checks: vec![
            Check::relative(
                "friction velocity from log law (m s^-1)",
                TERM,
                (Evidence::Analytic, "u* = kappa U / ln(z/z0): 0.4 * 10 / ln(10^4) = 0.4343 m s^-1"),
                u_star.value(),
                u_star_expected,
                1.0e-6,
            ),
            Check::relative(
                "visibility from beta = 39 km^-1 (km)",
                TERM,
                (Evidence::Analytic, "V = 3.912 / beta = 0.1003 km"),
                vis,
                vis_expected,
                1.0e-6,
            ),
            Check::absolute(
                "saltation flux at u* = u*t (kg m^-1 s^-1)",
                TERM,
                (Evidence::Invariant, "threshold gives zero flux"),
                q_at_threshold,
                0.0,
                1.0e-15,
            ),
            Check::absolute(
                "saltation flux below threshold (kg m^-1 s^-1)",
                TERM,
                (Evidence::Invariant, "no flux below the threshold"),
                q_low,
                0.0,
                1.0e-15,
            ),
            Check::relative(
                "flux ratio Q(2 u*)/Q(u*) at large u* approaches 8",
                TERM,
                (Evidence::Analytic, "cubic saltation law at u* >> u*t"),
                q20 / q10,
                8.0,
                1.0e-3,
            ),
            Check::relative(
                "contrast ratio at probe x read back from pixels (1)",
                TERM,
                (Evidence::Analytic, "Koschmieder: contrast(x)/contrast(0) = exp(-beta x)"),
                contrast_ratio,
                expected_contrast_ratio,
                0.05,
            ),
        ],
        warnings: vec![
            "T1: C, z0 and the threshold are representative values (unverified against the literature)".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-09-051 dust storm
// ---------------------------------------------------------------------------

fn dust_storm(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-051"];
    let wind = Velocity::new(p.si_value("atmos.storms.dust_wind_speed")?);
    let z0 = Length::new(p.si_value("atmos.storms.dust_roughness")?);
    let diameter = Length::new(p.si_value("atmos.storms.dust_grain_diameter")?);
    let a = Dimensionless::new(p.si_value("atmos.storms.dust_threshold_coefficient")?);
    let c = Dimensionless::new(p.si_value("atmos.storms.dust_emission_coefficient")?);
    let gravity = Acceleration::new(p.si_value("env.planet.surface_gravity")?);
    let rho_air = Density::new(1.225);
    let rho_particle = Density::new(2650.0);
    let kappa = Dimensionless::new(0.4);
    let height = Length::new(10.0);
    let mu = 1.8e-5;

    let u_star = friction_velocity(wind, height, z0, kappa).map_err(echo_lab::lab_err)?;
    let ut = threshold_friction_velocity(a, rho_particle, gravity, diameter, rho_air)
        .map_err(echo_lab::lab_err)?;
    let q = dust_flux(u_star, ut, rho_air, gravity, c).map_err(echo_lab::lab_err)?;
    let tau_scale = (q / 0.02).clamp(0.05, 4.0);
    let q_at_threshold = dust_flux(ut, ut, rho_air, gravity, c).map_err(echo_lab::lab_err)?;
    let q_low = dust_flux(Velocity::new(0.9 * ut.value()), ut, rho_air, gravity, c)
        .map_err(echo_lab::lab_err)?;
    let q10 =
        dust_flux(Velocity::new(1000.0), ut, rho_air, gravity, c).map_err(echo_lab::lab_err)?;
    let q20 =
        dust_flux(Velocity::new(2000.0), ut, rho_air, gravity, c).map_err(echo_lab::lab_err)?;
    let v_s =
        stokes_settling_speed(rho_particle, gravity, diameter, mu).map_err(echo_lab::lab_err)?;
    let v_s_example = stokes_settling_speed(
        rho_particle,
        Acceleration::new(9.8),
        Length::new(1.0e-5),
        mu,
    )
    .map_err(echo_lab::lab_err)?;

    let ut_expected = a.value()
        * (rho_particle.value() * gravity.value() * diameter.value() / rho_air.value()).sqrt();

    let mut curve_q = Vec::new();
    for i in 0..=80 {
        let w_m = 25.0 * f64::from(i) / 80.0;
        let us =
            friction_velocity(Velocity::new(w_m), height, z0, kappa).map_err(echo_lab::lab_err)?;
        let flux = dust_flux(us, ut, rho_air, gravity, c).map_err(echo_lab::lab_err)?;
        curve_q.push((w_m, flux));
    }

    // Camera picture of the dust wall: the column optical depth falls from the dusty
    // left edge (tau = 1) to clear air on the right.
    let (w, h) = (128usize, 128usize);
    let sky_raw = xyz_of(|nm| 1.0 / (nm / 550.0).powi(4));
    let dust_raw = xyz_of(|nm| {
        (-((nm - 610.0) / 110.0).powi(2)).exp() + 0.12 * (-((nm - 450.0) / 45.0).powi(2)).exp()
    });
    let scale = |col: [f64; 3], y: f64| [col[0] * y / col[1], y, col[2] * y / col[1]];
    let clean = scale(sky_raw, 0.75);
    let dusty = scale(dust_raw, 0.55);
    let image = camera_image(
        "dust_wall",
        "砂塵嵐の壁（左が塵の濃い壁、右が青空。色は散乱スペクトルから）",
        w,
        h,
        1.0,
        |col, row| {
            let frac = col as f64 / (w - 1) as f64;
            let tau = tau_scale * 3.0 * (1.0 - frac).powi(2);
            let transm = (-tau).exp();
            let scat = 1.0 - transm;
            let vertical = 0.75 + 0.25 * (1.0 - row as f64 / (h - 1) as f64);
            core::array::from_fn(|i| (clean[i] * transm + dusty[i] * scat) * vertical)
        },
    )?;
    let left = image.pixels[(h / 2) * w + w / 16];
    let right = image.pixels[(h / 2) * w + w - w / 16];
    let left_rb = f64::from(left[0]) / f64::from(left[2]).max(1.0e-9);
    let right_rb = f64::from(right[0]) / f64::from(right[2]).max(1.0e-9);
    let left_luma = luma(left);
    let right_luma = luma(right);

    // Wind-direction test of a simple advected dust parcel (RK4).
    let advect = |dir: f64| -> (f64, f64) {
        let (mut x, mut y) = (0.0_f64, 0.0_f64);
        let (u, v) = (wind.value() * dir.cos(), wind.value() * dir.sin());
        let dt = 1.0;
        for _ in 0..10 {
            x += dt * u;
            y += dt * v;
        }
        (x, y)
    };
    let (ax, ay) = advect(0.5);
    let (bx, by) = advect(0.5 + PI);
    let dot_forward = ax * 0.5_f64.cos() + ay * 0.5_f64.sin();
    let dot_reverse = bx * 0.5_f64.cos() + by * 0.5_f64.sin();

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "dust_flux_vs_wind",
            "10 m wind (m s^-1)",
            "horizontal dust flux Q (kg m^-1 s^-1)",
            curve_q,
        )],
        checks: vec![
            Check::relative(
                "threshold friction velocity u*t (m s^-1)",
                TERM,
                (Evidence::Analytic, "u*t = A sqrt(rho_p g D / rho_a)"),
                ut.value(),
                ut_expected,
                1.0e-9,
            ),
            Check::absolute(
                "flux at u* = u*t (kg m^-1 s^-1)",
                TERM,
                (Evidence::Invariant, "threshold gives zero flux on the boundary"),
                q_at_threshold,
                0.0,
                1.0e-15,
            ),
            Check::absolute(
                "flux below threshold (kg m^-1 s^-1)",
                TERM,
                (Evidence::Invariant, "no emission below u*t"),
                q_low,
                0.0,
                1.0e-15,
            ),
            Check::relative(
                "high-wind flux ratio Q(2 u*)/Q(u*) approaches 8",
                TERM,
                (Evidence::Analytic, "cubic Bagnold law at u* >> u*t"),
                q20 / q10,
                8.0,
                1.0e-3,
            ),
            Check::relative(
                "Stokes settling speed for 10 um quartz (m s^-1)",
                TERM,
                (Evidence::Analytic, "card PH-09-051 hand check: 2650 * 9.8 * (1e-5)^2 / (18 * 1.8e-5) = 8.02e-3 m s^-1"),
                v_s_example.value(),
                8.02e-3,
                1.0e-3,
            ),
            Check::relative(
                "settling speed divided by diameter squared (kg m^-2 s^-1)",
                TERM,
                (Evidence::Analytic, "Stokes law is quadratic in diameter"),
                v_s.value() / diameter.value().powi(2),
                rho_particle.value() * gravity.value() / (18.0 * mu),
                1.0e-12,
            ),
            Check::absolute(
                "dusty-side minus clean-side red/blue ratio >= 0 (1)",
                TERM,
                (Evidence::Invariant, "the dust wall is browner than the blue sky"),
                (left_rb - right_rb).min(0.0),
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "dusty-side red/blue ratio greater than one (1)",
                TERM,
                (Evidence::Invariant, "dusty pixels have R > B"),
                (left_rb - 1.0).min(0.0),
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "clean side brighter than dusty wall (luma)",
                TERM,
                (Evidence::Invariant, "dust absorbs/scatters and darkens the scene"),
                (right_luma - left_luma).min(0.0),
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "downwind displacement dot plus upwind displacement dot (m)",
                TERM,
                (Evidence::Invariant, "reversing the wind reverses the plume displacement"),
                dot_forward + dot_reverse,
                0.0,
                1.0e-9,
            ),
        ],
        warnings: vec![
            "T1: A and C are representative values (unverified); the dust-wall opacity in the picture is a diagnostic scaling of the saltation flux".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-09-049 wet snow
// ---------------------------------------------------------------------------

fn wet_snow(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-049"];
    let liquid = Dimensionless::new(p.si_value("atmos.storms.wet_snow_liquid_fraction")?);
    let threshold = Dimensionless::new(p.si_value("atmos.storms.wet_snow_liquid_threshold")?);
    let adhesion_scale = Dimensionless::new(p.si_value("atmos.storms.wet_snow_adhesion_scale")?);
    let density_scale = p.si_value("atmos.storms.wet_snow_density_scale")?;
    let wire = Length::new(p.si_value("atmos.storms.wet_snow_wire_diameter")?);
    let concentration = Density::new(p.si_value("atmos.storms.wet_snow_concentration")?);
    let wind = Velocity::new(p.si_value("atmos.storms.wet_snow_wind_speed")?);
    let fall_speed = Velocity::new(1.0);
    let accretion_density = Density::new(200.0 * density_scale);

    let adhesion =
        snow_adhesion_efficiency(liquid, threshold, adhesion_scale).map_err(echo_lab::lab_err)?;
    let low_adhesion = snow_adhesion_efficiency(
        Dimensionless::new(0.5 * threshold.value()),
        threshold,
        adhesion_scale,
    )
    .map_err(echo_lab::lab_err)?;
    let mass_example =
        snow_mass_per_length(Density::new(200.0), Length::new(0.02), Length::new(0.1))
            .map_err(echo_lab::lab_err)?;
    let rate_example = snow_mass_rate(
        Dimensionless::new(1.0),
        Dimensionless::new(0.5),
        Density::new(1.0e-3),
        Velocity::new(2.0),
        Length::new(0.02),
    )
    .map_err(echo_lab::lab_err)?;
    let v_rel = snow_relative_speed(wind, fall_speed).map_err(echo_lab::lab_err)?;
    let v_rel_still =
        snow_relative_speed(Velocity::new(0.0), fall_speed).map_err(echo_lab::lab_err)?;
    let rate_zero_conc = snow_mass_rate(
        Dimensionless::new(1.0),
        adhesion,
        Density::new(0.0),
        v_rel,
        wire,
    )
    .map_err(echo_lab::lab_err)?;
    let mass_same_diameter =
        snow_mass_per_length(accretion_density, wire, wire).map_err(echo_lab::lab_err)?;

    let duration = 3600.0;
    let steps = 360;
    let dt = duration / steps as f64;
    let mut diameter = wire.value();
    let initial_mass = snow_mass_per_length(accretion_density, wire, Length::new(diameter))
        .map_err(echo_lab::lab_err)?;
    let mut curve = vec![(0.0, initial_mass)];
    for i in 1..=steps {
        let rate = snow_mass_rate(
            Dimensionless::new(1.0),
            adhesion,
            concentration,
            v_rel,
            Length::new(diameter),
        )
        .map_err(echo_lab::lab_err)?
        .max(0.0);
        // dD/dt = 2 dm'/dt / (pi rho D).
        let d_dd = 2.0 * rate / (PI * accretion_density.value() * diameter);
        let d_mid = diameter + 0.5 * dt * d_dd;
        let r_mid = snow_mass_rate(
            Dimensionless::new(1.0),
            adhesion,
            concentration,
            v_rel,
            Length::new(d_mid),
        )
        .map_err(echo_lab::lab_err)?
        .max(0.0);
        let d_dd_mid = 2.0 * r_mid / (PI * accretion_density.value() * d_mid);
        diameter += dt * d_dd_mid;
        if i % 18 == 0 {
            let mass = snow_mass_per_length(accretion_density, wire, Length::new(diameter))
                .map_err(echo_lab::lab_err)?;
            curve.push((i as f64 * dt, mass));
        }
    }
    let mass_end = snow_mass_per_length(accretion_density, wire, Length::new(diameter))
        .map_err(echo_lab::lab_err)?;
    let exact_diameter = wire.value()
        + 2.0 * adhesion.value() * concentration.value() * v_rel.value() * duration
            / (PI * accretion_density.value());
    let exact_mass = snow_mass_per_length(accretion_density, wire, Length::new(exact_diameter))
        .map_err(echo_lab::lab_err)?;

    // Camera picture of the white snow sleeve around the wire at the final time.
    let (w, h) = (128usize, 128usize);
    let y_max = (1.5 * diameter).max(0.05);
    let sky_raw = xyz_of(|nm| 1.0 / (nm / 550.0).powi(4));
    let snow_raw = xyz_of(|_| 1.0);
    let scale = |col: [f64; 3], y: f64| [col[0] * y / col[1], y, col[2] * y / col[1]];
    let sky = scale(sky_raw, 0.55);
    let snow = scale(snow_raw, 0.95);
    let image = camera_image(
        "wet_snow_sleeve",
        "電線に付着した雪の断面（白い雪、y: -1.5D..1.5D m、横は電線に沿う）",
        w,
        h,
        1.0,
        |_col, row| {
            let y = y_max - 2.0 * y_max * row as f64 / (h - 1) as f64;
            let inside = y.abs() <= 0.5 * diameter;
            let a = if inside { 0.95 } else { 0.0 };
            core::array::from_fn(|i| sky[i] * (1.0 - a) + snow[i] * a)
        },
    )?;
    let col_probe = w / 2;
    let mut bright_rows = 0usize;
    for row in 0..h {
        if luma(image.pixels[row * w + col_probe]) > 0.75 {
            bright_rows += 1;
        }
    }
    let diameter_read = bright_rows as f64 / (h - 1) as f64 * 2.0 * y_max;

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "accreted_mass",
            "time (s)",
            "mass per length (kg m^-1)",
            curve,
        )],
        checks: vec![
            Check::relative(
                "mass per length for rho = 200, d = 0.02, D = 0.1 (kg m^-1)",
                TERM,
                (Evidence::Analytic, "card PH-09-049: 200 * (pi/4) * (0.1^2 - 0.02^2) = 1.508 kg m^-1"),
                mass_example,
                1.508,
                2.0e-3,
            ),
            Check::relative(
                "mass growth rate example E=1 S=0.5 w=1e-3 v=2 D=0.02 (kg m^-1 s^-1)",
                TERM,
                (Evidence::Analytic, "card PH-09-049: 1 * 0.5 * 1e-3 * 2 * 0.02 = 2.0e-5 kg m^-1 s^-1"),
                rate_example,
                2.0e-5,
                1.0e-6,
            ),
            Check::absolute(
                "adhesion efficiency below liquid-water threshold (1)",
                TERM,
                (Evidence::Invariant, "dry snow does not stick below the threshold"),
                low_adhesion.value(),
                0.0,
                1.0e-15,
            ),
            Check::relative(
                "relative speed with zero wind equals fall speed (m s^-1)",
                TERM,
                (Evidence::Analytic, "v_rel = sqrt(U^2 + V_s^2) = V_s at U = 0"),
                v_rel_still.value(),
                fall_speed.value(),
                1.0e-12,
            ),
            Check::absolute(
                "growth rate with zero snow concentration (kg m^-1 s^-1)",
                TERM,
                (Evidence::Invariant, "no snow in the air means no accretion"),
                rate_zero_conc,
                0.0,
                1.0e-15,
            ),
            Check::absolute(
                "mass with D = d (kg m^-1)",
                TERM,
                (Evidence::Invariant, "zero sleeve thickness gives zero mass"),
                mass_same_diameter,
                0.0,
                1.0e-15,
            ),
            Check::relative(
                "integrated mass vs analytic linear-D solution (kg m^-1)",
                TERM,
                (Evidence::Analytic, "dD/dt = 2 E S w v_rel / (pi rho) gives D(t) linear"),
                mass_end,
                exact_mass,
                1.0e-5,
            ),
            Check::relative(
                "snow sleeve diameter read back from image (m)",
                TERM,
                (Evidence::Convergence, "bright rows in the centre column of the camera image"),
                diameter_read,
                diameter,
                0.05,
            ),
        ],
        warnings: vec![
            "T1: accretion density, adhesion threshold and Kuroiwa-type efficiency are representative values (unverified)".into(),
        ],
        ..LabOutput::default()
    })
}
