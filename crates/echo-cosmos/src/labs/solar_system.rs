//! Labs of T-0399: magnetosphere and storms, radiation belts, meteors and entry heating, craters,
//! Yarkovsky drift and zodiacal light, atmospheric escape, planetesimals and free fall.

use core::f64::consts::PI;

use echo_lab::color::xyz_of;
use echo_lab::quick::{
    analytic, at_pixels, converged, curve, integrate, invariant, log_slope, map, measured,
    path_curve, root, solve, sunlit,
};
use echo_lab::{Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::solar_system as s;

const MU_0: f64 = 1.256_637_061_27e-6;
const PROTON: f64 = 1.672_621_925_95e-27;
const YEAR: f64 = 3.155_76e7;

fn magnetosphere(p: &ParamSet) -> Result<LabOutput, LabError> {
    const M: &[&str] = &["PH-18-027"];
    const D: &[&str] = &["PH-18-029"];
    let speed = p.si_value("cosmos.solar_system.wind_speed")?;
    let density = p.si_value("cosmos.solar_system.wind_density")?;
    let electric = p.si_value("cosmos.solar_system.storm_field")? * 1e3; // mV/m
    let standoff = |v: f64, n: f64| {
        s::magnetopause_standoff(s::EARTH_RADIUS_M, s::EARTH_DIPOLE_T, n * PROTON, v, MU_0)
            .map_or(f64::NAN, |r| r.value() / s::EARTH_RADIUS_M)
    };
    let here = standoff(speed, density);
    // Pressure balance solved without the closed form: the dipole doubled by the boundary current.
    let balance = root(2.0, 40.0, |r| {
        let b = 2.0 * s::dipole_equator_field(s::EARTH_DIPOLE_T, 1.0, r).unwrap_or(f64::NAN);
        density * PROTON * speed * speed - b * b / (2.0 * MU_0)
    })?;
    let q = s::dst_source_nt_per_h(electric, 1.0);
    let tau = 7.7;
    // Six hours of southward field, then recovery.
    let storm = solve([0.0], 0.05, 1200, |t, y| {
        let source = if t < 6.0 + 1e-9 { q } else { 0.0 };
        [s::dst_rhs(y[0], source, tau).unwrap_or(f64::NAN)]
    });
    let exact = s::dst_analytic(6.0, 0.0, q, tau).map_err(lab_err)?;
    // Dipole and its mirror image behind a plane at the standoff distance, noon-midnight plane.
    let field = |x: f64, z: f64| {
        let dipole = |x: f64| {
            let r2 = x * x + z * z;
            let r5 = r2.powf(2.5);
            [3.0 * x * z / r5, (3.0 * z * z - r2) / r5]
        };
        let (a, b) = (dipole(x), dipole(x - 2.0 * here));
        (a[0] + b[0]).hypot(a[1] + b[1])
    };
    let image = map(
        "noon_midnight_field",
        "昼夜子午面の磁場の強さ log10(|B|/B_E)（-5 から 0）。平面の磁気圏界面で太陽風を遮る鏡像の模型。太陽は右、右端が界面",
        (160, 128),
        (-5.0, 0.0),
        |x, y| {
            let (px, pz) = (here * (2.5 * x - 1.5), here * 2.0 * (y - 0.5));
            if px.hypot(pz) < 1.0 {
                0.0
            } else {
                field(px, pz).log10()
            }
        },
    )?;
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            curve(
                "standoff",
                "wind speed (km/s)",
                "distance of the magnetopause (Earth radii)",
                (0.5 * speed * 1e-3, 2.0 * speed * 1e-3, 40),
                |v| standoff(v * 1e3, density),
            ),
            path_curve("storm_dst", "time (h)", "Dst (nT)", &storm, 0),
        ],
        checks: vec![
            converged(
                "magnetopause distance from the pressure balance (Earth radii)",
                M,
                "root of rho v^2 = (2 B)^2 / 2 mu0",
                here,
                balance,
                1e-6,
            ),
            measured(
                "magnetopause distance in the mean solar wind (Earth radii)",
                M,
                "about 10-11 Earth radii (Shue 1998; unverified); the dipole model lies up to 15 % inside",
                standoff(4.0e5, 5.0e6),
                10.0,
                1.5,
            ),
            invariant(
                "field across the boundary over the dipole field (1)",
                M,
                "the mirror dipole cancels the normal and doubles the tangential field",
                field(here, 0.0) * here.powi(3),
                2.0,
                1e-9,
            ),
            converged(
                "Dst after six hours, integration against closed form (nT)",
                D,
                "Q tau (1 - exp(-t / tau))",
                storm[120].1[0],
                exact,
                1e-3 * exact.abs().max(1.0),
            ),
            analytic(
                "recovery time (h)",
                D,
                "exponential decay once the field has turned",
                20.0 / (storm[200].1[0] / storm[600].1[0]).ln(),
                tau,
                1e-6,
            ),
        ],
        ..LabOutput::default()
    })
}

fn belts(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-18-030"];
    let (q, me, c) = (1.602_176_634e-19, 9.109_383_713_9e-31, 2.997_924_58e8);
    let kinetic = p.si_value("cosmos.solar_system.belt_energy")?;
    let rest = me * c * c;
    let momentum = |e: f64| (e * (e + 2.0 * rest)).sqrt() / c;
    let shell = 4.5;
    let eq = s::dipole_field_magnitude(s::EARTH_DIPOLE_T, shell, 0.0).map_err(lab_err)?;
    let radius = |e: f64| s::gyroradius(momentum(e), q, eq).map_or(f64::NAN, |r| r.value());
    // Bounce of the guiding centre along the field line: v_par^2 = v^2 (1 - sin^2(a) B / B_eq).
    let pitch: f64 = 45.0_f64.to_radians();
    let along = |lat: f64| {
        s::dipole_field_magnitude(s::EARTH_DIPOLE_T, shell, lat).unwrap_or(f64::NAN) / eq
    };
    let mirror = root(0.0, 1.2, |lat| pitch.sin().powi(2) * along(lat) - 1.0)?;
    let ds = |lat: f64| shell * lat.cos() * (1.0 + 3.0 * lat.sin().powi(2)).sqrt();
    // Quarter bounce: substitution lat = mirror sin(u) removes the end singularity.
    let quarter = integrate(0.0, 0.5 * PI, 4000, |u| {
        let lat = mirror * u.sin();
        let free = (1.0 - pitch.sin().powi(2) * along(lat)).max(1e-300).sqrt();
        ds(lat) * mirror * u.cos() / free
    }) / shell;
    let image = map(
        "belt_field",
        "双極子の子午面。色は磁力線の L 値（1–8 地球半径）、中央の円は地球",
        (128, 128),
        (1.0, 8.0),
        |x, y| {
            let (a, b) = (16.0 * (x - 0.5), 16.0 * (y - 0.5));
            let r = a.hypot(b);
            if r < 1.0 {
                1.0
            } else {
                (r.powi(3) / (a * a).max(1e-9)).min(8.0)
            }
        },
    )?;
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            curve(
                "field_along_line",
                "magnetic latitude (rad)",
                "field over the equatorial field (1)",
                (0.0, 0.9, 60),
                along,
            ),
            curve(
                "gyroradius",
                "electron energy (MeV)",
                "gyroradius at L = 4.5 (km)",
                (0.2 * kinetic / 1.602e-13, 3.0 * kinetic / 1.602e-13, 40),
                |e| radius(e * 1.602_176_634e-13) * 1e-3,
            ),
        ],
        checks: vec![
            analytic(
                "field ratio at the turning point (1)",
                T,
                "conservation of the magnetic moment: 1 / sin^2 of the equatorial pitch angle",
                along(mirror),
                1.0 / s::mirror_pitch_sin2(eq, eq * along(mirror)).map_err(lab_err)?,
                1e-9,
            ),
            measured(
                "bounce integral for a pitch angle of 45 degrees (1)",
                T,
                "fit 1.30 - 0.56 sin(a) of the dipole bounce period (Hamlin 1961)",
                quarter,
                1.30 - 0.56 * pitch.sin(),
                0.02,
            ),
            analytic(
                "gyroradius of slow electrons times field over speed (1)",
                T,
                "non-relativistic limit m v / q B",
                radius(1e-19) * q * eq / (me * (2.0 * 1e-19 / me).sqrt()),
                1.0,
                1e-5,
            ),
        ],
        ..LabOutput::default()
    })
}

fn meteor(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-18-031"];
    const E: &[&str] = &["PH-18-032"];
    let mass = p.si_value("cosmos.solar_system.meteor_mass")?;
    let speed = p.si_value("cosmos.solar_system.meteor_speed")?;
    let nose = p.si_value("cosmos.solar_system.entry_nose_radius")?;
    // Loose cometary material that takes up the full heat flux (classical single-body theory).
    let (rho_m, cd, lambda, xi, tau) = (1000.0, 1.0, 1.0, 6.0e6, 5.0e-3);
    let (scale, sin_z) = (6.0e3, 45.0_f64.to_radians().sin());
    let area = |m: f64| 1.21 * (m.max(0.0) / rho_m).powf(2.0 / 3.0);
    // Density above 70 km, from 1e-6 kg/m^3 at 95 km (US Standard Atmosphere 1976, rounded).
    let air = |h: f64| s::atmosphere_density(1.0e-6, h - 95.0e3, scale).unwrap_or(f64::NAN);
    let h0 = 150.0e3;
    let dt = 1e-3;
    let path = solve([mass, speed, h0, 0.0], dt, 12_000, |_, y| {
        let (m, v, h) = (y[0], y[1], y[2]);
        if m < 1e-6 * mass || h < 0.0 {
            return [0.0; 4];
        }
        let a = area(m);
        let rho = air(h);
        let dv = s::meteor_deceleration(m, v, rho, a, cd).unwrap_or(f64::NAN);
        let dm = s::meteor_ablation_rate(v, rho, a, lambda, xi).unwrap_or(f64::NAN);
        let light =
            s::meteor_luminosity(m, v, rho, a, cd, lambda, xi, tau).map_or(f64::NAN, |x| x.value());
        [dm, dv, -v * sin_z, light]
    });
    let power: Vec<(f64, f64)> = path
        .windows(2)
        .map(|w| (w[0].1[2] * 1e-3, (w[1].1[3] - w[0].1[3]) / dt))
        .collect();
    let brightest = power
        .iter()
        .fold((0.0, 0.0), |b, x| if x.1 > b.1 { *x } else { b });
    let end = path[path.len() - 1].1;
    let kinetic = 0.5 * mass * speed * speed - 0.5 * end[0] * end[1] * end[1];
    // Mass loss without deceleration: ln(m/m0) follows from dm/dv = Lambda m / (Cd xi) v.
    let half = path
        .iter()
        .find(|x| x.1[0] < 0.5 * mass)
        .map_or(f64::NAN, |x| x.1[1]);
    let sigma = lambda / (cd * xi);
    // Trail against the night sky: magnesium 518, sodium 589 and iron lines, blurred by the lens.
    let lines = [(384.0, 0.6), (438.0, 0.6), (518.0, 1.0), (589.0, 0.9)];
    let colour = xyz_of(|nm| {
        lines
            .iter()
            .map(|(l, w)| w * (-0.5 * ((nm - l) / 2.0_f64).powi(2)).exp())
            .sum()
    });
    let brightness = |h: f64| {
        let i = power.partition_point(|x| x.0 > h).min(power.len() - 1);
        power[i].1 / brightest.1.max(1e-300)
    };
    let xyz = at_pixels(128, 128, |x, y| {
        let h = 65.0 + 55.0 * y;
        // 45 degree path: horizontal position follows the height.
        let off = (x - y) / 0.012;
        let l = brightness(h) * (-0.5 * off * off).exp() / colour[1];
        colour.map(|c| c * l)
    });
    let image = LabImage::from_xyz(
        "meteor_trail",
        "流星の光跡（高度 65–120 km、45° で突入。Na、Mg、Fe の輝線の色、明るさは光度の計算から）",
        128,
        128,
        &xyz,
        1.0,
    )?;
    let flux = |v: f64, rho: f64, r: f64| s::sutton_graves(rho, r, v, 1.7415e-4).map_err(lab_err);
    let wall = |q: f64| (q / (0.85 * 5.670_374_419e-8)).powf(0.25);
    let shuttle = flux(6.8e3, 8.3e-5, 0.6)?;
    let mut heating = Vec::new();
    for i in 0..=40 {
        let r = nose * (0.25 + 0.1 * f64::from(i));
        heating.push((r, wall(flux(6.8e3, 8.3e-5, r)?)));
    }
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "light_curve",
                "height (km)",
                "light (W)",
                power.iter().step_by(40).copied().collect(),
            ),
            Series::new(
                "entry_wall_temperature",
                "nose radius (m)",
                "radiative equilibrium temperature (K)",
                heating,
            ),
        ],
        checks: vec![
            invariant(
                "light over the lost kinetic energy (1)",
                T,
                "the luminous efficiency times the energy lost, whatever the path",
                end[3] / kinetic,
                tau,
                1e-4 * tau,
            ),
            analytic(
                "speed when half of the mass is gone (m/s)",
                T,
                "m / m0 = exp(-Lambda (v0^2 - v^2) / (2 Cd xi)), independent of the air",
                half,
                (speed * speed - 2.0 * 2.0_f64.ln() / sigma).max(0.0).sqrt(),
                2e-4,
            ),
            measured(
                "height of the brightest point of a 1 g meteor at 30 km/s (km)",
                T,
                "visual meteors peak near 80-95 km (video networks; unverified)",
                brightest.0 - scale * 1e-3 * ((speed / 3.0e4).powi(2) * (1e-3 / mass).cbrt()).ln(),
                85.0,
                8.0,
            ),
            measured(
                "wall temperature of the Shuttle nose at peak heating (K)",
                E,
                "about 1900 K (STS flight data; unverified)",
                wall(shuttle),
                1900.0,
                120.0,
            ),
            analytic(
                "exponents of the heating in speed and nose radius (1)",
                E,
                "q ~ V^3 R^(-1/2): sum of the logarithmic slopes 2.5",
                log_slope(&[(1.0, flux(5e3, 1e-4, 1.0)?), (2.0, flux(1e4, 1e-4, 1.0)?)])
                    + log_slope(&[(1.0, flux(5e3, 1e-4, 1.0)?), (2.0, flux(5e3, 1e-4, 2.0)?)]),
                2.5,
                1e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

fn crater(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-18-033"];
    let size = p.si_value("cosmos.solar_system.impactor_diameter")?;
    let transient = |d: f64| {
        // Gravity regime, impact at 45 degrees: 1.161 sin(45)^(1/3) (Collins 2005; unverified).
        s::transient_crater_diameter(d, 7800.0, 2300.0, 1.28e4, 9.81, 1.034).unwrap_or(f64::NAN)
    };
    let final_d = 1.25 * transient(size);
    // Bowl of depth D/5 with a raised rim that falls off as r^-3, low sun from the left.
    let height = |r: f64| {
        // r in units of the crater radius, height in units of the diameter
        if r < 1.0 {
            -s::SIMPLE_CRATER_DEPTH_RATIO + (s::SIMPLE_CRATER_DEPTH_RATIO + 0.04) * r * r
        } else {
            0.04 * r.powi(-3)
        }
    };
    let field = final_d * 2.0;
    let elevation = 30.0_f64.to_radians();
    let shade = |x: f64, y: f64| {
        let (px, py) = (4.0 * (x - 0.5), 4.0 * (y - 0.5));
        let r = px.hypot(py).max(1e-6);
        let e = 1e-4;
        // Slope along the light: heights are in diameters, lengths in radii.
        let slope = (height(r + e) - height(r - e)) / (2.0 * e) * 2.0 * px / r;
        let normal = (1.0 + slope * slope * (1.0 + (py / px.abs().max(1e-6)).powi(2))).sqrt();
        ((elevation.sin() + elevation.cos() * slope) / normal).max(0.0)
    };
    let image = sunlit(
        "simple_crater",
        &format!(
            "直径 {final_d:.0} m の単純クレーター（反射率 0.3、左から高度 30° の日光、影の投影なし、画面の幅 {field:.0} m）"
        ),
        (128, 128),
        256,
        |x, y| (shade(x, y) * 255.0) as usize,
        |m, _| 0.3 * m as f64 / 255.0,
    )?;
    // Diameter read back: along the light the slope jumps from uphill to downhill at the rim.
    let row = 64 * 128;
    let bright = |c: usize| f64::from(image.pixels[row + c][1]);
    let jump = |range: core::ops::Range<usize>| {
        range
            .max_by(|a, b| {
                let d = |c: usize| (bright(c + 1) - bright(c)).abs();
                d(*a).total_cmp(&d(*b))
            })
            .unwrap_or(0) as f64
    };
    let seen = (jump(64..126) - jump(1..63)) / 128.0 * field;
    let energy = s::impact_energy(50.0, 7800.0, 1.28e4).map_err(lab_err)?;
    Ok(LabOutput {
        images: vec![image],
        series: vec![curve(
            "crater_scaling",
            "impactor diameter (m)",
            "final crater diameter (m)",
            (0.2 * size, 3.0 * size, 40),
            |d| 1.25 * transient(d),
        )],
        checks: vec![
            measured(
                "diameter of Meteor Crater from a 50 m iron body (m)",
                T,
                "1.19 km across (Arizona; Kring 2017); estimates of the body range over 30-50 m",
                1.25 * transient(50.0),
                1190.0,
                450.0,
            ),
            analytic(
                "exponent of the crater size with the impactor size (1)",
                T,
                "gravity scaling: 1 - 0.22",
                log_slope(&[(10.0, transient(10.0)), (100.0, transient(100.0))]),
                0.78,
                1e-9,
            ),
            converged(
                "rim to rim distance read from the image (m)",
                T,
                "crater diameter used for the relief; one pixel is 1/64 of it",
                seen,
                final_d,
                2.5 * field / 128.0,
            ),
            measured(
                "energy of that impact (megatons of TNT)",
                T,
                "about 10 megatons (estimates 5-20; unverified)",
                energy / 4.184e15,
                10.0,
                7.0,
            ),
        ],
        ..LabOutput::default()
    })
}

fn small_forces(p: &ParamSet) -> Result<LabOutput, LabError> {
    const Y: &[&str] = &["PH-18-038"];
    const Z: &[&str] = &["PH-18-041"];
    let radius = p.si_value("cosmos.solar_system.asteroid_radius")?;
    let index = p.si_value("cosmos.solar_system.dust_index")?;
    let luminosity = s::SOLAR_CONSTANT * 4.0 * PI * s::AU_M * s::AU_M;
    let a = 1.126 * s::AU_M;
    let flux = s::solar_flux(luminosity, a).map_err(lab_err)?;
    let motion = s::mean_motion(s::SUN_GM, a).map_err(lab_err)?;
    let hot = (0.98 * flux / (0.9 * 5.670_374_419e-8)).powf(0.25);
    let theta = s::yarkovsky_theta(
        300.0,
        2.0 * PI / (4.296 * 3600.0),
        0.9,
        5.670_374_419e-8,
        hot,
    )
    .map_err(lab_err)?;
    let factor = s::yarkovsky_w(theta).map_err(lab_err)?;
    let drift = |r: f64| {
        let phi = s::yarkovsky_phi(flux, 2.997_924_58e8, 1190.0, r).unwrap_or(f64::NAN);
        s::yarkovsky_dadt(0.98, phi, motion, factor, 177.6_f64.to_radians().cos())
            .map_or(f64::NAN, |x| x * YEAR)
    };
    // Largest thermal factor: phase lag optimum at theta = sqrt 2.
    let mut best = 0.0_f64;
    for i in 1..4000 {
        let t = f64::from(i) * 1e-3;
        if s::yarkovsky_w(t).unwrap_or(0.0) > s::yarkovsky_w(best.max(1e-9)).unwrap_or(0.0) {
            best = t;
        }
    }
    let sky = |degrees: f64, g: f64, nu: f64| {
        s::zodiacal_brightness(
            degrees.to_radians(),
            1.0e-8,
            nu,
            1.0e-12,
            luminosity,
            g,
            s::AU_M,
            30.0 * s::AU_M,
        )
        .unwrap_or(f64::NAN)
    };
    let reference = sky(30.0, 0.3, index);
    let table: Vec<f64> = (0..=80)
        .map(|i| sky(15.0 + f64::from(i), 0.3, index))
        .collect();
    let image = map(
        "zodiacal_light",
        "日没後の西の空の黄道光（太陽からの離角 15–95°、黄道に沿う。明るさ log10(I/I(30°)) -1.5–0.5）",
        (128, 128),
        (-1.5, 0.5),
        |x, y| {
            // Ecliptic upright: elongation upwards, ecliptic latitude sideways. The cloud thins
            // out of its plane as exp(-3.5 |sin beta|) (fan model, Leinert 1981).
            let beta = (60.0 * (x - 0.5)).to_radians();
            let e = 80.0 * y;
            let i = (e as usize).min(79);
            let f = e - i as f64;
            let along = table[i] * (1.0 - f) + table[i + 1] * f;
            (along * (-3.5 * beta.sin().abs()).exp() / reference).log10()
        },
    )?;
    // Isotropic dust with density ~ 1/r: closed form of the line of sight.
    let e: f64 = 1.0;
    let closed = {
        // int_0^inf ds / r^3 = (1 + cos e) / sin^2 e / R^2, for n F ~ r^-3
        1.0e-8 * 1.0e-12 * luminosity / (4.0 * PI * s::AU_M * 4.0 * PI) * (1.0 + e.cos())
            / e.sin().powi(2)
    };
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            curve(
                "yarkovsky_drift",
                "asteroid radius (m)",
                "drift of the semi-major axis (m/yr)",
                (0.5 * radius, 3.0 * radius, 40),
                drift,
            ),
            curve(
                "zodiacal_profile",
                "elongation (deg)",
                "brightness over the value at 30 deg (1)",
                (20.0, 120.0, 50),
                |d| sky(d, 0.3, index) / reference,
            ),
        ],
        checks: vec![
            measured(
                "drift of Bennu (m/yr)",
                Y,
                "-284 m/yr from radar and spacecraft tracking (Farnocchia 2021)",
                drift(245.0),
                -284.0,
                40.0,
            ),
            analytic(
                "thermal parameter of the fastest drift (1)",
                Y,
                "maximum of x / (2 + 2 x + x^2) at sqrt 2",
                best,
                2.0_f64.sqrt(),
                1e-3,
            ),
            converged(
                "sky brightness of isotropic grains with density ~ 1/r (1)",
                Z,
                "closed line-of-sight integral (1 + cos e) / sin^2 e",
                sky(e.to_degrees(), 0.0, 1.0) / closed,
                1.0,
                5e-3,
            ),
            measured(
                "brightness at 30 over 90 degrees from the Sun (1)",
                Z,
                "about 10-13 on the ecliptic, brightness ~ elongation^-2.2 (Levasseur-Regourd tables; unverified)",
                sky(30.0, 0.3, 1.3) / sky(90.0, 0.3, 1.3),
                11.5,
                4.0,
            ),
        ],
        ..LabOutput::default()
    })
}

fn escape(p: &ParamSet) -> Result<LabOutput, LabError> {
    const J: &[&str] = &["PH-18-042"];
    const F: &[&str] = &["PH-18-043"];
    const G: &[&str] = &["PH-18-055"];
    const G_N: f64 = 6.674_30e-11;
    let kb = p.si_value("const.k_B")?;
    let temp = p.si_value("cosmos.solar_system.exobase_temperature")?;
    let slow = p.si_value("cosmos.solar_system.planetesimal_speed")?;
    let orbit = p.si_value("cosmos.solar_system.station_radius")?;
    let level = 6.871e6;
    let flux = |m: f64, t: f64| -> Result<f64, LabError> {
        let l = s::jeans_parameter(s::EARTH_GM, m, kb, t, level).map_err(lab_err)?;
        s::jeans_flux(1.0, t, m, kb, l).map_err(lab_err)
    };
    let h = s::H_ATOM_KG;
    let vm = (2.0 * kb * temp / h).sqrt();
    let vesc = (2.0 * s::EARTH_GM / level).sqrt();
    let direct = integrate(vesc, vesc + 10.0 * vm, 20_000, |v| {
        // Outward flux of a Maxwellian: n pi v^3 f(v)
        PI * v.powi(3) * (-(v / vm).powi(2)).exp() / (PI.powf(1.5) * vm.powi(3))
    });
    let mut escape_curve = Vec::new();
    for i in 0..=40 {
        let t = temp * (0.5 + 0.05 * f64::from(i));
        escape_curve.push((t, flux(h, t)?.max(1e-300).log10()));
    }
    // Growth of the larger of two bodies while the relative speed stays low.
    let grow = |m0: f64, v: f64| {
        solve([m0.ln()], 100.0 * YEAR, 400, move |_, y| {
            let m = y[0].exp();
            let r = s::body_radius(m, 2000.0).unwrap_or(f64::NAN);
            [s::accretion_rate(1.0e-9, r, m, v, G_N).unwrap_or(f64::NAN) / m]
        })
    };
    let small = grow(1.0e18, slow);
    let large = grow(1.0e19, slow);
    let ratio: Vec<(f64, f64)> = small
        .iter()
        .zip(&large)
        .step_by(10)
        .map(|(a, b)| (a.0 / YEAR, (b.1[0] - a.1[0]).exp()))
        .collect();
    // Direct check of the focusing factor: impact parameter that just grazes the body.
    let (m, r) = (1.0e20, s::body_radius(1.0e20, 2000.0).map_err(lab_err)?);
    let v2 = s::escape_speed_squared(m, r, G_N).map_err(lab_err)?;
    let section = s::accretion_cross_section(r, 100.0, v2).map_err(lab_err)?;
    let graze = {
        let gm = G_N * m;
        let miss = |b: f64| {
            // Closest approach of a hyperbolic orbit integrated from far away.
            let start = 60.0 * r;
            let orbit = solve(
                [-start, b, 100.0, 0.0],
                0.2 * r / v2.sqrt() * 0.25,
                16_000,
                |_, y| {
                    let d3 = (y[0] * y[0] + y[1] * y[1]).powf(1.5);
                    [y[2], y[3], -gm * y[0] / d3, -gm * y[1] / d3]
                },
            );
            orbit
                .iter()
                .map(|x| x.1[0].hypot(x.1[1]))
                .fold(f64::INFINITY, f64::min)
                - r
        };
        // Speed at the start already includes the pull from infinity.
        root(r, 6.0 * r, miss)?
    };
    let v_start2 = 100.0_f64.powi(2);
    let far = v_start2 - 2.0 * G_N * m / (60.0 * r);
    let n = s::mean_motion(s::EARTH_GM, orbit).map_err(lab_err)?;
    let state = [1.0, 0.0, 0.5, 0.0, 0.0, 0.0];
    let turn = 2.0 * PI / n;
    let numeric = solve(state, turn / 4000.0, 4000, |_, y| {
        s::cw_rhs(*y, n, [0.0; 3])
    });
    let exact = s::cw_solution(state, n, turn);
    let last = numeric[4000].1;
    let error = (0..3)
        .map(|i| (last[i] - exact[i]).abs())
        .fold(0.0, f64::max);
    let tide = s::radial_tidal_acceleration(s::EARTH_GM, orbit, 1.0).map_err(lab_err)?;
    let water = |g: f64| s::capillary_length(0.0728, 998.0, g).map_err(lab_err);
    Ok(LabOutput {
        series: vec![
            Series::new(
                "hydrogen_escape",
                "exobase temperature (K)",
                "log10 of the escape speed of the gas (m/s)",
                escape_curve,
            ),
            Series::new(
                "runaway_growth",
                "time (yr)",
                "mass ratio of two bodies (1)",
                ratio.clone(),
            ),
            Series::new(
                "floating_object",
                "along the orbit (m)",
                "radial distance (m)",
                numeric
                    .iter()
                    .step_by(40)
                    .map(|x| (x.1[1], x.1[0]))
                    .collect(),
            ),
        ],
        checks: vec![
            converged(
                "Jeans flux of hydrogen over the integral of the fast tail (1)",
                J,
                "outward flux of the Maxwellian above the escape speed",
                flux(h, temp)? / direct,
                1.0,
                1e-4,
            ),
            invariant(
                "log10 of the escape of oxygen over hydrogen, at most (1)",
                J,
                "oxygen is 16 times heavier: suppressed by about exp(-15 lambda), so Earth keeps it",
                (flux(16.0 * h, 1000.0)? / flux(h, 1000.0)?)
                    .log10()
                    .max(-60.0),
                -45.0,
                5.0,
            ),
            converged(
                "impact parameter of a grazing orbit against the focused cross-section (1)",
                F,
                "integrated two-body orbits from 60 radii; pi b^2 with the speed at infinity",
                PI * graze * graze * v_start2
                    / far
                    / s::accretion_cross_section(r, far.max(1.0).sqrt(), v2).map_err(lab_err)?,
                1.0,
                0.03,
            ),
            invariant(
                "focused cross-section over the geometric one (1)",
                F,
                "angular momentum and energy: 1 + v_esc^2 / v^2",
                section / (PI * r * r),
                1.0 + v2 / 1.0e4,
                1e-9,
            ),
            converged(
                "drift of a free object after one orbit, integration against closed form (m)",
                G,
                "Clohessy-Wiltshire solution: 6 pi per metre of radial offset",
                error,
                0.0,
                1e-6,
            ),
            analytic(
                "along-track drift per orbit (m)",
                G,
                "-12 pi x0 for an object released at rest 1 m above the centre",
                exact[1],
                -12.0 * PI,
                1e-9,
            ),
            measured(
                "residual acceleration 1 m from the centre of a station (micro-g)",
                G,
                "about 0.3 micro-g per metre at 400 km",
                tide / s::G0 * 1e6 * (orbit / 6.778e6).powi(3),
                0.26,
                0.02,
            ),
            analytic(
                "growth of the capillary length from 1 g to 1 micro-g (1)",
                G,
                "g^(-1/2): a drop of 2.7 m holds its shape",
                water(s::G0 * 1e-6)? / water(s::G0)?,
                1000.0,
                1e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "cosmos.magnetosphere",
            title: "太陽風が押す磁気圏と磁気嵐",
            terms: &["PH-18-027", "PH-18-029"],
            params: &[
                "cosmos.solar_system.wind_speed",
                "cosmos.solar_system.wind_density",
                "cosmos.solar_system.storm_field",
            ],
            run: magnetosphere,
        },
        Lab {
            id: "cosmos.radiation_belts",
            title: "放射線帯の捕捉粒子",
            terms: &["PH-18-030"],
            params: &["cosmos.solar_system.belt_energy"],
            run: belts,
        },
        Lab {
            id: "cosmos.meteor",
            title: "流星と大気突入の加熱",
            terms: &["PH-18-031", "PH-18-032"],
            params: &[
                "cosmos.solar_system.meteor_mass",
                "cosmos.solar_system.meteor_speed",
                "cosmos.solar_system.entry_nose_radius",
            ],
            run: meteor,
        },
        Lab {
            id: "cosmos.impact_crater",
            title: "衝突クレーター",
            terms: &["PH-18-033"],
            params: &["cosmos.solar_system.impactor_diameter"],
            run: crater,
        },
        Lab {
            id: "cosmos.yarkovsky_zodiacal",
            title: "ヤルコフスキー効果と黄道光",
            terms: &["PH-18-038", "PH-18-041"],
            params: &[
                "cosmos.solar_system.asteroid_radius",
                "cosmos.solar_system.dust_index",
            ],
            run: small_forces,
        },
        Lab {
            id: "cosmos.escape_accretion_freefall",
            title: "大気の散逸、微惑星の成長、微小重力",
            terms: &["PH-18-042", "PH-18-043", "PH-18-055"],
            params: &[
                "cosmos.solar_system.exobase_temperature",
                "cosmos.solar_system.planetesimal_speed",
                "cosmos.solar_system.station_radius",
            ],
            run: escape,
        },
    ]
}
