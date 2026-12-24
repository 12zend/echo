//! Phenomenon labs for tectonics terms T-0373.
//!
//! Terms: PH-13-001, PH-13-002, PH-13-003, PH-13-006, PH-13-021, PH-13-022,
//! PH-13-023, PH-13-024, PH-13-025, PH-13-040

use crate::tectonics::{convection, heat, lithosphere, magnetism, plate, subduction};
use echo_core::rng::Rng;
use echo_core::units::{Acceleration, Density, Length, Pressure, Temperature, Time, Velocity};
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;

const SECONDS_PER_YEAR: f64 = 3.15576e7;
const CM_PER_M: f64 = 100.0;

fn unit_from(lon: f64, lat: f64) -> [f64; 3] {
    let (sl, cl) = lat.sin_cos();
    let (so, co) = lon.sin_cos();
    [sl * co, sl * so, cl]
}

fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn rodrigues(axis: [f64; 3], v: [f64; 3], angle: f64) -> [f64; 3] {
    let c = angle.cos();
    let s = angle.sin();
    let dot = axis[0] * v[0] + axis[1] * v[1] + axis[2] * v[2];
    let axv = cross(axis, v);
    [
        v[0] * c + axv[0] * s + axis[0] * dot * (1.0 - c),
        v[1] * c + axv[1] * s + axis[1] * dot * (1.0 - c),
        v[2] * c + axv[2] * s + axis[2] * dot * (1.0 - c),
    ]
}

/// `erf` by composite Simpson integration of its defining integral.
fn erf_simpson(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let n = 400usize; // even
    let h = x / n as f64;
    let mut sum = 1.0 + (-x * x).exp(); // f(0) + f(x)
    for i in 1..n {
        let t = i as f64 * h;
        let w = if i % 2 == 0 { 2.0 } else { 4.0 };
        sum += w * (-t * t).exp();
    }
    sign * 2.0 / std::f64::consts::PI.sqrt() * sum * h / 3.0
}

fn independent_isotherm_depth(age_s: f64, kappa: f64, ratio: f64) -> f64 {
    let (mut lo, mut hi) = (0.0_f64, 4.0_f64);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if erf_simpson(mid) < ratio {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let z = 0.5 * (lo + hi);
    2.0 * z * (kappa * age_s).sqrt()
}

fn independent_airy_root(h: f64, rho_c: f64, rho_m: f64) -> f64 {
    let anomaly = |r: f64| -> f64 {
        // Midpoint integration of the column masses: crust above the datum vs
        // the mantle density deficit in the root below it.
        let n = 64usize;
        let dh = h / n as f64;
        let mut mountain = 0.0;
        for i in 0..n {
            let z = (i as f64 + 0.5) * dh;
            if z <= h {
                mountain += rho_c * dh;
            }
        }
        let dr = r / n as f64;
        let mut root = 0.0;
        for i in 0..n {
            let z = (i as f64 + 0.5) * dr;
            if z <= r {
                root += (rho_m - rho_c) * dr;
            }
        }
        mountain - root
    };
    let (mut lo, mut hi) = (0.0_f64, 20.0 * h.abs() + 1.0);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if anomaly(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

fn biot_savart_loop_axis(a: f64, current: f64, z: f64, segments: usize) -> f64 {
    let mu0 = 1.256_637_062_12e-6;
    let dphi = std::f64::consts::TAU / segments as f64;
    let mut bz = 0.0;
    for i in 0..segments {
        let phi = (i as f64 + 0.5) * dphi;
        let (s, c) = phi.sin_cos();
        // Source point on the loop and its tangent segment.
        let src = [a * c, a * s, 0.0];
        let dl = [-a * s * dphi, a * c * dphi, 0.0];
        let rvec = [-src[0], -src[1], z];
        let r2 = rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2];
        let r3 = r2 * r2.sqrt();
        let cross = [
            dl[1] * rvec[2] - dl[2] * rvec[1],
            dl[2] * rvec[0] - dl[0] * rvec[2],
            dl[0] * rvec[1] - dl[1] * rvec[0],
        ];
        bz += mu0 * current / (4.0 * std::f64::consts::PI) * cross[2] / r3;
    }
    bz
}

fn solve_tridiagonal(a: &[f64], b: &[f64], c: &[f64], d: &[f64]) -> Result<Vec<f64>, LabError> {
    let n = b.len();
    if n == 0 || a.len() != n || c.len() != n || d.len() != n {
        return Err(LabError("bad tridiagonal system".into()));
    }
    let mut cp = vec![0.0_f64; n];
    let mut dp = vec![0.0_f64; n];
    if b[0] == 0.0 {
        return Err(LabError("singular tridiagonal system".into()));
    }
    cp[0] = c[0] / b[0];
    dp[0] = d[0] / b[0];
    for i in 1..n {
        let denom = b[i] - a[i] * cp[i - 1];
        if denom == 0.0 {
            return Err(LabError("singular tridiagonal system".into()));
        }
        cp[i] = c[i] / denom;
        dp[i] = (d[i] - a[i] * dp[i - 1]) / denom;
    }
    let mut x = vec![0.0_f64; n];
    x[n - 1] = dp[n - 1];
    for i in (0..n - 1).rev() {
        x[i] = dp[i] - cp[i] * x[i + 1];
    }
    Ok(x)
}

// ---------------------------------------------------------------------------
// Plate motion and boundary types (PH-13-001)

fn plate_motion(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-13-001"];
    let radius = Length::new(p.si_value("geo.tectonics.planet_radius")?);
    let omega = p.si_value("geo.tectonics.plate_angular_rate")?;

    // Procedural plates and Euler poles (no real plate configuration).
    let rng = Rng::new(0x13_001, 1);
    let n_plates = 5usize;
    let mut seeds = Vec::with_capacity(n_plates);
    let mut poles = Vec::with_capacity(n_plates);
    for i in 0..n_plates {
        let u = rng.uniform_f64(i as u32, 0, 0);
        let v = rng.uniform_f64(i as u32, 0, 1);
        let z = 2.0 * u - 1.0;
        let s = (1.0 - z * z).max(0.0).sqrt();
        let phi = std::f64::consts::TAU * v;
        seeds.push([s * phi.cos(), s * phi.sin(), z]);

        let plon = std::f64::consts::TAU * rng.uniform_f64(i as u32, 0, 2);
        let plat = (2.0 * rng.uniform_f64(i as u32, 0, 3) - 1.0).asin();
        let factor = 0.55 + 0.9 * rng.uniform_f64(i as u32, 0, 4);
        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
        poles.push(plate::EulerPole {
            lon: plon,
            lat: plat,
            omega: sign * omega * factor,
        });
    }
    let omega_vecs: Vec<[f64; 3]> = poles.iter().map(|pole| pole.omega_vector()).collect();

    // Speed versus angular distance from an Euler pole (north-pole test pole).
    let test_pole = plate::EulerPole {
        lon: 0.0,
        lat: std::f64::consts::FRAC_PI_2,
        omega,
    };
    let mut speed_points = Vec::with_capacity(91);
    for i in 0..=90 {
        let delta_deg = i as f64 * 2.0;
        let delta = delta_deg.to_radians();
        let lat = std::f64::consts::FRAC_PI_2 - delta;
        let speed = plate::surface_speed(test_pole, radius, 0.0, lat).value();
        speed_points.push((delta_deg, speed * SECONDS_PER_YEAR * CM_PER_M));
    }

    // Diagnostic map: speed in plate interiors, boundary kind along boundaries.
    let (w, h) = (288usize, 144usize);
    let mut field = vec![0.0_f64; w * h];
    let max_speed = 4.0e-9_f64;
    for iy in 0..h {
        let lat = (0.5 - (iy as f64 + 0.5) / h as f64) * std::f64::consts::PI;
        for ix in 0..w {
            let lon = ((ix as f64 + 0.5) / w as f64 - 0.5) * std::f64::consts::TAU;
            let pnt = unit_from(lon, lat);
            let mut best = 0usize;
            let mut best_dot = -2.0_f64;
            let mut second = 0usize;
            let mut second_dot = -2.0_f64;
            for (i, seed) in seeds.iter().enumerate() {
                let dot = pnt[0] * seed[0] + pnt[1] * seed[1] + pnt[2] * seed[2];
                if dot > best_dot {
                    second = best;
                    second_dot = best_dot;
                    best = i;
                    best_dot = dot;
                } else if dot > second_dot {
                    second = i;
                    second_dot = dot;
                }
            }
            let gap = best_dot.clamp(-1.0, 1.0).acos() - second_dot.clamp(-1.0, 1.0).acos();
            if gap < 0.14 && second != best {
                let rel = plate::relative_velocity(
                    omega_vecs[best],
                    omega_vecs[second],
                    radius,
                    lon,
                    lat,
                );
                let mut normal = [
                    seeds[second][0] - seeds[best][0],
                    seeds[second][1] - seeds[best][1],
                    seeds[second][2] - seeds[best][2],
                ];
                let ndot = normal[0] * pnt[0] + normal[1] * pnt[1] + normal[2] * pnt[2];
                for (k, nk) in normal.iter_mut().enumerate() {
                    *nk -= ndot * pnt[k];
                }
                let nlen = norm(normal);
                if nlen > 0.0 {
                    normal = [normal[0] / nlen, normal[1] / nlen, normal[2] / nlen];
                }
                field[iy * w + ix] = match plate::boundary_kind(rel, normal, 0.2) {
                    plate::BoundaryKind::Convergent => 0.0,
                    plate::BoundaryKind::Transform => 0.5,
                    plate::BoundaryKind::Divergent => 1.0,
                };
            } else {
                let speed = plate::surface_speed(poles[best], radius, lon, lat).value();
                field[iy * w + ix] = (speed / max_speed).clamp(0.0, 1.0) * 0.9;
            }
        }
    }
    let image = LabImage::false_color(
        "tectonic_plates",
        "診断: プレート内部は表面速度 0..4e-9 m s^-1 を 0..0.9 に規格化、境界帯は 0=収束, 0.5=トランスフォーム, 1=発散（正規化値、範囲 0..1）",
        w,
        h,
        &field,
        (0.0, 1.0),
    )?;

    // Independent check 1: Rodrigues rotation finite difference.
    let pole = plate::EulerPole {
        lon: 0.7,
        lat: 0.4,
        omega,
    };
    let axis = unit_from(pole.lon, pole.lat);
    let point = unit_from(2.1, -0.3);
    let eps = 1.0e-5;
    let rp = rodrigues(axis, point, eps);
    let rm = rodrigues(axis, point, -eps);
    let diff_vec = [rp[0] - rm[0], rp[1] - rm[1], rp[2] - rm[2]];
    let expected_speed = radius.value() * omega * norm(diff_vec) / (2.0 * eps);
    let model_speed = plate::surface_speed(pole, radius, 2.1, -0.3).value();

    // Independent check 2: three-plate relative velocity closure.
    let lon = 1.1;
    let lat = -0.4;
    let v_ab = plate::relative_velocity(omega_vecs[0], omega_vecs[1], radius, lon, lat);
    let v_bc = plate::relative_velocity(omega_vecs[1], omega_vecs[2], radius, lon, lat);
    let v_ca = plate::relative_velocity(omega_vecs[2], omega_vecs[0], radius, lon, lat);
    let sum = [
        v_ab[0].value() + v_bc[0].value() + v_ca[0].value(),
        v_ab[1].value() + v_bc[1].value() + v_ca[1].value(),
        v_ab[2].value() + v_bc[2].value() + v_ca[2].value(),
    ];
    let scale = norm([v_ab[0].value(), v_ab[1].value(), v_ab[2].value()]);
    let closure = if scale > 0.0 { norm(sum) / scale } else { 0.0 };

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "plate_speed",
            "angular distance from pole (deg)",
            "surface speed (cm yr^-1)",
            speed_points,
        )],
        checks: vec![
            Check::relative(
                "surface speed vs Rodrigues finite difference (m s^-1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "Euler 極まわりの Rodrigues 回転を ±1e-5 rad で中心差分した速度と v=ω×r の比較",
                ),
                model_speed,
                expected_speed,
                1.0e-8,
            ),
            Check::absolute(
                "three-plate relative velocity closure (dimensionless)",
                TERMS,
                (Evidence::Invariant, "v_AB + v_BC + v_CA = 0"),
                closure,
                0.0,
                1.0e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Subduction and half-space cooling (PH-13-002)

fn subduction_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-13-002"];
    let kappa = p.si_value("geo.tectonics.thermal_diffusivity")?;
    let mantle = Temperature::new(p.si_value("geo.tectonics.mantle_temperature")?);
    let surface = Temperature::new(p.si_value("geo.tectonics.surface_temperature")?);
    let isotherm = Temperature::new(p.si_value("geo.tectonics.isotherm_temperature")?);
    let dip = p.si_value("geo.tectonics.subduction_dip")?;
    let age = Time::new(p.si_value("geo.tectonics.plate_age")?);

    let ratio = (isotherm.value() - surface.value()) / (mantle.value() - surface.value());
    if !ratio.is_finite() || ratio <= 0.0 || ratio >= 1.0 {
        return Err(LabError(format!(
            "isotherm fraction must be in (0, 1), got {ratio}"
        )));
    }

    let mut depth_points = Vec::with_capacity(101);
    for i in 1..=100 {
        let age_myr = 2.0 * i as f64;
        let t = Time::new(age_myr * 1.0e6 * SECONDS_PER_YEAR);
        let h = subduction::isotherm_depth(t, kappa, ratio)
            .map_err(lab_err)?
            .value()
            / 1000.0;
        depth_points.push((age_myr, h));
    }
    let mut slab_points = Vec::with_capacity(81);
    for i in 0..=80 {
        let x_km = 5.0 * i as f64;
        let z = subduction::slab_depth(Length::new(x_km * 1000.0), Length::new(0.0), dip).value()
            / 1000.0;
        slab_points.push((x_km, z));
    }

    let thickness = subduction::isotherm_depth(age, kappa, ratio)
        .map_err(lab_err)?
        .value();
    let vertical_thickness = thickness / dip.cos();
    let (w, h) = (192usize, 144usize);
    let depth_range = 250.0e3_f64;
    let x_range = 400.0e3_f64;
    let mut field = vec![mantle.value(); w * h];
    for iy in 0..h {
        let z = (iy as f64 + 0.5) / h as f64 * depth_range;
        for ix in 0..w {
            let x = (ix as f64 + 0.5) / w as f64 * x_range;
            let z_top = x * dip.tan();
            if z >= z_top && z <= z_top + vertical_thickness {
                let normal_depth = (z - z_top) * dip.cos();
                let t = subduction::half_space_temperature(
                    Length::new(normal_depth),
                    age,
                    kappa,
                    surface,
                    mantle,
                )
                .map_err(lab_err)?;
                field[iy * w + ix] = t.value();
            }
        }
    }
    let image = LabImage::false_color(
        "subduction_slab",
        "診断: 沈み込むスラブの温度 T (K)、横 0..400 km、深さ 0..250 km、色範囲はパラメータの T_s..T_m",
        w,
        h,
        &field,
        (surface.value(), mantle.value()),
    )?;

    let model_h = subduction::isotherm_depth(age, kappa, ratio)
        .map_err(lab_err)?
        .value();
    let expected_h = independent_isotherm_depth(age.value(), kappa, ratio);
    let example_age = Time::new(80.0e6 * 3.156e7);
    let example_h_km = subduction::isotherm_depth(example_age, 1.0e-6, 0.90)
        .map_err(lab_err)?
        .value()
        / 1000.0;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "isotherm_depth",
                "plate age (Myr)",
                "isotherm depth h (km)",
                depth_points,
            ),
            Series::new(
                "slab_geometry",
                "horizontal distance from trench (km)",
                "slab depth (km)",
                slab_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "isotherm depth vs Simpson erf + bisection (m)",
                TERMS,
                (
                    Evidence::Analytic,
                    "半無限冷却解の erf を定義の数値積分 (Simpson) で評価し T=T_c を二分法で解いた深さ",
                ),
                model_h,
                expected_h,
                1.0e-6,
            ),
            Check::relative(
                "isotherm depth at 80 Myr, ratio 0.90 (km)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-13-002 §4 の数値例（κ=1e-6 m² s^-1, t=80 Myr, ratio=0.90 で h≈117 km）",
                ),
                example_h_km,
                117.0,
                1.0e-3,
            ),
        ],
        warnings: vec![
            "沈み込みは T0/T1（半無限冷却と直線スラブ幾何）。スラブ内脱水・相転移を含む T2 は含まない。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lithosphere loading: collision, crustal deformation, isostasy and rebound
// (PH-13-003, PH-13-006, PH-13-024, PH-13-025)

fn lithosphere_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS_003: &[&str] = &["PH-13-003", "PH-13-024"];
    const TERMS_006: &[&str] = &["PH-13-006", "PH-13-025"];
    const TERMS_024: &[&str] = &["PH-13-006", "PH-13-024"];
    const TERMS_025: &[&str] = &["PH-13-025"];
    let rho_c = Density::new(p.si_value("geo.tectonics.crust_density")?);
    let rho_m = Density::new(p.si_value("geo.tectonics.mantle_density")?);
    let youngs = Pressure::new(p.si_value("geo.tectonics.youngs_modulus")?);
    let nu = p.si_value("geo.tectonics.poisson_ratio")?;
    let te = Length::new(p.si_value("geo.tectonics.elastic_thickness")?);
    let hm = Length::new(p.si_value("geo.tectonics.load_height")?);
    let gravity = Acceleration::new(p.si_value("geo.tectonics.gravity")?);
    let viscosity = p.si_value("geo.tectonics.mantle_viscosity")?;
    let shear = Pressure::new(p.si_value("geo.tectonics.shear_modulus")?);
    let ice_h = Length::new(p.si_value("geo.tectonics.ice_thickness")?);
    let ice_rho = Density::new(p.si_value("geo.tectonics.ice_density")?);
    let base_crust = Length::new(p.si_value("geo.tectonics.crust_thickness")?);
    if rho_m.value() <= rho_c.value() {
        return Err(LabError("mantle density must exceed crust density".into()));
    }
    let delta_rho = Density::new(rho_m.value() - rho_c.value());

    // 1D periodic flexure profile under a sinusoidal topographic load.
    let n = 128usize;
    let length = Length::new(400.0e3);
    let spacing = Length::new(length.value() / n as f64);
    let q0 = Pressure::new(rho_c.value() * gravity.value() * hm.value());
    let load: Vec<Pressure> = (0..n)
        .map(|j| {
            let angle = std::f64::consts::TAU * j as f64 / n as f64;
            Pressure::new(q0.value() * angle.cos())
        })
        .collect();
    let rigidity_independent = youngs.value() * te.value().powi(3) / (12.0 * (1.0 - nu * nu));
    let profile =
        lithosphere::flexure_profile(&load, spacing, rigidity_independent, delta_rho, gravity)
            .map_err(lab_err)?;
    let flexure_points: Vec<(f64, f64)> = profile
        .iter()
        .enumerate()
        .map(|(j, w)| (j as f64 * spacing.value() / 1000.0, w.value()))
        .collect();

    // Postglacial rebound curve.
    let tau = lithosphere::maxwell_time(viscosity, shear).map_err(lab_err)?;
    let d0 = lithosphere::ice_load_depression(ice_h, ice_rho, rho_m).map_err(lab_err)?;
    let duration = Time::new(20.0e3 * SECONDS_PER_YEAR);
    let curve = lithosphere::postglacial_uplift_curve(d0, tau, duration, 240).map_err(lab_err)?;
    let uplift_points: Vec<(f64, f64)> = curve
        .iter()
        .map(|(t, u)| (t.value() / (1.0e3 * SECONDS_PER_YEAR), u.value()))
        .collect();

    // Diagnostic map of crustal thickness under a smooth mountain belt.
    let (w, h) = (192usize, 144usize);
    let sigma_x = 70.0e3_f64;
    let sigma_y = 45.0e3_f64;
    let mut field = vec![0.0_f64; w * h];
    let mut max_field = base_crust.value() / 1000.0;
    for iy in 0..h {
        let y = ((iy as f64 + 0.5) / h as f64 - 0.5) * 300.0e3;
        for ix in 0..w {
            let x = ((ix as f64 + 0.5) / w as f64 - 0.5) * 400.0e3;
            let bump = (-0.5 * (x * x / (sigma_x * sigma_x) + y * y / (sigma_y * sigma_y))).exp();
            let local_h = Length::new(hm.value() * bump);
            let root = lithosphere::airy_root(local_h, rho_c, rho_m).map_err(lab_err)?;
            let hc = lithosphere::crustal_thickness(base_crust, local_h, root);
            let km = hc.value() / 1000.0;
            field[iy * w + ix] = km;
            if km > max_field {
                max_field = km;
            }
        }
    }
    let image = LabImage::false_color(
        "crustal_root",
        format!(
            "診断: 山脈下の地殻の厚さ (km)、範囲 {:.1}..{:.1} km（横 400 km × 縦 300 km）",
            base_crust.value() / 1000.0,
            max_field
        ),
        w,
        h,
        &field,
        (
            base_crust.value() / 1000.0,
            max_field.max(base_crust.value() / 1000.0 + 1.0),
        ),
    )?;

    // Check: Airy root against numerical column mass balance.
    let model_root = lithosphere::airy_root(hm, rho_c, rho_m)
        .map_err(lab_err)?
        .value();
    let expected_root = independent_airy_root(hm.value(), rho_c.value(), rho_m.value());

    // Check: flexure sinusoidal response against the analytic ODE solution.
    let k_wave = std::f64::consts::TAU / length.value();
    let expected_w0 =
        q0.value() / (rigidity_independent * k_wave.powi(4) + delta_rho.value() * gravity.value());
    let model_w0 = profile
        .first()
        .ok_or_else(|| LabError("empty flexure profile".into()))?
        .value();

    // Check: Maxwell relaxation integrated by RK4 vs exp(-t/tau).
    let tau_lab = viscosity / shear.value();
    let u0 = Length::new(1000.0);
    let t_ratio = 2.5;
    let model_u =
        lithosphere::maxwell_relaxation(u0, Time::new(tau_lab), Time::new(t_ratio * tau_lab), 400)
            .map_err(lab_err)?
            .value();
    let expected_u = u0.value() * (-t_ratio).exp();

    // Check: postglacial uplift vs 1 - exp(-t/tau).
    let d0_lab = ice_rho.value() * ice_h.value() / rho_m.value();
    let model_uplift = lithosphere::postglacial_uplift(
        Length::new(d0_lab),
        Time::new(tau_lab),
        Time::new(t_ratio * tau_lab),
        400,
    )
    .map_err(lab_err)?
    .value();
    let expected_uplift = d0_lab * (1.0 - (-t_ratio).exp());

    // PH-13-024 long-wavelength limit: on a 4000 km periodic domain the
    // sinusoidal load response approaches the local Airy compensation w=q/(Δρg).
    let long_n = 64usize;
    let long_length = Length::new(4000.0e3);
    let long_spacing = Length::new(long_length.value() / long_n as f64);
    let long_load: Vec<Pressure> = (0..long_n)
        .map(|j| {
            let angle = std::f64::consts::TAU * j as f64 / long_n as f64;
            Pressure::new(q0.value() * angle.cos())
        })
        .collect();
    let long_profile = lithosphere::flexure_profile(
        &long_load,
        long_spacing,
        rigidity_independent,
        delta_rho,
        gravity,
    )
    .map_err(lab_err)?;
    let long_w0 = long_profile
        .first()
        .ok_or_else(|| LabError("empty long flexure profile".into()))?
        .value();
    let local_airy = q0.value() / (delta_rho.value() * gravity.value());
    let long_wavelength_ratio = long_w0 / local_airy;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "flexure_profile",
                "horizontal distance (km)",
                "deflection w (m, downward positive)",
                flexure_points,
            ),
            Series::new(
                "postglacial_uplift",
                "time (kyr)",
                "uplift (m)",
                uplift_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "Airy root vs numerical column mass balance (m)",
                TERMS_003,
                (
                    Evidence::Invariant,
                    "地殻柱と根の柱の質量収支を中点則の数値積分と二分法で解いた根の深さ",
                ),
                model_root,
                expected_root,
                1.0e-6,
            ),
            Check::relative(
                "flexure response to cosine load vs analytic ODE solution (m)",
                TERMS_024,
                (
                    Evidence::Analytic,
                    "D w'''' + Δρ g w = q の正弦荷重に対する解析解 w=q0/(D k^4+Δρ g)",
                ),
                model_w0,
                expected_w0,
                1.0e-9,
            ),
            Check::absolute(
                "long-wavelength flexure approaches local Airy compensation (ratio error)",
                TERMS_003,
                (
                    Evidence::Analytic,
                    "長波長極限 k→0 で w→q/(Δρ g) に近づく（周期的 4000 km 領域、k=2π/4000 km）",
                ),
                (long_wavelength_ratio - 1.0).abs(),
                0.0,
                1.0e-2,
            ),
            Check::relative(
                "Maxwell relaxation RK4 vs exp(-t/tau) (m)",
                TERMS_006,
                (
                    Evidence::Analytic,
                    "du/dt = -u/τ の解析解 u0 exp(-t/τ) と RK4 数値解の比較",
                ),
                model_u,
                expected_u,
                1.0e-6,
            ),
            Check::relative(
                "postglacial uplift RK4 vs d0(1-exp(-t/tau)) (m)",
                TERMS_025,
                (
                    Evidence::Analytic,
                    "単一指数緩和 du/dt=(d0-u)/τ の解析解 d0(1-exp(-t/τ)) と RK4 数値解",
                ),
                model_uplift,
                expected_uplift,
                1.0e-6,
            ),
        ],
        warnings: vec![
            "地殻変動と後氷期隆起は粘弾性を単一 Maxwell/指数緩和で表す T0/T1。層構造・海水面再分配を含む T2 は含まない。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Geodynamo dipole and geomagnetic reversals (PH-13-021, PH-13-022)

fn geomagnetism_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS_021: &[&str] = &["PH-13-021"];
    const TERMS_022: &[&str] = &["PH-13-022"];
    let radius = Length::new(p.si_value("geo.tectonics.planet_radius")?);
    let moment = p.si_value("geo.tectonics.dipole_moment")?;
    let conductivity = p.si_value("geo.tectonics.core_conductivity")?;
    let flow_speed = Velocity::new(p.si_value("geo.tectonics.core_flow_speed")?);
    let core_radius = Length::new(p.si_value("geo.tectonics.core_radius")?);
    let mean_interval = Time::new(p.si_value("geo.tectonics.reversal_mean_interval")?);
    let mu = p.si_value("geo.tectonics.rikitake_mu")?;
    let a = p.si_value("geo.tectonics.rikitake_a")?;

    // Surface dipole field versus latitude.
    let field_points: Vec<(f64, f64)> = (0..=90)
        .map(|i| {
            let lat_deg = i as f64 * 2.0 - 90.0;
            let colat = (90.0 - lat_deg).to_radians();
            let b_ut = magnetism::dipole_surface_field(moment, radius, colat) * 1.0e6;
            (lat_deg, b_ut)
        })
        .collect();

    // Magnetic Reynolds number versus flow speed.
    let diffusivity = magnetism::magnetic_diffusivity(conductivity).map_err(lab_err)?;
    let mut rm_points = Vec::with_capacity(21);
    for i in 0..=20 {
        let speed = 2.0 * flow_speed.value() * i as f64 / 20.0;
        let rm = magnetism::magnetic_reynolds(Velocity::new(speed), core_radius, diffusivity)
            .map_err(lab_err)?;
        rm_points.push((speed * 1.0e3, rm));
    }

    // Poisson reversal polarity series.
    let rev_count = 12usize;
    let times = magnetism::reversal_times(mean_interval, rev_count, 0x13_022).map_err(lab_err)?;
    let mut polarity = Vec::with_capacity(2 * rev_count + 1);
    polarity.push((0.0, 1.0));
    let mut sign = 1.0;
    for t in &times {
        let t_myr = t.value() / (1.0e6 * SECONDS_PER_YEAR);
        polarity.push((t_myr, sign));
        sign = -sign;
        polarity.push((t_myr, sign));
    }

    // Rikitake trajectory around equilibrium.
    let eq = magnetism::rikitake_equilibrium(mu, a).map_err(lab_err)?;
    let initial = [eq[0] * 1.001, eq[1], eq[2] * 0.999];
    let trajectory =
        magnetism::rikitake_trajectory(initial, mu, a, 0.005, 4000).map_err(lab_err)?;
    let rikitake_points: Vec<(f64, f64)> = trajectory
        .iter()
        .enumerate()
        .step_by(10)
        .map(|(i, s)| (i as f64 * 0.005, s[0]))
        .collect();

    // Diagnostic surface field map (microtesla).
    let (w, h) = (256usize, 128usize);
    let mut field = vec![0.0_f64; w * h];
    for iy in 0..h {
        let lat = (0.5 - (iy as f64 + 0.5) / h as f64) * std::f64::consts::PI;
        let colat = std::f64::consts::FRAC_PI_2 - lat;
        let b_ut = magnetism::dipole_surface_field(moment, radius, colat) * 1.0e6;
        for ix in 0..w {
            field[iy * w + ix] = b_ut;
        }
    }
    let image = LabImage::false_color(
        "dipole_field",
        "診断: 地表の双極子磁場の強さ (µT)、緯度 -90..90°、範囲 0..80 µT",
        w,
        h,
        &field,
        (0.0, 80.0),
    )?;

    // Check 1: dipole pole field vs finite current-loop Biot-Savart integral.
    let loop_radius = 1.0e-3 * radius.value();
    let current = moment / (std::f64::consts::PI * loop_radius * loop_radius);
    let loop_field = biot_savart_loop_axis(loop_radius, current, radius.value(), 720);
    let model_pole = magnetism::dipole_surface_field(moment, radius, 0.0);
    // Check 2: pole/equator field ratio is exactly 2 for an axial dipole.
    let model_equator =
        magnetism::dipole_surface_field(moment, radius, std::f64::consts::FRAC_PI_2);
    let pole_equator_ratio = model_pole / model_equator;

    // Check 3: exponential reversal interval mean.
    let sample_count = 8000usize;
    let intervals =
        magnetism::reversal_intervals(mean_interval, sample_count, 0x13_0221).map_err(lab_err)?;
    let sample_mean = intervals.iter().map(|t| t.value()).sum::<f64>() / sample_count as f64;

    // Check 4: Rikitake decaying eigenmode rate vs -2 mu (eigenvector (x,-y,0)).
    let eps = 1.0e-8;
    let mut state = [eq[0] + eps * eq[0], eq[1] - eps * eq[1], eq[2]];
    let d0 = ((state[0] - eq[0]).powi(2) + (state[1] - eq[1]).powi(2) + (state[2] - eq[2]).powi(2))
        .sqrt();
    let duration = 2.0;
    let steps = 400usize;
    let dt = duration / steps as f64;
    for _ in 0..steps {
        state = magnetism::rikitake_step(state, dt, mu, a);
    }
    let d1 = ((state[0] - eq[0]).powi(2) + (state[1] - eq[1]).powi(2) + (state[2] - eq[2]).powi(2))
        .sqrt();
    let decay_rate = -(d1 / d0).ln() / duration;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "dipole_surface_field",
                "latitude (deg)",
                "magnetic flux density (uT)",
                field_points,
            ),
            Series::new(
                "magnetic_reynolds",
                "core flow speed (mm s^-1)",
                "magnetic Reynolds number Rm",
                rm_points,
            ),
            Series::new(
                "reversal_polarity",
                "time (Myr)",
                "dipole polarity sign",
                polarity,
            ),
            Series::new(
                "rikitake_x",
                "dimensionless time",
                "Rikitake variable x",
                rikitake_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "dipole pole field vs Biot-Savart current loop (T)",
                TERMS_021,
                (
                    Evidence::Analytic,
                    "半径 a=10^-3 R、I=M/(πa²) の円形電流ループの Biot–Savart 数値積分と双極子の極の磁束密度の比較",
                ),
                model_pole,
                loop_field,
                1.0e-3,
            ),
            Check::absolute(
                "axial dipole pole/equator field ratio",
                TERMS_021,
                (
                    Evidence::Invariant,
                    "軸対称双極子では極の磁束密度は赤道の 2 倍",
                ),
                pole_equator_ratio,
                2.0,
                1.0e-12,
            ),
            Check::relative(
                "reversal interval mean vs exponential mean tau (s)",
                TERMS_022,
                (
                    Evidence::Analytic,
                    "指数分布の平均は τ_rev（echo-core の固定シード Rng による 8000 個の標本平均）",
                ),
                sample_mean,
                mean_interval.value(),
                0.04,
            ),
            Check::relative(
                "Rikitake equilibrium decaying mode rate vs 2 mu (dimensionless)",
                TERMS_022,
                (
                    Evidence::Analytic,
                    "平衡点の Jacobian の固有ベクトル (x,-y,0) の固有値 -2μ と RK4 数値解の減衰率",
                ),
                decay_rate,
                2.0 * mu,
                1.0e-4,
            ),
        ],
        warnings: vec![
            "地磁気ダイナモは T0（双極子場と磁気拡散・Rm）。3D MHD 数値解（T2）は含まない。".into(),
            "Rikitake モデルは逆転の現象論的な低次元模型で、逆転の物理機構を再現しない。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Mantle convection and crustal heat flow (PH-13-023, PH-13-040)

fn critical_rayleigh_from_growth_rate() -> f64 {
    let critical_at = |k: f64| -> f64 {
        let growth = |ra: f64| convection::linear_growth_rate(ra, k, 1);
        let mut lo = 0.0_f64;
        let mut hi = 1.0_f64;
        while growth(hi) < 0.0 && hi < 1.0e12 {
            hi *= 2.0;
        }
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if growth(mid) < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    };
    // Golden-section minimization of the marginal curve over k.
    let mut lo = 0.5_f64;
    let mut hi = 4.0_f64;
    let inv_phi = (5.0_f64.sqrt() - 1.0) / 2.0;
    let mut x1 = hi - inv_phi * (hi - lo);
    let mut x2 = lo + inv_phi * (hi - lo);
    let mut f1 = critical_at(x1);
    let mut f2 = critical_at(x2);
    for _ in 0..90 {
        if f1 > f2 {
            lo = x1;
            x1 = x2;
            f1 = f2;
            x2 = lo + inv_phi * (hi - lo);
            f2 = critical_at(x2);
        } else {
            hi = x2;
            x2 = x1;
            f2 = f1;
            x1 = hi - inv_phi * (hi - lo);
            f1 = critical_at(x1);
        }
    }
    0.5 * (f1 + f2)
}

fn independent_steady_fd(
    thickness: f64,
    surface_temp: f64,
    surface_heat_flow: f64,
    conductivity: f64,
    heat_production: f64,
    nodes: usize,
) -> Result<Vec<f64>, LabError> {
    if nodes < 2 || nodes % 2 != 0 {
        return Err(LabError("FD nodes must be an even number >= 2".into()));
    }
    let n = nodes; // last index
    let dz = thickness / n as f64;
    let bottom_flux = surface_heat_flow - heat_production * thickness;
    // Unknowns T_1..T_n (index 0 is stored at slot 0 for T_1).
    let m = n;
    let mut lower = vec![0.0_f64; m];
    let mut diag = vec![0.0_f64; m];
    let mut upper = vec![0.0_f64; m];
    let mut rhs = vec![0.0_f64; m];
    let source = -heat_production * dz * dz / conductivity;
    for idx in 0..m {
        lower[idx] = 1.0;
        diag[idx] = -2.0;
        upper[idx] = 1.0;
        rhs[idx] = source;
    }
    lower[0] = 0.0;
    rhs[0] -= surface_temp; // -T_0 term with T_0 = surface_temp
    // Bottom Neumann boundary: T_n - T_{n-1} = (q_b/k) dz
    let last = m - 1;
    lower[last] = -1.0;
    diag[last] = 1.0;
    upper[last] = 0.0;
    rhs[last] = bottom_flux * dz / conductivity;
    let sol = solve_tridiagonal(&lower, &diag, &upper, &rhs)?;
    let mut profile = Vec::with_capacity(n + 1);
    profile.push(surface_temp);
    profile.extend(sol);
    if !profile.iter().all(|v| v.is_finite()) {
        return Err(LabError("FD temperature not finite".into()));
    }
    Ok(profile)
}

fn thermal_interior_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS_023: &[&str] = &["PH-13-023"];
    const TERMS_040: &[&str] = &["PH-13-040"];
    let rho_m = Density::new(p.si_value("geo.tectonics.mantle_density")?);
    let alpha = p.si_value("geo.tectonics.thermal_expansion")?;
    let kappa = p.si_value("geo.tectonics.thermal_diffusivity")?;
    let delta_t = p.si_value("geo.tectonics.mantle_delta_temperature")?;
    let mantle_thickness = Length::new(p.si_value("geo.tectonics.mantle_thickness")?);
    let viscosity = p.si_value("geo.tectonics.mantle_viscosity")?;
    let gravity = Acceleration::new(p.si_value("geo.tectonics.gravity")?);
    let surface_temp = Temperature::new(p.si_value("geo.tectonics.surface_temperature")?);
    let q_surface = p.si_value("geo.tectonics.continental_heat_flow")?;
    let conductivity = p.si_value("geo.tectonics.crust_conductivity")?;
    let heat_prod = p.si_value("geo.tectonics.crust_heat_production")?;
    let crust_h = Length::new(p.si_value("geo.tectonics.crust_thickness")?);

    let ra = convection::rayleigh_number(
        rho_m,
        alpha,
        delta_t,
        mantle_thickness,
        kappa,
        viscosity,
        gravity,
    )
    .map_err(lab_err)?;

    let growth_points: Vec<(f64, f64)> = (0..=80)
        .map(|i| {
            let k = 0.2 + 3.8 * i as f64 / 80.0;
            (k, convection::linear_growth_rate(ra, k, 1))
        })
        .collect();

    let profile = heat::steady_temperature_profile(
        crust_h,
        81,
        surface_temp,
        q_surface,
        conductivity,
        heat_prod,
    )
    .map_err(lab_err)?;
    let geo_points: Vec<(f64, f64)> = profile
        .iter()
        .map(|(z, t)| (z.value() / 1000.0, t.value()))
        .collect();

    // Diagnostic convection mode map scaled by Nusselt number.
    let nu = convection::nusselt_number(ra);
    let amp = 0.20 * nu / (1.0 + nu);
    let (w, h) = (192usize, 144usize);
    let k_c = std::f64::consts::PI / 2.0_f64.sqrt();
    let width = 2.0 * std::f64::consts::PI / k_c;
    let mut field = vec![0.0_f64; w * h];
    for iy in 0..h {
        let z = (iy as f64 + 0.5) / h as f64;
        let mode_z = (std::f64::consts::PI * z).sin();
        for ix in 0..w {
            let x = (ix as f64 + 0.5) / w as f64 * width;
            let val = (1.0 - z) + amp * mode_z * (k_c * x).cos();
            field[iy * w + ix] = val;
        }
    }
    let image = LabImage::false_color(
        "mantle_convection_mode",
        "診断: 無次元温度 T/T_m の線形臨界モードと Nusselt 数による振幅（表示範囲 -0.2..1.2、縦は深さ 0..1、横は臨界波長）",
        w,
        h,
        &field,
        (-0.2, 1.2),
    )?;

    let ra_c_model = critical_rayleigh_from_growth_rate();
    let ra_c_analytic = 27.0 * std::f64::consts::PI.powi(4) / 4.0;

    // Heat checks.
    let nodes = 4000usize;
    let fd_profile = independent_steady_fd(
        crust_h.value(),
        surface_temp.value(),
        q_surface,
        conductivity,
        heat_prod,
        nodes,
    )?;
    let z_mid = crust_h.value() * 0.5;
    let model_t_mid = heat::steady_temperature(
        Length::new(z_mid),
        crust_h,
        surface_temp,
        q_surface,
        conductivity,
        heat_prod,
    )
    .map_err(lab_err)?
    .value();
    let fd_t_mid = fd_profile[nodes / 2];

    // Energy balance by central difference of the model temperature at H/2.
    let dz = 100.0_f64;
    let t_plus = heat::steady_temperature(
        Length::new(z_mid + dz),
        crust_h,
        surface_temp,
        q_surface,
        conductivity,
        heat_prod,
    )
    .map_err(lab_err)?
    .value();
    let t_minus = heat::steady_temperature(
        Length::new(z_mid - dz),
        crust_h,
        surface_temp,
        q_surface,
        conductivity,
        heat_prod,
    )
    .map_err(lab_err)?
    .value();
    let mid_flux = conductivity * (t_plus - t_minus) / (2.0 * dz);
    let expected_mid_flux = q_surface - heat_prod * z_mid;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "mantle_growth_rate",
                "dimensionless wave number k (depth = 1)",
                "linear growth rate sigma (dimensionless)",
                growth_points,
            ),
            Series::new(
                "geotherm",
                "depth (km)",
                "temperature (K)",
                geo_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "critical Rayleigh number from growth-rate root vs 27 pi^4/4",
                TERMS_023,
                (
                    Evidence::Analytic,
                    "両面 free-slip の線形安定性の解析解 Ra_c=27π^4/4（Chandrasekhar 1961）と、分散関係の零点を数値探索した値",
                ),
                ra_c_model,
                ra_c_analytic,
                1.0e-8,
            ),
            Check::relative(
                "steady crust temperature vs finite-difference BVP (K)",
                TERMS_040,
                (
                    Evidence::Convergence,
                    "定常熱伝導 k T'' + A = 0 を有限差分（三重対角）で解いた温度と解析解の比較",
                ),
                model_t_mid,
                fd_t_mid,
                1.0e-4,
            ),
            Check::relative(
                "mid-crust heat flux vs energy balance q_s - A z (W m^-2)",
                TERMS_040,
                (
                    Evidence::Invariant,
                    "定常一次元熱収支 q(z)=q_s-Az と Fourier 則の中心差分による比較",
                ),
                mid_flux,
                expected_mid_flux,
                1.0e-7,
            ),
        ],
        warnings: vec![
            "地殻温度は一次元定常（T0/T1）。非定常 T2 は含まない。".into(),
            "マントル対流は線形分散関係（T0/T1）と Nu の経験則で、2次元非線形対流の数値解は含まない。Nu∝Ra^(1/3) の係数は未確認。".into(),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "geo.tectonics.plate_motion",
            title: "プレート運動と境界の分類（オイラー極）",
            terms: &["PH-13-001"],
            params: &[
                "geo.tectonics.planet_radius",
                "geo.tectonics.plate_angular_rate",
            ],
            run: plate_motion,
        },
        Lab {
            id: "geo.tectonics.subduction",
            title: "沈み込み帯の幾何と海洋リソスフェアの冷却",
            terms: &["PH-13-002"],
            params: &[
                "geo.tectonics.thermal_diffusivity",
                "geo.tectonics.mantle_temperature",
                "geo.tectonics.surface_temperature",
                "geo.tectonics.isotherm_temperature",
                "geo.tectonics.subduction_dip",
                "geo.tectonics.plate_age",
            ],
            run: subduction_lab,
        },
        Lab {
            id: "geo.tectonics.lithosphere",
            title: "大陸衝突・地殻変動・アイソスタシー・後氷期隆起",
            terms: &["PH-13-003", "PH-13-006", "PH-13-024", "PH-13-025"],
            params: &[
                "geo.tectonics.crust_density",
                "geo.tectonics.mantle_density",
                "geo.tectonics.youngs_modulus",
                "geo.tectonics.poisson_ratio",
                "geo.tectonics.elastic_thickness",
                "geo.tectonics.load_height",
                "geo.tectonics.gravity",
                "geo.tectonics.mantle_viscosity",
                "geo.tectonics.shear_modulus",
                "geo.tectonics.ice_thickness",
                "geo.tectonics.ice_density",
                "geo.tectonics.crust_thickness",
            ],
            run: lithosphere_lab,
        },
        Lab {
            id: "geo.tectonics.geomagnetism",
            title: "地磁気ダイナモの双極子場と地磁気逆転",
            terms: &["PH-13-021", "PH-13-022"],
            params: &[
                "geo.tectonics.planet_radius",
                "geo.tectonics.dipole_moment",
                "geo.tectonics.core_conductivity",
                "geo.tectonics.core_flow_speed",
                "geo.tectonics.core_radius",
                "geo.tectonics.reversal_mean_interval",
                "geo.tectonics.rikitake_mu",
                "geo.tectonics.rikitake_a",
            ],
            run: geomagnetism_lab,
        },
        Lab {
            id: "geo.tectonics.thermal_interior",
            title: "マントル対流と地殻熱流",
            terms: &["PH-13-023", "PH-13-040"],
            params: &[
                "geo.tectonics.mantle_density",
                "geo.tectonics.thermal_expansion",
                "geo.tectonics.thermal_diffusivity",
                "geo.tectonics.mantle_delta_temperature",
                "geo.tectonics.mantle_thickness",
                "geo.tectonics.mantle_viscosity",
                "geo.tectonics.gravity",
                "geo.tectonics.surface_temperature",
                "geo.tectonics.continental_heat_flow",
                "geo.tectonics.crust_conductivity",
                "geo.tectonics.crust_heat_production",
                "geo.tectonics.crust_thickness",
            ],
            run: thermal_interior_lab,
        },
    ]
}
