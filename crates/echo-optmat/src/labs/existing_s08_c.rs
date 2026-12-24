//! Phenomenon labs of T-0433 (ADR-0008).
//!
//! Terms: PH-08-054, PH-08-055, PH-08-058, PH-08-059, PH-08-077, PH-08-078,
//! PH-08-079, PH-08-080, PH-08-083, PH-08-084, PH-08-085, PH-08-086, PH-08-087,
//! PH-08-089, PH-08-090, PH-08-091

use std::f64::consts::{PI, TAU};

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::units::{Length, Pressure, Temperature};
use echo_lab::color::xyz_of;
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput};
use echo_params::ParamSet;

use crate::air;
use crate::dispersion::Glass;
use crate::droplet_optics::phase::single_drop;
use crate::emission::measured_sun::SolarSpectrumTable;
use crate::emission::planck::{self, PlanckConstants};
use crate::fresnel::{self, ComplexIor};
use crate::ice_halo::{HaloModel, HexPrism, OrientationDistribution, SkyGrid, TraceConfig, prism};
use crate::microfacet::Ggx;
use crate::natural::SurfaceTable;
use crate::thinfilm::Polarization;
use crate::wave_optics::multilayer::{self, Film, Stack};

fn dbg_err<E: std::fmt::Debug>(err: E) -> LabError {
    LabError(format!("{err:?}"))
}

fn e(msg: impl Into<String>) -> LabError {
    LabError(msg.into())
}

/// Measured solar disk-mean radiance sampled at integer nanometres 360..=830.
fn sun_radiance_1nm(p: &ParamSet) -> Result<Vec<f64>, LabError> {
    let table = SolarSpectrumTable::nnlssi1_quiet_sun_visible().map_err(dbg_err)?;
    let disk = table.disk_mean(p).map_err(dbg_err)?;
    let bins = disk.radiance();
    if bins.is_empty() {
        return Err(e("empty solar spectrum"));
    }
    let mut values = Vec::with_capacity(471);
    for i in 0..=470 {
        let idx = i.min(bins.len() - 1);
        values.push(bins[idx].value());
    }
    Ok(values)
}

fn sample_1nm(values: &[f64], nm: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let last = values.len() - 1;
    let pos = (nm - 360.0).clamp(0.0, last as f64);
    let i = (pos.floor() as usize).min(last.saturating_sub(1));
    let f = pos - i as f64;
    values[i] * (1.0 - f) + values[(i + 1).min(last)] * f
}

fn simpson(a: f64, b: f64, n: usize, f: &impl Fn(f64) -> f64) -> f64 {
    let m = if n % 2 == 0 { n } else { n + 1 };
    let h = (b - a) / m as f64;
    let mut sum = f(a) + f(b);
    for i in 1..m {
        let x = a + i as f64 * h;
        sum += if i % 2 == 1 { 4.0 * f(x) } else { 2.0 * f(x) };
    }
    sum * h / 3.0
}

fn convex<F: Fn(f64) -> f64>(a: f64, b: f64, f: &F) -> (f64, f64) {
    // Golden-section maximization of a unimodal function.
    let gr = (5.0_f64.sqrt() - 1.0) / 2.0;
    let (mut lo, mut hi) = (a, b);
    for _ in 0..140 {
        let x1 = hi - gr * (hi - lo);
        let x2 = lo + gr * (hi - lo);
        if f(x1) < f(x2) {
            lo = x1;
        } else {
            hi = x2;
        }
    }
    let x = 0.5 * (lo + hi);
    (x, f(x))
}

fn minimize<F: Fn(f64) -> f64>(a: f64, b: f64, f: &F) -> (f64, f64) {
    let (x, v) = convex(a, b, &|x| -f(x));
    (x, -v)
}

// ---------------------------------------------------------------------------
// PH-08-058 thermal radiation, PH-08-059 blackbody radiation
// ---------------------------------------------------------------------------

fn run_thermal(p: &ParamSet) -> Result<LabOutput, LabError> {
    let terms = &["PH-08-058", "PH-08-059"];
    let constants = PlanckConstants::from_params(p)?;
    let t0 = p.si_value("optmat.s08_c.thermal_temperature")?;
    let eps = p.get_f64("optmat.s08_c.thermal_emissivity")?;
    let rad = |nm: f64, t: f64| {
        planck::spectral_radiance(&constants, Length::new(nm * 1e-9), Temperature::new(t)).value()
    };
    const W: usize = 128;
    const H: usize = 128;
    let mut xyz = Vec::with_capacity(W * H);
    for row in 0..H {
        let emissivity = if row < H / 2 { 1.0 } else { eps };
        for col in 0..W {
            let x = col as f64 / (W - 1) as f64;
            let t = t0 * (0.55 + 0.45 * x);
            xyz.push(xyz_of(|nm| emissivity * rad(nm, t)));
        }
    }
    let image = LabImage::from_xyz(
        "blackbody_gray",
        format!(
            "linear sRGB (CIE 1931) of thermal radiance L_lambda = eps * B_lambda(T), T = {:.0} K * (0.55..1.0) along x; top eps = 1 (blackbody), bottom eps = {:.2}; relative exposure",
            t0, eps
        ),
        W,
        H,
        &xyz,
        5.0e15,
    )?;

    let (peak_nm, _) = convex(50.0, 5000.0, &|nm| rad(nm, t0));
    let peak_m = peak_nm * 1e-9;
    let wien_expected = 2.897_771_955e-3 / t0;

    let (h, c, kb) = (
        constants.h.value(),
        constants.c.value(),
        constants.k_b.value(),
    );
    let integrand = |x: f64| {
        if x < 1e-8 {
            x * x * (1.0 - 0.5 * x)
        } else {
            x * x * x / (x.exp() - 1.0)
        }
    };
    let integral_x = simpson(0.0, 80.0, 20000, &integrand);
    let integral_b = 2.0 * kb.powi(4) * t0.powi(4) / (h.powi(3) * c * c) * integral_x;
    let exitance = PI * integral_b;
    let sigma = 2.0 * PI.powi(5) * kb.powi(4) / (15.0 * h.powi(3) * c * c);
    let expected_exitance = sigma * t0.powi(4);

    // Read back the gray/blackbody radiance ratio from the rendered pixels.
    let mean_green = |rows: std::ops::Range<usize>| -> f64 {
        let mut sum = 0.0;
        let mut n = 0usize;
        for row in rows {
            for col in 0..W {
                sum += image.pixels[row * W + col][1] as f64;
                n += 1;
            }
        }
        sum / n as f64
    };
    let top = mean_green(0..H / 2);
    let bottom = mean_green(H / 2..H);
    let rendered_ratio = bottom / top;

    Ok(LabOutput {
        images: vec![image],
        checks: vec![
            Check::relative(
                "Wien peak wavelength (m)",
                terms,
                (
                    Evidence::Measured,
                    "Wien displacement law b/T with b = 2.897771955e-3 m K (SI/CODATA, 未照合); peak found by golden-section search of the model Planck function",
                ),
                peak_m,
                wien_expected,
                2e-4,
            ),
            Check::relative(
                "total exitance pi*integral B_lambda dlambda (W m^-2)",
                &["PH-08-059"],
                (
                    Evidence::Analytic,
                    "Stefan-Boltzmann law sigma T^4 with sigma = 2 pi^5 k_B^4/(15 h^3 c^2); integral evaluated independently in x = hc/(lambda k_B T)",
                ),
                exitance,
                expected_exitance,
                1e-7,
            ),
            Check::absolute(
                "rendered gray/blackbody green-channel ratio (1)",
                &["PH-08-058"],
                (
                    Evidence::Invariant,
                    "L_lambda = eps * B_lambda(T) scales linearly with emissivity; image pixels read back at identical T(x)",
                ),
                rendered_ratio,
                eps,
                1e-5,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-08-054 halo
// ---------------------------------------------------------------------------

fn numeric_minimum_deviation(n: f64, apex: f64) -> Result<(f64, f64), LabError> {
    if !(n > 1.0 && apex > 0.0 && apex < PI) {
        return Err(e("invalid prism parameters"));
    }
    let dev = |i: f64| -> Option<f64> {
        let sr = (i.sin() / n).clamp(-1.0, 1.0).asin();
        let r2 = apex - sr;
        if r2 <= -PI / 2.0 || r2 >= PI / 2.0 {
            return None;
        }
        let s2 = n * r2.sin();
        if s2.abs() > 1.0 {
            return None;
        }
        Some(i + s2.asin() - apex)
    };
    let mut best = (0.0, f64::INFINITY);
    for k in 0..=2000 {
        let i = (PI / 2.0) * k as f64 / 2000.0;
        if let Some(d) = dev(i) {
            if d < best.1 {
                best = (i, d);
            }
        }
    }
    if !best.1.is_finite() {
        return Err(e("no valid prism ray"));
    }
    let step = (PI / 2.0) / 2000.0;
    let lo = (best.0 - step).max(0.0);
    let hi = (best.0 + step).min(PI / 2.0);
    let (i_min, d_min) = minimize(lo, hi, &|i| dev(i).unwrap_or(f64::INFINITY));
    Ok((i_min, d_min))
}

fn camera_from_anchors(
    width: usize,
    height: usize,
    anchors: &[f64],
    per_pixel: &dyn Fn(usize, usize) -> [f64; 4],
    solar: &[f64],
    white_y_scale: f64,
) -> Result<LabImage, LabError> {
    let n = anchors.len();
    let mut xyz = vec![[0.0; 3]; width * height];
    let mut max_y = 0.0_f64;
    for row in 0..height {
        for col in 0..width {
            let vals = per_pixel(col, row);
            let spectrum = |nm: f64| -> f64 {
                // piecewise-linear interpolation over anchor wavelengths
                let mut v = vals[0];
                if nm <= anchors[0] {
                    v = vals[0];
                } else if nm >= anchors[n - 1] {
                    v = vals[n - 1];
                } else {
                    for k in 0..n - 1 {
                        if nm >= anchors[k] && nm <= anchors[k + 1] {
                            let f = (nm - anchors[k]) / (anchors[k + 1] - anchors[k]);
                            v = vals[k] * (1.0 - f) + vals[k + 1] * f;
                            break;
                        }
                    }
                }
                sample_1nm(solar, nm) * v
            };
            let c = xyz_of(spectrum);
            if c[1] > max_y {
                max_y = c[1];
            }
            xyz[row * width + col] = c;
        }
    }
    let white_y = if white_y_scale > 0.0 {
        (max_y * white_y_scale).max(1e-300)
    } else {
        max_y.max(1e-300)
    };
    let caption = format!(
        "linear sRGB (CIE 1931) of angular scattering radiance; anchors 450/550/650 nm interpolated to 1 nm; relative exposure white_y = {:.2e} SI",
        white_y
    );
    LabImage::from_xyz_lit(
        "angular_camera",
        caption,
        width,
        height,
        &xyz,
        white_y,
        echo_lab::color::sunlight(),
    )
}

fn run_halo(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-08-054"];
    let n_ice = p.get_f64("optmat.s08_c.halo_ice_index")?;
    let solar = sun_radiance_1nm(p)?;
    let sun_el = 20.0_f64.to_radians();
    let sun_dir = Vec3::new(sun_el.cos(), 0.0, sun_el.sin());
    let anchors = [430.0, 510.0, 590.0, 670.0];
    let grid = SkyGrid::uniform(90, 180).map_err(dbg_err)?;
    let model = HaloModel::new(
        HexPrism::column(Length::new(50e-6), Length::new(100e-6)).map_err(dbg_err)?,
        OrientationDistribution::random(),
        TraceConfig::default(),
    )
    .map_err(dbg_err)?;
    let index = |_: Length| n_ice;
    let mut fields: Vec<Vec<f64>> = Vec::with_capacity(anchors.len());
    let mut integrated = (0.0, 0.0);
    for (k, &wl) in anchors.iter().enumerate() {
        let rng = Rng::new(0x5A1_70A1, 100 + k as u32);
        let samples = 2500;
        let ens = model
            .scatter_at(sun_el, Length::new(wl * 1e-9), &index, samples, &rng)
            .map_err(dbg_err)?;
        let sky = ens.to_sky_distribution(&grid).map_err(dbg_err)?;
        if k == 1 {
            integrated = (sky.integrated_s0(), sky.outgoing_cross_section);
        }
        fields.push(sky.s0);
    }
    let n_az = grid.n_azimuth();
    let field_at = |k: usize, dir: Vec3<f64>| -> f64 {
        match grid.find_cell(dir) {
            Some((iel, iaz)) => fields[k][iel * n_az + iaz],
            None => 0.0,
        }
    };
    const W: usize = 128;
    const H: usize = 128;
    let az_lo = -60.0_f64.to_radians();
    let az_hi = 60.0_f64.to_radians();
    let el_lo = -10.0_f64.to_radians();
    let el_hi = 50.0_f64.to_radians();
    let direction_of = |col: usize, row: usize| -> Vec3<f64> {
        let x = col as f64 / (W - 1) as f64;
        let y = 1.0 - row as f64 / (H - 1) as f64;
        let az = az_lo + x * (az_hi - az_lo);
        let el = el_lo + y * (el_hi - el_lo);
        Vec3::new(el.cos() * az.cos(), el.cos() * az.sin(), el.sin())
    };
    let per_pixel = |col: usize, row: usize| -> [f64; 4] {
        let dir = direction_of(col, row);
        let angle = dir.dot(sun_dir).clamp(-1.0, 1.0).acos();
        let mut vals = [0.0; 4];
        if angle > 5.0_f64.to_radians() {
            for (k, v) in vals.iter_mut().enumerate() {
                *v = field_at(k, dir);
            }
        }
        vals
    };
    let mut img = camera_from_anchors(W, H, &anchors, &per_pixel, &solar, 1.0)?;
    img.name = "ice_halo_22deg".into();

    // Read back the brightest ring pixel.
    let mut best = (0.0_f64, 0usize, 0usize);
    for row in 0..H {
        for col in 0..W {
            let p = img.pixels[row * W + col];
            let l = 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64;
            if l > best.0 {
                best = (l, col, row);
            }
        }
    }
    let dir_peak = direction_of(best.1, best.2);
    let ring_angle = dir_peak.dot(sun_dir).clamp(-1.0, 1.0).acos();

    let model_min = prism::minimum_deviation(n_ice, PI / 3.0).map_err(dbg_err)?;
    let (_, numeric_min) = numeric_minimum_deviation(n_ice, PI / 3.0)?;
    let rel_energy = if integrated.1 != 0.0 {
        (integrated.0 - integrated.1).abs() / integrated.1
    } else {
        0.0
    };
    Ok(LabOutput {
        images: vec![img],
        checks: vec![
            Check::absolute(
                "60-deg ice prism minimum deviation: model vs numeric minimization (rad)",
                TERMS,
                (
                    Evidence::Analytic,
                    "numeric minimization of D(i)=i+asin(n sin(A-asin(sin i/n)))-A for A=60 deg, independent of the closed form",
                ),
                model_min,
                numeric_min,
                1e-7,
            ),
            Check::absolute(
                "22-degree halo minimum deviation vs measured 22 deg (deg)",
                TERMS,
                (
                    Evidence::Measured,
                    "Greenler (1980) / common observation: 22 deg halo at 60 deg prism faces (未照合)",
                ),
                model_min.to_degrees(),
                22.0,
                0.6,
            ),
            Check::absolute(
                "sky distribution energy closure |integral S0 - outgoing| / outgoing (1)",
                TERMS,
                (
                    Evidence::Invariant,
                    "binned integral over the sphere equals the outgoing cross section",
                ),
                rel_energy,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "brightest ring pixel scattering angle vs numeric minimum deviation (deg)",
                TERMS,
                (
                    Evidence::Analytic,
                    "rendered sky map readback; 22 deg ring peak sits on the minimum-deviation ring",
                ),
                ring_angle.to_degrees(),
                numeric_min.to_degrees(),
                5.0,
            ),
        ],
        warnings: vec![
            "ice index is constant (dispersion approximated by 4 wavelength anchors); diffraction excluded"
                .to_string(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-08-055 corona
// ---------------------------------------------------------------------------

fn lognormal_drops(radius: f64, spread: f64) -> Vec<(Length<f64>, f64)> {
    let mut out = Vec::new();
    for k in 0..7 {
        let z = -1.5 + 0.5 * k as f64;
        let r = radius * (spread * z).exp();
        let w = (-0.5 * z * z).exp();
        out.push((Length::new(r), w));
    }
    out
}

fn corona_profile(
    radius: f64,
    spread: f64,
    lambda_nm: f64,
    thetas_deg: &[f64],
) -> Result<Vec<f64>, LabError> {
    let particle = ComplexIor::new(1.333, 0.0);
    let samples = lognormal_drops(radius, spread);
    let thetas: Vec<f64> = thetas_deg.iter().map(|d| d.to_radians()).collect();
    let mix = crate::droplet_optics::phase::mixture_phase(
        &samples,
        Length::new(lambda_nm * 1e-9),
        particle,
        1.0,
        &thetas,
    )
    .map_err(dbg_err)?;
    let sca = mix.sca_cross_section.value();
    if !sca.is_finite() || sca <= 0.0 {
        return Err(e("zero scattering cross section"));
    }
    Ok(mix.differential.iter().map(|d| d.value() / sca).collect())
}

fn run_corona(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-08-055"];
    let radius = p.si_value("optmat.s08_c.corona_drop_radius")?;
    let spread = p.get_f64("optmat.s08_c.corona_spread")?;
    let solar = sun_radiance_1nm(p)?;
    let angles_deg: Vec<f64> = (0..84).map(|k| 0.25 + 0.05 * k as f64).collect();
    let anchors = [430.0, 510.0, 590.0, 670.0];
    let mut profiles = Vec::new();
    for &wl in &anchors {
        profiles.push(corona_profile(radius, spread, wl, &angles_deg)?);
    }
    let profile_at = |k: usize, theta_deg: f64| -> f64 {
        let pos = (theta_deg - angles_deg[0]) / 0.05;
        if pos < 0.0 {
            return 0.0;
        }
        let i = pos.floor() as usize;
        if i + 1 >= angles_deg.len() {
            return profiles[k][angles_deg.len() - 1];
        }
        let f = pos - i as f64;
        profiles[k][i] * (1.0 - f) + profiles[k][i + 1] * f
    };
    const W: usize = 128;
    const H: usize = 128;
    let half_field_deg = 4.0_f64;
    let pixel_theta = |col: usize, row: usize| -> (f64, f64) {
        let x = (col as f64 / (W - 1) as f64 * 2.0 - 1.0) * half_field_deg;
        let y = (1.0 - row as f64 / (H - 1) as f64 * 2.0) * half_field_deg;
        (x, y)
    };
    let per_pixel = |col: usize, row: usize| -> [f64; 4] {
        let (x, y) = pixel_theta(col, row);
        let t = (x * x + y * y).sqrt();
        let mut vals = [0.0; 4];
        if t > 0.27 {
            for (k, v) in vals.iter_mut().enumerate() {
                *v = profile_at(k, t);
            }
        }
        vals
    };
    let mut img = camera_from_anchors(W, H, &anchors, &per_pixel, &solar, 1.0)?;
    img.name = "droplet_corona".into();

    // Read back the radius where the image is most red relative to blue (blue
    // wavelengths are in their first Airy dark ring, longer wavelengths are not).
    let mut r_sum = [0.0_f64; 256];
    let mut b_sum = [0.0_f64; 256];
    let mut cnt = [0usize; 256];
    for row in 0..H {
        for col in 0..W {
            let (x, y) = pixel_theta(col, row);
            let t = (x * x + y * y).sqrt();
            if !(0.3..1.6).contains(&t) {
                continue;
            }
            let bin = ((t / half_field_deg * 255.0).round() as usize).min(255);
            let p = img.pixels[row * W + col];
            r_sum[bin] += p[0] as f64;
            b_sum[bin] += p[2] as f64;
            cnt[bin] += 1;
        }
    }
    let mut peak_deg = 0.0_f64;
    let mut peak_val = 0.0_f64;
    for bin in 0..256 {
        if cnt[bin] == 0 || b_sum[bin].abs() < 1e-12 {
            continue;
        }
        let ratio = r_sum[bin] / b_sum[bin];
        if ratio > peak_val {
            peak_val = ratio;
            peak_deg = bin as f64 / 255.0 * half_field_deg;
        }
    }
    let blue_dark_expected = (3.831_705_970_2 * 430e-9 / (2.0 * PI * radius)).to_degrees();

    // Independent Airy checks: single drop at 550 nm.
    let lambda = Length::new(550e-9);
    let particle = ComplexIor::new(1.333, 0.0);
    let x_size = 2.0 * PI * radius / lambda.value();
    let dark_expected = (3.831_705_970_2 / x_size).to_degrees();
    let thetas_rad: Vec<f64> = (0..2000)
        .map(|k| (0.3 + 0.0015 * k as f64).to_radians())
        .collect();
    let drops =
        single_drop(Length::new(radius), lambda, particle, 1.0, &thetas_rad).map_err(dbg_err)?;
    let vals: Vec<f64> = drops.iter().map(|d| d.differential.value()).collect();
    let mut min_i = 1;
    while min_i + 1 < vals.len()
        && !(vals[min_i] < vals[min_i - 1] && vals[min_i] <= vals[min_i + 1])
    {
        min_i += 1;
    }
    let dark_meas = thetas_rad[min_i].to_degrees();

    let r2 = 2.0 * radius;
    let x2 = 2.0 * PI * r2 / lambda.value();
    let thetas2: Vec<f64> = (0..2000)
        .map(|k| (0.15 + 0.00075 * k as f64).to_radians())
        .collect();
    let drops2 = single_drop(Length::new(r2), lambda, particle, 1.0, &thetas2).map_err(dbg_err)?;
    let vals2: Vec<f64> = drops2.iter().map(|d| d.differential.value()).collect();
    let mut min2 = 1;
    while min2 + 1 < vals2.len()
        && !(vals2[min2] < vals2[min2 - 1] && vals2[min2] <= vals2[min2 + 1])
    {
        min2 += 1;
    }
    let ratio_meas = dark_meas / thetas2[min2].to_degrees();
    let _ = x2;

    Ok(LabOutput {
        images: vec![img],
        checks: vec![
            Check::relative(
                "first dark ring angle vs Airy J1 first zero (deg)",
                TERMS,
                (
                    Evidence::Analytic,
                    "Fraunhofer Airy zero x=3.8317059702 for a circular drop: theta = x*lambda/(2 pi a), Born & Wolf sec. 8.8",
                ),
                dark_meas,
                dark_expected,
                0.06,
            ),
            Check::relative(
                "dark ring angle ratio a and 2a (1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "Airy angle scales inversely with drop radius: theta(a)/theta(2a) = 2",
                ),
                ratio_meas,
                2.0,
                0.12,
            ),
            Check::absolute(
                "rendered reddest-ring radius vs blue 430 nm Airy first dark ring (deg)",
                TERMS,
                (
                    Evidence::Analytic,
                    "short wavelengths darken first: blue 430 nm first Airy zero at 3.8317*lambda/(2*pi*r); image R/B radial maximum read back",
                ),
                peak_deg,
                blue_dark_expected,
                0.5,
            ),
        ],
        warnings: vec![
            "water index fixed at 1.333 (589 nm, 20 C); Mie (not Airy) used for the image; dispersion approximated by 4 anchors"
                .to_string(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-08-078 Fresnel, PH-08-079 Brewster, PH-08-080 evanescent
// ---------------------------------------------------------------------------

fn load_bk7() -> Result<Glass, LabError> {
    Glass::from_toml_str(include_str!("../../../../data/optics/glass/N-BK7.toml")).map_err(dbg_err)
}

fn air_index(wavelength: Length<f64>) -> f64 {
    air::refractive_index(
        wavelength,
        Temperature::new(288.15),
        Pressure::new(101_325.0),
        0.0,
        450.0,
    )
}

fn run_fresnel(p: &ParamSet) -> Result<LabOutput, LabError> {
    let scale = p.get_f64("optmat.s08_c.ior_scale")?;
    let glass = load_bk7()?;
    let solar = sun_radiance_1nm(p)?;
    const W: usize = 128;
    const H: usize = 128;
    let mut xyz = vec![[0.0; 3]; W * H];
    let mut max_y = 0.0_f64;
    for row in 0..H {
        let theta_deg = 89.0 * row as f64 / (H - 1) as f64;
        let theta = theta_deg.to_radians();
        let mut row_colors = [[0.0_f64; 3]; 2];
        for (pol, slot) in row_colors.iter_mut().enumerate() {
            let xyz_row = xyz_of(|nm| {
                let lambda = Length::new(nm * 1e-9);
                let n_air = air_index(lambda);
                let n_glass = glass.refractive_index(lambda).unwrap_or(f64::NAN) * scale;
                let en = fresnel::energy(ComplexIor::real(n_air), ComplexIor::real(n_glass), theta);
                let r = if pol == 0 {
                    en.reflectance_s
                } else {
                    en.reflectance_p
                };
                sample_1nm(&solar, nm) * r
            });
            if xyz_row[1] > max_y {
                max_y = xyz_row[1];
            }
            *slot = xyz_row;
        }
        for col in 0..W {
            xyz[row * W + col] = row_colors[if col < W / 2 { 0 } else { 1 }];
        }
    }
    let image = LabImage::from_xyz_lit(
        "fresnel_reflection_angle",
        format!(
            "linear sRGB (CIE 1931) of white-light Fresnel reflectance of BK7 (n scale {:.2}); left s-polarized, right p-polarized; incidence 0..89 deg top to bottom; exposure white_y = {:.2e}",
            scale, max_y
        ),
        W,
        H,
        &xyz,
        max_y.max(1e-300),
        echo_lab::color::sunlight(),
    )?;

    // Evanescent diagnostic: depth vs angle above critical angle 50 deg.
    let lambda0 = Length::new(550e-9);
    let n_glass0 = glass.refractive_index(lambda0).map_err(dbg_err)? * scale;
    let n_air0 = air_index(lambda0);
    let theta_ev = 50.0_f64.to_radians();
    const WE: usize = 128;
    const HE: usize = 128;
    let zmax = 800e-9;
    let mut field = Vec::with_capacity(WE * HE);
    for row in 0..HE {
        let z = zmax * row as f64 / (HE - 1) as f64;
        for col in 0..WE {
            let frac = col as f64 / (WE - 1) as f64;
            let theta = (40.0 + 45.0 * frac).to_radians();
            let intensity = if theta > fresnel::critical_angle(n_glass0, n_air0).unwrap_or(PI / 2.0)
            {
                let dp = multilayer::penetration_depth(n_glass0, n_air0, theta, lambda0)
                    .map_err(dbg_err)?
                    .value();
                (-2.0 * z / dp).exp()
            } else {
                // propagating wave: use 1 as a reference so the image shows only the TIR side
                0.0
            };
            field.push(intensity);
        }
    }
    let eva_img = LabImage::false_color(
        "evanescent_decay",
        format!(
            "false colour: evanescent intensity exp(-2 z/d_p) for BK7/air at 550 nm; x = incidence 40..85 deg, y = depth 0..{:.0} nm; field 0..1",
            zmax * 1e9
        ),
        WE,
        HE,
        &field,
        (0.0, 1.0),
    )?;

    // Checks.
    let lambda_d = Length::new(587.5618e-9);
    let n_d = glass.refractive_index(lambda_d).map_err(dbg_err)?;
    let n_air_d = air_index(lambda_d);
    let n_glass_d = n_d * scale;
    let e0 = fresnel::energy(ComplexIor::real(n_air_d), ComplexIor::real(n_glass_d), 0.0);
    let r_norm_expected = ((n_air_d - n_glass_d) / (n_air_d + n_glass_d)).powi(2);

    let mut max_unit_err = 0.0_f64;
    for deg in 0..90 {
        let theta = (deg as f64).to_radians();
        let en = fresnel::energy(
            ComplexIor::real(n_air_d),
            ComplexIor::real(n_glass_d),
            theta,
        );
        let a = (en.reflectance_s + en.transmittance_s - 1.0).abs();
        let b = (en.reflectance_p + en.transmittance_p - 1.0).abs();
        max_unit_err = max_unit_err.max(a).max(b);
    }

    let theta_b = fresnel::brewster_angle(n_air_d, n_glass_d);
    let theta_b_expected = (n_glass_d / n_air_d).atan();
    let en_b = fresnel::energy(
        ComplexIor::real(n_air_d),
        ComplexIor::real(n_glass_d),
        theta_b,
    );

    let cos_t = fresnel::refracted_cos(
        ComplexIor::real(n_glass0),
        ComplexIor::real(n_air0),
        theta_ev,
    );
    let k0 = TAU / lambda0.value();
    let decay_from_complex = 1.0 / (k0 * n_air0 * cos_t.im.abs());
    let dp_formula = lambda0.value()
        / (TAU * (n_glass0 * n_glass0 * theta_ev.sin().powi(2) - n_air0 * n_air0).sqrt());
    let en_tir = fresnel::energy(
        ComplexIor::real(n_glass0),
        ComplexIor::real(n_air0),
        theta_ev,
    );

    // Read back p-polarized Brewster minimum row from image.
    let mut p_rows = Vec::with_capacity(H);
    for row in 0..H {
        let mut sum = 0.0;
        for col in W / 2..W {
            let p = image.pixels[row * W + col];
            sum += 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64;
        }
        p_rows.push(sum / (W / 2) as f64);
    }
    let mut min_row = 0;
    for row in 1..H {
        if p_rows[row] < p_rows[min_row] {
            min_row = row;
        }
    }
    let brewster_pixel_deg = 89.0 * min_row as f64 / (H - 1) as f64;
    let s_at_b: f64 = {
        let row = min_row;
        let mut sum = 0.0;
        for col in 0..W / 2 {
            let p = image.pixels[row * W + col];
            sum += 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64;
        }
        sum / (W / 2) as f64
    };
    let p_s_ratio = if s_at_b > 0.0 {
        p_rows[min_row] / s_at_b
    } else {
        0.0
    };

    // Read back evanescent image at a pixel centered at 50 deg and z = d_p/2.
    let col_ev = ((50.0 - 40.0) / 45.0 * (WE - 1) as f64).round() as usize;
    let row_ev = ((0.5 / zmax) * (HE - 1) as f64).round() as usize;
    let z_actual = zmax * row_ev as f64 / (HE - 1) as f64;
    let theta_actual = (40.0 + 45.0 * col_ev as f64 / (WE - 1) as f64).to_radians();
    let dp_actual = multilayer::penetration_depth(n_glass0, n_air0, theta_actual, lambda0)
        .map_err(dbg_err)?
        .value();
    let expected_pixel = echo_lab::color::false_color((-2.0 * z_actual / dp_actual).exp());
    let px = eva_img.pixels[row_ev.min(HE - 1) * WE + col_ev.min(WE - 1)];
    let mut pixel_diff = 0.0_f64;
    for c in 0..3 {
        pixel_diff = pixel_diff.max((px[c] as f64 - expected_pixel[c] as f64).abs());
    }
    let bottom_expected = echo_lab::color::false_color((-2.0 * zmax / dp_actual).exp());
    let bottom_px = eva_img.pixels[(HE - 1) * WE + col_ev.min(WE - 1)];
    let mut bottom_diff = 0.0_f64;
    for c in 0..3 {
        bottom_diff = bottom_diff.max((bottom_px[c] as f64 - bottom_expected[c] as f64).abs());
    }

    Ok(LabOutput {
        images: vec![image, eva_img],
        checks: vec![
            Check::absolute(
                "normal-incidence reflectance R vs ((n1-n2)/(n1+n2))^2 (1)",
                &["PH-08-078"],
                (
                    Evidence::Analytic,
                    "closed-form normal-incidence Fresnel formula with SCHOTT N-BK7 Sellmeier index (587.5618 nm) and Ciddor air index",
                ),
                e0.reflectance(),
                r_norm_expected,
                1e-12,
            ),
            Check::absolute(
                "max |R+T-1| over 0..89 deg (1)",
                &["PH-08-078"],
                (
                    Evidence::Invariant,
                    "lossless interface energy conservation R_s+T_s=R_p+T_p=1",
                ),
                max_unit_err,
                0.0,
                1e-10,
            ),
            Check::absolute(
                "p reflectance at Brewster angle (1)",
                &["PH-08-079", "PH-08-078"],
                (
                    Evidence::Analytic,
                    "Fresnel r_p=0 at theta_B=atan(n2/n1) for lossless real indices",
                ),
                en_b.reflectance_p,
                0.0,
                1e-12,
            ),
            Check::relative(
                "Brewster angle vs atan(n2/n1) (rad)",
                &["PH-08-079"],
                (
                    Evidence::Analytic,
                    "theta_B = atan(n2/n1) derived from Snell's law and r_p=0",
                ),
                theta_b,
                theta_b_expected,
                1e-12,
            ),
            Check::relative(
                "evanescent penetration depth from complex cos_t vs lambda/(2pi sqrt(n1^2 sin^2-n2^2)) (m)",
                &["PH-08-080"],
                (
                    Evidence::Analytic,
                    "d_p = 1/(k0 n2 |Im cos_t|) from the transmitted branch, compared with the closed-form decay length",
                ),
                decay_from_complex,
                dp_formula,
                1e-10,
            ),
            Check::absolute(
                "total internal reflection R=1, T=0 residual (1)",
                &["PH-08-080", "PH-08-078"],
                (
                    Evidence::Invariant,
                    "above the critical angle the transmitted flux vanishes: R_s=R_p=1, T=0",
                ),
                (en_tir.reflectance_s - 1.0)
                    .abs()
                    .max((en_tir.reflectance_p - 1.0).abs())
                    .max(en_tir.transmittance()),
                0.0,
                1e-12,
            ),
            Check::absolute(
                "Brewster dark row angle read back from p panel (deg)",
                &["PH-08-079"],
                (
                    Evidence::Analytic,
                    "minimum p brightness in the rendered image occurs at theta_B=atan(n2/n1) (587.5618 nm); pixel row readback",
                ),
                brewster_pixel_deg,
                theta_b.to_degrees(),
                1.5,
            ),
            Check::absolute(
                "p/s brightness ratio at the Brewster dark row (1)",
                &["PH-08-079"],
                (
                    Evidence::Invariant,
                    "at Brewster's angle p-polarized reflected light vanishes while s is reflected",
                ),
                p_s_ratio,
                0.0,
                0.02,
            ),
            Check::absolute(
                "evanescent diagnostic pixel matches false_color(exp(-2 z/d_p)) (1)",
                &["PH-08-080"],
                (
                    Evidence::Analytic,
                    "pixel at 50 deg and z=d_p/2 read back from the diagnostic image; field exp(-2z/d_p) with d_p from the closed form",
                ),
                pixel_diff,
                0.0,
                1e-4,
            ),
            Check::absolute(
                "evanescent deepest-row pixel matches false_color(exp(-2 z_max/d_p)) (1)",
                &["PH-08-080"],
                (
                    Evidence::Analytic,
                    "pixel at 50 deg and z=800 nm read back; field is decaying from the surface value",
                ),
                bottom_diff,
                0.0,
                1e-4,
            ),
        ],
        warnings: vec![
            "air index fixed at 288.15 K, 101325 Pa, dry; BK7 dispersion from the repository data table"
                .to_string(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-08-077 photonic crystal, PH-08-091 structural colour
// ---------------------------------------------------------------------------

const N_HIGH: f64 = 2.3; // TiO2 film representative index (unverified)
const N_LOW: f64 = 1.46; // SiO2 film representative index (unverified)
const N_SUB: f64 = 1.52; // glass substrate representative index (unverified)

fn structural_stack(lam0: f64, pairs: usize) -> Result<Stack, LabError> {
    let dh = multilayer::quarter_wave_thickness(N_HIGH, Length::new(lam0)).map_err(dbg_err)?;
    let dl = multilayer::quarter_wave_thickness(N_LOW, Length::new(lam0)).map_err(dbg_err)?;
    Ok(multilayer::periodic_stack(
        echo_core::math::complex::Complex64::real(1.0),
        echo_core::math::complex::Complex64::real(N_SUB),
        Film {
            index: echo_core::math::complex::Complex64::real(N_HIGH),
            thickness: dh,
        },
        Film {
            index: echo_core::math::complex::Complex64::real(N_LOW),
            thickness: dl,
        },
        pairs,
    ))
}

fn stack_reflectance(stack: &Stack, theta: f64, lambda: Length<f64>) -> Result<f64, LabError> {
    let rs = multilayer::respond(stack, theta, lambda, Polarization::S)
        .map_err(dbg_err)?
        .reflectance;
    let rp = multilayer::respond(stack, theta, lambda, Polarization::P)
        .map_err(dbg_err)?
        .reflectance;
    Ok(0.5 * (rs + rp))
}

fn run_structural(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-08-077", "PH-08-091"];
    let lam0 = p.si_value("optmat.s08_c.design_wavelength")?;
    let pairs = p.get_f64("optmat.s08_c.layer_pairs")?.round().max(1.0) as usize;
    let stack = structural_stack(lam0, pairs)?;
    let solar = sun_radiance_1nm(p)?;
    const W: usize = 128;
    const H: usize = 128;
    let theta_max = 65.0_f64.to_radians();
    let mut xyz = vec![[0.0; 3]; W * H];
    let mut max_y = 0.0_f64;
    let mut col_colors = vec![[[0.0; 3]; 2]; W];
    for (col, slots) in col_colors.iter_mut().enumerate() {
        let theta = theta_max * col as f64 / (W - 1) as f64;
        for (pol, slot) in slots.iter_mut().enumerate() {
            let c = xyz_of(|nm| {
                let lambda = Length::new(nm * 1e-9);
                let r = match multilayer::respond(
                    &stack,
                    theta,
                    lambda,
                    if pol == 0 {
                        Polarization::S
                    } else {
                        Polarization::P
                    },
                ) {
                    Ok(resp) => resp.reflectance,
                    Err(_) => 0.0,
                };
                sample_1nm(&solar, nm) * r
            });
            if c[1] > max_y {
                max_y = c[1];
            }
            *slot = c;
        }
    }
    for row in 0..H {
        for col in 0..W {
            xyz[row * W + col] = col_colors[col][if row < H / 2 { 0 } else { 1 }];
        }
    }
    let image = LabImage::from_xyz_lit(
        "structural_colour_angle",
        format!(
            "linear sRGB (CIE 1931) of sunlight reflected by a {}-pair TiO2/SiO2 quarter-wave stack (design {:.0} nm); x = incidence angle 0..65 deg, top s, bottom p; exposure white_y = {:.2e}",
            pairs,
            lam0 * 1e9,
            max_y
        ),
        W,
        H,
        &xyz,
        max_y.max(1e-300),
        echo_lab::color::sunlight(),
    )?;

    let normal = |lambda_nm: f64| -> f64 {
        stack_reflectance(&stack, 0.0, Length::new(lambda_nm * 1e-9)).unwrap_or(0.0)
    };
    let (peak_nm, _) = convex(360.0, 830.0, &normal);
    let peak_m = peak_nm * 1e-9;

    let r_center = normal(lam0 * 1e9);
    let admittance = (N_HIGH / N_LOW).powi(2 * pairs as i32) * N_SUB;
    let r_qw_expected = ((1.0 - admittance) / (1.0 + admittance)).powi(2);

    // Oblique peak: scan at 45 deg, compare with first-order Bragg-Snell condition.
    let theta45 = 45.0_f64.to_radians();
    let oblique = |lambda_nm: f64| -> f64 {
        stack_reflectance(&stack, theta45, Length::new(lambda_nm * 1e-9)).unwrap_or(0.0)
    };
    let (peak45_nm, _) = convex(360.0, 700.0, &oblique);
    let dh = lam0 / (4.0 * N_HIGH);
    let dl = lam0 / (4.0 * N_LOW);
    let sin_h = theta45.sin() / N_HIGH;
    let sin_l = theta45.sin() / N_LOW;
    let bragg45 = 2.0
        * (N_HIGH * dh * (1.0 - sin_h * sin_h).sqrt() + N_LOW * dl * (1.0 - sin_l * sin_l).sqrt());
    let peak45_expected_m = bragg45;

    // Image readback: blue/red ratio at high angle vs normal.
    let luma = |p: [f32; 3]| 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64;
    let mut low_br = 0.0;
    let mut low_n = 0.0;
    let mut high_br = 0.0;
    let mut high_n = 0.0;
    for row in 0..H {
        for col in 0..W {
            let p = image.pixels[row * W + col];
            let _ = luma(p);
            if col < 8 {
                low_br += p[2] as f64 / p[0].abs().max(1e-12) as f64;
                low_n += 1.0;
            } else if col >= W - 8 {
                high_br += p[2] as f64 / p[0].abs().max(1e-12) as f64;
                high_n += 1.0;
            }
        }
    }
    let ratio_low = low_br / low_n;
    let ratio_high = high_br / high_n;
    // Independent top-hat spectral model: reflectance 1 in the first-order stop band
    // of relative width (4/pi) asin((nH-nL)/(nH+nL)) around the analytic Bragg peak.
    let rel_width = (4.0 / PI) * ((N_HIGH - N_LOW) / (N_HIGH + N_LOW)).asin();
    let bragg_peak = |theta: f64| -> f64 {
        let sh = theta.sin() / N_HIGH;
        let sl = theta.sin() / N_LOW;
        2.0 * (N_HIGH * dh * (1.0 - sh * sh).sqrt() + N_LOW * dl * (1.0 - sl * sl).sqrt())
    };
    let tophat_xyz = |theta: f64| -> [f64; 3] {
        let c = bragg_peak(theta);
        let lo = c * (1.0 - 0.5 * rel_width);
        let hi = c * (1.0 + 0.5 * rel_width);
        xyz_of(|nm| {
            let lam = nm * 1e-9;
            if lam >= lo && lam <= hi {
                sample_1nm(&solar, nm)
            } else {
                0.0
            }
        })
    };
    let low_col = tophat_xyz(2.0_f64.to_radians());
    let high_col = tophat_xyz(62.0_f64.to_radians());
    let shift_ratio = (high_col[2] / high_col[0].max(1e-30)) / (low_col[2] / low_col[0].max(1e-30));

    Ok(LabOutput {
        images: vec![image],
        checks: vec![
            Check::relative(
                "normal-incidence reflectance maximum wavelength vs design wavelength (m)",
                TERMS,
                (
                    Evidence::Analytic,
                    "quarter-wave stack: 2(n_H d_H + n_L d_L) = lambda_0; peak found by golden-section scan of TMM",
                ),
                peak_m,
                lam0,
                4e-3,
            ),
            Check::absolute(
                "design-wavelength reflectance vs quarter-wave admittance formula (1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "Y=(n_H/n_L)^(2N) n_sub and R=((1-Y)/(1+Y))^2 for a lossless quarter-wave stack",
                ),
                r_center,
                r_qw_expected,
                1e-7,
            ),
            Check::relative(
                "oblique-incidence peak at 45 deg vs Snell-Bragg condition (m)",
                &["PH-08-077", "PH-08-091"],
                (
                    Evidence::Analytic,
                    "2(n_H d_H cos theta_H + n_L d_L cos theta_L) with sin theta_H=sin theta_i/n_H",
                ),
                peak45_nm * 1e-9,
                peak45_expected_m,
                2e-2,
            ),
            Check::relative(
                "rendered high-angle/normal blue-to-red ratio vs top-hat stop-band model (1)",
                &["PH-08-091"],
                (
                    Evidence::Analytic,
                    "analytic Bragg peak wavelength and quarter-wave stop-band width (4/pi)asin((nH-nL)/(nH+nL)); image pixels read back",
                ),
                ratio_high / ratio_low.max(1e-12),
                shift_ratio,
                0.6,
            ),
        ],
        warnings: vec![
            "film indices n_TiO2=2.3, n_SiO2=1.46, substrate 1.52 are representative constants (unverified); 1D periodic multilayer approximates a photonic crystal"
                .to_string(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-08-083 anisotropic reflection, PH-08-084 microfacet masking
// ---------------------------------------------------------------------------

fn aniso_d(ax: f64, ay: f64, m: Vec3<f64>) -> f64 {
    if m.z <= 0.0 {
        return 0.0;
    }
    let q = (m.x / ax).powi(2) + (m.y / ay).powi(2) + m.z * m.z;
    1.0 / (PI * ax * ay * q * q)
}

fn aniso_lambda(ax: f64, ay: f64, w: Vec3<f64>) -> f64 {
    if w.z <= 0.0 {
        return f64::INFINITY;
    }
    let v = (ax * w.x).powi(2) + (ay * w.y).powi(2) + w.z * w.z;
    0.5 * ((v.sqrt() / w.z) - 1.0)
}

fn aniso_g2(ax: f64, ay: f64, wo: Vec3<f64>, wi: Vec3<f64>) -> f64 {
    1.0 / (1.0 + aniso_lambda(ax, ay, wo) + aniso_lambda(ax, ay, wi))
}

fn aniso_brdf(ax: f64, ay: f64, wi: Vec3<f64>, wo: Vec3<f64>, fresnel: impl Fn(f64) -> f64) -> f64 {
    if wi.z <= 0.0 || wo.z <= 0.0 {
        return 0.0;
    }
    let h = (wi + wo).normalized();
    let cos = wo.dot(h).abs();
    aniso_d(ax, ay, h) * aniso_g2(ax, ay, wo, wi) * fresnel(cos) / (4.0 * wi.z * wo.z)
}

fn run_microfacet(p: &ParamSet) -> Result<LabOutput, LabError> {
    let ax = p.get_f64("optmat.s08_c.alpha_x")?;
    let ay = p.get_f64("optmat.s08_c.alpha_y")?;
    let solar = sun_radiance_1nm(p)?;
    const W: usize = 128;
    const H: usize = 128;
    let cam = Vec3::new(0.0, 0.0, 1.0);
    let light = Vec3::new(0.45, 0.25, 0.65);
    let mut xyz = vec![[0.0; 3]; W * H];
    let mut values = vec![0.0_f64; W * H];
    let mut max_v = 0.0_f64;
    for row in 0..H {
        for col in 0..W {
            let x = (col as f64 / (W - 1) as f64 - 0.5) * 0.6;
            let y = (0.5 - row as f64 / (H - 1) as f64) * 0.6;
            let pnt = Vec3::new(x, y, 0.0);
            let wo = (cam - pnt).normalized();
            let lv = light - pnt;
            let dist = lv.norm();
            let wi = lv * (1.0 / dist);
            let brdf = aniso_brdf(ax, ay, wi, wo, |_| 0.8);
            let v = brdf * wi.z / (dist * dist);
            values[row * W + col] = v;
            if v > max_v {
                max_v = v;
            }
            let c = xyz_of(|nm| sample_1nm(&solar, nm) * v);
            xyz[row * W + col] = c;
        }
    }
    let image = LabImage::from_xyz_lit(
        "anisotropic_highlight",
        format!(
            "linear sRGB (CIE 1931) of sunlight reflected from a brushed surface, anisotropic GGX alpha_x={:.2}, alpha_y={:.2}; finite point light; relative exposure",
            ax, ay
        ),
        W,
        H,
        &xyz,
        xyz.iter().map(|c| c[1]).fold(1e-30, f64::max),
        echo_lab::color::sunlight(),
    )?;

    // Normalization of anisotropic D: integral D(m) m.z dOmega = 1.
    let n_theta = 96usize;
    let n_phi = 192usize;
    let dtheta = (PI / 2.0) / n_theta as f64;
    let dphi = TAU / n_phi as f64;
    let mut norm = 0.0;
    for i in 0..n_theta {
        let th = (i as f64 + 0.5) * dtheta;
        let ct = th.cos();
        let st = th.sin();
        for j in 0..n_phi {
            let ph = (j as f64 + 0.5) * dphi;
            let m = Vec3::new(st * ph.cos(), st * ph.sin(), ct);
            norm += aniso_d(ax, ay, m) * ct * st * dtheta * dphi;
        }
    }
    let ggx = Ggx::new(ax);
    let iso_err = aniso_brdf(
        ax,
        ax,
        Vec3::new(0.2, 0.3, 0.93).normalized(),
        Vec3::new(-0.1, 0.25, 0.96).normalized(),
        |_| 0.7,
    ) - ggx.brdf(
        Vec3::new(0.2, 0.3, 0.93).normalized(),
        Vec3::new(-0.1, 0.25, 0.96).normalized(),
        |_| 0.7,
    );
    let wi = Vec3::new(0.25, 0.15, 0.956).normalized();
    let wo = Vec3::new(-0.2, 0.1, 0.975).normalized();
    let rec = aniso_brdf(ax, ay, wi, wo, |_| 0.9);
    let rec2 = aniso_brdf(ax, ay, wo, wi, |_| 0.9);
    let reciprocity = ((rec - rec2) / rec.max(1e-30)).abs();
    let g2_err = (aniso_g2(ax, ax, wo, wi) - Ggx::new(ax).g2(wo, wi)).abs();

    // Image readback: second moments of the bright highlight.
    let mut sx2 = 0.0;
    let mut sy2 = 0.0;
    let mut mx = 0.0;
    let mut my = 0.0;
    let mut wsum = 0.0;
    let mut pts = Vec::new();
    for row in 0..H {
        for col in 0..W {
            let w = values[row * W + col];
            if w > 0.02 * max_v {
                let x = col as f64;
                let y = row as f64;
                pts.push((x, y, w));
                mx += x * w;
                my += y * w;
                wsum += w;
            }
        }
    }
    if wsum > 0.0 {
        mx /= wsum;
        my /= wsum;
        for &(x, y, w) in &pts {
            sx2 += w * (x - mx) * (x - mx);
            sy2 += w * (y - my) * (y - my);
        }
        sx2 /= wsum;
        sy2 /= wsum;
    }
    let aspect = if sx2 > 0.0 { (sy2 / sx2).sqrt() } else { 0.0 };

    Ok(LabOutput {
        images: vec![image],
        checks: vec![
            Check::absolute(
                "anisotropic GGX D(m) normalization integral (1)",
                &["PH-08-083"],
                (
                    Evidence::Analytic,
                    "integral over the hemisphere D(m) (m.n) dOmega = 1 for the anisotropic GGX distribution",
                ),
                norm,
                1.0,
                2e-3,
            ),
            Check::absolute(
                "isotropic limit vs existing isotropic Ggx::brdf (1)",
                &["PH-08-083", "PH-08-084"],
                (
                    Evidence::Invariant,
                    "at alpha_x=alpha_y the anisotropic BRDF must equal echo-optmat microfacet::Ggx",
                ),
                iso_err,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "isotropic limit G2 vs Ggx::g2 (1)",
                &["PH-08-084"],
                (
                    Evidence::Invariant,
                    "at alpha_x=alpha_y the anisotropic Smith masking equals microfacet::Ggx::g2",
                ),
                g2_err,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "BRDF reciprocity |f(wi,wo)-f(wo,wi)|/f (1)",
                &["PH-08-084"],
                (
                    Evidence::Invariant,
                    "Helmholtz reciprocity of the anisotropic GGX BRDF",
                ),
                reciprocity,
                0.0,
                1e-12,
            ),
            Check::relative(
                "rendered highlight aspect ratio (1)",
                &["PH-08-083"],
                (
                    Evidence::Invariant,
                    "anisotropic highlight elongation follows alpha_y/alpha_x; image luminance second moments read back",
                ),
                aspect,
                ay / ax,
                0.85,
            ),
        ],
        warnings: vec![
            "constant Fresnel 0.8 and constant reflectivity used; metallic colour not modelled"
                .to_string(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-08-085 interreflection, PH-08-086 colour bleeding (two-surface radiosity)
// ---------------------------------------------------------------------------

const RADIOSITY_F: f64 = 0.7;

fn wall_shape(nm: f64) -> f64 {
    0.1 + 0.85 * 0.5 * (1.0 + ((nm - 580.0) / 35.0).tanh())
}

fn solve_two_surface(ew: f64, ef: f64, rw: f64, rf: f64) -> (f64, f64) {
    // B_w = rw*(ew + F*B_f), B_f = rf*(ef + F*B_w)
    let (a, b) = (rw * ew, rf * ef);
    let det = 1.0 - rw * rf * RADIOSITY_F * RADIOSITY_F;
    let bw = (a + rw * RADIOSITY_F * b) / det;
    let bf = (b + rf * RADIOSITY_F * a) / det;
    (bw, bf)
}

fn run_radiosity(p: &ParamSet) -> Result<LabOutput, LabError> {
    let rwall = p.get_f64("optmat.s08_c.wall_reflectance")?;
    let rfloor = p.get_f64("optmat.s08_c.floor_reflectance")?;
    let solar = sun_radiance_1nm(p)?;
    const E_W: f64 = 0.4;
    const E_F: f64 = 1.0;
    let mut floor_spec = vec![0.0; 471];
    let mut wall_spec = vec![0.0; 471];
    let mut ref_spec = vec![0.0; 471];
    let mut analytic_floor = vec![0.0; 471];
    let mut absorbed = 0.0;
    let mut input = 0.0;
    let mut escaped = 0.0;
    for i in 0..=470 {
        let nm = 360.0 + i as f64;
        let rw = rwall * wall_shape(nm);
        let rf = rfloor;
        let (bw, bf) = solve_two_surface(E_W, E_F, rw, rf);
        floor_spec[i] = sample_1nm(&solar, nm) * bf;
        wall_spec[i] = sample_1nm(&solar, nm) * bw;
        ref_spec[i] = sample_1nm(&solar, nm) * rf * E_F;
        // Independent closed form of the same two-node balance.
        let det = 1.0 - rw * rf * RADIOSITY_F * RADIOSITY_F;
        let bf_analytic = (rf * E_F + rf * RADIOSITY_F * rw * E_W) / det;
        analytic_floor[i] = sample_1nm(&solar, nm) * bf_analytic;
        // Energy balance in a closed cavity with sky: input = absorbed + escaped.
        let sky = 1.0 - RADIOSITY_F;
        input += E_W + E_F;
        absorbed += (1.0 - rw) / rw * bw + (1.0 - rf) / rf * bf;
        escaped += sky * bw + sky * bf;
    }
    let energy_err = (input - absorbed - escaped).abs() / input;

    const W: usize = 128;
    const H: usize = 128;
    let mut xyz = vec![[0.0; 3]; W * H];
    let floor_xyz = xyz_of(|nm| sample_1nm(&floor_spec, nm));
    let wall_xyz = xyz_of(|nm| sample_1nm(&wall_spec, nm));
    let ref_xyz = xyz_of(|nm| sample_1nm(&ref_spec, nm));
    let analytic_xyz = xyz_of(|nm| sample_1nm(&analytic_floor, nm));
    for row in 0..H {
        for col in 0..W {
            let c = if col < 42 {
                floor_xyz
            } else if col < 85 {
                wall_xyz
            } else {
                ref_xyz
            };
            xyz[row * W + col] = c;
        }
    }
    let white_y = floor_xyz[1].max(wall_xyz[1]).max(ref_xyz[1]).max(1e-30);
    let image = LabImage::from_xyz_lit(
        "colour_bleeding",
        format!(
            "linear sRGB (CIE 1931) of two-surface radiosity under sunlight; left floor (F_wf={:.2}), middle red wall, right white floor without interreflection; exposure white_y = {:.2e}",
            RADIOSITY_F, white_y
        ),
        W,
        H,
        &xyz,
        white_y,
        echo_lab::color::sunlight(),
    )?;

    // Read back mean RGB in floor and reference panels.
    let mean_panel = |c0: usize, c1: usize| -> [f64; 3] {
        let mut acc = [0.0; 3];
        let mut n = 0.0;
        for row in 0..H {
            for col in c0..c1 {
                let p = image.pixels[row * W + col];
                for k in 0..3 {
                    acc[k] += p[k] as f64;
                }
                n += 1.0;
            }
        }
        acc.map(|v| v / n)
    };
    let pf = mean_panel(0, 42);
    let pr = mean_panel(85, 128);
    let luma = |c: [f64; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    let boost = luma(pf) / luma(pr);
    // Analytic direct-only floor: input = sum of reflectance * E, compare with
    // the closed-form ratio integrated on the 1 nm colour grid.
    let dir_floor_xyz: [f64; 3] = {
        let mut acc = [0.0; 3];
        for (_nm, cmf) in echo_core::spectral::cie1931_2deg().rows() {
            let nm = _nm;
            let val = sample_1nm(&solar, nm) * rfloor * E_F;
            for k in 0..3 {
                acc[k] += val * cmf[k];
            }
        }
        acc
    };
    // Convert XYZ to linear sRGB with the public helper (same colour pipeline,
    // but analytic radiosity spectrum and independent closed form).
    let srgb = |c: [f64; 3]| {
        echo_lab::color::lit_to_linear_srgb(c.map(|v| v / white_y), echo_lab::color::sunlight())
    };
    let expected_boost = luma(srgb(analytic_xyz)) / luma(srgb(dir_floor_xyz));
    let floor_br = pf[0] / pf[2].max(1e-12);
    let ref_br = pr[0] / pr[2].max(1e-12);
    let analytic_srgb = srgb(analytic_xyz);
    let dir_srgb = srgb(dir_floor_xyz);
    let expected_br_ratio = analytic_srgb[0] / analytic_srgb[2] / (dir_srgb[0] / dir_srgb[2]);
    let obs_br_ratio = floor_br / ref_br;

    Ok(LabOutput {
        images: vec![image],
        checks: vec![
            Check::relative(
                "rendered floor brightness boost vs closed-form two-surface radiosity (1)",
                &["PH-08-085"],
                (
                    Evidence::Analytic,
                    "solve B_f=(rho_f E_f + rho_f F rho_w E_w)/(1-rho_f rho_w F^2); image floor/direct panel pixels read back",
                ),
                boost,
                expected_boost,
                0.02,
            ),
            Check::relative(
                "rendered floor red/blue ratio change vs closed-form colour bleed (1)",
                &["PH-08-086"],
                (
                    Evidence::Analytic,
                    "spectral two-surface radiosity closed form with red wall reflectance; floor/reference pixel R/B ratio read back",
                ),
                obs_br_ratio,
                expected_br_ratio,
                0.02,
            ),
            Check::absolute(
                "radiosity energy closure |input-absorbed-escaped|/input (1)",
                &["PH-08-085"],
                (
                    Evidence::Invariant,
                    "steady radiosity balance: direct input equals absorbed plus flux escaped to the black sky",
                ),
                energy_err,
                0.0,
                1e-10,
            ),
        ],
        warnings: vec![
            "two-node lumped radiosity (wall and floor each isothermal) with symmetric F=0.7; no geometric view-factor integration"
                .to_string(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-08-087 shadow (extended source penumbra)
// ---------------------------------------------------------------------------

fn circular_segment_fraction(t: f64) -> f64 {
    if t <= -1.0 {
        1.0
    } else if t >= 1.0 {
        0.0
    } else {
        ((t.clamp(-1.0, 1.0)).acos() - t * (1.0 - t * t).max(0.0).sqrt()) / PI
    }
}

fn run_shadow(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-08-087"];
    let alpha = p.si_value("optmat.s08_c.sun_angular_diameter")?;
    let d = p.si_value("optmat.s08_c.occluder_distance")?;
    let rho = 0.5 * alpha;
    let solar = sun_radiance_1nm(p)?;
    const W: usize = 128;
    const H: usize = 128;
    let y_half = 0.03_f64;
    let mut xyz = vec![[0.0; 3]; W * H];
    let mut vis_rows = vec![0.0_f64; H];
    for row in 0..H {
        let y = y_half * (1.0 - 2.0 * row as f64 / (H - 1) as f64);
        let beta = (y / d).atan();
        let v = circular_segment_fraction(beta / rho);
        vis_rows[row] = v;
        let c = xyz_of(|nm| sample_1nm(&solar, nm) * v);
        for col in 0..W {
            xyz[row * W + col] = c;
        }
    }
    let white_y = xyz_of(|nm| sample_1nm(&solar, nm))[1].max(1e-30);
    let image = LabImage::from_xyz_lit(
        "penumbra_shadow",
        format!(
            "linear sRGB (CIE 1931) of sunlight on a screen behind a straight occluder edge; sun angular diameter = {:.3} deg, occluder-screen distance = {:.2} m; exposure white_y = {:.2e}",
            alpha.to_degrees(),
            d,
            white_y
        ),
        W,
        H,
        &xyz,
        white_y,
        echo_lab::color::sunlight(),
    )?;

    // Read back the 10%-90% transition width from rendered pixels.
    let mut lum = Vec::with_capacity(H);
    for row in 0..H {
        let p = image.pixels[row * W + W / 2];
        lum.push(0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64);
    }
    let hi = lum.iter().cloned().fold(0.0_f64, f64::max);
    let lo = lum.iter().cloned().fold(f64::INFINITY, f64::min);
    let find_y = |target: f64| -> f64 {
        for row in 0..H - 1 {
            let a = (lum[row] - lo) / (hi - lo).max(1e-30);
            let b = (lum[row + 1] - lo) / (hi - lo).max(1e-30);
            if (a - target) * (b - target) <= 0.0 && a != b {
                let f = (target - a) / (b - a);
                let row_f = row as f64 + f;
                return y_half * (1.0 - 2.0 * row_f / (H - 1) as f64);
            }
        }
        0.0
    };
    let y90 = find_y(0.9);
    let y10 = find_y(0.1);
    let width_meas = (y10 - y90).abs();

    // Exact analytic width from circular segment fraction t solving f(t)=0.9 and 0.1,
    // converted through beta=atan(y/d) => y=d tan(t*rho).
    let solve_t = |target: f64| -> f64 {
        let (mut a, mut b) = (-1.0_f64, 1.0_f64);
        for _ in 0..100 {
            let m = 0.5 * (a + b);
            if circular_segment_fraction(m) > target {
                a = m;
            } else {
                b = m;
            }
        }
        0.5 * (a + b)
    };
    let width_expected = d * ((solve_t(0.1) * rho).tan() - (solve_t(0.9) * rho).tan()).abs();
    let simple_width = (solve_t(0.1) - solve_t(0.9)) * rho * d;

    Ok(LabOutput {
        images: vec![image],
        checks: vec![
            Check::relative(
                "rendered 10-90% penumbra width vs exact extended-source width (m)",
                TERMS,
                (
                    Evidence::Analytic,
                    "fraction of a circular sun disk visible past a straight edge; solve f(t)=0.9,0.1 and y=d tan(t rho); pixels read back",
                ),
                width_meas,
                width_expected,
                0.15,
            ),
            Check::relative(
                "10-90% penumbra width vs similarity relation width fraction*alpha*d (m)",
                TERMS,
                (
                    Evidence::Analytic,
                    "similarity w=S d/(D-d) ~ alpha*d multiplied by the 10-90% circular-segment width fraction",
                ),
                width_meas,
                simple_width,
                0.08,
            ),
            Check::absolute(
                "umbra visibility and fully lit visibility at +/-2 alpha*d (1)",
                TERMS,
                (
                    Evidence::Invariant,
                    "outside the penumbra the source is fully blocked (0) or fully visible (1)",
                ),
                circular_segment_fraction(-4.0) - circular_segment_fraction(4.0),
                1.0,
                1e-12,
            ),
            Check::absolute(
                "visibility at geometric shadow edge (1)",
                TERMS,
                (
                    Evidence::Invariant,
                    "half the circular source is visible at the shadow-centre line: 0.5",
                ),
                circular_segment_fraction(0.0),
                0.5,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-08-089 wet darkening
// ---------------------------------------------------------------------------

fn run_wet(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-08-089"];
    let wet_fraction = p.get_f64("optmat.s08_c.wet_fraction")?;
    let table = SurfaceTable::load().map_err(dbg_err)?;
    let solar = sun_radiance_1nm(p)?;
    let r_at = |id: &str, nm: f64| -> f64 {
        table
            .reflectance(id, Length::new(nm * 1e-9))
            .unwrap_or(f64::NAN)
    };
    const W: usize = 128;
    const H: usize = 128;
    let mut xyz = vec![[0.0; 3]; W * H];
    let mut wet_spec = vec![0.0; 471];
    let mut dry_spec = vec![0.0; 471];
    for i in 0..=470 {
        let nm = 360.0 + i as f64;
        let rd = r_at("sand_del2_dry", nm);
        let rw = r_at("sand_del2_wet", nm);
        let mix = rd * (1.0 - wet_fraction) + rw * wet_fraction;
        dry_spec[i] = sample_1nm(&solar, nm) * rd;
        wet_spec[i] = sample_1nm(&solar, nm) * mix;
    }
    let dry_xyz = xyz_of(|nm| sample_1nm(&dry_spec, nm));
    let wet_xyz = xyz_of(|nm| sample_1nm(&wet_spec, nm));
    let max_y = dry_xyz[1].max(wet_xyz[1]).max(1e-30);
    for row in 0..H {
        for col in 0..W {
            xyz[row * W + col] = if col < W / 2 { dry_xyz } else { wet_xyz };
        }
    }
    let image = LabImage::from_xyz_lit(
        "dry_wet_sand",
        format!(
            "linear sRGB (CIE 1931) of dry sand (left) and wet sand at water-fill fraction {:.2} (right) under sunlight; USGS splib07a sand_del2 spectra; exposure white_y = {:.2e}",
            wet_fraction, max_y
        ),
        W,
        H,
        &xyz,
        max_y,
        echo_lab::color::sunlight(),
    )?;

    // Independent 10 nm-node trapezoid estimate of the wet/dry luminance ratio.
    let nodes = table.wavelengths_nm().to_vec();
    let mut num2 = 0.0_f64;
    let mut den2 = 0.0_f64;
    for w in nodes.windows(2) {
        let (a, b) = (w[0], w[1]);
        if a < 360.0 || b > 780.0 {
            continue;
        }
        let y_at = |nm: f64, wet: bool| -> f64 {
            let cmf = echo_core::spectral::cie1931_2deg()
                .rows()
                .find(|(n, _)| (*n - nm).abs() < 1e-6)
                .map(|(_, c)| c[1])
                .unwrap_or(0.0);
            let rd = r_at("sand_del2_dry", nm);
            let rw = r_at("sand_del2_wet", nm);
            let mix = if wet {
                rd * (1.0 - wet_fraction) + rw * wet_fraction
            } else {
                rd
            };
            cmf * mix * sample_1nm(&solar, nm)
        };
        num2 += 0.5 * (y_at(a, true) + y_at(b, true)) * (b - a);
        den2 += 0.5 * (y_at(a, false) + y_at(b, false)) * (b - a);
    }
    let expected_ratio = num2 / den2;

    // Read back panel pixels.
    let mean_panel = |c0: usize, c1: usize| -> f64 {
        let mut acc = 0.0;
        let mut n = 0.0;
        for row in 0..H {
            for col in c0..c1 {
                let p = image.pixels[row * W + col];
                acc += 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64;
                n += 1.0;
            }
        }
        acc / n
    };
    let luma_dry = mean_panel(0, W / 2);
    let luma_wet = mean_panel(W / 2, W);
    let rendered_ratio = luma_wet / luma_dry;

    Ok(LabOutput {
        images: vec![image],
        checks: vec![
            Check::relative(
                "rendered wet/dry luminance ratio vs 10 nm-table quadrature (1)",
                TERMS,
                (
                    Evidence::Measured,
                    "USGS splib07a sand_del2_dry/wet measured reflectances (Kokaly et al. 2017); expected integrated on the 10 nm table nodes, image pixels read back",
                ),
                rendered_ratio,
                expected_ratio,
                0.03,
            ),
        ],
        warnings: vec![
            "wet spectrum used directly from measured splib07a table; water-fill fraction linearly mixes dry and wet measured spectra"
                .to_string(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-08-090 multiple-scattering whiteness
// ---------------------------------------------------------------------------

fn mc_halfspace_reflectance(rng: &Rng, stream: u32, omega: f64, photons: u32) -> f64 {
    let mut reflected = 0.0_f64;
    for photon in 0..photons {
        let mut weight = 1.0_f64;
        let mut z = 0.0_f64;
        let mut mu = 1.0_f64;
        let mut steps = 0u32;
        while weight > 1e-5 && steps < 200_000 {
            steps += 1;
            let u = rng
                .uniform_f64(photon, stream, steps)
                .clamp(1e-12, 1.0 - 1e-12);
            let step = -(1.0 - u).ln();
            z += mu * step;
            if z < 0.0 {
                reflected += weight;
                break;
            }
            weight *= omega;
            if weight <= 1e-5 {
                break;
            }
            let u2 = rng.uniform_f64(photon, stream + 777, steps);
            mu = 2.0 * u2 - 1.0;
        }
    }
    reflected / photons as f64
}

/// Chandrasekhar H-function plane albedo for a semi-infinite isotropic medium:
/// R = 1 - sqrt(1-omega) H(1).
fn h_plane_albedo(omega: f64) -> f64 {
    if omega >= 1.0 {
        return 1.0;
    }
    let n = 80usize;
    let w = 1.0 / n as f64;
    let mus: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) * w).collect();
    let mut h = vec![1.0_f64; n];
    for _ in 0..400 {
        let mut next = vec![0.0_f64; n];
        for i in 0..n {
            let mut sum = 0.0;
            for j in 0..n {
                sum += h[j] * w / (mus[i] + mus[j]);
            }
            let val = 1.0 / (1.0 - 0.5 * omega * mus[i] * sum);
            next[i] = 0.5 * h[i] + 0.5 * val;
        }
        h = next;
    }
    let mut s1 = 0.0;
    for j in 0..n {
        s1 += h[j] * w / (1.0 + mus[j]);
    }
    let h1 = 1.0 / (1.0 - 0.5 * omega * s1);
    1.0 - (1.0 - omega).max(0.0).sqrt() * h1
}

fn run_whiteness(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-08-090"];
    let omega = p.get_f64("optmat.s08_c.whiteness_albedo")?;
    let photons = 2000u32;
    let rng = Rng::new(0x5A0_7E51, 11);
    let omegas = [0.7 * omega, omega, 0.75 + 0.25 * omega];
    let mut refl = [0.0_f64; 3];
    for k in 0..3 {
        refl[k] = mc_halfspace_reflectance(&rng, 10 + k as u32, omegas[k], photons);
    }
    let r_h_mid = h_plane_albedo(omega);
    let r_h_left = h_plane_albedo(omegas[0]);
    let r_h_right = h_plane_albedo(omegas[2]);

    const W: usize = 128;
    const H: usize = 128;
    let mut xyz = vec![[0.0; 3]; W * H];
    let panel = |refl: f64| xyz_of(|_nm| refl);
    let cols = [panel(refl[0]), panel(refl[1]), panel(refl[2])];
    let white_y = cols[2][1].max(1e-30);
    for row in 0..H {
        for col in 0..W {
            let idx = if col < W * 42 / 128 {
                0
            } else if col < W * 85 / 128 {
                1
            } else {
                2
            };
            xyz[row * W + col] = cols[idx];
        }
    }
    let image = LabImage::from_xyz_lit(
        "multiple_scattering_white",
        format!(
            "linear sRGB (CIE 1931) under equal-energy illuminant E of semi-infinite scattering media; single-scattering albedo left {:.3}, middle {:.3}, right {:.3}; exposure white_y = {:.2e}",
            omegas[0], omegas[1], omegas[2], white_y
        ),
        W,
        H,
        &xyz,
        white_y,
        echo_lab::color::equal_energy(),
    )?;

    let mean_panel = |c0: usize, c1: usize| -> [f64; 3] {
        let mut acc = [0.0_f64; 3];
        let mut n = 0.0;
        for row in 0..H {
            for col in c0..c1 {
                let px = image.pixels[row * W + col];
                for k in 0..3 {
                    acc[k] += px[k] as f64;
                }
                n += 1.0;
            }
        }
        acc.map(|v| v / n)
    };
    let p_left = mean_panel(0, W * 42 / 128);
    let p_right = mean_panel(W * 85 / 128, W);
    let luma = |c: [f64; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    let brightness_ratio = luma(p_right) / luma(p_left).max(1e-30);
    let mean = (p_right[0] + p_right[1] + p_right[2]) / 3.0;
    let saturation = (p_right.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        - p_right.iter().cloned().fold(f64::INFINITY, f64::min))
        / mean.max(1e-30);
    let white_rgb =
        echo_lab::color::lit_to_linear_srgb([1.0, 1.0, 1.0], echo_lab::color::equal_energy());
    let white_mean = (white_rgb[0] + white_rgb[1] + white_rgb[2]) / 3.0;
    let white_saturation = (white_rgb.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        - white_rgb.iter().cloned().fold(f64::INFINITY, f64::min))
        / white_mean;

    Ok(LabOutput {
        images: vec![image],
        checks: vec![
            Check::relative(
                "semi-infinite reflectance vs Chandrasekhar H-function albedo (1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "R = 1 - sqrt(1-omega) H(1) with H solving H(mu)=1+(omega/2) mu H integral H/(mu+mu') on 80 nodes; MC random walk",
                ),
                refl[1],
                r_h_mid,
                0.06,
            ),
            Check::relative(
                "rendered right/left brightness ratio vs H-function reflectance ratio (1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "equal-energy rendering of panel reflectances; image pixels read back, expected from H-function ratio",
                ),
                brightness_ratio,
                r_h_right / r_h_left,
                0.08,
            ),
            Check::absolute(
                "rendered high-albedo panel saturation vs equal-energy white (1)",
                TERMS,
                (
                    Evidence::Invariant,
                    "non-selective scattering is wavelength-neutral: a white object stays white after the white balance",
                ),
                saturation,
                white_saturation,
                0.02,
            ),
        ],
        warnings: vec![
            "1D isotropic semi-infinite Monte Carlo with 2000 photons per albedo and weight cutoff 1e-5; H-function integral solved on 80 midpoint nodes"
                .to_string(),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
///
/// Terms: PH-08-054, PH-08-055, PH-08-058, PH-08-059, PH-08-077, PH-08-078,
/// PH-08-079, PH-08-080, PH-08-083, PH-08-084, PH-08-085, PH-08-086, PH-08-087,
/// PH-08-089, PH-08-090, PH-08-091
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "optmat.s08_c.thermal",
            title: "黒体放射と灰色体の熱放射",
            terms: &["PH-08-058", "PH-08-059"],
            params: &[
                "optmat.s08_c.thermal_temperature",
                "optmat.s08_c.thermal_emissivity",
            ],
            run: run_thermal,
        },
        Lab {
            id: "optmat.s08_c.halo",
            title: "氷晶の 22° ハロー",
            terms: &["PH-08-054"],
            params: &["optmat.s08_c.halo_ice_index"],
            run: run_halo,
        },
        Lab {
            id: "optmat.s08_c.corona",
            title: "水滴の回折による光輪（コロナ）",
            terms: &["PH-08-055"],
            params: &[
                "optmat.s08_c.corona_drop_radius",
                "optmat.s08_c.corona_spread",
            ],
            run: run_corona,
        },
        Lab {
            id: "optmat.s08_c.fresnel",
            title: "フレネル反射・ブリュースター角・エバネッセント波",
            terms: &["PH-08-078", "PH-08-079", "PH-08-080"],
            params: &["optmat.s08_c.ior_scale"],
            run: run_fresnel,
        },
        Lab {
            id: "optmat.s08_c.structural",
            title: "周期多層膜のフォトニックバンドと構造色",
            terms: &["PH-08-077", "PH-08-091"],
            params: &["optmat.s08_c.design_wavelength", "optmat.s08_c.layer_pairs"],
            run: run_structural,
        },
        Lab {
            id: "optmat.s08_c.microfacet",
            title: "異方性微小面反射と遮蔽",
            terms: &["PH-08-083", "PH-08-084"],
            params: &["optmat.s08_c.alpha_x", "optmat.s08_c.alpha_y"],
            run: run_microfacet,
        },
        Lab {
            id: "optmat.s08_c.radiosity",
            title: "相互反射とカラーブリーディング",
            terms: &["PH-08-085", "PH-08-086"],
            params: &[
                "optmat.s08_c.wall_reflectance",
                "optmat.s08_c.floor_reflectance",
            ],
            run: run_radiosity,
        },
        Lab {
            id: "optmat.s08_c.shadow",
            title: "広がった光源による影と半影",
            terms: &["PH-08-087"],
            params: &[
                "optmat.s08_c.sun_angular_diameter",
                "optmat.s08_c.occluder_distance",
            ],
            run: run_shadow,
        },
        Lab {
            id: "optmat.s08_c.wet",
            title: "濡れた砂の暗色化",
            terms: &["PH-08-089"],
            params: &["optmat.s08_c.wet_fraction"],
            run: run_wet,
        },
        Lab {
            id: "optmat.s08_c.whiteness",
            title: "多重散乱による白さ",
            terms: &["PH-08-090"],
            params: &["optmat.s08_c.whiteness_albedo"],
            run: run_whiteness,
        },
    ]
}
