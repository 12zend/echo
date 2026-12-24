//! Phenomenon labs of crystals, plasmons and optical fibres (T-0356, ADR-0008).
//!
//! Terms: PH-08-034, PH-08-035, PH-08-099, PH-08-100, PH-08-101, PH-08-118

#![allow(clippy::needless_range_loop)] // grid kernels with many physical inputs

use std::f64::consts::{FRAC_PI_4, PI};

use echo_core::math::complex::Complex64;
use echo_core::units::{Length, Velocity};
use echo_lab::color::xyz_of;
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::crystals_plasmon::{
    CrystalsError, birefringence, fiber, photoelastic, plasmon, rotation,
};
use crate::metal::MetalIor;
use crate::mie;
use crate::wave_optics::bessel::j0;

fn ce<T>(r: Result<T, CrystalsError>) -> Result<T, LabError> {
    r.map_err(lab_err)
}

fn bisect(mut lo: f64, mut hi: f64, f: impl Fn(f64) -> f64) -> Result<f64, LabError> {
    let mut flo = f(lo);
    let fhi = f(hi);
    if flo == 0.0 {
        return Ok(lo);
    }
    if fhi == 0.0 {
        return Ok(hi);
    }
    if flo.signum() == fhi.signum() || !flo.is_finite() || !fhi.is_finite() {
        return Err(LabError("bisection bracket does not bracket a root".into()));
    }
    for _ in 0..120 {
        let mid = 0.5 * (lo + hi);
        let fm = f(mid);
        if fm == 0.0 || (hi - lo).abs() < 1e-15 * mid.abs().max(1.0) {
            return Ok(mid);
        }
        if flo.signum() == fm.signum() {
            lo = mid;
            flo = fm;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

fn invert_false_color(px: [f32; 3]) -> f64 {
    const ANCHORS: [[f64; 3]; 5] = [
        [0.27, 0.00, 0.33],
        [0.23, 0.32, 0.55],
        [0.13, 0.57, 0.55],
        [0.37, 0.79, 0.38],
        [0.99, 0.91, 0.14],
    ];
    fn encode(v: f64) -> f64 {
        let x = v.clamp(0.0, 1.0);
        if x <= 0.003_130_8 {
            12.92 * x
        } else {
            1.055 * x.powf(1.0 / 2.4) - 0.055
        }
    }
    let enc = [
        encode(f64::from(px[0])),
        encode(f64::from(px[1])),
        encode(f64::from(px[2])),
    ];
    let mut best_err = f64::INFINITY;
    let mut best_t = 0.0;
    for i in 0..4 {
        let a = ANCHORS[i];
        let b = ANCHORS[i + 1];
        let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let p = [enc[0] - a[0], enc[1] - a[1], enc[2] - a[2]];
        let denom = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if denom <= 0.0 {
            continue;
        }
        let f = ((p[0] * d[0] + p[1] * d[1] + p[2] * d[2]) / denom).clamp(0.0, 1.0);
        let err = (a[0] + f * d[0] - enc[0]).powi(2)
            + (a[1] + f * d[1] - enc[1]).powi(2)
            + (a[2] + f * d[2] - enc[2]).powi(2);
        if err < best_err {
            best_err = err;
            best_t = (i as f64 + f) / 4.0;
        }
    }
    best_t
}

fn luminance(px: [f32; 3]) -> f64 {
    0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2])
}

fn flat_xyz() -> [f64; 3] {
    xyz_of(|nm| {
        if (380.0..=780.0).contains(&nm) {
            1.0
        } else {
            0.0
        }
    })
}

fn run_birefringence(p: &ParamSet) -> Result<LabOutput, LabError> {
    let max_thickness = Length::new(p.si_value("optmat.crystals.thickness")?);
    let axis = p.si_value("optmat.crystals.analyzer_angle")?;
    let no = 1.6584;
    let r = p.si_value("optmat.crystals.delta_n")?;
    let ne = no + r;
    let lambda_ref = Length::new(589.0e-9);
    let delta = ce(birefringence::retardance(r, max_thickness, lambda_ref))?;
    // Limits of the index ellipsoid are the principal indices.
    let n0 = ce(birefringence::extraordinary_index(no, ne, 0.0))?;
    // Parse-independent scalar formula for the crossed-polarizer transmission.
    let scalar = (2.0 * axis).sin().powi(2) * (0.5 * delta).sin().powi(2);
    let jones = ce(birefringence::retarder_jones(delta, axis, 0.0))?;
    let out = birefringence::apply_jones(&jones, [Complex64::real(1.0), Complex64::ZERO]);
    let jones_intensity = out[1].norm_sqr();
    let in_norm = out[0].norm_sqr() + out[1].norm_sqr();

    // White-light wedge image (x = thickness, y = constant across the wedge).
    const W: usize = 128;
    const H: usize = 128;
    let white = flat_xyz();
    let white_y = white[1].max(1e-30);
    let mut cols = Vec::with_capacity(W);
    for col in 0..W {
        let d = max_thickness.value() * col as f64 / (W - 1) as f64;
        let xyz = xyz_of(|nm| {
            if !(400.0..=700.0).contains(&nm) {
                return 0.0;
            }
            let lam = Length::new(nm * 1.0e-9);
            let dl = birefringence::retardance(r, Length::new(d), lam).unwrap_or(f64::NAN);
            birefringence::crossed_transmission(dl, axis)
        });
        cols.push(xyz);
    }
    let mut xyz = Vec::with_capacity(W * H);
    for _row in 0..H {
        for c in &cols {
            xyz.push(*c);
        }
    }
    let image = LabImage::from_xyz_lit(
        "birefringent_wedge",
        format!(
            "white-light transmission of a calcite wedge (0..{:.1} um) between crossed polarizers at {:.0} deg, linear sRGB; white = flat spectrum Y",
            max_thickness.value() * 1e6,
            axis.to_degrees()
        ),
        W,
        H,
        &xyz,
        white_y,
        echo_lab::color::equal_energy(),
    )?;
    let row = H / 2;
    let lum: Vec<f64> = (0..W)
        .map(|col| luminance(image.pixels[row * W + col]))
        .collect();
    let (peak_col, _) =
        lum.iter()
            .enumerate()
            .skip(1)
            .fold((1usize, f64::NEG_INFINITY), |(bi, bv), (i, &v)| {
                if v > bv { (i, v) } else { (bi, bv) }
            });
    let peak_d = max_thickness.value() * peak_col as f64 / (W - 1) as f64;
    // Independent expected first luminance maximum by a fine scan of the scalar formula.
    let mut best_d = 0.0;
    let mut best_y = f64::NEG_INFINITY;
    let n_scan = 2000;
    for k in 1..=n_scan {
        let d = max_thickness.value() * k as f64 / n_scan as f64;
        let y = xyz_of(|nm| {
            if !(400.0..=700.0).contains(&nm) {
                return 0.0;
            }
            let dl = 2.0 * PI * d * r / (nm * 1.0e-9);
            (2.0 * axis).sin().powi(2) * (0.5 * dl).sin().powi(2)
        })[1];
        if y > best_y {
            best_y = y;
            best_d = d;
        }
    }

    let mut series = Vec::new();
    for k in 0..=100 {
        let d = max_thickness.value() * k as f64 / 100.0;
        let dl = ce(birefringence::retardance(r, Length::new(d), lambda_ref))?;
        series.push((d * 1e6, birefringence::crossed_transmission(dl, axis)));
    }
    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "crossed_transmission_vs_thickness",
            "thickness (um)",
            "transmittance (1)",
            series,
        )],
        checks: vec![
            Check::absolute(
                "index ellipsoid axis limit n(0) - n_o (1)",
                &["PH-08-034"],
                (
                    Evidence::Analytic,
                    "index ellipsoid 1/n^2(theta)=cos^2/n_o^2+sin^2/n_e^2 gives n(0)=n_o",
                ),
                n0 - no,
                0.0,
                1e-12,
            ),
            Check::relative(
                "retarder Jones intensity vs sin^2(2a) sin^2(delta/2) (1)",
                &["PH-08-034"],
                (
                    Evidence::Analytic,
                    "2x2 Jones matrix product compared with the scalar crossed-polarizer formula",
                ),
                jones_intensity,
                scalar,
                1e-12,
            ),
            Check::absolute(
                "lossless retarder norm preservation (1)",
                &["PH-08-034"],
                (
                    Evidence::Invariant,
                    "unitary Jones matrix preserves |Ex|^2+|Ey|^2",
                ),
                in_norm,
                1.0,
                1e-12,
            ),
            Check::absolute(
                "first white-light luminance maximum thickness from image (m)",
                &["PH-08-034"],
                (
                    Evidence::Analytic,
                    "luminance column read from the Camera image compared with a fine scalar scan of crossed-polarizer transmission",
                ),
                peak_d,
                best_d,
                max_thickness.value() / (W - 1) as f64 * 0.6,
            ),
        ],
        ..LabOutput::default()
    })
}

fn run_rotation(p: &ParamSet) -> Result<LabOutput, LabError> {
    // Polarimetry units of the model: deg dm^-1 (g/mL)^-1 and g/mL.
    let specific = p
        .si_value("optmat.crystals.specific_rotation")?
        .to_degrees()
        * 100.0;
    let concentration = p.si_value("optmat.crystals.concentration")? * 1.0e-3;
    let path_length = Length::new(p.si_value("optmat.crystals.path_length")?);
    let theta_deg = ce(rotation::biot_rotation_degrees(
        specific,
        concentration,
        path_length,
    ))?;
    let theta_rad = theta_deg.to_radians();
    // Independent unit conversion: [alpha] deg dm^-1 (g/mL)^-1 -> rad m^2 kg^-1.
    let specific_si = specific * (PI / 180.0) / 100.0;
    let expected_rad = specific_si * (concentration * 1000.0) * path_length.value();
    let field = rotation::apply_rotation([Complex64::real(1.0), Complex64::ZERO], theta_rad)
        .map_err(lab_err)?;
    let out_intensity = field[1].norm_sqr();
    let expected_intensity = theta_rad.sin().powi(2);

    const W: usize = 128;
    const H: usize = 128;
    let white = flat_xyz();
    let white_y = white[1].max(1e-30);
    let mut cols = Vec::with_capacity(W);
    for col in 0..W {
        let l = path_length.value() * col as f64 / (W - 1) as f64;
        let ang = ce(rotation::biot_rotation_degrees(
            specific,
            concentration,
            Length::new(l),
        ))?
        .to_radians();
        cols.push(xyz_of(|nm| {
            rotation::sucrose_rotatory_dispersion(Length::new(nm * 1.0e-9))
                .map_or(f64::NAN, |d| (ang * d).sin().powi(2))
        }));
    }
    let mut xyz = Vec::with_capacity(W * H);
    for _row in 0..H {
        for c in &cols {
            xyz.push(*c);
        }
    }
    let image = LabImage::from_xyz_lit(
        "sugar_rotation_wedge",
        format!(
            "white light through a sucrose solution (0..{:.2} m) between crossed polarizers, linear sRGB; concentration {:.2} g/mL",
            path_length.value(),
            concentration
        ),
        W,
        H,
        &xyz,
        white_y,
        echo_lab::color::equal_energy(),
    )?;
    let row = H / 2;
    let lum: Vec<f64> = (0..W)
        .map(|col| luminance(image.pixels[row * W + col]))
        .collect();
    let (peak_col, _) =
        lum.iter()
            .enumerate()
            .fold((0usize, f64::NEG_INFINITY), |(bi, bv), (i, &v)| {
                if v > bv { (i, v) } else { (bi, bv) }
            });
    let l_peak = path_length.value() * peak_col as f64 / (W - 1) as f64;
    // Quarter turn at the centroid of the luminous efficiency for a flat spectrum, 560 nm.
    let dispersion = (0.5893_f64.powi(2) - 0.0213) / (0.56_f64.powi(2) - 0.0213);
    let l_expected = 90.0 / (10.0 * specific * dispersion * concentration);

    let mut series = Vec::new();
    for k in 0..=100 {
        let l = path_length.value() * k as f64 / 100.0;
        let ang = ce(rotation::biot_rotation_degrees(
            specific,
            concentration,
            Length::new(l),
        ))?
        .to_radians();
        series.push((l, ang.sin().powi(2)));
    }
    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "rotation_transmission",
            "path length (m)",
            "transmittance between crossed polarizers (1)",
            series,
        )],
        checks: vec![
            Check::relative(
                "Biot rotation angle via SI conversion (rad)",
                &["PH-08-035"],
                (
                    Evidence::Analytic,
                    "theta = [alpha] l c converted independently from deg dm^-1 (g/mL)^-1 to rad m^2 kg^-1",
                ),
                theta_rad,
                expected_rad,
                1e-12,
            ),
            Check::relative(
                "crossed-polarizer intensity vs sin^2(theta) (1)",
                &["PH-08-035"],
                (
                    Evidence::Analytic,
                    "rotated linear polarization projected on the crossed analyzer has intensity sin^2(theta)",
                ),
                out_intensity,
                expected_intensity,
                1e-12,
            ),
            Check::absolute(
                "rotation norm preservation (1)",
                &["PH-08-035"],
                (
                    Evidence::Invariant,
                    "lossless optical rotation preserves the polarization intensity",
                ),
                field[0].norm_sqr() + field[1].norm_sqr(),
                1.0,
                1e-12,
            ),
            Check::absolute(
                "first brightness maximum path length from image (m)",
                &["PH-08-035"],
                (
                    Evidence::Analytic,
                    "pixel luminance maximum occurs where theta = 90 deg, l = 90 deg / (10 [alpha](560 nm) c), 560 nm being the luminous centroid of a flat spectrum",
                ),
                l_peak,
                l_expected,
                0.04 * l_expected * 1.2,
            ),
        ],
        ..LabOutput::default()
    })
}

fn run_photoelastic(p: &ParamSet) -> Result<LabOutput, LabError> {
    let coefficient = p.si_value("optmat.crystals.photoelastic_coefficient")?;
    let thickness = Length::new(p.si_value("optmat.crystals.photoelastic_thickness")?);
    let sigma_max = p.si_value("optmat.crystals.photoelastic_stress")?;
    let width = Length::new(0.02);
    let height = Length::new(0.02);
    let moment = ce(photoelastic::moment_for_edge_stress(
        sigma_max, width, height,
    ))?;
    let lambda_nm = 550.0;
    let lambda = Length::new(lambda_nm * 1e-9);
    let axis = FRAC_PI_4;

    // Independent moment integral: integral sigma_xx(y) y w dy = M over y in [-h/2, h/2].
    let n_quad = 400usize;
    let mut moment_int = 0.0;
    let dy = height.value() / n_quad as f64;
    for k in 0..n_quad {
        let y = -0.5 * height.value() + (k as f64 + 0.5) * dy;
        let stress = ce(photoelastic::bending_stress(
            moment,
            width,
            height,
            Length::new(y),
        ))?;
        moment_int += stress * y * width.value() * dy;
    }
    let edge_delta = ce(photoelastic::retardance_from_stress(
        coefficient,
        thickness,
        lambda,
        sigma_max,
        0.0,
    ))?;
    let jones = ce(birefringence::retarder_jones(edge_delta, axis, 0.0))?;
    let out = birefringence::apply_jones(&jones, [Complex64::real(1.0), Complex64::ZERO]);
    let jones_intensity = out[1].norm_sqr();
    let scalar = (2.0 * axis).sin().powi(2) * (0.5 * edge_delta).sin().powi(2);

    const W: usize = 128;
    const H: usize = 128;
    let color_xyz = xyz_of(|nm| (-0.5 * ((nm - 550.0) / 3.0).powi(2)).exp());
    let white_y = color_xyz[1].max(1e-30);
    let mut xyz = Vec::with_capacity(W * H);
    for row in 0..H {
        let y = 0.5 * height.value() - height.value() * row as f64 / (H - 1) as f64;
        let stress = ce(photoelastic::bending_stress(
            moment,
            width,
            height,
            Length::new(y),
        ))?;
        let delta = ce(photoelastic::retardance_from_stress(
            coefficient,
            thickness,
            lambda,
            stress,
            0.0,
        ))?;
        let trans = birefringence::crossed_transmission(delta, axis);
        for _col in 0..W {
            xyz.push([
                color_xyz[0] * trans,
                color_xyz[1] * trans,
                color_xyz[2] * trans,
            ]);
        }
    }
    let image = LabImage::from_xyz(
        "photoelastic_fringes",
        format!(
            "550 nm crossed-polarizer transmission through a bent 20 mm beam, Camera linear sRGB; edge stress {:.2} MPa, thickness {:.1} mm",
            sigma_max * 1e-6,
            thickness.value() * 1e3
        ),
        W,
        H,
        &xyz,
        white_y,
    )?;
    // Read the first bright row above the dark neutral axis.
    let col = W / 2;
    let lum: Vec<f64> = (0..H)
        .map(|row| luminance(image.pixels[row * W + col]))
        .collect();
    let center = 0.5 * (H - 1) as f64;
    let mut best_row = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    for (row, &v) in lum.iter().enumerate().take(H / 2) {
        if v > best_val {
            best_val = v;
            best_row = row;
        }
    }
    let y_bright = (center - best_row as f64) * height.value() / (H - 1) as f64;
    let y_expected =
        0.5 * height.value() * lambda.value() / (2.0 * thickness.value() * coefficient * sigma_max);

    let mut series = Vec::new();
    for k in 0..=100 {
        let y = -0.5 * height.value() + height.value() * k as f64 / 100.0;
        let stress = ce(photoelastic::bending_stress(
            moment,
            width,
            height,
            Length::new(y),
        ))?;
        let delta = ce(photoelastic::retardance_from_stress(
            coefficient,
            thickness,
            lambda,
            stress,
            0.0,
        ))?;
        series.push((y * 1e3, birefringence::crossed_transmission(delta, axis)));
    }
    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "photoelastic_profile",
            "y (mm)",
            "transmittance (1)",
            series,
        )],
        checks: vec![
            Check::relative(
                "bending moment integral over cross-section (N m)",
                &["PH-08-099"],
                (
                    Evidence::Invariant,
                    "equilibrium: integral sigma_xx(y) y w dy over the beam depth equals the applied moment M",
                ),
                moment_int,
                moment,
                1e-5,
            ),
            Check::relative(
                "edge retardance Jones transmission vs scalar formula (1)",
                &["PH-08-099"],
                (
                    Evidence::Analytic,
                    "Jones matrix of the stress-induced retarder compared with sin^2(2 alpha) sin^2(delta/2)",
                ),
                jones_intensity,
                scalar,
                1e-12,
            ),
            Check::absolute(
                "first bright fringe |y| from image (m)",
                &["PH-08-099"],
                (
                    Evidence::Analytic,
                    "retardance equals pi at |y| = (h/2) lambda / (2 t C sigma_max); read back the brightest row above the neutral axis",
                ),
                y_bright,
                y_expected,
                height.value() / (H - 1) as f64 * 1.5,
            ),
        ],
        ..LabOutput::default()
    })
}

fn run_spr(p: &ParamSet) -> Result<LabOutput, LabError> {
    let thickness = Length::new(p.si_value("optmat.crystals.spr_film_thickness")?);
    let damping_scale = p.si_value("optmat.crystals.spr_damping_scale")?;
    let prism = p.si_value("optmat.crystals.spr_prism_index")?;
    let wavelength = Length::new(633.0e-9);
    let c = Velocity::new(p.si_value("const.c")?);
    let omega = 2.0 * PI * c.value() / wavelength.value();
    let gamma = plasmon::GOLD_GAMMA * damping_scale;
    let eps = ce(plasmon::drude_epsilon(omega, plasmon::GOLD_OMEGA_P, gamma))?;
    let k0 = 2.0 * PI / wavelength.value();
    let ksp = ce(plasmon::surface_plasmon_k(k0, eps, 1.0))?;
    let denom = eps + Complex64::real(1.0);
    let residual =
        (ksp * ksp * denom - Complex64::new(k0 * k0, 0.0) * eps).abs() / (eps.abs() * k0 * k0);
    let resonance_expected = ce(plasmon::spr_resonance_angle(wavelength, prism, eps, 1.0))?;
    // Locate the reflectance minimum of the Kretschmann scan.
    let refl = |theta: f64| -> f64 {
        plasmon::kretschmann_response(
            wavelength,
            theta,
            prism,
            thickness,
            plasmon::GOLD_OMEGA_P,
            gamma,
            1.0,
            c,
        )
        .map(|r| r.reflectance)
        .unwrap_or(f64::NAN)
    };
    let mut scan = Vec::with_capacity(401);
    let mut best_i = 0usize;
    let mut best_r = f64::INFINITY;
    for k in 0..=400 {
        let theta = (25.0 + 55.0 * k as f64 / 400.0).to_radians();
        let r = refl(theta);
        scan.push((theta.to_degrees(), r));
        if r < best_r {
            best_r = r;
            best_i = k;
        }
    }
    let lo = (25.0 + 55.0 * (best_i.saturating_sub(1)) as f64 / 400.0).to_radians();
    let hi = (25.0 + 55.0 * (best_i + 1).min(400) as f64 / 400.0).to_radians();
    let mut a = lo;
    let mut b = hi;
    let f = |t: f64| -refl(t);
    for _ in 0..80 {
        let m1 = a + (b - a) / 3.0;
        let m2 = b - (b - a) / 3.0;
        if f(m1) < f(m2) {
            b = m2;
        } else {
            a = m1;
        }
    }
    let min_angle = 0.5 * (a + b);
    let mut energy_residual: f64 = 0.0;
    for &theta_deg in &[30.0_f64, 40.0, 50.0, 60.0, 70.0] {
        let r = plasmon::kretschmann_response(
            wavelength,
            theta_deg.to_radians(),
            prism,
            thickness,
            plasmon::GOLD_OMEGA_P,
            gamma,
            1.0,
            c,
        )
        .map_err(lab_err)?;
        energy_residual =
            energy_residual.max((r.reflectance + r.transmittance + r.absorptance - 1.0).abs());
    }

    // Camera image: white-light TM reflectance versus angle.
    const W: usize = 128;
    const H: usize = 128;
    let white = flat_xyz();
    let white_y = white[1].max(1e-30);
    let mut cols = Vec::with_capacity(W);
    for col in 0..W {
        let theta = (25.0 + 50.0 * col as f64 / (W - 1) as f64).to_radians();
        let xyz = xyz_of(|nm| {
            if !(400.0..=700.0).contains(&nm) {
                return 0.0;
            }
            let lam = Length::new(nm * 1.0e-9);
            plasmon::kretschmann_response(
                lam,
                theta,
                prism,
                thickness,
                plasmon::GOLD_OMEGA_P,
                gamma,
                1.0,
                c,
            )
            .map(|r| r.reflectance)
            .unwrap_or(0.0)
        });
        cols.push(xyz);
    }
    let mut xyz = Vec::with_capacity(W * H);
    for _row in 0..H {
        for col in &cols {
            xyz.push(*col);
        }
    }
    let image = LabImage::from_xyz_lit(
        "spr_angle_scan",
        format!(
            "white-light p-polarized Kretschmann reflectance vs incidence angle 25..75 deg, linear sRGB; gold film {:.0} nm, prism n {:.2}",
            thickness.value() * 1e9,
            prism
        ),
        W,
        H,
        &xyz,
        white_y,
        echo_lab::color::equal_energy(),
    )?;
    let row = H / 2;
    let lum: Vec<f64> = (0..W)
        .map(|col| luminance(image.pixels[row * W + col]))
        .collect();
    let (dark_col, _) =
        lum.iter()
            .enumerate()
            .fold((0usize, f64::INFINITY), |(bi, bv), (i, &v)| {
                if v < bv { (i, v) } else { (bi, bv) }
            });
    let dark_angle = (25.0 + 50.0 * dark_col as f64 / (W - 1) as f64).to_radians();

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "spr_reflectance_vs_angle",
            "incidence angle (deg)",
            "p-polarized reflectance (1)",
            scan,
        )],
        checks: vec![
            Check::absolute(
                "surface plasmon dispersion residual (1)",
                &["PH-08-100"],
                (
                    Evidence::Analytic,
                    "k_sp^2 (eps_m + eps_d) = k0^2 eps_m eps_d",
                ),
                residual,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "Kretschmann reflectance minimum angle vs dispersion (rad)",
                &["PH-08-100"],
                (
                    Evidence::Analytic,
                    "TMM reflectance minimum located numerically vs prism phase-matching angle asin(Re k_sp / (k0 n_p))",
                ),
                min_angle,
                resonance_expected,
                0.03,
            ),
            Check::absolute(
                "TMM energy conservation R + T + A = 1 (1)",
                &["PH-08-100"],
                (
                    Evidence::Invariant,
                    "flux conservation at 30, 40, 50, 60, 70 deg",
                ),
                energy_residual,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "dark band angle read back from image (rad)",
                &["PH-08-100"],
                (
                    Evidence::Analytic,
                    "minimum luminance column mapped by the caption angle scale equals the prism phase-matching angle",
                ),
                dark_angle,
                resonance_expected,
                0.03,
            ),
        ],
        ..LabOutput::default()
    })
}

fn metal_epsilon(ior: &crate::fresnel::ComplexIor) -> Complex64 {
    Complex64::new(ior.n * ior.n - ior.k * ior.k, 2.0 * ior.n * ior.k)
}

fn run_lspr(p: &ParamSet) -> Result<LabOutput, LabError> {
    let radius = Length::new(p.si_value("optmat.crystals.lspr_radius")?);
    let density = p.si_value("optmat.crystals.lspr_number_density")?;
    let au = MetalIor::load("Au").map_err(lab_err)?;
    let ag = MetalIor::load("Ag").map_err(lab_err)?;
    let n_medium = 1.33;
    let eps_m = n_medium * n_medium;
    let path = Length::new(1.0e-4);

    let mut tau_au = vec![0.0; 471];
    let mut tau_ag = vec![0.0; 471];
    for (i, tau) in tau_au.iter_mut().enumerate() {
        let lam = Length::new((360.0 + i as f64) * 1e-9);
        let ior = au.ior_at(lam).map_err(lab_err)?;
        let eps = metal_epsilon(&ior);
        let (ext, _, _) = ce(plasmon::quasistatic_cross_sections(radius, lam, eps, eps_m))?;
        *tau = ce(plasmon::suspension_transmittance(density, path, ext))?;
    }
    for (i, tau) in tau_ag.iter_mut().enumerate() {
        let lam = Length::new((360.0 + i as f64) * 1e-9);
        let ior = ag.ior_at(lam).map_err(lab_err)?;
        let eps = metal_epsilon(&ior);
        let (ext, _, _) = ce(plasmon::quasistatic_cross_sections(radius, lam, eps, eps_m))?;
        *tau = ce(plasmon::suspension_transmittance(density, path, ext))?;
    }
    let sample = |values: &[f64], nm: f64| -> f64 {
        let pos = (nm - 360.0).clamp(0.0, 470.0);
        let i = pos.floor() as usize;
        if i >= 470 {
            values[470]
        } else {
            let f = pos - i as f64;
            values[i] * (1.0 - f) + values[i + 1] * f
        }
    };
    let xyz_au = xyz_of(|nm| {
        if (380.0..=780.0).contains(&nm) {
            sample(&tau_au, nm)
        } else {
            0.0
        }
    });
    let xyz_ag = xyz_of(|nm| {
        if (380.0..=780.0).contains(&nm) {
            sample(&tau_ag, nm)
        } else {
            0.0
        }
    });
    let white = flat_xyz();
    let white_y = white[1].max(1e-30);
    const W: usize = 128;
    const H: usize = 128;
    let mut xyz = Vec::with_capacity(W * H);
    for _row in 0..H {
        for col in 0..W {
            xyz.push(if col < W / 2 { xyz_au } else { xyz_ag });
        }
    }
    let image = LabImage::from_xyz_lit(
        "colloid_colours",
        format!(
            "white light through Au (left) and Ag (right) nanoparticle colloids, linear sRGB; radius {:.0} nm, density {:.1e} m^-3, path 0.1 mm",
            radius.value() * 1e9,
            density
        ),
        W,
        H,
        &xyz,
        white_y,
        echo_lab::color::equal_energy(),
    )?;
    let mut sums = [[0.0_f64; 3]; 2];
    for row in 0..H {
        for col in 0..W {
            let side = if col < W / 2 { 0 } else { 1 };
            for c in 0..3 {
                sums[side][c] += f64::from(image.pixels[row * W + col][c]);
            }
        }
    }
    let frac = |sums: [f64; 3]| sums.map(|v| v / (sums[0] + sums[1] + sums[2]));
    let au_rgb = echo_lab::color::lit_to_linear_srgb(xyz_au, echo_lab::color::equal_energy());
    let ag_rgb = echo_lab::color::lit_to_linear_srgb(xyz_ag, echo_lab::color::equal_energy());
    let expected_au = au_rgb.map(|v| v / (au_rgb[0] + au_rgb[1] + au_rgb[2]));
    let expected_ag = ag_rgb.map(|v| v / (ag_rgb[0] + ag_rgb[1] + ag_rgb[2]));
    let measured_au = frac(sums[0]);
    let measured_ag = frac(sums[1]);

    // Quasistatic limit vs exact Mie at a small radius and 550 nm.
    let small_r = Length::new(2.0e-9);
    let lam = Length::new(550.0e-9);
    let ior550 = au.ior_at(lam).map_err(lab_err)?;
    let eps550 = metal_epsilon(&ior550);
    let (qs_ext, _, _) = ce(plasmon::quasistatic_cross_sections(
        small_r, lam, eps550, eps_m,
    ))?;
    let x = mie::size_parameter(small_r, lam, n_medium);
    let m = mie::relative_index(ior550, n_medium).map_err(|e| lab_err(format!("{e:?}")))?;
    let eff = mie::efficiencies(x, m).map_err(|e| lab_err(format!("{e:?}")))?;
    let mie_ext = eff.q_ext * PI * small_r.value() * small_r.value();
    let qs_sca = ce(plasmon::quasistatic_cross_sections(
        radius, lam, eps550, eps_m,
    ))?
    .1
    .value();
    let qs_abs = ce(plasmon::quasistatic_cross_sections(
        radius, lam, eps550, eps_m,
    ))?
    .2
    .value();
    let qs_ext_r = ce(plasmon::quasistatic_cross_sections(
        radius, lam, eps550, eps_m,
    ))?
    .0
    .value();
    let sum_residual = (qs_ext_r - qs_sca - qs_abs).abs() / qs_ext_r;

    // Peak wavelength of the quasistatic extinction and the Re(eps)+2 eps_m = 0 root.
    let mut peak_lam = 0.0;
    let mut peak_ext = f64::NEG_INFINITY;
    for k in 0..=350 {
        let nm = 400.0 + k as f64;
        let lam_k = Length::new(nm * 1e-9);
        let ior = au.ior_at(lam_k).map_err(lab_err)?;
        let eps = metal_epsilon(&ior);
        let (ext, _, _) = ce(plasmon::quasistatic_cross_sections(
            radius, lam_k, eps, eps_m,
        ))?;
        if ext.value() > peak_ext {
            peak_ext = ext.value();
            peak_lam = nm * 1e-9;
        }
    }
    let re_eps = |lam_m: f64| -> f64 {
        au.ior_at(Length::new(lam_m))
            .map(|ior| metal_epsilon(&ior).re)
            .unwrap_or(f64::NAN)
    };
    let mut root = f64::NAN;
    let mut prev = re_eps(400e-9) + 2.0 * eps_m;
    for k in 1..=350 {
        let lam_m = (400.0 + k as f64) * 1e-9;
        let cur = re_eps(lam_m) + 2.0 * eps_m;
        if prev.signum() != cur.signum() {
            root = bisect(lam_m - 1e-9, lam_m, |l| re_eps(l) + 2.0 * eps_m)?;
            break;
        }
        prev = cur;
    }

    let mut series = Vec::new();
    for k in 0..=100 {
        let nm = 400.0 + 300.0 * k as f64 / 100.0;
        series.push((nm, sample(&tau_au, nm)));
    }
    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "au_colloid_transmittance",
            "wavelength (nm)",
            "transmittance (1)",
            series,
        )],
        checks: vec![
            Check::relative(
                "quasistatic extinction vs Mie small-particle limit (m^2)",
                &["PH-08-101"],
                (
                    Evidence::Convergence,
                    "x = 0.0304: exact Mie Q_ext pi a^2 approaches quasistatic k Im(alpha); difference is O(x^2)",
                ),
                qs_ext.value(),
                mie_ext,
                1e-2,
            ),
            Check::absolute(
                "quasistatic Q_ext = Q_sca + Q_abs residual (1)",
                &["PH-08-101"],
                (
                    Evidence::Invariant,
                    "extinction = scattering + absorption by construction of k Im(alpha) and k^4 |alpha|^2/(6 pi)",
                ),
                sum_residual,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "LSPR peak wavelength vs Re(eps)+2 eps_m=0 root (m)",
                &["PH-08-101"],
                (
                    Evidence::Analytic,
                    "extinction peak from the tabulated Au dielectric function compared with the bisection root of the quasistatic resonance condition",
                ),
                peak_lam,
                root,
                25.0e-9,
            ),
            Check::relative(
                "image Au red channel fraction (1)",
                &["PH-08-101"],
                (
                    Evidence::Analytic,
                    "pixels read back from the left half of the Camera image compared with the CIE integral of the Au colloid transmission",
                ),
                measured_au[0],
                expected_au[0],
                1e-3,
            ),
            Check::relative(
                "image Ag green channel fraction (1)",
                &["PH-08-101"],
                (
                    Evidence::Analytic,
                    "pixels read back from the right half of the Camera image compared with the CIE integral of the Ag colloid transmission",
                ),
                measured_ag[1],
                expected_ag[1],
                1e-3,
            ),
        ],
        ..LabOutput::default()
    })
}

fn run_fiber(p: &ParamSet) -> Result<LabOutput, LabError> {
    let delta_n = p.si_value("optmat.crystals.fiber_delta_n")?;
    let radius = Length::new(p.si_value("optmat.crystals.fiber_core_radius")?);
    // Power attenuation in m^-1 to dB/km.
    let loss = p.si_value("optmat.crystals.fiber_attenuation")? * 1.0e4 / std::f64::consts::LN_10;
    let n_core = 1.4585;
    let n_clad = n_core - delta_n;
    let wavelength = Length::new(589.0e-9);
    let na = ce(fiber::numerical_aperture(n_core, n_clad))?;
    let acceptance = ce(fiber::acceptance_angle(n_core, n_clad))?;
    // Independent geometric boundary: n_core cos(theta_core) = n_clad with Snell.
    let boundary = bisect(0.0, PI / 2.0, |a| {
        n_core * (1.0 - (a.sin() / n_core).powi(2)).max(0.0).sqrt() - n_clad
    })?;
    let _ = ce(fiber::v_number(radius, na, wavelength))?;
    let v_lp11 = fiber::cutoff_v(fiber::LpMode::Lp11);
    let j0_root = bisect(1.0, 4.0, j0)?;
    let length = Length::new(1000.0);
    let power0 = 1.0;
    let transmitted = ce(fiber::transmitted_power(power0, loss, length))?;
    let expected_transmitted = power0 * 10.0_f64.powf(-loss * (length.value() / 1000.0) / 10.0);

    // Angular acceptance disc image (x, y are launch angles -0.2..0.2 rad).
    const W: usize = 128;
    const H: usize = 128;
    let mut field = Vec::with_capacity(W * H);
    for row in 0..H {
        let ay = -0.2 + 0.4 * row as f64 / (H - 1) as f64;
        for col in 0..W {
            let ax = -0.2 + 0.4 * col as f64 / (W - 1) as f64;
            let angle = (ax * ax + ay * ay).sqrt();
            let guided = ce(fiber::meridional_ray_guided(angle, n_core, n_clad))?;
            field.push(if guided { transmitted } else { 0.0 });
        }
    }
    let image = LabImage::false_color(
        "fiber_acceptance",
        format!(
            "meridional-ray acceptance disc of a step-index fibre, launch angles -0.2..0.2 rad; false colour of transmitted power in 0..1 (loss {:.2} dB/km over 1 km)",
            loss
        ),
        W,
        H,
        &field,
        (0.0, 1.0),
    )?;
    // Read back the acceptance radius from decoded pixels.
    let mut max_r2 = 0.0_f64;
    for row in 0..H {
        let ay = -0.2 + 0.4 * row as f64 / (H - 1) as f64;
        for col in 0..W {
            let t = invert_false_color(image.pixels[row * W + col]);
            if t > 0.5 {
                let ax = -0.2 + 0.4 * col as f64 / (W - 1) as f64;
                max_r2 = max_r2.max(ax * ax + ay * ay);
            }
        }
    }
    let measured_radius = max_r2.sqrt();

    let mut accept_curve = Vec::new();
    for k in 0..=100 {
        let angle = -0.2 + 0.4 * k as f64 / 100.0;
        let guided = ce(fiber::meridional_ray_guided(angle, n_core, n_clad))?;
        accept_curve.push((angle, if guided { transmitted } else { 0.0 }));
    }
    let mut v_curve = Vec::new();
    for k in 0..=60 {
        let nm = 400.0 + 1200.0 * k as f64 / 60.0;
        let vv = ce(fiber::v_number(radius, na, Length::new(nm * 1e-9)))?;
        v_curve.push((nm, vv));
    }
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "fiber_guided_power",
                "launch angle (rad)",
                "transmitted power (W)",
                accept_curve,
            ),
            Series::new("fiber_v_number", "wavelength (nm)", "V (1)", v_curve),
        ],
        checks: vec![
            Check::absolute(
                "acceptance angle vs Snell/TIR geometry (rad)",
                &["PH-08-118"],
                (
                    Evidence::Analytic,
                    "boundary of n_core cos(theta_core) = n_clad with sin(theta_launch) = n_core sin(theta_core), solved by bisection",
                ),
                acceptance,
                boundary,
                1e-10,
            ),
            Check::relative(
                "LP11 cutoff V vs first zero of J0 (1)",
                &["PH-08-118"],
                (
                    Evidence::Analytic,
                    "zero of the Bessel function J0 found by bisection on echo_optmat::wave_optics::bessel::j0",
                ),
                v_lp11,
                j0_root,
                1e-8,
            ),
            Check::relative(
                "1 km transmitted power vs 10^(-loss L/10) (W)",
                &["PH-08-118"],
                (
                    Evidence::Analytic,
                    "Beer-Lambert attenuation P = P0 10^(-loss_dB * L_km / 10)",
                ),
                transmitted,
                expected_transmitted,
                1e-12,
            ),
            Check::absolute(
                "acceptance radius read back from image (rad)",
                &["PH-08-118"],
                (
                    Evidence::Analytic,
                    "outermost decoded pixel above 0.5 transmittance mapped by the caption angle grid equals the Snell/TIR acceptance angle",
                ),
                measured_radius,
                boundary,
                0.005,
            ),
        ],
        ..LabOutput::default()
    })
}

/// All labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "optmat.crystals_birefringence",
            title: "方解石くさびの複屈折色と位相差",
            terms: &["PH-08-034"],
            params: &[
                "optmat.crystals.delta_n",
                "optmat.crystals.thickness",
                "optmat.crystals.analyzer_angle",
            ],
            run: run_birefringence,
        },
        Lab {
            id: "optmat.crystals_rotation",
            title: "ショ糖溶液の旋光",
            terms: &["PH-08-035"],
            params: &[
                "optmat.crystals.specific_rotation",
                "optmat.crystals.concentration",
                "optmat.crystals.path_length",
            ],
            run: run_rotation,
        },
        Lab {
            id: "optmat.crystals_photoelastic",
            title: "曲げはりの光弾性しま",
            terms: &["PH-08-099"],
            params: &[
                "optmat.crystals.photoelastic_coefficient",
                "optmat.crystals.photoelastic_thickness",
                "optmat.crystals.photoelastic_stress",
            ],
            run: run_photoelastic,
        },
        Lab {
            id: "optmat.crystals_spr",
            title: "Kretschmann 配置の表面プラズモン共鳴",
            terms: &["PH-08-100"],
            params: &[
                "optmat.crystals.spr_film_thickness",
                "optmat.crystals.spr_damping_scale",
                "optmat.crystals.spr_prism_index",
            ],
            run: run_spr,
        },
        Lab {
            id: "optmat.crystals_lspr",
            title: "金・銀ナノ粒子コロイドの局在プラズモン発色",
            terms: &["PH-08-101"],
            params: &[
                "optmat.crystals.lspr_radius",
                "optmat.crystals.lspr_number_density",
            ],
            run: run_lspr,
        },
        Lab {
            id: "optmat.crystals_fiber",
            title: "光ファイバの開口数・V 数・伝送損失",
            terms: &["PH-08-118"],
            params: &[
                "optmat.crystals.fiber_delta_n",
                "optmat.crystals.fiber_core_radius",
                "optmat.crystals.fiber_attenuation",
            ],
            run: run_fiber,
        },
    ]
}
