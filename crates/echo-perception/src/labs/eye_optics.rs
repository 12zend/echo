//! Labs of T-0387: eye optics, accommodation, pupil, vergence, photoreception,
//! intraocular scatter, chromatic aberration and vitreous floaters.
//!
//! Terms: PH-16-001, PH-16-002, PH-16-003, PH-16-004, PH-16-005,
//! PH-16-009, PH-16-010, PH-16-031, PH-16-032, PH-16-033, PH-16-073

use core::f64::consts::PI;

use echo_core::spectral::cie1931_2deg;
use echo_core::units::{InverseLength, Length, Time};
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

use crate::eye_optics as eye;

// Parameter ids.
const P_R1: &str = "percept.cornea.anterior_radius";
const P_R2: &str = "percept.cornea.posterior_radius";
const P_FOCAL: &str = "percept.eye.focal_length";
const P_LCA: &str = "percept.eye.lca.scale";
const P_AGE: &str = "percept.observer.age";
const P_AMP: &str = "percept.accommodation.amplitude.scale";
const P_TAU_ACC: &str = "percept.accommodation.time_constant";
const P_IPD: &str = "percept.observer.ipd";
const P_PUPIL_SCALE: &str = "percept.pupil.diameter.scale";
const P_PUPIL_LATENCY: &str = "percept.pupil.latency";
const P_PUPIL_TAU: &str = "percept.pupil.time_constant";
const P_ETA: &str = "percept.photoreceptor.quantum_efficiency.scale";
const P_BLEACH: &str = "percept.photoreceptor.bleaching.rate.scale";
const P_STRAY: &str = "percept.eye.straylight.scale";
const P_FLOATERS: &str = "percept.vitreous.floater.count";
const P_FLOATER_SIZE: &str = "percept.vitreous.floater.diameter_scale";

const LAB_A_PARAMS: &[&str] = &[P_R1, P_R2, P_FOCAL, P_LCA];
const LAB_B_PARAMS: &[&str] = &[
    P_AGE,
    P_AMP,
    P_TAU_ACC,
    P_IPD,
    P_PUPIL_SCALE,
    P_PUPIL_LATENCY,
    P_PUPIL_TAU,
];
const LAB_C_PARAMS: &[&str] = &[P_ETA, P_BLEACH];
const LAB_D_PARAMS: &[&str] = &[P_STRAY];
const LAB_E_PARAMS: &[&str] = &[P_FLOATERS, P_FLOATER_SIZE];

fn len(p: &ParamSet, id: &str) -> Result<Length, LabError> {
    Ok(Length::new(p.si_value(id)?))
}

fn seconds(p: &ParamSet, id: &str) -> Result<Time, LabError> {
    Ok(Time::new(p.si_value(id)?))
}

// ---------------------------------------------------------------------------
// Independent numerical helpers (not called by the models)
// ---------------------------------------------------------------------------

/// Refracts a unit 2-D direction `(dz, dy)` at a surface normal `(nz, ny)`
/// using the vector form of Snell's law. Returns `(dz', dy')`.
fn snell_refract(
    (dz, dy): (f64, f64),
    (nz, ny): (f64, f64),
    n_before: f64,
    n_after: f64,
) -> Option<(f64, f64)> {
    let cos_i = -(dz * nz + dy * ny);
    if cos_i <= 0.0 {
        return None;
    }
    let eta = n_before / n_after;
    let sin2_t = eta * eta * (1.0 - cos_i * cos_i);
    if sin2_t >= 1.0 {
        return None;
    }
    let cos_t = (1.0 - sin2_t).sqrt();
    let k = eta * cos_i - cos_t;
    let tx = eta * dz + k * nz;
    let ty = eta * dy + k * ny;
    let norm = (tx * tx + ty * ty).sqrt();
    if norm > 0.0 {
        Some((tx / norm, ty / norm))
    } else {
        None
    }
}

/// Intersects a ray `(z0, y0) + t (dz, dy)` with a sphere centered at `zc`
/// (on the axis) of radius `r`; returns the first point with `t > 1e-12`.
fn hit_sphere(
    (z0, y0): (f64, f64),
    (dz, dy): (f64, f64),
    zc: f64,
    r: f64,
) -> Option<(f64, f64, f64)> {
    let rz = z0 - zc;
    let b = rz * dz + y0 * dy;
    let c = rz * rz + y0 * y0 - r * r;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let sq = disc.sqrt();
    for t in [-b - sq, -b + sq] {
        if t > 1e-12 {
            return Some((z0 + t * dz, y0 + t * dy, t));
        }
    }
    None
}

/// Exact vector-Snell paraxial power of a thick two-spherical-surface lens,
/// measured as `P = -n_out * (dy/dz) / y_in` for a ray parallel to the axis.
fn snell_two_surface_power(
    n_air: f64,
    n_cornea: f64,
    n_aqueous: f64,
    r1: f64,
    r2: f64,
    thickness: f64,
    height: f64,
) -> Result<f64, LabError> {
    let (mut pz, mut py) = (-1e-2, height);
    let (mut dz, mut dy) = (1.0, 0.0);
    // Anterior surface: vertex at z = 0, centre at z = r1.
    let (hx, hy, _) = hit_sphere((pz, py), (dz, dy), r1, r1.abs())
        .ok_or_else(|| LabError("anterior sphere miss".into()))?;
    let (nz, ny) = ((hx - r1) / r1.abs(), hy / r1.abs());
    let (tdz, tdy) = snell_refract((dz, dy), (nz, ny), n_air, n_cornea)
        .ok_or_else(|| LabError("anterior refraction failed".into()))?;
    (pz, py, dz, dy) = (hx, hy, tdz, tdy);
    // Posterior surface: vertex at z = thickness, centre at z = thickness + r2.
    let c2 = thickness + r2;
    let (hx2, hy2, _) = hit_sphere((pz, py), (dz, dy), c2, r2.abs())
        .ok_or_else(|| LabError("posterior sphere miss".into()))?;
    let (nz2, ny2) = ((hx2 - c2) / r2.abs(), hy2 / r2.abs());
    let (odz, ody) = snell_refract((dz, dy), (nz2, ny2), n_cornea, n_aqueous)
        .ok_or_else(|| LabError("posterior refraction failed".into()))?;
    if odz.abs() < 1e-15 {
        return Err(LabError("ray parallel to image plane".into()));
    }
    Ok(-n_aqueous * (ody / odz) / height)
}

/// Exact vector-Snell paraxial power of a single spherical refracting surface
/// (vertex at z = 0, centre at z = radius).
fn snell_single_surface_power(
    n_before: f64,
    n_after: f64,
    radius: f64,
    height: f64,
) -> Result<f64, LabError> {
    let (pz, py) = (-1e-2, height);
    let (dz, dy) = (1.0, 0.0);
    let (hx, hy, _) = hit_sphere((pz, py), (dz, dy), radius, radius.abs())
        .ok_or_else(|| LabError("single sphere miss".into()))?;
    let (nz, ny) = ((hx - radius) / radius.abs(), hy / radius.abs());
    let (odz, ody) = snell_refract((dz, dy), (nz, ny), n_before, n_after)
        .ok_or_else(|| LabError("single refraction failed".into()))?;
    if odz.abs() < 1e-15 {
        return Err(LabError("ray parallel to image plane".into()));
    }
    Ok(-n_after * (ody / odz) / height)
}

/// Independent RK4 integration of `dD/dt = (target - D) / tau` after a delay.
fn pupil_rk4(d0: f64, d1: f64, tau: f64, delay: f64, t: f64) -> f64 {
    if t <= delay {
        return d0;
    }
    let span = t - delay;
    let steps = ((span / 1e-3).ceil() as usize).max(1);
    let dt = span / steps as f64;
    let mut d = d0;
    for _ in 0..steps {
        let k1 = (d1 - d) / tau;
        let k2 = (d1 - (d + 0.5 * dt * k1)) / tau;
        let k3 = (d1 - (d + 0.5 * dt * k2)) / tau;
        let k4 = (d1 - (d + dt * k3)) / tau;
        d += dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
    }
    d
}

/// Independent RK4 integration of the saturated first-order accommodation ODE.
fn accommodation_rk4(demand: f64, initial: f64, tau: f64, a_max: f64, t: f64) -> f64 {
    let target = demand.min(a_max);
    let steps = ((t / 5e-4).ceil() as usize).max(1);
    let dt = t / steps as f64;
    let mut a = initial.min(a_max);
    for _ in 0..steps {
        let k1 = (target - a) / tau;
        let k2 = (target - (a + 0.5 * dt * k1)) / tau;
        let k3 = (target - (a + 0.5 * dt * k2)) / tau;
        let k4 = (target - (a + dt * k3)) / tau;
        a += dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
    }
    a
}

/// Independent thin-lens ray trace for the near point: find the object
/// distance where a ray of height `y = 1e-4 m` focuses on the retina plane.
fn near_point_by_ray(a_max_d: f64) -> Result<f64, LabError> {
    let p_relaxed = 60.0_f64;
    let d_image = 1.0 / p_relaxed;
    let p_max = p_relaxed + a_max_d;
    let height = 1e-4_f64;
    let residual = |d: f64| -> f64 {
        let slope_in = height / d;
        let slope_out = slope_in - p_max * height;
        height + slope_out * d_image
    };
    let (mut lo, mut hi) = (1e-3_f64, 1e2_f64);
    if residual(lo) < 0.0 || residual(hi) > 0.0 {
        return Err(LabError("near-point bracket failed".into()));
    }
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if residual(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// Independent RK4 integration of Beer-Lambert transmittance through a slab
/// of unit thickness with optical density `od`.
fn beer_lambert_transmittance(od: f64) -> f64 {
    let alpha = 10.0_f64.ln() * od;
    let steps = 400;
    let h = 1.0 / steps as f64;
    let mut trans = 1.0_f64;
    for _ in 0..steps {
        let k1 = -alpha * trans;
        let k2 = -alpha * (trans + 0.5 * h * k1);
        let k3 = -alpha * (trans + 0.5 * h * k2);
        let k4 = -alpha * (trans + h * k3);
        trans += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
    }
    trans
}

/// Independent Euler integration of `df/dt = -k f` for the bleaching curve.
fn bleaching_euler(k: f64, t: f64, dt: f64) -> f64 {
    let steps = (t / dt).round() as usize;
    let h = t / steps.max(1) as f64;
    let mut f = 1.0_f64;
    for _ in 0..steps {
        f += h * (-k * f);
    }
    f
}

/// Area of overlap of two discs of radii `a` and `b` separated by `r`.
fn disc_overlap_area(a: f64, b: f64, r: f64) -> f64 {
    if a <= 0.0 || b <= 0.0 {
        return 0.0;
    }
    if r >= a + b {
        return 0.0;
    }
    let (small, large) = if a <= b { (a, b) } else { (b, a) };
    if r <= large - small {
        return PI * small * small;
    }
    let r2 = r * r;
    let a2 = a * a;
    let b2 = b * b;
    let x = (r2 + a2 - b2) / (2.0 * r * a);
    let y = (r2 + b2 - a2) / (2.0 * r * b);
    let prod = (-r + a + b) * (r + a - b) * (r - a + b) * (r + a + b);
    a2 * x.clamp(-1.0, 1.0).acos() + b2 * y.clamp(-1.0, 1.0).acos() - 0.5 * prod.max(0.0).sqrt()
}

/// Finds the first local minimum of the in-focus PSF by scanning outward and
/// refining with a golden-section search.
fn first_psf_minimum(lambda: Length, pupil: Length) -> Result<f64, LabError> {
    let intensity = |theta: f64| -> Result<f64, LabError> {
        eye::psf_intensity(theta, lambda, pupil, InverseLength::new(0.0)).map_err(|e| LabError(e.0))
    };
    let step = 1e-6_f64;
    let mut i_prev2 = intensity(0.0)?;
    let mut i_prev = intensity(step)?;
    let mut found = None;
    for i in 2..=1000 {
        let theta = i as f64 * step;
        let current = intensity(theta)?;
        if current > i_prev && i_prev < i_prev2 {
            found = Some((theta - 2.0 * step, theta));
            break;
        }
        i_prev2 = i_prev;
        i_prev = current;
    }
    let (mut a, mut b) = found.ok_or_else(|| LabError("no PSF minimum found".into()))?;
    let gr = (5.0_f64.sqrt() - 1.0) / 2.0;
    let mut c = b - gr * (b - a);
    let mut d = a + gr * (b - a);
    let mut fc = intensity(c)?;
    let mut fd = intensity(d)?;
    for _ in 0..60 {
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - gr * (b - a);
            fc = intensity(c)?;
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + gr * (b - a);
            fd = intensity(d)?;
        }
    }
    Ok(0.5 * (a + b))
}

// ---------------------------------------------------------------------------
// Lab A: corneal refraction, retinal image, axial chromatic aberration
// ---------------------------------------------------------------------------

fn refraction_image(p: &ParamSet) -> Result<LabOutput, LabError> {
    let r1 = len(p, P_R1)?;
    let r2 = len(p, P_R2)?;
    let focal = len(p, P_FOCAL)?;
    let lca_scale = p.get_f64(P_LCA)?;

    let thickness = Length::new(eye::CORNEA_THICKNESS);
    let p_cornea = eye::cornea_power_thick(
        eye::AIR_INDEX,
        eye::CORNEA_INDEX,
        eye::AQUEOUS_INDEX,
        r1,
        r2,
        thickness,
    )
    .map_err(|e| LabError(e.0))?;
    let p_cornea_ref = eye::cornea_power_thick(
        eye::AIR_INDEX,
        eye::CORNEA_INDEX,
        eye::AQUEOUS_INDEX,
        Length::new(7.7e-3),
        Length::new(6.8e-3),
        thickness,
    )
    .map_err(|e| LabError(e.0))?;
    let delta_cornea = p_cornea.value() - p_cornea_ref.value();

    let p_ref_d = 60.0_f64;
    let n_ref = 1.336_f64;
    let power_at = |nm: f64| -> Result<f64, LabError> {
        let pc = eye::chromatic_power(
            Length::new(nm * 1e-9),
            InverseLength::new(p_ref_d),
            n_ref,
            lca_scale,
        )
        .map_err(|e| LabError(e.0))?;
        Ok(pc.value() + delta_cornea)
    };

    // Curve of total power against wavelength.
    let mut power_points = Vec::new();
    for step in 0..=28 {
        let nm = 420.0 + 10.0 * step as f64;
        power_points.push((nm, power_at(nm)?));
    }

    // Retinal image height against field angle.
    let mut height_points = Vec::new();
    for step in 0..=10 {
        let angle = 0.01 * step as f64;
        let h = eye::retinal_image_height(angle, focal).map_err(|e| LabError(e.0))?;
        height_points.push((angle, h.value() * 1e6));
    }

    // Render a white point source on the retina through the diffraction PSF
    // with wavelength-dependent defocus.
    const N: usize = 48;
    const NR: usize = 64;
    let half = 0.050e-3_f64;
    let theta_max = half * 2.0_f64.sqrt() / focal.value();
    let pupil = Length::new(3.0e-3);
    let cmf = cie1931_2deg();
    let wavelengths: Vec<f64> = (0..=30).map(|i| 400.0 + 10.0 * i as f64).collect();
    let cmfs: Vec<[f64; 3]> = wavelengths
        .iter()
        .map(|&nm| cmf.eval(Length::new(nm * 1e-9)))
        .collect();
    let mut profiles: Vec<Vec<f64>> = Vec::with_capacity(wavelengths.len());
    for &nm in &wavelengths {
        let lambda = Length::new(nm * 1e-9);
        let total_p = power_at(nm)?;
        let defocus = InverseLength::new(total_p - p_ref_d);
        let mut profile = Vec::with_capacity(NR);
        for ir in 0..NR {
            let theta = theta_max * ir as f64 / (NR - 1) as f64;
            let value =
                eye::psf_intensity(theta, lambda, pupil, defocus).map_err(|e| LabError(e.0))?;
            profile.push(value);
        }
        profiles.push(profile);
    }
    let mut xyz = vec![[0.0_f64; 3]; N * N];
    let center = (N - 1) as f64 / 2.0;
    for iy in 0..N {
        for ix in 0..N {
            let x = (ix as f64 - center) / center * half;
            let y = (iy as f64 - center) / center * half;
            let theta = (x * x + y * y).sqrt() / focal.value();
            let pos = (theta / theta_max).clamp(0.0, 1.0) * (NR - 1) as f64;
            let i0 = (pos.floor() as usize).min(NR - 2);
            let frac = pos - i0 as f64;
            let mut acc = [0.0_f64; 3];
            for (wi, &_nm) in wavelengths.iter().enumerate() {
                let weight = if wi == 0 || wi == 30 { 0.5 } else { 1.0 } * 10.0;
                let intensity = profiles[wi][i0] * (1.0 - frac) + profiles[wi][i0 + 1] * frac;
                let s = weight * intensity;
                for c in 0..3 {
                    acc[c] += s * cmfs[wi][c];
                }
            }
            xyz[iy * N + ix] = acc;
        }
    }
    let y_max = xyz.iter().map(|c| c[1]).fold(0.0_f64, f64::max);
    let white_y = if y_max > 0.0 { y_max / 0.9 } else { 1.0 };
    let image = LabImage::from_xyz_lit(
        "retinal_image",
        "等エネルギー白色点光源の網膜像（網膜面 0.10 mm 四方、最大輝度 = 0.9 の露出）",
        N,
        N,
        &xyz,
        white_y,
        echo_lab::color::equal_energy(),
    )?;

    // Independent checks.
    let ray_power = snell_two_surface_power(
        eye::AIR_INDEX,
        eye::CORNEA_INDEX,
        eye::AQUEOUS_INDEX,
        r1.value(),
        r2.value(),
        thickness.value(),
        1e-5,
    )?;
    let zero = first_psf_minimum(Length::new(555e-9), Length::new(3e-3))?;
    let airy_expected = 1.22 * 555e-9 / 3e-3;
    let radius = (n_ref - 1.0) / p_ref_d;
    let p_blue = snell_single_surface_power(1.0, 1.3372, radius, 1e-5)?;
    let p_red = snell_single_surface_power(1.0, 1.3311, radius, 1e-5)?;
    let delta_expected = (p_blue - p_red) * lca_scale;
    let delta_value = eye::chromatic_power(
        Length::new(486.1e-9),
        InverseLength::new(p_ref_d),
        n_ref,
        lca_scale,
    )
    .map_err(|e| LabError(e.0))?
    .value()
        - eye::chromatic_power(
            Length::new(656.3e-9),
            InverseLength::new(p_ref_d),
            n_ref,
            lca_scale,
        )
        .map_err(|e| LabError(e.0))?
        .value();

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "power_vs_wavelength",
                "wavelength (nm)",
                "ocular power (D = m^-1)",
                power_points,
            ),
            Series::new(
                "image_height",
                "field angle (rad)",
                "retinal image height (um)",
                height_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "cornea thick-lens power (D)",
                &["PH-16-002"],
                (
                    Evidence::Convergence,
                    "exact vector Snell ray trace through both spherical corneal surfaces at height 1e-5 m",
                ),
                p_cornea.value(),
                ray_power,
                1e-3,
            ),
            Check::relative(
                "first PSF zero angle (rad)",
                &["PH-16-010"],
                (
                    Evidence::Analytic,
                    "Airy first zero theta = 1.22 lambda / D at 555 nm, D = 3 mm",
                ),
                zero,
                airy_expected,
                1e-2,
            ),
            Check::relative(
                "chromatic power difference 486.1-656.3 nm (D)",
                &["PH-16-033"],
                (
                    Evidence::Convergence,
                    "Snell ray trace through a spherical surface with the card water indices 1.3372 and 1.3311",
                ),
                delta_value,
                delta_expected,
                2e-3,
            ),
        ],
        warnings: vec![
            "簡約眼（単一屈折面の色収差と回折積分）。Navarro 模型眼の面形状と眼の媒質分散の原典値は未照合。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab B: accommodation, pupil reflex and vergence
// ---------------------------------------------------------------------------

fn near_response(p: &ParamSet) -> Result<LabOutput, LabError> {
    let age = p.get_f64(P_AGE)?;
    let amp_scale = p.get_f64(P_AMP)?;
    let tau_acc = seconds(p, P_TAU_ACC)?;
    let ipd = len(p, P_IPD)?;
    let pupil_scale = p.get_f64(P_PUPIL_SCALE)?;
    let pupil_latency = seconds(p, P_PUPIL_LATENCY)?;
    let pupil_tau = seconds(p, P_PUPIL_TAU)?;

    let a_max = eye::accommodation_amplitude(age, amp_scale).map_err(|e| LabError(e.0))?;
    let near = eye::near_point(age, amp_scale).map_err(|e| LabError(e.0))?;

    // Pupil step from 6 mm (dark) to 2.5 mm (bright), scaled by the parameter.
    let d0 = Length::new(6.0e-3 * pupil_scale);
    let d1 = Length::new(2.5e-3 * pupil_scale);
    let mut pupil_points = Vec::new();
    for step in 0..=75 {
        let t = 0.02 * step as f64;
        let d = eye::pupil_step_response(d0, d1, Time::new(t), pupil_tau, pupil_latency)
            .map_err(|e| LabError(e.0))?;
        pupil_points.push((t, d.value() * 1e3));
    }

    // Accommodation step 2 D -> 4 D (0.5 m to 0.25 m) and a near target 0.06 m.
    let mut acc_far = Vec::new();
    let mut acc_near = Vec::new();
    for step in 0..=100 {
        let t = 0.01 * step as f64;
        let a_far = eye::accommodation_response(
            InverseLength::new(4.0),
            InverseLength::new(2.0),
            Time::new(t),
            tau_acc,
            a_max,
        )
        .map_err(|e| LabError(e.0))?;
        let a_near = eye::accommodation_response(
            InverseLength::new(1.0 / 0.06),
            InverseLength::new(2.0),
            Time::new(t),
            tau_acc,
            a_max,
        )
        .map_err(|e| LabError(e.0))?;
        acc_far.push((t, a_far.value()));
        acc_near.push((t, a_near.value()));
    }

    // Convergence angle against fixation distance.
    let mut vergence_points = Vec::new();
    for step in 0..=30 {
        let d = 0.1 + 0.2 * step as f64;
        let angle = eye::convergence_angle(ipd, Length::new(d)).map_err(|e| LabError(e.0))?;
        vergence_points.push((d, angle.to_degrees()));
    }

    // Independent checks.
    let near_ray = near_point_by_ray(a_max.value())?;
    let pupil_value = eye::pupil_step_response(d0, d1, Time::new(0.5), pupil_tau, pupil_latency)
        .map_err(|e| LabError(e.0))?
        .value()
        * 1e3;
    let pupil_expected = pupil_rk4(
        d0.value(),
        d1.value(),
        pupil_tau.value(),
        pupil_latency.value(),
        0.5,
    ) * 1e3;
    let acc_value = eye::accommodation_response(
        InverseLength::new(4.0),
        InverseLength::new(2.0),
        Time::new(0.3),
        tau_acc,
        a_max,
    )
    .map_err(|e| LabError(e.0))?
    .value();
    let acc_expected = accommodation_rk4(4.0, 2.0, tau_acc.value(), a_max.value(), 0.3);
    let d_test = 0.25_f64;
    let conv_value = eye::convergence_angle(ipd, Length::new(d_test)).map_err(|e| LabError(e.0))?;
    let e_half = 0.5 * ipd.value();
    let conv_expected = ((d_test * d_test - e_half * e_half) / (d_test * d_test + e_half * e_half))
        .clamp(-1.0, 1.0)
        .acos();
    let area_ratio = eye::pupil_area(Length::new(8.0e-3))
        .map_err(|e| LabError(e.0))?
        .value()
        / eye::pupil_area(Length::new(2.0e-3))
            .map_err(|e| LabError(e.0))?
            .value();

    let mut warnings = vec![
        "Hofstetter の調節力式と瞳孔径の経験式（T1）の係数は未照合。実験室は T0/T2 の一次系を示す。".into(),
    ];
    if (1.0 / 0.06) > a_max.value() {
        warnings.push(format!(
            "0.06 m の対象の調節要求 {:.2} D は調節力 {:.2} D を超え、ぼけが残る。",
            1.0 / 0.06,
            a_max.value()
        ));
    }

    Ok(LabOutput {
        series: vec![
            Series::new(
                "pupil_diameter",
                "time (s)",
                "pupil diameter (mm)",
                pupil_points,
            ),
            Series::new(
                "accommodation_far",
                "time (s)",
                "accommodation (D)",
                acc_far,
            ),
            Series::new(
                "accommodation_near",
                "time (s)",
                "accommodation (D)",
                acc_near,
            ),
            Series::new(
                "vergence_angle",
                "fixation distance (m)",
                "convergence angle (deg)",
                vergence_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "near point (m)",
                &["PH-16-003"],
                (
                    Evidence::Convergence,
                    "thin-lens ray trace with bisection on the object distance, relaxed power 60 D",
                ),
                near.value(),
                near_ray,
                1e-4,
            ),
            Check::relative(
                "pupil diameter at 0.5 s (mm)",
                &["PH-16-004"],
                (
                    Evidence::Convergence,
                    "RK4 integration of dD/dt = (D_target - D)/tau after the latency step (dt <= 1 ms)",
                ),
                pupil_value,
                pupil_expected,
                1e-4,
            ),
            Check::relative(
                "pupil area ratio D=8 mm / D=2 mm",
                &["PH-16-004"],
                (
                    Evidence::Analytic,
                    "area scales as D^2, so the ratio is 4^2 = 16",
                ),
                area_ratio,
                16.0,
                1e-12,
            ),
            Check::relative(
                "accommodation at 0.3 s after 2->4 D step (D)",
                &["PH-16-005"],
                (
                    Evidence::Convergence,
                    "RK4 integration of the saturated first-order ODE (dt <= 0.5 ms)",
                ),
                acc_value,
                acc_expected,
                1e-4,
            ),
            Check::absolute(
                "convergence angle at 0.25 m (rad)",
                &["PH-16-009"],
                (
                    Evidence::Analytic,
                    "angle between the two lines from the eyes at (+/-e/2, 0) to the target at (0, d)",
                ),
                conv_value,
                conv_expected,
                1e-9,
            ),
        ],
        warnings,
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab C: photoreception
// ---------------------------------------------------------------------------

fn photoreception(p: &ParamSet) -> Result<LabOutput, LabError> {
    let eta_scale = p.get_f64(P_ETA)?;
    let bleach_scale = p.get_f64(P_BLEACH)?;
    let eta = eye::ROD_QUANTUM_EFFICIENCY * eta_scale;
    if eta > 1.0 {
        return Err(LabError(format!(
            "scaled quantum efficiency {eta} exceeds 1"
        )));
    }
    // Lab exposure rate scale (constant-flux setting, not a physical default).
    let base_rate = 0.8_f64;
    let bleach_rate = base_rate * bleach_scale * eta_scale;

    let mut spectrum = Vec::new();
    for step in 0..=150 {
        let nm = 400.0 + 2.0 * step as f64;
        let od = eye::rod_optical_density(Length::new(nm * 1e-9)).map_err(|e| LabError(e.0))?;
        let a = eye::absorbance_from_optical_density(od).map_err(|e| LabError(e.0))?;
        spectrum.push((nm, a * eta));
    }
    let mut bleach_points = Vec::new();
    for step in 0..=100 {
        let t = 0.05 * step as f64;
        let f = eye::unbleached_fraction(bleach_rate, Time::new(t)).map_err(|e| LabError(e.0))?;
        bleach_points.push((t, f));
    }

    let lambda = Length::new(498e-9);
    let od_peak = eye::rod_optical_density(lambda).map_err(|e| LabError(e.0))?;
    let a_peak = eye::absorbance_from_optical_density(od_peak).map_err(|e| LabError(e.0))?;
    let t_rk4 = beer_lambert_transmittance(od_peak);
    let energy = eye::photon_energy(lambda)
        .map_err(|e| LabError(e.0))?
        .value();
    let f_analytic =
        eye::unbleached_fraction(bleach_rate, Time::new(1.0)).map_err(|e| LabError(e.0))?;
    let dt = 1e-3_f64;
    let f_rk4 = bleaching_euler(bleach_rate, 1.0, dt);
    let err_dt = (f_rk4 - f_analytic).abs();
    let f_half = bleaching_euler(bleach_rate, 1.0, 0.5 * dt);
    let err_half = (f_half - f_analytic).abs();
    let order = if err_dt > 0.0 && err_half > 0.0 {
        (err_dt / err_half).log2()
    } else {
        0.0
    };

    Ok(LabOutput {
        series: vec![
            Series::new(
                "rod_isomerization_spectrum",
                "wavelength (nm)",
                "isomerization probability per incident photon (1)",
                spectrum,
            ),
            Series::new(
                "bleaching",
                "time (s)",
                "unbleached pigment fraction (1)",
                bleach_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "photon energy at 498 nm (J)",
                &["PH-16-001"],
                (
                    Evidence::Analytic,
                    "E = hc/lambda with SI 2019 exact h and c (card value 3.989e-19 J)",
                ),
                energy,
                3.989e-19,
                1e-4,
            ),
            Check::relative(
                "rod absorbance at 498 nm",
                &["PH-16-001"],
                (
                    Evidence::Convergence,
                    "RK4 integration of Beer-Lambert dT/dz = -ln(10) OD T over a unit slab",
                ),
                a_peak,
                t_rk4,
                1e-8,
            ),
            Check::absolute(
                "absorbed + transmitted fraction",
                &["PH-16-001"],
                (
                    Evidence::Invariant,
                    "photon conservation: absorbed (model) + transmitted (RK4 Beer-Lambert) = 1",
                ),
                a_peak + t_rk4,
                1.0,
                1e-8,
            ),
            Check::relative(
                "unbleached fraction at 1 s",
                &["PH-16-001"],
                (
                    Evidence::Convergence,
                    "Euler integration of df/dt = -k f with dt = 1 ms",
                ),
                f_analytic,
                f_rk4,
                1e-3,
            ),
            Check::absolute(
                "Euler bleaching convergence order",
                &["PH-16-001"],
                (
                    Evidence::Convergence,
                    "observed order log2(err(dt)/err(dt/2)) against the exponential solution",
                ),
                order,
                1.0,
                0.05,
            ),
        ],
        warnings: vec![
            "桿体の吸収曲線はガウス型の T0 代用で、Dartnall テンプレートの係数と錐体（PH-16-012）は含まない。光学濃度の既定はカードの例示値。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab D: intraocular scatter and veiling glare
// ---------------------------------------------------------------------------

fn intraocular_scatter(p: &ParamSet) -> Result<LabOutput, LabError> {
    let scale = p.get_f64(P_STRAY)?;
    let k = 0.1 * scale;
    let half_width = 16;
    let n_kernel = 2 * half_width + 1;
    let kernel = eye::straylight_psf_2d(k, 1.0, 2.5, half_width).map_err(|e| LabError(e.0))?;
    let kernel_core =
        eye::straylight_psf_2d(0.0, 1.0, 2.5, half_width).map_err(|e| LabError(e.0))?;

    const N: usize = 48;
    let mut scene = vec![0.0_f64; N * N];
    for y in 0..N {
        for x in 0..N {
            if (20..28).contains(&x) && (20..28).contains(&y) {
                scene[y * N + x] = 1.0;
            }
        }
    }
    let out = eye::convolve_2d(&scene, N, N, &kernel, half_width).map_err(|e| LabError(e.0))?;

    let white_xyz = echo_lab::color::xyz_of(|_| 1.0);
    let v_max = out.iter().copied().fold(0.0_f64, f64::max);
    let white_y = if v_max > 0.0 && white_xyz[1] > 0.0 {
        v_max * white_xyz[1] * 0.08
    } else {
        1.0
    };
    let xyz: Vec<[f64; 3]> = out
        .iter()
        .map(|&v| [v * white_xyz[0], v * white_xyz[1], v * white_xyz[2]])
        .collect();
    let image = LabImage::from_xyz_lit(
        "scatter_glare",
        "等エネルギー白色の明るい小領域と眼内散乱のハロー（露出: 最大輝度の 12.5 倍を白に写像）",
        N,
        N,
        &xyz,
        white_y,
        echo_lab::color::equal_energy(),
    )?;

    let mut radial = Vec::new();
    let center_row = half_width * n_kernel;
    for r in 0..=half_width {
        radial.push((r as f64, kernel[center_row + half_width + r]));
    }
    let mut profile = Vec::new();
    for x in 0..N {
        profile.push((x as f64, out[24 * N + x]));
    }

    // Checks.
    let sum_kernel: f64 = kernel.iter().sum();
    let sum_core: f64 = kernel_core.iter().sum();
    let halo_fraction = sum_kernel - (1.0 - k) * sum_core;
    let sum_in: f64 = scene.iter().sum();
    let sum_out: f64 = out.iter().sum();
    let c = 0.8_f64;
    let veiled = eye::veiled_contrast(c, k).map_err(|e| LabError(e.0))?;
    let l_max = 0.9_f64;
    let l_min = 0.1_f64;
    let l_mean = 0.5 * (l_max + l_min);
    let max_v = l_max + k * l_mean;
    let min_v = l_min + k * l_mean;
    let expected_contrast = (max_v - min_v) / (max_v + min_v);

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "scatter_psf_radial",
                "radius (pixel)",
                "PSF weight (1)",
                radial,
            ),
            Series::new(
                "scattered_profile",
                "pixel x along center row",
                "retinal luminance (relative)",
                profile,
            ),
        ],
        checks: vec![
            Check::relative(
                "scattered halo energy fraction",
                &["PH-16-031"],
                (
                    Evidence::Analytic,
                    "integral of the wide Gaussian halo equals the scatter fraction k",
                ),
                halo_fraction,
                k,
                1e-6,
            ),
            Check::relative(
                "image energy after scatter convolution",
                &["PH-16-031"],
                (
                    Evidence::Invariant,
                    "scattering conserves total energy; sum(output)/sum(input) = 1",
                ),
                sum_out / sum_in,
                1.0,
                1e-7,
            ),
            Check::relative(
                "veiled Michelson contrast C=0.8, k=0.1*scale",
                &["PH-16-032"],
                (
                    Evidence::Analytic,
                    "Michelson contrast recomputed from the pixel luminances Lmax+kLm and Lmin+kLm",
                ),
                veiled,
                expected_contrast,
                1e-6,
            ),
        ],
        warnings: vec![
            "散乱カーネルはガウス型の現象論的模型。Vos 系の実測散乱関数と係数は未照合。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab E: vitreous floaters
// ---------------------------------------------------------------------------

fn floaters(p: &ParamSet) -> Result<LabOutput, LabError> {
    let count = p.get_f64(P_FLOATERS)?;
    let size_scale = p.get_f64(P_FLOATER_SIZE)?;
    const L_NODE: f64 = 0.017;
    let l_node = Length::new(L_NODE);
    let pupil = Length::new(3.0e-3);
    let d_base = 0.1e-3 * size_scale;
    let z_ref = Length::new(3.0e-3);

    let mut shadow_points = Vec::new();
    let mut angle_points = Vec::new();
    for step in 0..=12 {
        let z = 1e-3 * step as f64;
        let s = eye::floater_shadow_diameter(Length::new(d_base), Length::new(z), l_node)
            .map_err(|e| LabError(e.0))?;
        let theta = eye::floater_apparent_angle(Length::new(d_base), Length::new(z), l_node)
            .map_err(|e| LabError(e.0))?;
        shadow_points.push((z * 1e3, s.value() * 1e3));
        angle_points.push((z * 1e3, theta.to_degrees()));
    }

    let s_ref = eye::floater_shadow_diameter(Length::new(d_base), z_ref, l_node)
        .map_err(|e| LabError(e.0))?;
    let b_ref = eye::floater_blur_diameter(pupil, z_ref, l_node).map_err(|e| LabError(e.0))?;
    let a_sh = 0.5 * s_ref.value();
    let b_bl = 0.5 * b_ref.value().max(1e-12);

    // Diagnostic reference map of the shadow (blocked fraction).
    const ND: usize = 48;
    let half_retina = 0.6e-3_f64;
    let mut blocked = vec![0.0_f64; ND * ND];
    let dcenter = (ND - 1) as f64 / 2.0;
    for iy in 0..ND {
        for ix in 0..ND {
            let x = (ix as f64 - dcenter) / dcenter * half_retina;
            let y = (iy as f64 - dcenter) / dcenter * half_retina;
            let r = (x * x + y * y).sqrt();
            let overlap = disc_overlap_area(a_sh, b_bl, r);
            blocked[iy * ND + ix] = (overlap / (PI * b_bl * b_bl)).clamp(0.0, 1.0);
        }
    }
    let diag = LabImage::false_color(
        "floater_shadow",
        "参考例の網膜上の遮光率（無次元、0–0.25、d = 0.1 mm×倍率、z = 3 mm、瞳孔 3 mm）",
        ND,
        ND,
        &blocked,
        (0.0, 0.25),
    )?;

    // Observed visual field: sky with a luminance gradient and the floaters.
    // Only debris close to the retina is noticed: with a pupil of 3 mm the penumbra of a body
    // 3 mm in front of the retina is wider than its shadow and dims the field by a few percent.
    const N: usize = 193;
    let half_angle = 4.0 * PI / 180.0;
    let white_xyz = echo_lab::color::xyz_of(|_| 1.0);
    // (x, y) in units of the half field, size relative to the parameter, distance to the retina (m).
    let positions = [
        (0.0, 0.0, 1.0, 0.8e-3),
        (-0.40, 0.30, 0.7, 0.3e-3),
        (0.45, -0.35, 0.85, 0.5e-3),
        (-0.25, -0.45, 0.6, 0.2e-3),
        (0.10, 0.55, 0.75, 0.2e-3),
        (-0.60, -0.10, 0.9, 1.2e-3),
        (0.65, 0.40, 0.5, 0.3e-3),
        (-0.10, -0.65, 0.8, 3.0e-3),
    ];
    let n_floaters = count.round().max(0.0) as usize;
    let mut floaters: Vec<(f64, f64, f64, f64)> = Vec::new();
    for &(fx, fy, size_factor, depth) in positions.iter().take(n_floaters) {
        let d = Length::new(d_base * size_factor);
        let angle = eye::floater_apparent_angle(d, Length::new(depth), l_node)
            .map_err(|e| LabError(e.0))?;
        let blur = eye::floater_blur_diameter(pupil, Length::new(depth), l_node)
            .map_err(|e| LabError(e.0))?
            .value()
            / L_NODE;
        floaters.push((
            fx * half_angle,
            fy * half_angle,
            0.5 * angle,
            0.5 * blur.max(1e-9),
        ));
    }
    let center = (N - 1) as f64 / 2.0;
    let mut xyz = vec![[0.0_f64; 3]; N * N];
    for iy in 0..N {
        for ix in 0..N {
            let ax = (ix as f64 - center) / center * half_angle;
            let ay = (iy as f64 - center) / center * half_angle;
            let mut luminance = 1.0 - 0.25 * (iy as f64 / (N - 1) as f64);
            for &(fx, fy, a, b) in &floaters {
                let r = ((ax - fx).powi(2) + (ay - fy).powi(2)).sqrt();
                if r < a + b {
                    let blocked_frac = disc_overlap_area(a, b, r) / (PI * b * b);
                    luminance *= 1.0 - blocked_frac.clamp(0.0, 1.0);
                }
            }
            xyz[iy * N + ix] = [
                luminance * white_xyz[0],
                luminance * white_xyz[1],
                luminance * white_xyz[2],
            ];
        }
    }
    let edge_y = |i: usize| 1.0 - 0.25 * (i as f64 / (N - 1) as f64);
    let mid = (N - 1) / 2;
    let central_dimming = 1.0 - xyz[mid * N + mid][1] / (white_xyz[1] * edge_y(mid));
    let white_y = white_xyz[1].max(1e-12);
    let view = LabImage::from_xyz_lit(
        "floaters_view",
        "観測者の視野（等エネルギー白色の空、視野 ±4°、白 = 空の最大輝度、網膜の前 0.2–3 mm の浮遊物の影）",
        N,
        N,
        &xyz,
        white_y,
        echo_lab::color::equal_energy(),
    )?;

    // Checks.
    let app_rad = eye::floater_apparent_angle(Length::new(d_base), z_ref, l_node)
        .map_err(|e| LabError(e.0))?;
    let exact_rad = 2.0 * (d_base / (2.0 * (L_NODE - z_ref.value()))).atan();
    let s_zero = eye::floater_shadow_diameter(Length::new(d_base), Length::new(0.0), l_node)
        .map_err(|e| LabError(e.0))?;

    Ok(LabOutput {
        images: vec![view, diag],
        series: vec![
            Series::new(
                "shadow_diameter_vs_z",
                "distance from retina z (mm)",
                "retinal shadow diameter (mm)",
                shadow_points,
            ),
            Series::new(
                "apparent_angle_vs_z",
                "distance from retina z (mm)",
                "apparent angular diameter (deg)",
                angle_points,
            ),
        ],
        checks: vec![
            Check::absolute(
                "apparent angular diameter at d=0.1 mm, z=3 mm (deg)",
                &["PH-16-073"],
                (
                    Evidence::Analytic,
                    "exact subtended angle 2 atan(d / (2 (L_node - z))) at the nodal point",
                ),
                app_rad.to_degrees(),
                exact_rad.to_degrees(),
                1e-3,
            ),
            Check::relative(
                "retinal shadow diameter at z = 0 (m)",
                &["PH-16-073"],
                (
                    Evidence::Invariant,
                    "T0 limit z -> 0: the shadow on the retina equals the floater diameter d",
                ),
                s_zero.value(),
                d_base,
                1e-12,
            ),
            Check::absolute(
                "dimming read from the image behind the central floater (z = 0.8 mm)",
                &["PH-16-073"],
                (
                    Evidence::Analytic,
                    "solid angle of the floater over that of the pupil seen from the retina, (d L / (z p))^2",
                ),
                central_dimming,
                if n_floaters == 0 {
                    0.0
                } else {
                    (d_base * L_NODE / (0.8e-3 * pupil.value())).powi(2).min(1.0)
                },
                1e-9,
            ),
        ],
        warnings: vec![
            "浮遊物の数と深さは個人差が大きく、既定は例示の配置。L_node = 17 mm、瞳孔径 3 mm は模型眼の代表値（未照合）。".into(),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "perception.eye_optics.refraction_image",
            title: "角膜屈折・網膜像・眼の色収差",
            terms: &["PH-16-002", "PH-16-010", "PH-16-033"],
            params: LAB_A_PARAMS,
            run: refraction_image,
        },
        Lab {
            id: "perception.eye_optics.near_response",
            title: "調節・瞳孔反射・輻輳",
            terms: &["PH-16-003", "PH-16-004", "PH-16-005", "PH-16-009"],
            params: LAB_B_PARAMS,
            run: near_response,
        },
        Lab {
            id: "perception.eye_optics.photoreception",
            title: "桿体の光受容と漂白",
            terms: &["PH-16-001"],
            params: LAB_C_PARAMS,
            run: photoreception,
        },
        Lab {
            id: "perception.eye_optics.intraocular_scatter",
            title: "眼球内散乱と眼内迷光",
            terms: &["PH-16-031", "PH-16-032"],
            params: LAB_D_PARAMS,
            run: intraocular_scatter,
        },
        Lab {
            id: "perception.eye_optics.floaters",
            title: "飛蚊症（硝子体浮遊物の影）",
            terms: &["PH-16-073"],
            params: LAB_E_PARAMS,
            run: floaters,
        },
    ]
}
