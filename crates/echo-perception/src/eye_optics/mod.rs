//! Eye optics: photoreception absorption, corneal refraction, accommodation,
//! pupil reflex, vergence, retinal image formation, intraocular scatter, axial
//! chromatic aberration and vitreous floaters.
//!
//! All quantities are SI (`echo_core::units` where a named dimension exists).
//! Refractive power uses dioptres = m^-1. Angles are radians unless the name
//! says degrees.
//!
//! Terms: PH-16-001, PH-16-002, PH-16-003, PH-16-004, PH-16-005,
//! PH-16-009, PH-16-010, PH-16-031, PH-16-032, PH-16-033, PH-16-073

use core::f64::consts::PI;
use core::fmt;

use echo_core::units::{Area, Energy, InverseLength, Length, Time};

/// Error of an eye-optics model call (invalid wavelength, geometry, etc.).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OcularError(pub String);

impl fmt::Display for OcularError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for OcularError {}

fn err(message: impl Into<String>) -> OcularError {
    OcularError(message.into())
}

fn positive(value: f64, name: &str) -> Result<f64, OcularError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(err(format!(
            "{name} must be finite and positive, got {value}"
        )))
    }
}

fn non_negative(value: f64, name: &str) -> Result<f64, OcularError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(err(format!(
            "{name} must be finite and non-negative, got {value}"
        )))
    }
}

// ---------------------------------------------------------------------------
// PH-16-001 Photoreception
// ---------------------------------------------------------------------------

/// Planck constant, 6.62607015e-34 J s (SI 2019 exact, BIPM SI Brochure 9th ed.).
pub const PLANCK_CONSTANT: f64 = 6.626_070_15e-34;

/// Speed of light in vacuum, 299792458 m s^-1 (SI 2019 exact).
pub const SPEED_OF_LIGHT: f64 = 299_792_458.0;

/// Peak wavelength of rod photopigment (rhodopsin), 498 nm.
///
/// Source: PH-16-001 card (Dartnall template; primary reference unverified).
pub const ROD_PEAK_NM: f64 = 498.0;

/// Gaussian width of the rod absorbance template, 35 nm.
///
/// A smooth T0 placeholder for the Dartnall curve; the width is an unverified
/// model parameter until the cited template is entered from its source.
pub const ROD_BAND_SIGMA_NM: f64 = 35.0;

/// Peak optical density of the rod outer segment template for A(peak) = 0.5.
///
/// `-log10(0.5) = 0.30103`. The card's A = 0.5 is an illustrative value, not
/// a measured default; it is used only as the lab's baseline optical density.
pub const ROD_PEAK_OD: f64 = core::f64::consts::LOG10_2;

/// Rod quantum efficiency 0.67 (PH-16-001 card; bibliography unverified).
pub const ROD_QUANTUM_EFFICIENCY: f64 = 0.67;

/// Energy of one photon, `E = h c / lambda`.
///
/// Terms: PH-16-001
pub fn photon_energy(lambda: Length) -> Result<Energy, OcularError> {
    let l = positive(lambda.value(), "wavelength")?;
    Ok(Energy::new(PLANCK_CONSTANT * SPEED_OF_LIGHT / l))
}

/// Absorbance `A = 1 - 10^(-OD)` of a layer with optical density `od`.
///
/// Terms: PH-16-001
pub fn absorbance_from_optical_density(od: f64) -> Result<f64, OcularError> {
    let d = non_negative(od, "optical density")?;
    Ok(1.0 - 10.0_f64.powf(-d))
}

/// Direct transmittance `T = 10^(-OD)` of a layer with optical density `od`.
///
/// Terms: PH-16-001
pub fn optical_transmittance(od: f64) -> Result<f64, OcularError> {
    let d = non_negative(od, "optical density")?;
    Ok(10.0_f64.powf(-d))
}

/// Rod outer-segment optical density template `OD(lambda)`.
///
/// Gaussian band centered on the rod peak (498 nm). The shape is a T0
/// placeholder for the Dartnall photopigment template.
///
/// Terms: PH-16-001
pub fn rod_optical_density(lambda: Length) -> Result<f64, OcularError> {
    let l = positive(lambda.value(), "wavelength")?;
    let nm = l * 1e9;
    let x = (nm - ROD_PEAK_NM) / ROD_BAND_SIGMA_NM;
    Ok(ROD_PEAK_OD * (-0.5 * x * x).exp())
}

/// Rod photoisomerization rate per unit retinal area from a spectral photon flux.
///
/// `spectral_photon_flux(lambda_nm)` returns photons m^-2 s^-1 nm^-1. The
/// integral `N = integral Phi(lambda) A(lambda) eta dlambda` is evaluated on a
/// 1 nm grid over 380..=780 nm with the trapezoidal rule.
///
/// Terms: PH-16-001
pub fn rod_absorption_rate<F>(
    spectral_photon_flux: F,
    quantum_efficiency: f64,
) -> Result<f64, OcularError>
where
    F: Fn(f64) -> f64,
{
    let eta = positive(quantum_efficiency, "quantum efficiency")?;
    if eta > 1.0 {
        return Err(err(format!("quantum efficiency must be <= 1, got {eta}")));
    }
    let mut integral = 0.0;
    let mut previous = 0.0;
    let mut have_previous = false;
    for step in 0..=400 {
        let nm = 380.0 + step as f64;
        let od = rod_optical_density(Length::new(nm * 1e-9))?;
        let a = absorbance_from_optical_density(od)?;
        let phi = spectral_photon_flux(nm);
        if !(phi.is_finite() && phi >= 0.0) {
            return Err(err(format!(
                "spectral photon flux must be finite and non-negative, got {phi}"
            )));
        }
        let value = phi * a * eta;
        if have_previous {
            integral += 0.5 * (previous + value);
        }
        previous = value;
        have_previous = true;
    }
    Ok(integral)
}

/// Unbleached photopigment fraction `f(t) = exp(-k t)` of a first-order
/// bleaching model starting from the dark-adapted state `f(0) = 1`.
///
/// Terms: PH-16-001
pub fn unbleached_fraction(rate_per_second: f64, t: Time) -> Result<f64, OcularError> {
    let k = non_negative(rate_per_second, "bleaching rate")?;
    let time = non_negative(t.value(), "time")?;
    Ok((-k * time).exp())
}

// ---------------------------------------------------------------------------
// PH-16-002 Corneal refraction
// ---------------------------------------------------------------------------

/// Refractive index of air (standard-state approximation, PH-16-002 card).
pub const AIR_INDEX: f64 = 1.000;

/// Corneal refractive index (Gullstrand-type schematic eye, card value).
pub const CORNEA_INDEX: f64 = 1.376;

/// Aqueous humour refractive index (Gullstrand-type schematic eye, card value).
pub const AQUEOUS_INDEX: f64 = 1.336;

/// Central corneal thickness 0.5 mm (PH-16-002 card, bibliography unverified).
pub const CORNEA_THICKNESS: f64 = 0.5e-3;

/// Refractive power `(n' - n) / r` of a spherical refracting surface.
///
/// Sign convention: `r > 0` when the centre of curvature lies behind the
/// surface along the direction of light propagation.
///
/// Terms: PH-16-002
pub fn surface_power(
    index_before: f64,
    index_after: f64,
    radius: Length,
) -> Result<InverseLength, OcularError> {
    positive(index_before, "index_before")?;
    positive(index_after, "index_after")?;
    let r = radius.value();
    if !(r.is_finite() && r != 0.0) {
        return Err(err(format!("radius must be finite and non-zero, got {r}")));
    }
    Ok(InverseLength::new((index_after - index_before) / r))
}

/// Thick two-surface power of the cornea, `P = P1 + P2 - (d/n_c) P1 P2`.
///
/// Terms: PH-16-002
pub fn cornea_power_thick(
    index_air: f64,
    index_cornea: f64,
    index_aqueous: f64,
    radius_anterior: Length,
    radius_posterior: Length,
    thickness: Length,
) -> Result<InverseLength, OcularError> {
    let n_air = positive(index_air, "index_air")?;
    let n_c = positive(index_cornea, "index_cornea")?;
    let n_aq = positive(index_aqueous, "index_aqueous")?;
    let d = non_negative(thickness.value(), "corneal thickness")?;
    let p1 = surface_power(n_air, n_c, radius_anterior)?.value();
    let p2 = surface_power(n_c, n_aq, radius_posterior)?.value();
    Ok(InverseLength::new(p1 + p2 - (d / n_c) * p1 * p2))
}

// ---------------------------------------------------------------------------
// PH-16-003 Accommodation and PH-16-005 accommodation response
// ---------------------------------------------------------------------------

/// Hofstetter amplitude of accommodation intercept, 18.5 D (card; unverified).
pub const HOFSTETTER_INTERCEPT_D: f64 = 18.5;

/// Hofstetter amplitude of accommodation slope, 0.30 D per year (card; unverified).
pub const HOFSTETTER_SLOPE_D_PER_YEAR: f64 = 0.30;

/// Amplitude of accommodation from Hofstetter's average relation,
/// `A_max = (18.5 - 0.30 age) * scale`, clamped at zero for high age.
///
/// Terms: PH-16-003
pub fn accommodation_amplitude(age_years: f64, scale: f64) -> Result<InverseLength, OcularError> {
    let age = non_negative(age_years, "age")?;
    let s = non_negative(scale, "amplitude scale")?;
    let raw = HOFSTETTER_INTERCEPT_D - HOFSTETTER_SLOPE_D_PER_YEAR * age;
    Ok(InverseLength::new(raw.max(0.0) * s))
}

/// Near point distance `1 / A_max`; an error when the amplitude is zero.
///
/// Terms: PH-16-003
pub fn near_point(age_years: f64, scale: f64) -> Result<Length, OcularError> {
    let amplitude = accommodation_amplitude(age_years, scale)?.value();
    if amplitude <= 0.0 {
        return Err(err("accommodation amplitude is zero: no finite near point"));
    }
    Ok(Length::new(1.0 / amplitude))
}

/// First-order accommodation response starting from `initial` to a step demand,
/// saturated at `a_max`.
///
/// `A(t) = A_target - (A_target - A0) exp(-t / tau)`, with
/// `A_target = min(demand, a_max)` and `A0` clamped to `a_max`.
///
/// Terms: PH-16-003, PH-16-005
pub fn accommodation_response(
    demand: InverseLength,
    initial: InverseLength,
    t: Time,
    tau: Time,
    a_max: InverseLength,
) -> Result<InverseLength, OcularError> {
    let d = non_negative(demand.value(), "accommodation demand")?;
    let a0 = non_negative(initial.value(), "initial accommodation")?;
    let time = non_negative(t.value(), "time")?;
    let tau_s = positive(tau.value(), "time constant")?;
    let limit = non_negative(a_max.value(), "accommodation amplitude")?;
    let target = d.min(limit);
    let start = a0.min(limit);
    Ok(InverseLength::new(
        target - (target - start) * (-time / tau_s).exp(),
    ))
}

/// Blur angle `theta_blur = p * |delta P|` in radians for pupil diameter `p`
/// and defocus `delta P` (card PH-16-003).
///
/// Terms: PH-16-003
pub fn blur_angle(pupil_diameter: Length, defocus: InverseLength) -> Result<f64, OcularError> {
    let p = positive(pupil_diameter.value(), "pupil diameter")?;
    let dp = defocus.value();
    if !dp.is_finite() {
        return Err(err(format!("defocus must be finite, got {dp}")));
    }
    Ok(p * dp.abs())
}

// ---------------------------------------------------------------------------
// PH-16-004 Pupil reflex
// ---------------------------------------------------------------------------

/// Pupil area `pi (D/2)^2`.
///
/// Terms: PH-16-004
pub fn pupil_area(diameter: Length) -> Result<Area, OcularError> {
    let d = positive(diameter.value(), "pupil diameter")?;
    let r = 0.5 * d;
    Ok(Area::new(PI * r * r))
}

/// Retinal illuminance in trolands (Td = cd m^-2 times pupil area in mm^2).
///
/// Terms: PH-16-004
pub fn retinal_illuminance(
    luminance_cd_m2: f64,
    pupil_diameter: Length,
) -> Result<f64, OcularError> {
    let l = non_negative(luminance_cd_m2, "luminance")?;
    let area_mm2 = pupil_area(pupil_diameter)?.value() * 1e6;
    Ok(l * area_mm2)
}

/// First-order pupil diameter response with a pure latency before the step.
///
/// For `t <= latency` the diameter is `d0`; afterwards it moves towards `d1`
/// with time constant `tau` (PH-16-004 T2 dynamics).
///
/// Terms: PH-16-004
pub fn pupil_step_response(
    d0: Length,
    d1: Length,
    t: Time,
    tau: Time,
    latency: Time,
) -> Result<Length, OcularError> {
    let start = positive(d0.value(), "initial diameter")?;
    let target = positive(d1.value(), "target diameter")?;
    let time = non_negative(t.value(), "time")?;
    let tau_s = positive(tau.value(), "time constant")?;
    let delay = non_negative(latency.value(), "latency")?;
    if time <= delay {
        return Ok(Length::new(start));
    }
    let dt = time - delay;
    Ok(Length::new(target - (target - start) * (-dt / tau_s).exp()))
}

// ---------------------------------------------------------------------------
// PH-16-009 Vergence
// ---------------------------------------------------------------------------

/// Binocular convergence angle `2 atan(e / (2 d))` in radians.
///
/// `ipd` is the inter-pupillary distance and `distance` the fixation distance;
/// an infinite distance gives zero angle.
///
/// Terms: PH-16-009
pub fn convergence_angle(ipd: Length, distance: Length) -> Result<f64, OcularError> {
    let e = positive(ipd.value(), "inter-pupillary distance")?;
    let d = distance.value();
    if d.is_nan() || d <= 0.0 {
        return Err(err(format!("fixation distance must be positive, got {d}")));
    }
    if d.is_infinite() {
        return Ok(0.0);
    }
    Ok(2.0 * (e / (2.0 * d)).atan())
}

// ---------------------------------------------------------------------------
// PH-16-010 Retinal image formation, PH-16-033 chromatic aberration
// ---------------------------------------------------------------------------

/// Retinal image height `h' = f' tan(theta)` in metres (signed by `theta`).
///
/// Terms: PH-16-010
pub fn retinal_image_height(angle_rad: f64, focal_length: Length) -> Result<Length, OcularError> {
    let f = positive(focal_length.value(), "focal length")?;
    if !angle_rad.is_finite() || angle_rad.abs() >= 0.5 * PI {
        return Err(err(format!(
            "angle must be finite and within (-pi/2, pi/2), got {angle_rad}"
        )));
    }
    Ok(Length::new(f * angle_rad.tan()))
}

/// Ocular refractive index model `n(lambda)` for the axial chromatic model.
///
/// Cauchy dispersion calibrated to the PH-16-033 card's water values:
/// `n(486.1 nm) = 1.3372`, `n(656.3 nm) = 1.3311` (Hale & Querry 1973,
/// unverified; water is a substitute for eye media). The absolute value is
/// anchored to `n(589 nm) = 1.336` (card representative eye index).
///
/// Terms: PH-16-033
pub fn eye_refractive_index(lambda: Length) -> Result<f64, OcularError> {
    let l = positive(lambda.value(), "wavelength")?;
    let inv1 = 1.0 / (486.1e-9_f64).powi(2);
    let inv2 = 1.0 / (656.3e-9_f64).powi(2);
    let b = (1.3372 - 1.3311) / (inv1 - inv2);
    let a = 1.336 - b / (589.0e-9_f64).powi(2);
    Ok(a + b / (l * l))
}

/// Effective single-surface ocular power at wavelength `lambda`:
/// `P(lambda) = P_ref [1 + lca_scale (n(lambda) - n_ref) / (n_ref - 1)]`.
///
/// `lca_scale = 0` is the achromatic T0 limit.
///
/// Terms: PH-16-033
pub fn chromatic_power(
    lambda: Length,
    reference_power: InverseLength,
    reference_index: f64,
    lca_scale: f64,
) -> Result<InverseLength, OcularError> {
    let p_ref = positive(reference_power.value(), "reference power")?;
    let n_ref = positive(reference_index, "reference index")?;
    if n_ref <= 1.0 {
        return Err(err(format!(
            "reference index must be greater than 1, got {n_ref}"
        )));
    }
    let scale = non_negative(lca_scale, "lca scale")?;
    let n = eye_refractive_index(lambda)?;
    Ok(InverseLength::new(
        p_ref * (1.0 + scale * (n - n_ref) / (n_ref - 1.0)),
    ))
}

/// Bessel function J0(x) (series for |x| <= 16, asymptotic beyond).
fn bessel_j0(x: f64) -> f64 {
    let ax = x.abs();
    if ax <= 16.0 {
        let y = -0.25 * x * x;
        let mut sum = 1.0;
        let mut term = 1.0;
        let mut max_term = 1.0_f64;
        for m in 1..=80 {
            let mf = m as f64;
            term *= y / (mf * mf);
            sum += term;
            max_term = max_term.max(term.abs());
            if m > 20 && term.abs() < 1e-17 * max_term {
                break;
            }
        }
        sum
    } else {
        let omega = ax - PI / 4.0;
        let prefactor = (2.0 / (PI * ax)).sqrt();
        let c = omega.cos();
        let s = omega.sin();
        let inv = 1.0 / ax;
        let p = 1.0 - 9.0 / 128.0 * inv * inv;
        let q = inv / 8.0;
        prefactor * (c * p + s * q)
    }
}

/// Point-spread intensity at angle `theta_rad` for a circular pupil of
/// diameter `pupil_diameter`, wavelength `lambda` and defocus `defocus`.
///
/// The amplitude is the diffraction integral over the pupil with a quadratic
/// defocus phase; the on-axis in-focus value is normalised to 1.
///
/// Terms: PH-16-010, PH-16-033
pub fn psf_intensity(
    theta_rad: f64,
    lambda: Length,
    pupil_diameter: Length,
    defocus: InverseLength,
) -> Result<f64, OcularError> {
    if !theta_rad.is_finite() {
        return Err(err(format!("theta must be finite, got {theta_rad}")));
    }
    let l = positive(lambda.value(), "wavelength")?;
    let d = positive(pupil_diameter.value(), "pupil diameter")?;
    let dp = defocus.value();
    if !dp.is_finite() {
        return Err(err(format!("defocus must be finite, got {dp}")));
    }
    let a = 0.5 * d;
    let z = 2.0 * PI / l * a * theta_rad.sin();
    let phase = PI * dp * a * a / l;
    const N: usize = 64;
    let h = 1.0 / N as f64;
    let mut re = 0.0;
    let mut im = 0.0;
    for i in 0..=N {
        let x = i as f64 * h;
        let weight = if i == 0 || i == N {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        } * h
            / 3.0;
        let base = 2.0 * x * bessel_j0(z * x);
        let ph = phase * x * x;
        re += weight * base * ph.cos();
        im += weight * base * ph.sin();
    }
    Ok(re * re + im * im)
}

// ---------------------------------------------------------------------------
// PH-16-031 Intraocular scatter, PH-16-032 veiling glare
// ---------------------------------------------------------------------------

/// Two-dimensional intraocular scattering point-spread kernel on a square
/// pixel grid with `half_width` pixels on either side of the centre.
///
/// `k` is the fraction scattered into the wide halo; the rest stays in the
/// narrow core. Both components are normalised 2-D Gaussians sampled at pixel
/// centres. The kernel is row-major with side `2 * half_width + 1`.
///
/// Terms: PH-16-031
pub fn straylight_psf_2d(
    k: f64,
    sigma_core_px: f64,
    sigma_halo_px: f64,
    half_width: usize,
) -> Result<Vec<f64>, OcularError> {
    let k = non_negative(k, "scatter fraction")?;
    if k > 1.0 {
        return Err(err(format!("scatter fraction must be <= 1, got {k}")));
    }
    let sc = positive(sigma_core_px, "core sigma")?;
    let sh = positive(sigma_halo_px, "halo sigma")?;
    let n = 2 * half_width + 1;
    let mut kernel = vec![0.0; n * n];
    let gaussian =
        |r2: f64, sigma: f64| (-0.5 * r2 / (sigma * sigma)).exp() / (2.0 * PI * sigma * sigma);
    for j in 0..n {
        for i in 0..n {
            let dx = i as f64 - half_width as f64;
            let dy = j as f64 - half_width as f64;
            let r2 = dx * dx + dy * dy;
            kernel[j * n + i] = (1.0 - k) * gaussian(r2, sc) + k * gaussian(r2, sh);
        }
    }
    Ok(kernel)
}

/// Convolves a scalar image with an odd square kernel, treating out-of-bounds
/// pixels as zero.
///
/// Terms: PH-16-031
pub fn convolve_2d(
    image: &[f64],
    width: usize,
    height: usize,
    kernel: &[f64],
    half_width: usize,
) -> Result<Vec<f64>, OcularError> {
    if width == 0 || height == 0 || image.len() != width * height {
        return Err(err("image size does not match width * height"));
    }
    let n = 2 * half_width + 1;
    if kernel.len() != n * n {
        return Err(err("kernel size does not match half_width"));
    }
    let mut out = vec![0.0; image.len()];
    for y in 0..height {
        for x in 0..width {
            let mut sum = 0.0;
            for ky in 0..n {
                let sy = y as isize + ky as isize - half_width as isize;
                if sy < 0 || sy >= height as isize {
                    continue;
                }
                let row_in = sy as usize * width;
                let row_k = ky * n;
                for kx in 0..n {
                    let sx = x as isize + kx as isize - half_width as isize;
                    if sx < 0 || sx >= width as isize {
                        continue;
                    }
                    sum += image[row_in + sx as usize] * kernel[row_k + kx];
                }
            }
            out[y * width + x] = sum;
        }
    }
    Ok(out)
}

/// Michelson contrast after adding a uniform veil of fraction `k` of the mean
/// luminance: `C' = C / (1 + k)`.
///
/// Terms: PH-16-032
pub fn veiled_contrast(contrast: f64, k: f64) -> Result<f64, OcularError> {
    if !(contrast.is_finite() && contrast >= 0.0) {
        return Err(err(format!(
            "contrast must be finite and >= 0, got {contrast}"
        )));
    }
    let k = non_negative(k, "veil fraction")?;
    Ok(contrast / (1.0 + k))
}

// ---------------------------------------------------------------------------
// PH-16-073 Vitreous floaters
// ---------------------------------------------------------------------------

fn floater_geometry(
    floater_diameter: Length,
    z_from_retina: Length,
    node_to_retina: Length,
) -> Result<(f64, f64, f64), OcularError> {
    let d = positive(floater_diameter.value(), "floater diameter")?;
    let l = positive(node_to_retina.value(), "node-to-retina distance")?;
    let z = z_from_retina.value();
    if !(z.is_finite() && z >= 0.0 && z < l) {
        return Err(err(format!(
            "floater distance z must satisfy 0 <= z < L_node, got z={z}, L_node={l}"
        )));
    }
    Ok((d, z, l))
}

/// Apparent angular diameter of a floater seen through the nodal point,
/// `theta = d / (L_node - z)` in radians (small-angle T0 geometry).
///
/// Terms: PH-16-073
pub fn floater_apparent_angle(
    floater_diameter: Length,
    z_from_retina: Length,
    node_to_retina: Length,
) -> Result<f64, OcularError> {
    let (d, z, l) = floater_geometry(floater_diameter, z_from_retina, node_to_retina)?;
    Ok(d / (l - z))
}

/// Diameter of the floater's shadow on the retina, `s = d L_node / (L_node - z)`.
///
/// Terms: PH-16-073
pub fn floater_shadow_diameter(
    floater_diameter: Length,
    z_from_retina: Length,
    node_to_retina: Length,
) -> Result<Length, OcularError> {
    let (d, z, l) = floater_geometry(floater_diameter, z_from_retina, node_to_retina)?;
    Ok(Length::new(d * l / (l - z)))
}

/// Penumbra (blur) diameter of a floater shadow cast through a pupil of
/// diameter `pupil_diameter`: `b = pupil * z / (L_node - z)`, by similar triangles from a point of
/// the floater to the edges of the pupil, taken at the nodal distance.
///
/// Terms: PH-16-073
pub fn floater_blur_diameter(
    pupil_diameter: Length,
    z_from_retina: Length,
    node_to_retina: Length,
) -> Result<Length, OcularError> {
    let p = positive(pupil_diameter.value(), "pupil diameter")?;
    let l = positive(node_to_retina.value(), "node-to-retina distance")?;
    let z = non_negative(z_from_retina.value(), "floater distance")?;
    if z >= l {
        return Err(err(format!(
            "floater distance z must be smaller than L_node, got z={z}, L_node={l}"
        )));
    }
    Ok(Length::new(p * z / (l - z)))
}
