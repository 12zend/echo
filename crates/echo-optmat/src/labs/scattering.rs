//! Phenomenon labs of scattering (T-0353, ADR-0008).
//!
//! The labs cover general, elastic and inelastic scattering, forward and backward
//! scattering, atmospheric scattering and sunset reddening, attenuation, phase, and phase and
//! group velocity.
//!
//! Terms: PH-08-012, PH-08-015, PH-08-016, PH-08-017, PH-08-018, PH-08-019, PH-08-020,
//! PH-08-023, PH-08-025, PH-08-028, PH-08-030, PH-08-039, PH-08-040

use std::f64::consts::{PI, TAU};

use echo_core::units::{Length, Temperature, Velocity};
use echo_lab::color::xyz_of;
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::dispersion::Glass;
use crate::emission::measured_sun::SolarSpectrumTable;
use crate::emission::planck::PlanckConstants;
use crate::scattering::{ScatteringError, atmosphere, attenuation, dispersion, inelastic, phase};

/// Fixed exposure of the sky images: luminance mapped to display white, in the SI radiance
/// units of the measured Sun (W sr^-1 m^-2 m^-1) summed on the 1 nm colour grid.
const SKY_WHITE_Y: f64 = 3.0e14;

/// Fixed exposure of the sunset image (same units as [`SKY_WHITE_Y`]).
const SUNSET_WHITE_Y: f64 = 4.0e14;

/// Fixed exposure of the white-light fringe image (same units as [`SKY_WHITE_Y`]).
const FRINGE_WHITE_Y: f64 = 4.0e15;

/// Refractive index of water near 589 nm at 20 °C (Hale & Querry 1973, card PH-08-015).
const WATER_INDEX: f64 = 1.333;

/// BK7 Sellmeier coefficients from `data/optics/glass/N-BK7.toml` (SCHOTT datasheet), repeated
/// here as the independent expected-value path for the group velocity check.
const BK7_B: [f64; 3] = [1.039_612_12, 0.231_792_344, 1.010_469_45];
/// Squared resonance wavelengths of BK7 in µm² (same source).
const BK7_C_UM2: [f64; 3] = [0.006_000_698_67, 0.020_017_914_4, 103.560_653];

fn sc<T>(result: Result<T, ScatteringError>) -> Result<T, LabError> {
    result.map_err(lab_err)
}

/// Composites Simpson's rule on `[a, b]` with an even number of intervals.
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

/// Adaptive Simpson integration on `[a, b]` with absolute tolerance `eps`.
fn adaptive_simpson(a: f64, b: f64, f: &impl Fn(f64) -> f64, eps: f64) -> f64 {
    let fa = f(a);
    let fb = f(b);
    let m = 0.5 * (a + b);
    let fm = f(m);
    let whole = (b - a) / 6.0 * (fa + 4.0 * fm + fb);
    adaptive_rec(f, a, b, fa, fm, fb, whole, eps, 30)
}

#[allow(clippy::too_many_arguments)]
fn adaptive_rec(
    f: &impl Fn(f64) -> f64,
    a: f64,
    b: f64,
    fa: f64,
    fm: f64,
    fb: f64,
    whole: f64,
    eps: f64,
    depth: u32,
) -> f64 {
    let m = 0.5 * (a + b);
    let lm = 0.5 * (a + m);
    let rm = 0.5 * (m + b);
    let flm = f(lm);
    let frm = f(rm);
    let left = (m - a) / 6.0 * (fa + 4.0 * flm + fm);
    let right = (b - m) / 6.0 * (fm + 4.0 * frm + fb);
    let delta = left + right - whole;
    if depth == 0 || delta.abs() <= 15.0 * eps {
        left + right + delta / 15.0
    } else {
        adaptive_rec(f, a, m, fa, flm, fm, left, eps * 0.5, depth - 1)
            + adaptive_rec(f, m, b, fm, frm, fb, right, eps * 0.5, depth - 1)
    }
}

/// Analytic forward-hemisphere fraction of `p_HG`, written independently in the check.
fn analytic_forward_fraction(g: f64) -> f64 {
    if g.abs() < 1e-8 {
        0.5 + 0.75 * g
    } else {
        (1.0 - g * g) / (2.0 * g) * (1.0 / (1.0 - g) - 1.0 / (1.0 + g * g).sqrt())
    }
}

/// Linear interpolation of a table sampled at 1 nm from 360 to 830 nm.
fn sample_1nm(values: &[f64], nm: f64) -> f64 {
    let last = values.len().saturating_sub(1);
    if values.is_empty() {
        return 0.0;
    }
    let pos = (nm - 360.0).clamp(0.0, last as f64);
    let i = (pos.floor() as usize).min(last);
    if i >= last {
        return values[i];
    }
    let f = pos - i as f64;
    values[i] * (1.0 - f) + values[i + 1] * f
}

/// Measured solar disk-mean radiance sampled at integer nanometres 360..=830.
fn sun_radiance_1nm(p: &ParamSet) -> Result<Vec<f64>, LabError> {
    let table = SolarSpectrumTable::nnlssi1_quiet_sun_visible().map_err(lab_err)?;
    let disk = table.disk_mean(p).map_err(lab_err)?;
    let bins = disk.radiance();
    if bins.is_empty() {
        return Err(LabError("empty solar spectrum".into()));
    }
    let mut values = Vec::with_capacity(471);
    for i in 0..=470 {
        let idx = i.min(bins.len() - 1);
        let value = bins
            .get(idx)
            .ok_or_else(|| LabError("solar bin missing".into()))?
            .value();
        values.push(value);
    }
    Ok(values)
}

fn run_phase(p: &ParamSet) -> Result<LabOutput, LabError> {
    let g = p.get_f64("optmat.scattering.phase_asymmetry_g")?;
    let _ = sc(phase::henyey_greenstein(0.0, g))?;
    let pfn = |mu: f64| phase::henyey_greenstein(mu, g).unwrap_or(f64::NAN);
    let norm = 2.0 * PI * adaptive_simpson(-1.0, 1.0, &pfn, 1e-12);
    let mean_cos = 2.0 * PI * adaptive_simpson(-1.0, 1.0, &|mu| mu * pfn(mu), 1e-12);
    let forward = 2.0 * PI * adaptive_simpson(0.0, 1.0, &pfn, 1e-12);
    let backward = 2.0 * PI * adaptive_simpson(-1.0, 0.0, &pfn, 1e-12);
    let forward_expected = analytic_forward_fraction(g);
    let backward_expected = 1.0 - forward_expected;

    let mut curve = Vec::with_capacity(181);
    for deg in 0..=180 {
        let theta = (deg as f64).to_radians();
        let value = sc(phase::henyey_greenstein(theta.cos(), g))?;
        curve.push((deg as f64, value));
    }
    let mut warnings = Vec::new();
    if g < 0.0 {
        warnings.push("g < 0 is a counterfactual backward-scattering medium".to_string());
    }
    Ok(LabOutput {
        series: vec![Series::new(
            "phase_function",
            "scattering angle (deg)",
            "p_HG (sr^-1)",
            curve,
        )],
        checks: vec![
            Check::absolute(
                "phase function normalization (1)",
                &["PH-08-012"],
                (
                    Evidence::Analytic,
                    "2π∫_{-1}^{1} p_HG(μ) dμ = 1 over the sphere",
                ),
                norm,
                1.0,
                1e-9,
            ),
            Check::absolute(
                "mean cosine <cos theta> (1)",
                &["PH-08-019"],
                (
                    Evidence::Analytic,
                    "first moment of the Henyey-Greenstein phase function ⟨μ⟩ = g",
                ),
                mean_cos,
                g,
                1e-9,
            ),
            Check::absolute(
                "forward-hemisphere scattering fraction (1)",
                &["PH-08-019"],
                (
                    Evidence::Analytic,
                    "2π∫_0^1 p_HG dμ = (1−g²)/(2g)[1/(1−g) − 1/√(1+g²)]",
                ),
                forward,
                forward_expected,
                1e-9,
            ),
            Check::absolute(
                "backward-hemisphere scattering fraction (1)",
                &["PH-08-020"],
                (
                    Evidence::Analytic,
                    "2π∫_{-1}^0 p_HG dμ = 1 − forward-hemisphere fraction",
                ),
                backward,
                backward_expected,
                1e-9,
            ),
        ],
        warnings,
        ..LabOutput::default()
    })
}

/// Exact Brillouin shift (Hz) from conservation of photon energy and momentum with a linear
/// acoustic branch `ω_a = v_a q`, solved by bisection independently of the first-order formula.
fn exact_brillouin_shift_hz(
    lambda0: f64,
    n: f64,
    sound_speed: f64,
    angle: f64,
    c: f64,
) -> Result<f64, LabError> {
    let omega0 = TAU * c / lambda0;
    let k0 = n * omega0 / c;
    let residual = |omega_s: f64| {
        let ks = n * omega_s / c;
        let q = (k0 * k0 + ks * ks - 2.0 * k0 * ks * angle.cos())
            .max(0.0)
            .sqrt();
        omega_s - omega0 + sound_speed * q
    };
    let mut lo = 0.5 * omega0;
    let mut hi = 1.5 * omega0;
    if residual(lo) > 0.0 || residual(hi) < 0.0 {
        return Err(LabError("Brillouin root bracket failed".into()));
    }
    for _ in 0..120 {
        let mid = 0.5 * (lo + hi);
        if residual(mid) > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Ok((omega0 - 0.5 * (lo + hi)) / TAU)
}

fn run_inelastic(p: &ParamSet) -> Result<LabOutput, LabError> {
    let constants = PlanckConstants::from_params(p)?;
    let shift = p.si_value("optmat.scattering.raman_shift_wavenumber")?;
    let sound = Velocity::new(p.si_value("optmat.scattering.brillouin_sound_speed")?);
    let temperature = Temperature::new(p.si_value("optmat.scattering.temperature")?);
    let c = constants.c.value();
    let h = constants.h.value();
    let k_b = constants.k_b.value();
    let lambda0 = Length::new(532e-9);

    let elastic = sc(inelastic::elastic_scatter(lambda0))?;
    let raman_s = sc(inelastic::raman_scatter(lambda0, shift, true))?;
    let raman_as = sc(inelastic::raman_scatter(lambda0, shift, false))?;
    let ratio = sc(inelastic::raman_intensity_ratio(
        lambda0,
        shift,
        temperature,
        &constants,
    ))?;
    let bri_s = sc(inelastic::brillouin_scatter(
        lambda0,
        WATER_INDEX,
        sound,
        PI,
        true,
        constants.c,
    ))?;
    let bri_as = sc(inelastic::brillouin_scatter(
        lambda0,
        WATER_INDEX,
        sound,
        PI,
        false,
        constants.c,
    ))?;
    let bri_shift = sc(inelastic::brillouin_frequency_shift(
        WATER_INDEX,
        sound,
        lambda0,
        PI,
    ))?;
    let bri_ratio = sc(inelastic::anti_stokes_ratio(
        echo_core::units::Frequency::new(c / lambda0.value()),
        bri_shift,
        temperature,
        &constants,
    ))?;

    let lam_s_nm = raman_s.outgoing.value() * 1e9;
    let lam_as_nm = raman_as.outgoing.value() * 1e9;
    let mut raman_curve = Vec::with_capacity(581);
    for i in 0..=580 {
        let nm = 430.0 + 0.5 * i as f64;
        let gauss = |center: f64, width: f64| (-0.5 * ((nm - center) / width).powi(2)).exp();
        let total = gauss(532.0, 0.45)
            + 0.45 * gauss(lam_s_nm, 0.45)
            + 0.45 * ratio * gauss(lam_as_nm, 0.45)
            + 1e-12;
        raman_curve.push((nm, total.log10()));
    }

    let offset_s_pm = (bri_s.outgoing.value() - lambda0.value()) * 1e12;
    let offset_as_pm = (bri_as.outgoing.value() - lambda0.value()) * 1e12;
    let mut brillouin_curve = Vec::with_capacity(401);
    for i in 0..=400 {
        let pm = -20.0 + 0.1 * i as f64;
        let gauss = |center: f64, width: f64| (-0.5 * ((pm - center) / width).powi(2)).exp();
        let total = gauss(0.0, 0.18)
            + 0.45 * gauss(offset_s_pm, 0.18)
            + 0.45 * bri_ratio * gauss(offset_as_pm, 0.18)
            + 1e-12;
        brillouin_curve.push((pm, total.log10()));
    }

    let lambda_s = raman_s.outgoing.value();
    let lambda_as = raman_as.outgoing.value();
    let residual_s = ((c / lambda0.value() - c / lambda_s) - c * shift).abs() / (c * shift);
    let residual_as = ((c / lambda_as - c / lambda0.value()) - c * shift).abs() / (c * shift);
    let shift_ratio_observed = (lambda_s - lambda0.value()) / lambda0.value();
    let shift_ratio_expected = lambda0.value() * shift / (1.0 - lambda0.value() * shift);
    let nu_s = c / lambda_s;
    let nu_as = c / lambda_as;
    let ratio_expected =
        (nu_as / nu_s).powi(4) * (-(h * (nu_as - nu_s) * 0.5) / (k_b * temperature.value())).exp();
    let exact_hz = exact_brillouin_shift_hz(lambda0.value(), WATER_INDEX, sound.value(), PI, c)?;
    let model_hz = c / lambda0.value() - c / bri_s.outgoing.value();
    let elastic_shift =
        ((c / elastic.outgoing.value()) - (c / lambda0.value())).abs() / (c / lambda0.value());

    Ok(LabOutput {
        series: vec![
            Series::new(
                "raman_spectrum",
                "wavelength (nm)",
                "log10 relative intensity (1)",
                raman_curve,
            ),
            Series::new(
                "brillouin_spectrum",
                "wavelength offset (pm)",
                "log10 relative intensity (1)",
                brillouin_curve,
            ),
        ],
        checks: vec![
            Check::absolute(
                "elastic photon frequency relative shift (1)",
                &["PH-08-017"],
                (
                    Evidence::Invariant,
                    "elastic scattering exchanges no energy: ν_out = ν_in",
                ),
                elastic_shift,
                0.0,
                1e-15,
            ),
            Check::absolute(
                "Raman Stokes energy shift residual / (c ν̃) (1)",
                &["PH-08-015", "PH-08-018"],
                (
                    Evidence::Invariant,
                    "energy conservation: c/λ_0 − c/λ_S = cν̃ for Stokes scattering",
                ),
                residual_s,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "Raman anti-Stokes energy shift residual / (c ν̃) (1)",
                &["PH-08-015", "PH-08-018"],
                (
                    Evidence::Invariant,
                    "energy conservation: c/λ_AS − c/λ_0 = cν̃ for anti-Stokes scattering",
                ),
                residual_as,
                0.0,
                1e-12,
            ),
            Check::relative(
                "Raman Stokes relative wavelength shift (1)",
                &["PH-08-018"],
                (
                    Evidence::Analytic,
                    "1/λ_S = 1/λ_0 − ν̃ ⇒ Δλ/λ_0 = λ_0ν̃/(1 − λ_0ν̃)",
                ),
                shift_ratio_observed,
                shift_ratio_expected,
                1e-12,
            ),
            Check::relative(
                "Raman anti-Stokes/Stokes intensity ratio (1)",
                &["PH-08-015"],
                (
                    Evidence::Invariant,
                    "detailed balance: (ν_AS/ν_S)^4 exp(−h(ν_AS−ν_S)/(2 k_B T))",
                ),
                ratio,
                ratio_expected,
                1e-8,
            ),
            Check::relative(
                "Brillouin frequency shift at 180 deg (Hz)",
                &["PH-08-016"],
                (
                    Evidence::Analytic,
                    "exact root of photon-phonon energy and momentum conservation (bisection); first-order limit 2 n v_a/λ_0, difference O(v_a/c)",
                ),
                model_hz,
                exact_hz,
                2e-5,
            ),
        ],
        warnings: vec![
            "water refractive index 1.333 is the 589 nm, 20 °C value (approximate at 532 nm)"
                .to_string(),
        ],
        ..LabOutput::default()
    })
}

struct SkyContext {
    solar: Vec<f64>,
    tau_r: Vec<f64>,
    tau_a: Vec<f64>,
}

fn sky_context(p: &ParamSet, aod: f64) -> Result<SkyContext, LabError> {
    let solar = sun_radiance_1nm(p)?;
    let mut tau_r = Vec::with_capacity(471);
    let mut tau_a = Vec::with_capacity(471);
    for i in 0..=470 {
        let lambda = Length::new((360.0 + i as f64) * 1e-9);
        tau_r.push(sc(atmosphere::molecular_optical_depth(lambda))?);
        tau_a.push(sc(atmosphere::aerosol_optical_depth(lambda, aod))?);
    }
    Ok(SkyContext {
        solar,
        tau_r,
        tau_a,
    })
}

#[allow(clippy::too_many_arguments)]
fn render_sky(
    ctx: &SkyContext,
    sun_zenith: f64,
    aod: f64,
    elevation_lo_deg: f64,
    elevation_hi_deg: f64,
    azimuth_half_deg: f64,
    name: &'static str,
    white_y: f64,
) -> Result<LabImage, LabError> {
    const WIDTH: usize = 192;
    const HEIGHT: usize = 144;
    let mu_s = sun_zenith.cos();
    if !(mu_s.is_finite() && mu_s > 0.0) {
        return Err(LabError("the Sun is below the horizon".into()));
    }
    let mut xyz = Vec::with_capacity(WIDTH * HEIGHT);
    for row in 0..HEIGHT {
        let y = 1.0 - row as f64 / (HEIGHT - 1) as f64;
        let elev_deg = elevation_lo_deg + y * (elevation_hi_deg - elevation_lo_deg);
        let elev = elev_deg.to_radians();
        let mu_v = elev.sin();
        let sin_zv = elev.cos();
        for col in 0..WIDTH {
            let x = col as f64 / (WIDTH - 1) as f64;
            let az_deg = -azimuth_half_deg + x * 2.0 * azimuth_half_deg;
            let az = az_deg.to_radians();
            let cos_scatter =
                (sun_zenith.sin() * sin_zv * az.cos() + sun_zenith.cos() * mu_v).clamp(-1.0, 1.0);
            let p_r = sc(atmosphere::normalized_rayleigh_phase(cos_scatter))?;
            let p_a = sc(atmosphere::aerosol_phase(cos_scatter))?;
            let spectrum = xyz_of(|nm| {
                let solar = sample_1nm(&ctx.solar, nm);
                let tau_r = sample_1nm(&ctx.tau_r, nm);
                let tau_a = sample_1nm(&ctx.tau_a, nm);
                let tau_total = tau_r + tau_a;
                let weight = tau_r * p_r + tau_a * p_a;
                let factor =
                    atmosphere::plane_parallel_single_scatter(mu_s, mu_v, tau_total, weight)
                        .unwrap_or(f64::NAN);
                solar * factor
            });
            xyz.push(spectrum);
        }
    }
    let caption = format!(
        "linear sRGB (CIE 1931) of single-scattered sky radiance; exposure white_y = {white_y:.1e} SI; Sun zenith = {:.1} deg, AOD(550) = {aod:.2}",
        sun_zenith.to_degrees()
    );
    LabImage::from_xyz(name, caption, WIDTH, HEIGHT, &xyz, white_y)
}

fn run_sky(p: &ParamSet) -> Result<LabOutput, LabError> {
    let sun_zenith = p.si_value("optmat.scattering.sky_sun_zenith")?;
    let aod = p.get_f64("optmat.scattering.aerosol_optical_depth")?;
    let ctx = sky_context(p, aod)?;
    let image = render_sky(
        &ctx,
        sun_zenith,
        aod,
        5.0,
        85.0,
        90.0,
        "sky_day",
        SKY_WHITE_Y,
    )?;

    let mut tau_rayleigh = Vec::with_capacity(471);
    let mut tau_total = Vec::with_capacity(471);
    for i in 0..=470 {
        let nm = 360.0 + i as f64;
        let tr = ctx
            .tau_r
            .get(i)
            .ok_or_else(|| LabError("missing tau_r".into()))?;
        let ta = ctx
            .tau_a
            .get(i)
            .ok_or_else(|| LabError("missing tau_a".into()))?;
        tau_rayleigh.push((nm, *tr));
        tau_total.push((nm, *tr + *ta));
    }

    let tau550 = sc(atmosphere::molecular_optical_depth(Length::new(550e-9)))?;
    let tau400 = sc(atmosphere::molecular_optical_depth(Length::new(400e-9)))?;
    let tau800 = sc(atmosphere::molecular_optical_depth(Length::new(800e-9)))?;
    let table_ratio = 0.36022 / 0.021228;
    let p_r_fn = |mu: f64| atmosphere::normalized_rayleigh_phase(mu).unwrap_or(f64::NAN);
    let phase_norm = 2.0 * PI * adaptive_simpson(-1.0, 1.0, &p_r_fn, 1e-12);
    let mut warnings = Vec::new();
    if aod > 0.3 {
        warnings.push(
            "AOD > 0.3: plane-parallel single scattering (T1) underestimates multiple scattering"
                .to_string(),
        );
    }
    if sun_zenith > 1.2 {
        warnings.push(
            "Sun near the horizon: plane-parallel approximation and spherical atmosphere differ"
                .to_string(),
        );
    }
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "rayleigh_optical_depth",
                "wavelength (nm)",
                "tau_R (1)",
                tau_rayleigh,
            ),
            Series::new(
                "total_optical_depth",
                "wavelength (nm)",
                "tau_R + tau_a (1)",
                tau_total,
            ),
        ],
        checks: vec![
            Check::relative(
                "Rayleigh optical depth at 550 nm (1)",
                &["PH-08-023"],
                (
                    Evidence::Measured,
                    "Bodhaine et al. (1999) Table 3: τ_R(550 nm) = 0.097069 (sea level, 45°N, 360 ppm CO2; Ciddor n differs slightly)",
                ),
                tau550,
                0.097069,
                5e-4,
            ),
            Check::relative(
                "Rayleigh optical depth ratio τ(400)/τ(800) (1)",
                &["PH-08-023"],
                (
                    Evidence::Measured,
                    "Bodhaine et al. (1999) Table 3: 0.36022 / 0.021228 = 16.97 (λ^-4 trend with air dispersion)",
                ),
                tau400 / tau800,
                table_ratio,
                5e-4,
            ),
            Check::absolute(
                "normalized air Rayleigh phase integral (1)",
                &["PH-08-023"],
                (
                    Evidence::Analytic,
                    "2π∫_{-1}^{1} p_R dμ = 2π∫ P11 dμ/(4π) = 1",
                ),
                phase_norm,
                1.0,
                1e-9,
            ),
        ],
        warnings,
        ..LabOutput::default()
    })
}

/// Numerically integrated relative air mass of an exponential atmosphere of scale height
/// 8.4 km over a spherical Earth of radius 6371 km along a straight ray at zenith angle z.
fn exponential_air_mass(zenith_rad: f64) -> f64 {
    const H: f64 = 8_400.0;
    const R: f64 = 6.371e6;
    let sin_z = zenith_rad.sin();
    let cos_z = zenith_rad.cos();
    let top = R + 12.0 * H;
    let s_max = (top * top - (R * sin_z) * (R * sin_z)).max(0.0).sqrt() - R * cos_z;
    let density = |s: f64| {
        let r = (R * R + s * s + 2.0 * R * s * cos_z).max(0.0).sqrt();
        (-(r - R) / H).exp()
    };
    simpson(0.0, s_max, 20_000, &density) / H
}

fn run_sunset(p: &ParamSet) -> Result<LabOutput, LabError> {
    let sun_zenith = p.si_value("optmat.scattering.sunset_sun_zenith")?;
    let aod = p.get_f64("optmat.scattering.aerosol_optical_depth")?;
    let ctx = sky_context(p, aod)?;
    let image = render_sky(
        &ctx,
        sun_zenith,
        aod,
        2.0,
        45.0,
        60.0,
        "sky_sunset",
        SUNSET_WHITE_Y,
    )?;
    let air_mass = sc(atmosphere::kasten_young_air_mass(sun_zenith))?;
    let mut transmittance = Vec::with_capacity(471);
    for i in 0..=470 {
        let nm = 360.0 + i as f64;
        let lambda = Length::new(nm * 1e-9);
        let t = sc(atmosphere::direct_transmittance(lambda, air_mass, aod))?;
        transmittance.push((nm, t));
    }

    let air_mass_expected = exponential_air_mass(sun_zenith);
    let t700 = sc(atmosphere::direct_transmittance(
        Length::new(700e-9),
        air_mass,
        aod,
    ))?;
    let t500 = sc(atmosphere::direct_transmittance(
        Length::new(500e-9),
        air_mass,
        aod,
    ))?;
    let aod500 = aod * (500.0 / 550.0_f64).powf(-1.3);
    let aod700 = aod * (700.0 / 550.0_f64).powf(-1.3);
    let tau500 = 0.14336 + aod500;
    let tau700 = 0.036424 + aod700;
    let ratio_expected = ((tau500 - tau700) * air_mass).exp();
    let mut warnings = Vec::new();
    if sun_zenith > 1.5 {
        warnings.push(
            "Sun below 4 deg elevation: Earth curvature and refraction become important"
                .to_string(),
        );
    }
    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "direct_transmittance",
            "wavelength (nm)",
            "direct transmittance (1)",
            transmittance,
        )],
        checks: vec![
            Check::relative(
                "Kasten-Young air mass (1)",
                &["PH-08-025"],
                (
                    Evidence::Convergence,
                    "direct numerical integration of an exponential atmosphere (H = 8.4 km, R_E = 6371 km); the Kasten-Young fit approximates this",
                ),
                air_mass,
                air_mass_expected,
                3e-2,
            ),
            Check::relative(
                "direct transmittance ratio T(700)/T(500) (1)",
                &["PH-08-025"],
                (
                    Evidence::Measured,
                    "Bodhaine et al. (1999) Table 3 τ_R(500)=0.14336, τ_R(700)=0.036424; Ångström α=1.3; Ciddor n differs slightly",
                ),
                t700 / t500,
                ratio_expected,
                5e-3,
            ),
        ],
        warnings,
        ..LabOutput::default()
    })
}

fn run_attenuation(p: &ParamSet) -> Result<LabOutput, LabError> {
    let sigma = echo_core::units::InverseLength::new(
        p.si_value("optmat.scattering.extinction_coefficient")?,
    );
    let intensity = 1.0_f64;
    let vacuum = echo_core::units::InverseLength::new(0.0);
    let mut curve = Vec::with_capacity(191);
    for i in 0..=190 {
        let r = 1.0 + 0.1 * i as f64;
        let e = sc(attenuation::point_source_irradiance(
            intensity,
            Length::new(r),
            sigma,
        ))?;
        curve.push((r, e.value()));
    }
    let r0 = 2.0;
    let e_vac_r = sc(attenuation::point_source_irradiance(
        intensity,
        Length::new(r0),
        vacuum,
    ))?;
    let e_vac_2r = sc(attenuation::point_source_irradiance(
        intensity,
        Length::new(2.0 * r0),
        vacuum,
    ))?;
    let inverse_square = 4.0 * e_vac_2r.value() / e_vac_r.value();

    let start = 1.0_f64;
    let end = 4.0_f64;
    let steps = 4000;
    let h = (end - start) / steps as f64;
    let sig = sigma.value();
    let mut e_rk = sc(attenuation::point_source_irradiance(
        intensity,
        Length::new(start),
        sigma,
    ))?
    .value();
    let deriv = |r: f64, e: f64| -(sig + 2.0 / r) * e;
    for i in 0..steps {
        let r = start + i as f64 * h;
        let k1 = deriv(r, e_rk);
        let k2 = deriv(r + 0.5 * h, e_rk + 0.5 * h * k1);
        let k3 = deriv(r + 0.5 * h, e_rk + 0.5 * h * k2);
        let k4 = deriv(r + h, e_rk + h * k3);
        e_rk += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    let e_model_end = sc(attenuation::point_source_irradiance(
        intensity,
        Length::new(end),
        sigma,
    ))?
    .value();

    Ok(LabOutput {
        series: vec![Series::new(
            "irradiance",
            "distance (m)",
            "irradiance (W m^-2)",
            curve,
        )],
        checks: vec![
            Check::absolute(
                "vacuum inverse-square factor 4 E(2r)/E(r) (1)",
                &["PH-08-028"],
                (
                    Evidence::Invariant,
                    "energy conservation for a point source in vacuum: E ∝ 1/r²",
                ),
                inverse_square,
                1.0,
                1e-12,
            ),
            Check::relative(
                "irradiance at r=4 m vs RK4 of dE/dr = −σE − 2E/r (W m^-2)",
                &["PH-08-028"],
                (
                    Evidence::Convergence,
                    "RK4 integration from r = 1 m with model E(1), 4000 steps (relative error O(h^4))",
                ),
                e_model_end,
                e_rk,
                1e-8,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Analytic group index of BK7 from the Sellmeier coefficients, `n_g = n - λ dn/dλ` with λ in µm.
fn bk7_group_index_analytic(lambda_nm: f64) -> f64 {
    let l = lambda_nm * 1e-3;
    let l2 = l * l;
    let mut s = 0.0;
    let mut ds = 0.0;
    for (b, c) in BK7_B.iter().zip(BK7_C_UM2.iter()) {
        let d = l2 - c;
        s += b * l2 / d;
        ds += -2.0 * b * l * c / (d * d);
    }
    let n = (1.0 + s).sqrt();
    let dn_dl = ds / (2.0 * n);
    n - l * dn_dl
}

fn run_dispersion(p: &ParamSet) -> Result<LabOutput, LabError> {
    let glass = Glass::from_toml_str(include_str!("../../../../data/optics/glass/N-BK7.toml"))
        .map_err(lab_err)?;
    let constants = PlanckConstants::from_params(p)?;
    let span = p.si_value("optmat.scattering.wedge_opd_span")?;
    let c = constants.c;

    let mut vp_curve = Vec::with_capacity(101);
    let mut vg_curve = Vec::with_capacity(101);
    for i in 0..=100 {
        let nm = 380.0 + 4.0 * i as f64;
        let lambda = Length::new(nm * 1e-9);
        let n = glass.refractive_index(lambda).map_err(lab_err)?;
        let vp = sc(dispersion::phase_velocity(n, c))?;
        let vg = sc(dispersion::group_velocity(&glass, lambda, c))?;
        vp_curve.push((nm, vp.value()));
        vg_curve.push((nm, vg.value()));
    }

    let solar = sun_radiance_1nm(p)?;
    const WIDTH: usize = 192;
    const HEIGHT: usize = 144;
    let mut xyz = Vec::with_capacity(WIDTH * HEIGHT);
    for row in 0..HEIGHT {
        let y = 1.0 - row as f64 / (HEIGHT - 1) as f64;
        for col in 0..WIDTH {
            let x = col as f64 / (WIDTH - 1) as f64;
            let opd = span * (0.8 * x + 0.2 * y);
            let spectrum = xyz_of(|nm| {
                let s = sample_1nm(&solar, nm);
                let phase = TAU * opd / (nm * 1e-9);
                s * 0.5 * (1.0 + phase.cos())
            });
            xyz.push(spectrum);
        }
    }
    let caption = format!(
        "linear sRGB (CIE 1931) of white-light two-beam interference; max OPD = {:.2} µm; exposure white_y = {:.1e} SI",
        span * 1e6,
        FRINGE_WHITE_Y
    );
    let image = LabImage::from_xyz(
        "white_light_fringes",
        caption,
        WIDTH,
        HEIGHT,
        &xyz,
        FRINGE_WHITE_Y,
    )?;

    let lambda_d = Length::new(587.5618e-9);
    let n_d = glass.refractive_index(lambda_d).map_err(lab_err)?;
    let vp_d = sc(dispersion::phase_velocity(n_d, c))?;
    let vp_expected = c.value() / 1.51680;
    let vg_d = sc(dispersion::group_velocity(&glass, lambda_d, c))?;
    let vg_expected = c.value() / bk7_group_index_analytic(587.5618);

    let thickness = Length::new(1.0e-3);
    let opl = sc(dispersion::optical_path_length(n_d, thickness))?;
    let phi1 = sc(dispersion::phase_difference(opl, lambda_d))?;
    let phi2 = sc(dispersion::phase_difference(
        Length::new(opl.value() + lambda_d.value()),
        lambda_d,
    ))?;
    let periodicity = (((phi2 - phi1) / TAU) - 1.0).abs();

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "phase_velocity",
                "wavelength (nm)",
                "v_p (m s^-1)",
                vp_curve,
            ),
            Series::new(
                "group_velocity",
                "wavelength (nm)",
                "v_g (m s^-1)",
                vg_curve,
            ),
        ],
        checks: vec![
            Check::absolute(
                "phase periodicity for one added wavelength (2π cycles)",
                &["PH-08-030"],
                (
                    Evidence::Invariant,
                    "2π periodicity: Δφ(OPL + λ) − Δφ(OPL) = 2π",
                ),
                periodicity,
                0.0,
                1e-10,
            ),
            Check::relative(
                "phase velocity at 587.5618 nm (m s^-1)",
                &["PH-08-040"],
                (
                    Evidence::Measured,
                    "SCHOTT N-BK7 datasheet n_d = 1.51680 (data/optics/glass/N-BK7.toml); v_p = c/n",
                ),
                vp_d.value(),
                vp_expected,
                1e-4,
            ),
            Check::relative(
                "group velocity at 587.5618 nm (m s^-1)",
                &["PH-08-039"],
                (
                    Evidence::Analytic,
                    "central difference of public n(λ) against analytic n_g = n − λ dn/dλ from the BK7 Sellmeier coefficients",
                ),
                vg_d.value(),
                vg_expected,
                1e-8,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
///
/// Terms: PH-08-012, PH-08-015, PH-08-016, PH-08-017, PH-08-018, PH-08-019, PH-08-020,
/// PH-08-023, PH-08-025, PH-08-028, PH-08-030, PH-08-039, PH-08-040
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "optmat.scattering.phase",
            title: "散乱の位相関数（前方・後方）",
            terms: &["PH-08-012", "PH-08-019", "PH-08-020"],
            params: &["optmat.scattering.phase_asymmetry_g"],
            run: run_phase,
        },
        Lab {
            id: "optmat.scattering.inelastic",
            title: "弾性・非弾性散乱（ラマン・ブリルアン）",
            terms: &["PH-08-015", "PH-08-016", "PH-08-017", "PH-08-018"],
            params: &[
                "optmat.scattering.raman_shift_wavenumber",
                "optmat.scattering.brillouin_sound_speed",
                "optmat.scattering.temperature",
            ],
            run: run_inelastic,
        },
        Lab {
            id: "optmat.scattering.sky",
            title: "大気のレイリー散乱（昼の空）",
            terms: &["PH-08-023"],
            params: &[
                "optmat.scattering.sky_sun_zenith",
                "optmat.scattering.aerosol_optical_depth",
            ],
            run: run_sky,
        },
        Lab {
            id: "optmat.scattering.sunset",
            title: "夕焼け散乱",
            terms: &["PH-08-025"],
            params: &[
                "optmat.scattering.sunset_sun_zenith",
                "optmat.scattering.aerosol_optical_depth",
            ],
            run: run_sunset,
        },
        Lab {
            id: "optmat.scattering.attenuation",
            title: "点光源の減衰（逆二乗と消散）",
            terms: &["PH-08-028"],
            params: &["optmat.scattering.extinction_coefficient"],
            run: run_attenuation,
        },
        Lab {
            id: "optmat.scattering.dispersion",
            title: "位相・群速度と白光干渉縞",
            terms: &["PH-08-030", "PH-08-039", "PH-08-040"],
            params: &["optmat.scattering.wedge_opd_span"],
            run: run_dispersion,
        },
    ]
}
