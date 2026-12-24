//! Tests of the scattering and dispersion reference models (`echo_optmat::scattering`).
//!
//! Expected values come from independent routes: numerical quadrature of phase functions,
//! energy conservation with SI constants, a root of the photon-phonon conservation equations,
//! measured tables, and an analytic derivative of the BK7 Sellmeier formula.
//!
//! Terms: PH-08-012, PH-08-015, PH-08-016, PH-08-017, PH-08-018, PH-08-019, PH-08-020,
//! PH-08-023, PH-08-025, PH-08-028, PH-08-030, PH-08-039, PH-08-040

use std::f64::consts::PI;

use echo_core::units::{Frequency, InverseLength, Length, Temperature, Velocity};
use echo_optmat::dispersion::Glass;
use echo_optmat::emission::planck::PlanckConstants;
use echo_optmat::scattering::atmosphere;
use echo_optmat::scattering::attenuation;
use echo_optmat::scattering::dispersion;
use echo_optmat::scattering::inelastic::{self, ScatteringProcess};
use echo_optmat::scattering::phase::{self, Medium};
use echo_params::{Overrides, Registry};

fn nm(x: f64) -> Length {
    Length::new(x * 1e-9)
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

fn planck_constants() -> PlanckConstants {
    let toml = r#"
[const.h]
label = "h"
unit = "J s"
default = 6.62607015e-34
source = "SI"
range = [6.0e-34, 7.0e-34]
propagation = ["direct"]
[const.c]
label = "c"
unit = "m s^-1"
default = 299792458.0
source = "SI"
range = [2.9e8, 3.0e8]
propagation = ["direct"]
[const.k_B]
label = "kB"
unit = "J K^-1"
default = 1.380649e-23
source = "SI"
range = [1.3e-23, 1.4e-23]
propagation = ["direct"]
"#;
    let registry = Registry::from_toml_strs(&[("constants", toml)]).unwrap();
    let params = registry.with_overrides(&Overrides::new()).unwrap();
    PlanckConstants::from_params(&params).unwrap()
}

#[test]
fn hg_phase_normalization_and_moments() {
    for g in [-0.9, -0.4, 0.0, 0.3, 0.85, 0.95] {
        let f = |mu: f64| phase::henyey_greenstein(mu, g).unwrap();
        let norm = 2.0 * PI * adaptive_simpson(-1.0, 1.0, &f, 1e-12);
        let mean = 2.0 * PI * adaptive_simpson(-1.0, 1.0, &|mu| mu * f(mu), 1e-12);
        let forward = 2.0 * PI * adaptive_simpson(0.0, 1.0, &f, 1e-12);
        assert!((norm - 1.0).abs() < 1e-8, "g={g}: norm={norm}");
        assert!((mean - g).abs() < 1e-7, "g={g}: mean={mean}");
        let analytic = if g.abs() < 1e-8 {
            0.5 + 0.75 * g
        } else {
            (1.0 - g * g) / (2.0 * g) * (1.0 / (1.0 - g) - 1.0 / (1.0 + g * g).sqrt())
        };
        assert!(
            (forward - analytic).abs() < 1e-8,
            "g={g}: forward={forward}, analytic={analytic}"
        );
        let backward = phase::hg_backward_fraction(g).unwrap();
        assert!((backward - (1.0 - analytic)).abs() < 1e-12);
    }
    assert!(phase::henyey_greenstein(0.0, 1.0).is_err());
    assert!(phase::henyey_greenstein(1.1, 0.5).is_err());
    assert!(phase::hg_forward_fraction(-1.0).is_err());
}

#[test]
fn medium_albedo_and_transmittance() {
    let m = Medium::new(InverseLength::new(0.8), InverseLength::new(0.2)).unwrap();
    assert!((m.extinction().value() - 1.0).abs() < 1e-15);
    assert!((m.single_scattering_albedo().unwrap() - 0.8).abs() < 1e-15);
    assert!((m.optical_depth(Length::new(2.0)).unwrap() - 2.0).abs() < 1e-15);
    assert!((m.transmittance(Length::new(2.0)).unwrap() - (-2.0_f64).exp()).abs() < 1e-15);
    assert!(Medium::new(InverseLength::new(-1.0), InverseLength::new(0.0)).is_err());
    let c = phase::coefficient_from_cross_section(2e-30, 2.5e25).unwrap();
    assert!((c.value() - 5e-5).abs() < 1e-18);
}

#[test]
fn raman_and_brillouin_energy_conservation() {
    let constants = planck_constants();
    let lambda0 = nm(532.0);
    let shift = 340_000.0;
    let s = inelastic::raman_scatter(lambda0, shift, true).unwrap();
    let as_ = inelastic::raman_scatter(lambda0, shift, false).unwrap();
    assert_eq!(s.process, ScatteringProcess::RamanStokes);
    assert_eq!(as_.process, ScatteringProcess::RamanAntiStokes);
    assert!(!s.process.is_elastic());
    assert!(s.outgoing.value() > lambda0.value());
    assert!(as_.outgoing.value() < lambda0.value());
    let c = constants.c.value();
    let residual_s = (c / lambda0.value() - c / s.outgoing.value()) - c * shift;
    let residual_as = (c / as_.outgoing.value() - c / lambda0.value()) - c * shift;
    assert!(residual_s.abs() / (c * shift) < 1e-13);
    assert!(residual_as.abs() / (c * shift) < 1e-13);
    assert!(inelastic::raman_wavelength(lambda0, 2.0 / lambda0.value(), true).is_err());

    let ratio_cold =
        inelastic::raman_intensity_ratio(lambda0, shift, Temperature::new(250.0), &constants)
            .unwrap();
    let ratio_hot =
        inelastic::raman_intensity_ratio(lambda0, shift, Temperature::new(350.0), &constants)
            .unwrap();
    assert!(ratio_hot > ratio_cold * 1.5);
    let ratio =
        inelastic::raman_intensity_ratio(lambda0, shift, Temperature::new(293.15), &constants)
            .unwrap();
    let nu_s = c / s.outgoing.value();
    let nu_as = c / as_.outgoing.value();
    let expected = (nu_as / nu_s).powi(4)
        * (-(constants.h.value() * (nu_as - nu_s) * 0.5) / (constants.k_b.value() * 293.15)).exp();
    assert!((ratio / expected - 1.0).abs() < 1e-10);

    let elastic = inelastic::elastic_scatter(lambda0).unwrap();
    assert_eq!(elastic.process, ScatteringProcess::Elastic);
    assert_eq!(elastic.outgoing.value(), lambda0.value());

    let sound = Velocity::new(1482.0);
    let shift_back = inelastic::brillouin_frequency_shift(1.333, sound, lambda0, PI).unwrap();
    let expected_back = 2.0 * 1.333 * 1482.0 / lambda0.value();
    assert!((shift_back.value() / expected_back - 1.0).abs() < 1e-14);
    let shift_side = inelastic::brillouin_frequency_shift(1.333, sound, lambda0, 0.5 * PI).unwrap();
    assert!(
        (shift_side.value() / shift_back.value() - 0.5_f64.sqrt()).abs() < 1e-14,
        "sin(theta/2) scaling"
    );
    let bs = inelastic::brillouin_scatter(lambda0, 1.333, sound, PI, true, constants.c).unwrap();
    let model_shift = c / lambda0.value() - c / bs.outgoing.value();
    let exact = exact_brillouin_shift(lambda0.value(), 1.333, 1482.0, PI, c);
    let rel = ((model_shift - exact) / exact).abs();
    eprintln!("Brillouin first-order vs exact relative difference = {rel:.3e}");
    assert!(rel < 1e-5, "rel={rel:e}");
    assert!(inelastic::brillouin_frequency_shift(1.333, sound, lambda0, 4.0).is_err());
    assert!(inelastic::elastic_scatter(Length::new(0.0)).is_err());
    assert!(Frequency::new(shift_back.value()).value() > 0.0);
}

fn exact_brillouin_shift(lambda0: f64, n: f64, sound_speed: f64, angle: f64, c: f64) -> f64 {
    let omega0 = 2.0 * PI * c / lambda0;
    let k0 = n * omega0 / c;
    let residual = |omega_s: f64| {
        let ks = n * omega_s / c;
        let q = (k0 * k0 + ks * ks - 2.0 * k0 * ks * angle.cos())
            .max(0.0)
            .sqrt();
        omega_s - omega0 + sound_speed * q
    };
    let (mut lo, mut hi) = (0.5 * omega0, 1.5 * omega0);
    assert!(residual(lo) <= 0.0 && residual(hi) >= 0.0);
    for _ in 0..120 {
        let mid = 0.5 * (lo + hi);
        if residual(mid) > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    (omega0 - 0.5 * (lo + hi)) / (2.0 * PI)
}

#[test]
fn atmospheric_optical_depth_and_air_mass() {
    let tau550 = atmosphere::molecular_optical_depth(nm(550.0)).unwrap();
    let tau400 = atmosphere::molecular_optical_depth(nm(400.0)).unwrap();
    let tau800 = atmosphere::molecular_optical_depth(nm(800.0)).unwrap();
    eprintln!(
        "tau_R(550) = {tau550:.6}, vs Bodhaine 0.097069 rel = {:.3e}",
        (tau550 - 0.097069) / 0.097069
    );
    eprintln!(
        "tau_R(400)/tau_R(800) = {:.4}, vs table {:.4} rel = {:.3e}",
        tau400 / tau800,
        0.36022 / 0.021228,
        (tau400 / tau800 - 0.36022 / 0.021228) / (0.36022 / 0.021228)
    );
    let tau_a1 = atmosphere::aerosol_optical_depth(nm(550.0), 0.1).unwrap();
    let tau_a2 = atmosphere::aerosol_optical_depth(nm(1100.0), 0.1).unwrap();
    assert!((tau_a1 - 0.1).abs() < 1e-15);
    assert!((tau_a2 / tau_a1 - 2.0_f64.powf(-1.3)).abs() < 1e-12);

    let m0 = atmosphere::kasten_young_air_mass(0.0).unwrap();
    let m60 = atmosphere::kasten_young_air_mass(60.0_f64.to_radians()).unwrap();
    let m90 = atmosphere::kasten_young_air_mass(PI / 2.0).unwrap();
    let m85 = atmosphere::kasten_young_air_mass(85.0_f64.to_radians()).unwrap();
    assert!((m0 - 1.0).abs() < 1e-3, "m0={m0}");
    assert!((m60 - 1.994).abs() < 5e-3);
    assert!((m90 - 37.9).abs() < 0.2, "m90={m90}");
    let numeric85 = exponential_air_mass(85.0_f64.to_radians());
    let numeric60 = exponential_air_mass(60.0_f64.to_radians());
    eprintln!(
        "air mass KY(60)={m60:.4}, numeric={numeric60:.4} rel={:.3e}",
        (m60 - numeric60) / numeric60
    );
    eprintln!(
        "air mass KY(85)={m85:.4}, numeric={numeric85:.4} rel={:.3e}",
        (m85 - numeric85) / numeric85
    );
    assert!(atmosphere::kasten_young_air_mass(-0.1).is_err());
    assert!(atmosphere::kasten_young_air_mass(2.0).is_err());
    assert!(atmosphere::aerosol_optical_depth(nm(550.0), -0.1).is_err());

    let phase_f = |mu: f64| atmosphere::normalized_rayleigh_phase(mu).unwrap();
    let norm = 2.0 * PI * simpson(-1.0, 1.0, 4096, &phase_f);
    assert!((norm - 1.0).abs() < 1e-9, "norm={norm}");

    let small = atmosphere::plane_parallel_single_scatter(0.5, 0.5, 1e-6, 2e-7).unwrap();
    let expected_small = 2e-7 / 0.5;
    assert!((small / expected_small - 1.0).abs() < 1e-5);
    let a = atmosphere::plane_parallel_single_scatter(0.3, 0.4, 0.2, 0.05).unwrap();
    let b = atmosphere::plane_parallel_single_scatter(0.300001, 0.4, 0.2, 0.05).unwrap();
    assert!((a - b).abs() < 1e-3);
    let equal = atmosphere::plane_parallel_single_scatter(0.4, 0.4, 0.2, 0.05).unwrap();
    let near = atmosphere::plane_parallel_single_scatter(0.4 + 1e-11, 0.4, 0.2, 0.05).unwrap();
    assert!((equal - near).abs() < 1e-9);
}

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

#[test]
fn attenuation_inverse_square_and_beer_lambert() {
    let vacuum = InverseLength::new(0.0);
    let e1 = attenuation::point_source_irradiance(1.0, Length::new(2.0), vacuum).unwrap();
    let e2 = attenuation::point_source_irradiance(1.0, Length::new(4.0), vacuum).unwrap();
    assert!((4.0 * e2.value() / e1.value() - 1.0).abs() < 1e-14);
    assert!((e1.value() - 0.25).abs() < 1e-15);

    let sigma = InverseLength::new(0.05);
    let e3 = attenuation::point_source_irradiance(1.0, Length::new(3.0), sigma).unwrap();
    let expected = (1.0 / 9.0) * (-0.05 * 3.0_f64).exp();
    assert!((e3.value() / expected - 1.0).abs() < 1e-14);
    assert!((attenuation::optical_depth(sigma, Length::new(3.0)).unwrap() - 0.15).abs() < 1e-15);
    assert!(
        (attenuation::transmittance(sigma, Length::new(3.0)).unwrap() - (-0.15_f64).exp()).abs()
            < 1e-15
    );
    assert!(attenuation::point_source_irradiance(1.0, Length::new(0.0), vacuum).is_err());
    assert!(
        attenuation::point_source_irradiance(1.0, Length::new(1.0), InverseLength::new(-1.0))
            .is_err()
    );
}

#[test]
fn dispersion_velocities_and_phase_periodicity() {
    let glass =
        Glass::from_toml_str(include_str!("../../../data/optics/glass/N-BK7.toml")).unwrap();
    let c = Velocity::new(299_792_458.0);
    let lambda_d = nm(587.5618);
    let n_d = glass.refractive_index(lambda_d).unwrap();
    assert!((n_d - 1.5168).abs() < 2e-5, "n_d={n_d}");
    let vp = dispersion::phase_velocity(n_d, c).unwrap();
    assert!((vp.value() / (c.value() / 1.51680) - 1.0).abs() < 1e-4);
    let vg = dispersion::group_velocity(&glass, lambda_d, c).unwrap();
    assert!(vg.value() < vp.value());
    assert!(vg.value() < c.value());
    let ng_analytic = bk7_group_index_analytic(587.5618);
    let vg_expected = c.value() / ng_analytic;
    eprintln!(
        "BK7 group velocity model={:.3}, analytic={:.3}, rel={:.3e}",
        vg.value(),
        vg_expected,
        (vg.value() - vg_expected) / vg_expected
    );
    assert!((vg.value() / vg_expected - 1.0).abs() < 1e-7);

    let opl = dispersion::optical_path_length(n_d, Length::new(1e-3)).unwrap();
    let phi1 = dispersion::phase_difference(opl, lambda_d).unwrap();
    let phi2 = dispersion::phase_difference(Length::new(opl.value() + lambda_d.value()), lambda_d)
        .unwrap();
    assert!(((phi2 - phi1) / (2.0 * PI) - 1.0).abs() < 1e-10);
    let max = dispersion::two_beam_intensity(1.0, 1.0, 0.0).unwrap();
    let min = dispersion::two_beam_intensity(1.0, 1.0, PI).unwrap();
    assert!((max - 4.0).abs() < 1e-15);
    assert!(min.abs() < 1e-15);
    assert!(dispersion::phase_velocity(0.0, c).is_err());
    assert!(dispersion::group_velocity(&glass, nm(100.0), c).is_err());
}

const BK7_B: [f64; 3] = [1.039_612_12, 0.231_792_344, 1.010_469_45];
const BK7_C_UM2: [f64; 3] = [0.006_000_698_67, 0.020_017_914_4, 103.560_653];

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
    n - l * ds / (2.0 * n)
}

#[test]
fn labs_show_blue_day_sky_red_sunset_and_white_light_fringes() {
    use echo_lab::ImageKind;
    use std::path::PathBuf;
    let params = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../params");
    let registry = Registry::load_dir(params).unwrap();
    let p = registry.with_overrides(&Overrides::new()).unwrap();
    let labs = echo_optmat::labs::scattering::labs();
    for lab in &labs {
        let out = (lab.run)(&p).unwrap();
        for img in &out.images {
            assert_eq!(img.kind, ImageKind::Camera);
            let n = img.pixels.len() as f64;
            let mut mean = [0.0_f64; 3];
            let mut max = [0.0_f64; 3];
            let mut min = f64::INFINITY;
            let mut hi = 0.0_f64;
            for px in &img.pixels {
                for c in 0..3 {
                    mean[c] += px[c] as f64 / n;
                    max[c] = max[c].max(px[c] as f64);
                }
                let l = 0.2126 * px[0] as f64 + 0.7152 * px[1] as f64 + 0.0722 * px[2] as f64;
                min = min.min(l);
                hi = hi.max(l);
            }
            assert!(hi < 10.0, "{} is overexposed: max luminance {hi}", lab.id);
            assert!(min >= -1.0, "{} has a large negative pixel", lab.id);
            eprintln!(
                "{}: mean RGB=({:.3},{:.3},{:.3}) max=({:.3},{:.3},{:.3})",
                img.name, mean[0], mean[1], mean[2], max[0], max[1], max[2]
            );
            if img.name == "sky_day" {
                assert!(mean[2] > mean[0] * 1.1, "day sky should be bluish");
            }
            if img.name == "sky_sunset" {
                assert!(mean[0] > mean[2] * 1.5, "sunset sky should be reddish");
            }
            if img.name == "white_light_fringes" {
                assert!(hi - min > 0.05, "fringes need contrast");
            }
        }
    }
}
