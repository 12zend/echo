//! Tests for fog rainbows, glories, the rain-curtain radiance and the Alexander dark
//! band. Terms: PH-08-053, PH-08-055, PH-08-112.
//!
//! References are independent of the code under test: the exact Mie series, the
//! Airy and geometric rainbow models, the CIE 1931 2° colour-matching functions in
//! `echo-core`, and the IAPWS R9-97 water index.

use std::f64::consts::PI;

use echo_core::spectral::{Spectrum, spectrum_to_xyz};
use echo_core::units::{Density, Length, Temperature};
use echo_optmat::droplet_optics::airy_rainbow::{caustic, mixture_differential};
use echo_optmat::droplet_optics::phase::mixture_phase;
use echo_optmat::droplet_optics::thin_layer::single_scatter_radiance;
use echo_optmat::fresnel::ComplexIor;
use echo_optmat::transparent::WaterIor;

fn water_n(lambda_nm: f64) -> f64 {
    WaterIor::load()
        .unwrap()
        .refractive_index(
            Length::new(lambda_nm * 1e-9),
            Temperature::new(293.15),
            Density::new(998.2),
        )
        .unwrap()
}

/// Gaussian size mixture (relative width `sigma_rel`) of `count` radii, in metres.
fn gaussian_mixture(radius_um: f64, sigma_rel: f64, count: usize) -> Vec<(Length<f64>, f64)> {
    (0..count)
        .map(|k| {
            let d = -4.0 * sigma_rel + 8.0 * sigma_rel * k as f64 / (count - 1) as f64;
            let w = (-0.5 * (d / sigma_rel).powi(2)).exp();
            (Length::new(radius_um * (1.0 + d) * 1e-6), w)
        })
        .collect()
}

/// CIE 1931 chromaticity `(x, y)` of a spectrum given as `(nm, value)` points.
fn chromaticity(points: &[(f64, f64)]) -> (f64, f64) {
    let pts: Vec<(Length<f64>, f64)> = points
        .iter()
        .map(|&(nm, v)| (Length::new(nm * 1e-9), v))
        .collect();
    let spectrum = Spectrum::new(&pts).unwrap();
    let [x, y, z] = spectrum_to_xyz(&spectrum);
    let sum = x + y + z;
    (x / sum, y / sum)
}

/// Distance of a chromaticity from the equal-energy white point (1/3, 1/3).
fn saturation(xy: (f64, f64)) -> f64 {
    ((xy.0 - 1.0 / 3.0).powi(2) + (xy.1 - 1.0 / 3.0).powi(2)).sqrt()
}

/// Full width at half maximum (degrees) of a profile sampled at `x` (degrees), about
/// its maximum, by linear interpolation on both sides.
fn fwhm_deg(x: &[f64], v: &[f64]) -> (f64, f64) {
    let (ip, &vp) = v
        .iter()
        .enumerate()
        .fold((0, &f64::NEG_INFINITY), |(bi, bv), (i, val)| {
            if val > bv { (i, val) } else { (bi, bv) }
        });
    let half = 0.5 * vp;
    let cross = |range: Vec<usize>| -> f64 {
        for w in range.windows(2) {
            let (i, j) = (w[0], w[1]);
            if (v[i] - half) * (v[j] - half) <= 0.0 {
                return x[i] + (half - v[i]) / (v[j] - v[i]) * (x[j] - x[i]);
            }
        }
        f64::NAN
    };
    let lo = cross((0..=ip).rev().collect());
    let hi = cross((ip..v.len()).collect());
    (x[ip], hi - lo)
}

#[test]
fn fog_rainbow_arc_is_wider_and_further_inward_for_small_drops() {
    // Primary-bow profile at 589 nm versus antisolar angle, for several sizes.
    // Expected from the drop-size dependence of the Airy shift (proportional to
    // a^(-2/3)): small drops shift the arc inward (smaller antisolar angle) and
    // broaden it. Colour is taken at the arc peak of each size.
    let lambda_nm = 589.0;
    let n = water_n(lambda_nm);
    let lambda = Length::new(lambda_nm * 1e-9);
    let antisolar: Vec<f64> = (0..=2000)
        .map(|k| 28.0 + 22.0 * k as f64 / 2000.0)
        .collect();
    let thetas: Vec<f64> = antisolar.iter().map(|d| (180.0 - d).to_radians()).collect();
    let mut rows = Vec::new();
    let mut sats = Vec::new();
    for radius_um in [5.0_f64, 10.0, 20.0, 250.0] {
        let samples = gaussian_mixture(radius_um, 0.03, 7);
        let v: Vec<f64> = mixture_phase(&samples, lambda, ComplexIor::new(n, 0.0), 1.0, &thetas)
            .unwrap()
            .differential
            .iter()
            .map(|d| d.value())
            .collect();
        let (peak_deg, width_deg) = fwhm_deg(&antisolar, &v);
        // Colour at the arc peak: spectrum over 400 to 700 nm at this antisolar angle.
        let theta_peak = (180.0 - peak_deg).to_radians();
        let spectrum: Vec<(f64, f64)> = (0..13)
            .map(|k| {
                let nm = 400.0 + 25.0 * k as f64;
                let nk = water_n(nm);
                let ld = Length::new(nm * 1e-9);
                let d = mixture_phase(&samples, ld, ComplexIor::new(nk, 0.0), 1.0, &[theta_peak])
                    .unwrap()
                    .differential[0]
                    .value();
                (nm, d)
            })
            .collect();
        let xy = chromaticity(&spectrum);
        println!(
            "a={radius_um} um: arc peak at antisolar {peak_deg:.3} deg, FWHM {width_deg:.3} deg, \
             peak chromaticity ({:.4}, {:.4}), saturation {:.4}",
            xy.0,
            xy.1,
            saturation(xy)
        );
        rows.push((radius_um, peak_deg, width_deg));
        sats.push(saturation(xy));
    }
    // The 0.5 mm bow is much more saturated than the fog bows (5 to 20 um).
    let fog_max = sats[..3].iter().cloned().fold(0.0, f64::max);
    assert!(sats[3] > 3.0 * fog_max, "saturations {sats:?}");
    // Inward shift and broadening as the drops get smaller (monotone over the sizes).
    for w in rows.windows(2) {
        assert!(
            w[0].1 < w[1].1,
            "peak angle must grow with radius: {rows:?}"
        );
        assert!(
            w[0].2.is_finite() && w[1].2.is_finite(),
            "FWHM not found: {rows:?}"
        );
        assert!(w[0].2 > w[1].2, "FWHM must shrink with radius: {rows:?}");
    }
}

#[test]
fn glory_ring_near_backscatter_scales_with_drop_size() {
    // Intensity as a function of phi (angle from exact backscatter) for drops of 5, 10
    // and 20 um at 0.5 um. Mixture of 3 % width averages out the Mie ripple.
    let lambda = Length::new(0.5e-6);
    let particle = ComplexIor::new(1.333, 0.0);
    let phi: Vec<f64> = (1..=4000).map(|k| 0.001 * k as f64).collect(); // 0.001 .. 4 deg
    let thetas: Vec<f64> = phi.iter().map(|p| (180.0 - p).to_radians()).collect();
    let mut first = Vec::new();
    for radius_um in [5.0_f64, 10.0, 20.0] {
        let samples = gaussian_mixture(radius_um, 0.03, 7);
        let mix = mixture_phase(&samples, lambda, particle, 1.0, &thetas).unwrap();
        let v: Vec<f64> = mix.differential.iter().map(|d| d.value()).collect();
        let maxima: Vec<usize> = (1..v.len() - 1)
            .filter(|&i| v[i] > v[i - 1] && v[i] >= v[i + 1])
            .collect();
        let i0 = maxima[0];
        // Polarization at the first maximum, for the central radius (single drop).
        let pol = echo_optmat::droplet_optics::phase::single_drop(
            Length::new(radius_um * 1e-6),
            lambda,
            particle,
            1.0,
            &[thetas[i0]],
        )
        .unwrap()[0]
            .polarization;
        println!(
            "a={radius_um} um: first glory maximum at phi {:.4} deg, P (central radius) {pol:.4}, \
             other maxima {:?}",
            phi[i0],
            maxima
                .iter()
                .skip(1)
                .take(2)
                .map(|&i| phi[i])
                .collect::<Vec<_>>()
        );
        first.push((radius_um, phi[i0]));
    }
    // Ring angle versus drop radius: log-slope between 5 um and 20 um.
    let slope = (first[2].1 / first[0].1).ln() / (first[2].0 / first[0].0).ln();
    println!("glory ring log-slope d ln(phi) / d ln(a) = {slope:.3}");
    assert!((-1.2..=-0.8).contains(&slope), "slope {slope}");
}

#[test]
fn rain_layer_single_scattering_integrates_to_the_optical_depth() {
    // Integral over the sphere of the single-scattered radiance (E N dC/dOmega) equals
    // E N C_sca, with C_sca from the Q_sca series. Radius 20 um, 550 nm.
    let lambda = Length::new(0.55e-6);
    let particle = ComplexIor::new(1.333, 0.0);
    let samples = gaussian_mixture(20.0, 0.03, 7);
    let steps = 2000;
    let thetas: Vec<f64> = (0..=steps).map(|k| PI * k as f64 / steps as f64).collect();
    let mix = mixture_phase(&samples, lambda, particle, 1.0, &thetas).unwrap();
    let (e, n) = (1.0, 1.0);
    let radiance: Vec<f64> = mix
        .differential
        .iter()
        .map(|d| single_scatter_radiance(e, n, d.value()))
        .collect();
    // Simpson rule for the integral of L dOmega = 2 pi int L sin(theta) dtheta.
    let h = PI / steps as f64;
    let mut s = 0.0;
    for k in 0..=steps {
        let w = if k == 0 || k == steps {
            1.0
        } else if k % 2 == 1 {
            4.0
        } else {
            2.0
        };
        s += w * radiance[k] * thetas[k].sin();
    }
    let integral = s * h / 3.0 * 2.0 * PI;
    let expected = e * n * mix.sca_cross_section.value();
    let rel = (integral - expected).abs() / expected;
    println!("rain layer: integral {integral:e}, E N C_sca {expected:e}, rel {rel:.2e}");
    assert!(rel < 1e-4, "relative difference {rel}");
}

#[test]
fn alexander_dark_band_is_darker_than_inside_the_primary_in_mie_and_airy() {
    // Scattering angle 133.5 deg (antisolar 46.5 deg, the dark band between the
    // secondary at about 129.3 deg and the primary at about 138 deg) and 140 deg (inside
    // the primary bow, antisolar 40 deg). Drops of 250 um radius (0.5 mm diameter),
    // 589 nm, 2 % size mixture. Mie is exact; Airy is the primary plus the secondary
    // Airy profile; the geometric rays give zero in the band.
    let lambda = Length::new(589e-9);
    let n = water_n(589.0);
    let samples = gaussian_mixture(250.0, 0.02, 11);
    let thetas: Vec<f64> = [133.5_f64, 140.0].iter().map(|d| d.to_radians()).collect();
    let mie: Vec<f64> = mixture_phase(&samples, lambda, ComplexIor::new(n, 0.0), 1.0, &thetas)
        .unwrap()
        .differential
        .iter()
        .map(|d| d.value())
        .collect();
    let c1 = caustic(n, 1).unwrap();
    let c2 = caustic(n, 2).unwrap();
    let airy1 = mixture_differential(&c1, &samples, lambda, &thetas);
    let airy2 = mixture_differential(&c2, &samples, lambda, &thetas);
    let airy: Vec<f64> = (0..2)
        .map(|i| airy1[i].value() + airy2[i].value())
        .collect();
    println!(
        "dark band (133.5 deg): Mie {:e}, Airy {:e}; inside (140 deg): Mie {:e}, Airy {:e}",
        mie[0], airy[0], mie[1], airy[1]
    );
    println!(
        "band/inside ratio: Mie {:.4}, Airy {:.4}",
        mie[0] / mie[1],
        airy[0] / airy[1]
    );
    assert!(mie[0] < mie[1], "Mie: band must be darker");
    assert!(airy[0] < airy[1], "Airy: band must be darker");
}

#[test]
fn rain_curtain_radiance_with_sky_background_colour() {
    // Single-scattered radiance of a thin curtain of 250 um drops (optical depth 0.01,
    // equal-energy sun), at three antisolar angles, plus a sky background. The sky
    // spectrum is an input here: a constant radiance with a (550/lambda)^4 colour
    // shape, which is an assumption, not a measured sky. Prints the chromaticities.
    let samples = gaussian_mixture(250.0, 0.02, 11);
    let antisolar = [40.0_f64, 46.5, 55.0];
    let thetas: Vec<f64> = antisolar.iter().map(|d| (180.0 - d).to_radians()).collect();
    let nms: Vec<f64> = (0..13).map(|k| 400.0 + 25.0 * k as f64).collect();
    let mut rain = vec![vec![0.0; nms.len()]; antisolar.len()];
    let mut c_sca_ref = 0.0;
    for (j, &nm) in nms.iter().enumerate() {
        let lambda = Length::new(nm * 1e-9);
        let mix = mixture_phase(
            &samples,
            lambda,
            ComplexIor::new(water_n(nm), 0.0),
            1.0,
            &thetas,
        )
        .unwrap();
        c_sca_ref = mix.sca_cross_section.value();
        for (i, d) in mix.differential.iter().enumerate() {
            rain[i][j] = d.value();
        }
    }
    // Column density for optical depth 0.01 (mixture weights sum to 1).
    let column = 0.01 / c_sca_ref;
    let sky: Vec<f64> = nms.iter().map(|&nm| 1e-3 * (550.0 / nm).powi(4)).collect();
    for (i, a) in antisolar.iter().enumerate() {
        let rain_points: Vec<(f64, f64)> = nms
            .iter()
            .enumerate()
            .map(|(j, &nm)| (nm, single_scatter_radiance(1.0, column, rain[i][j])))
            .collect();
        let sum_points: Vec<(f64, f64)> = rain_points
            .iter()
            .enumerate()
            .map(|(j, &(nm, v))| (nm, v + sky[j]))
            .collect();
        let sky_points: Vec<(f64, f64)> = nms.iter().cloned().zip(sky.iter().cloned()).collect();
        let c_rain = chromaticity(&rain_points);
        let c_sum = chromaticity(&sum_points);
        let c_sky = chromaticity(&sky_points);
        println!(
            "antisolar {a} deg: rain-only chromaticity ({:.4}, {:.4}), rain+sky ({:.4}, {:.4}), sky ({:.4}, {:.4})",
            c_rain.0, c_rain.1, c_sum.0, c_sum.1, c_sky.0, c_sky.1
        );
    }
}
