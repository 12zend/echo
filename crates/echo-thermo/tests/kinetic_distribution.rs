//! Maxwell-Boltzmann sampling, moments, goodness-of-fit and equipartition.
//!
//! Terms: PH-06-001, PH-06-036

use echo_core::rng::Rng;
use echo_core::units::{Mass, Temperature, Velocity};
use echo_thermo::kinetic::distribution::{
    equipartition_energy_per_dof, kinetic_temperature, mean_kinetic_energy, mean_speed,
    most_probable_speed, rms_speed, sample_speed, sample_velocity, speed_cdf, speed_pdf,
    standard_normal,
};
use echo_thermo::kinetic::{AVOGADRO, BOLTZMANN, KineticError};

const N2_MOLAR_MASS: f64 = 28.014e-3;
const PI: f64 = core::f64::consts::PI;

fn n2_mass() -> Mass {
    Mass::new(N2_MOLAR_MASS / AVOGADRO)
}

fn rel_err(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

fn simpson_speed_moment(a: f64, b: f64, n: usize, t: f64, m: f64, power: u32) -> f64 {
    // Integrate v^power * f(v) dv by composite Simpson; n must be even.
    let h = (b - a) / n as f64;
    let inv_vp = (m / (2.0 * BOLTZMANN * t)).sqrt();
    let f = |v: f64| -> f64 {
        let x = v * inv_vp;
        4.0 / PI.sqrt() * x * x * (-x * x).exp() * inv_vp * v.powi(power as i32)
    };
    let mut sum = f(a) + f(b);
    for i in 1..n {
        let v = a + i as f64 * h;
        sum += if i % 2 == 0 { 2.0 * f(v) } else { 4.0 * f(v) };
    }
    sum * h / 3.0
}

#[test]
fn speed_moments_match_the_reference_values_and_integrals() {
    let mass = n2_mass();
    for t_k in [300.0, 1000.0] {
        let t = Temperature::new(t_k);
        let vp = most_probable_speed(t, mass).expect("valid").value();
        let vbar = mean_speed(t, mass).expect("valid").value();
        let vrms = rms_speed(t, mass).expect("valid").value();
        let vp_ref = (2.0 * BOLTZMANN * t_k / mass.value()).sqrt();
        let vbar_ref = (8.0 * BOLTZMANN * t_k / (PI * mass.value())).sqrt();
        let vrms_ref = (3.0 * BOLTZMANN * t_k / mass.value()).sqrt();
        assert!(rel_err(vp, vp_ref) < 1e-14, "vp={vp} ref={vp_ref}");
        assert!(rel_err(vbar, vbar_ref) < 1e-14);
        assert!(rel_err(vrms, vrms_ref) < 1e-14);
        assert!(rel_err(vbar / vp, 2.0 / PI.sqrt()) < 1e-14);
        assert!(rel_err(vrms / vp, (1.5_f64).sqrt()) < 1e-14);

        // The pdf integrates to one, and its moments reproduce vp, vbar, vrms.
        let vmax = 8.0 * vp;
        let p_int = simpson_speed_moment(0.0, vmax, 4000, t_k, mass.value(), 0);
        assert!((p_int - 1.0).abs() < 1e-6, "integral = {p_int}");
        let v_mean = simpson_speed_moment(0.0, vmax, 4000, t_k, mass.value(), 1);
        let v2_mean = simpson_speed_moment(0.0, vmax, 4000, t_k, mass.value(), 2);
        assert!(rel_err(v_mean, vbar) < 1e-5, "int v={v_mean} vbar={vbar}");
        assert!(rel_err(v2_mean.sqrt(), vrms) < 1e-5);
    }

    // Check the CDF against numerical integration of the pdf.
    let mass = n2_mass();
    let t = Temperature::new(300.0);
    let vp = most_probable_speed(t, mass).expect("valid").value();
    for frac in [0.1, 0.5, 1.0, 2.0, 4.0] {
        let v = frac * vp;
        let cdf = speed_cdf(Velocity::new(v), t, mass).expect("valid");
        let integral = simpson_speed_moment(0.0, v, 4000, 300.0, mass.value(), 0);
        assert!(
            (cdf - integral).abs() < 2e-7,
            "v/vp={frac}: cdf={cdf} int={integral}"
        );
    }
    assert_eq!(speed_cdf(Velocity::new(0.0), t, mass).expect("valid"), 0.0);
    assert_eq!(speed_cdf(Velocity::new(1e6), t, mass).expect("valid"), 1.0);
}

#[test]
fn pdf_matches_closed_form_and_rejects_invalid_inputs() {
    let mass = n2_mass();
    let t = Temperature::new(300.0);
    let v = Velocity::new(400.0);
    let f = speed_pdf(v, t, mass).expect("valid").value();
    let a = mass.value() / (2.0 * BOLTZMANN * 300.0);
    let f_ref = 4.0 * PI * (a / PI).powf(1.5) * 400.0 * 400.0 * (-a * 400.0 * 400.0).exp();
    assert!(rel_err(f, f_ref) < 1e-13, "f={f} ref={f_ref}");

    assert!(matches!(
        speed_pdf(Velocity::new(-1.0), t, mass),
        Err(KineticError::OutOfRange { .. })
    ));
    assert!(matches!(
        speed_pdf(v, Temperature::new(0.0), mass),
        Err(KineticError::OutOfRange { .. })
    ));
    assert!(matches!(
        speed_pdf(v, t, Mass::new(0.0)),
        Err(KineticError::OutOfRange { .. })
    ));
    assert!(matches!(
        most_probable_speed(Temperature::new(-1.0), mass),
        Err(KineticError::OutOfRange { .. })
    ));
}

#[test]
fn sampled_moments_and_equipartition_are_accurate() {
    let mass = n2_mass();
    let n_samples: u32 = 1_000_000;
    let rng = Rng::new(0x1234_5678_9abc_def0, 7);
    for t_k in [300.0, 1000.0] {
        let t = Temperature::new(t_k);
        let mut sum_v2 = 0.0;
        let mut sum_vx2 = 0.0;
        for i in 0..n_samples {
            let v = sample_velocity(&rng, 0, i, t, mass).expect("valid");
            let vx = v[0].value();
            let vy = v[1].value();
            let vz = v[2].value();
            sum_vx2 += vx * vx;
            sum_v2 += vx * vx + vy * vy + vz * vz;
        }
        let n = n_samples as f64;
        let mean_v2 = sum_v2 / n;
        let mean_vx2 = sum_vx2 / n;
        let expected_v2 = 3.0 * BOLTZMANN * t_k / mass.value();
        let rel = rel_err(mean_v2, expected_v2);
        eprintln!("T={t_k} K: <v^2> rel err = {rel:.3e}");
        assert!(rel < 1e-3, "T={t_k}: <v^2> rel err {rel}");
        // Equipartition per translational degree of freedom: <1/2 m v^2>/3 = 1/2 kT.
        let rel_dof = rel_err(0.5 * mass.value() * mean_v2 / 3.0, 0.5 * BOLTZMANN * t_k);
        assert!(
            rel_dof < 1e-3,
            "T={t_k}: per-dof equipartition rel err {rel_dof}"
        );
        // A single Cartesian component has a larger statistical error; check
        // against <vx^2> = kT/m within 4 sigma.
        let expected_vx2 = BOLTZMANN * t_k / mass.value();
        let sigma_vx2 = ((2.0 / n).sqrt() * expected_vx2).max(1e-300);
        assert!(
            (mean_vx2 - expected_vx2).abs() <= 4.0 * sigma_vx2,
            "T={t_k}: vx^2 {mean_vx2} vs {expected_vx2}"
        );

        let e_mean = mean_kinetic_energy(t).expect("valid").value();
        assert!(rel_err(e_mean, 1.5 * BOLTZMANN * t_k) < 1e-14);
        let per_dof = equipartition_energy_per_dof(t).expect("valid").value();
        assert!(rel_err(per_dof, 0.5 * BOLTZMANN * t_k) < 1e-14);
        let t_back = kinetic_temperature(echo_core::units::Energy::new(e_mean), 1)
            .expect("valid")
            .value();
        assert!(rel_err(t_back, t_k) < 1e-13);
    }
}

/// Natural logarithm of the gamma function via the Lanczos approximation
/// with g = 7 and nine coefficients.
fn ln_gamma(x: f64) -> f64 {
    const C: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z = x - 1.0;
    let t = z + 7.5;
    let mut sum = C[0];
    for (i, &c) in C.iter().enumerate().skip(1) {
        sum += c / (z + i as f64);
    }
    0.5 * (2.0 * PI).ln() + (z + 0.5) * t.ln() - t + sum.ln()
}

/// Regularized upper incomplete gamma Q(a, x) for the chi-square p-value.
fn gamma_q(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    if x < a + 1.0 {
        // Series for P(a, x).
        let mut ap = a;
        let mut sum = 1.0 / a;
        let mut del = sum;
        for _ in 0..1000 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() < sum.abs() * 1e-15 {
                break;
            }
        }
        let p = sum * (-x + a * x.ln() - ln_gamma(a)).exp();
        1.0 - p
    } else {
        // Continued fraction for Q(a, x).
        let tiny = 1.0e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / tiny;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..1000 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < tiny {
                d = tiny;
            }
            c = b + an / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-15 {
                break;
            }
        }
        (-x + a * x.ln() - ln_gamma(a)).exp() * h
    }
}

#[test]
fn speed_distribution_passes_chi_square_goodness_of_fit() {
    let mass = n2_mass();
    let t_k = 300.0;
    let t = Temperature::new(t_k);
    let vp = most_probable_speed(t, mass).expect("valid").value();
    // Equal-probability bins in x = v / vp using the analytic CDF.
    let bins = 14usize;
    let edges: Vec<f64> = (1..bins)
        .map(|i| {
            // Find x such that CDF(x * vp) = i / bins by bisection.
            let target = i as f64 / bins as f64;
            let (mut lo, mut hi) = (0.0_f64, 4.0_f64);
            for _ in 0..80 {
                let mid = 0.5 * (lo + hi);
                let cdf = speed_cdf(Velocity::new(mid * vp), t, mass).expect("valid");
                if cdf < target {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            0.5 * (lo + hi) * vp
        })
        .collect();
    let mut counts = vec![0usize; bins];
    let rng = Rng::new(0xfeed_face_cafe_beef, 11);
    let n_samples: u32 = 140_000;
    for i in 0..n_samples {
        let v = sample_speed(&rng, 0, i, t, mass).expect("valid").value();
        let mut bin = bins - 1;
        for (k, &edge) in edges.iter().enumerate() {
            if v < edge {
                bin = k;
                break;
            }
        }
        counts[bin] += 1;
    }
    let expected = n_samples as f64 / bins as f64;
    let chi2: f64 = counts
        .iter()
        .map(|&c| {
            let d = c as f64 - expected;
            d * d / expected
        })
        .sum();
    let df = (bins - 1) as f64;
    let p_value = gamma_q(df / 2.0, chi2 / 2.0);
    eprintln!("chi2 = {chi2:.3}, df = {df}, p = {p_value:.4}");
    assert!(chi2 < 60.0, "chi2 = {chi2} (df = {df})");
    assert!(p_value > 0.01, "p = {p_value} (chi2 = {chi2}, df = {df})");
}

#[test]
fn sampling_is_deterministic_and_seed_dependent() {
    let mass = n2_mass();
    let t = Temperature::new(300.0);
    let rng_a = Rng::new(42, 3);
    let rng_b = Rng::new(42, 3);
    let rng_c = Rng::new(43, 3);
    let v1 = sample_velocity(&rng_a, 5, 9, t, mass).expect("valid");
    let v2 = sample_velocity(&rng_b, 5, 9, t, mass).expect("valid");
    let v3 = sample_velocity(&rng_c, 5, 9, t, mass).expect("valid");
    assert_eq!(v1, v2);
    assert_ne!(v1, v3);
    let z1 = standard_normal(&rng_a, 0, 0, 0);
    let z2 = standard_normal(&rng_b, 0, 0, 0);
    assert_eq!(z1, z2);
    // Repeated standard normals have zero mean and unit variance in a large sample.
    let rng = Rng::new(7, 0);
    let n = 200_000u32;
    let mut s = 0.0;
    let mut s2 = 0.0;
    for i in 0..n {
        let z = standard_normal(&rng, 0, i, 0);
        s += z;
        s2 += z * z;
    }
    let mean = s / n as f64;
    let var = s2 / n as f64 - mean * mean;
    assert!(mean.abs() < 5.0 / (n as f64).sqrt(), "mean = {mean}");
    assert!((var - 1.0).abs() < 0.02, "var = {var}");
}
