//! Tests for damping, driven resonance, partials, timbre descriptors and beats
//! (PH-17-012, PH-17-025, PH-17-038, PH-17-039).
//! Reference values come from time integration (RK4), a sampled tone with a numerical envelope,
//! and exact rational sums (H_10 = 7381/2520).

use std::f64::consts::PI;

use echo_acoustics::instruments::InstrumentError;
use echo_acoustics::instruments::string::{inharmonicity, stiff_frequency};
use echo_acoustics::instruments::tone::{
    beat_envelope, beat_frequency, beat_modulation_depth, decay_time, driven_amplitude, peak_ratio,
    resonance_peak_frequency, sawtooth_amplitudes, spectral_centroid_amplitude,
    spectral_centroid_power, write_wav_mono16,
};
use echo_core::units::{Acceleration, Frequency, Length, Pressure, Time};

/// One RK4 step of x'' = −ω0² x − 2ζω0 x' + g(t).
fn rk4_step(
    x: &mut f64,
    v: &mut f64,
    t: f64,
    dt: f64,
    w0: f64,
    zeta: f64,
    drive: &dyn Fn(f64) -> f64,
) {
    let f = |t: f64, x: f64, v: f64| -w0 * w0 * x - 2.0 * zeta * w0 * v + drive(t);
    let k1x = *v;
    let k1v = f(t, *x, *v);
    let k2x = *v + 0.5 * dt * k1v;
    let k2v = f(t + 0.5 * dt, *x + 0.5 * dt * k1x, *v + 0.5 * dt * k1v);
    let k3x = *v + 0.5 * dt * k2v;
    let k3v = f(t + 0.5 * dt, *x + 0.5 * dt * k2x, *v + 0.5 * dt * k2v);
    let k4x = *v + dt * k3v;
    let k4v = f(t + dt, *x + dt * k3x, *v + dt * k3v);
    *x += dt / 6.0 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
    *v += dt / 6.0 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
}

#[test]
fn free_decay_peak_ratio_and_decay_time_match_time_integration() {
    // f0 = 440 Hz, ζ = 0.01: successive peaks differ by exp(2πζ/√(1−ζ²)).
    let f0 = 440.0;
    let zeta = 0.01;
    let w0 = 2.0 * PI * f0;
    let dt = 1e-7;
    let (mut x, mut v, mut t) = (1.0_f64, 0.0_f64, 0.0_f64);
    let mut peaks: Vec<(f64, f64)> = Vec::new(); // (time, |x|) at velocity sign changes
    let zero = |_t: f64| 0.0;
    let mut prev_v = v;
    let t_end = 0.08;
    while t < t_end {
        rk4_step(&mut x, &mut v, t, dt, w0, zeta, &zero);
        t += dt;
        if prev_v > 0.0 && v <= 0.0 {
            peaks.push((t, x.abs()));
        }
        prev_v = v;
    }
    let ratio_measured = peaks[0].1 / peaks[1].1;
    let ratio_exact = peak_ratio(zeta).expect("0 < ζ < 1");
    assert!(
        (ratio_measured / ratio_exact - 1.0).abs() < 1e-5,
        "peak ratio {ratio_measured} vs {ratio_exact}"
    );
    // Amplitude decays as exp(−t/τ). Compare the peak near t = τ with e^{-1} of the first peak.
    let tau = decay_time(Frequency::new(f0), zeta).expect("ζ > 0").value();
    let (t_near, a_near) = *peaks
        .iter()
        .min_by(|p, q| (p.0 - tau).abs().total_cmp(&(q.0 - tau).abs()))
        .expect("peaks exist");
    let expected = peaks[0].1 * (-(t_near - peaks[0].0) / tau).exp();
    assert!(
        (a_near / expected - 1.0).abs() < 1e-3,
        "decay {a_near} vs {expected}"
    );
}

#[test]
fn driven_steady_state_matches_the_resonance_formula() {
    // f0 = 100 Hz, ζ = 0.05, F0/m = 1 m/s². Run 19 decay times so the transient is gone.
    let f0 = 100.0;
    let zeta = 0.05;
    let w0 = 2.0 * PI * f0;
    let drive_acc = 1.0;
    let dt = 1e-5;
    let t_total = 0.6;
    let t_measure = 0.1;
    for ratio in [0.5_f64, 1.0, 1.5] {
        let fe = f0 * ratio;
        let we = 2.0 * PI * fe;
        let drive = move |t: f64| drive_acc * (we * t).cos();
        let (mut x, mut v, mut t) = (0.0_f64, 0.0_f64, 0.0_f64);
        let mut peak = 0.0_f64;
        while t < t_total {
            rk4_step(&mut x, &mut v, t, dt, w0, zeta, &drive);
            t += dt;
            if t > t_total - t_measure {
                peak = peak.max(x.abs());
            }
        }
        let formula = driven_amplitude(
            Acceleration::new(drive_acc),
            Frequency::new(f0),
            zeta,
            Frequency::new(fe),
        )
        .value();
        assert!(
            (peak / formula - 1.0).abs() < 2e-3,
            "ratio {ratio}: RK4 {peak} vs formula {formula}"
        );
    }
}

#[test]
fn resonance_peak_position_and_height_match_the_scan() {
    // ζ = 0.1, f0 = 100 Hz: f_p = f0 sqrt(1 − 2ζ²). The height is (F0/m) / (2 ζ ω0² sqrt(1 − ζ²)).
    let f0 = Frequency::new(100.0);
    let zeta = 0.1;
    let drive = Acceleration::new(1.0);
    let fp = resonance_peak_frequency(f0, zeta)
        .expect("ζ < 1/√2")
        .value();
    let (mut best_f, mut best_a) = (0.0, 0.0);
    let mut f = 80.0;
    while f <= 120.0 {
        let a = driven_amplitude(drive, f0, zeta, Frequency::new(f)).value();
        if a > best_a {
            best_a = a;
            best_f = f;
        }
        f += 1e-4;
    }
    assert!(
        (best_f - fp).abs() < 2e-3,
        "scan peak {best_f} vs formula {fp}"
    );
    let w0 = 2.0 * PI * 100.0;
    let height = 1.0 / (2.0 * zeta * w0 * w0 * (1.0 - zeta * zeta).sqrt());
    assert!(
        (best_a / height - 1.0).abs() < 1e-6,
        "height {best_a} vs {height}"
    );
    assert!(resonance_peak_frequency(f0, 0.8).is_err());
}

#[test]
fn sawtooth_centroids_match_exact_rational_sums() {
    // A_n = 1/n for n = 1..10. Amplitude centroid = 10 f0 / H_10 with H_10 = 7381/2520.
    // Power centroid = (Σ 1/n) / (Σ 1/n²) f0.
    let f0 = Frequency::new(440.0);
    let amps = sawtooth_amplitudes(10);
    let h10 = 7381.0 / 2520.0;
    let got_amp = spectral_centroid_amplitude(f0, &amps).value();
    assert!(
        (got_amp - 440.0 * 10.0 / h10).abs() < 1e-9,
        "amplitude centroid {got_amp}"
    );
    let sum1: f64 = (1..=10).map(|n| 1.0 / n as f64).sum();
    let sum2: f64 = (1..=10).map(|n| 1.0 / (n as f64 * n as f64)).sum();
    let got_pow = spectral_centroid_power(f0, &amps).value();
    assert!(
        (got_pow - 440.0 * sum1 / sum2).abs() < 1e-9,
        "power centroid {got_pow}"
    );
    assert!((sum1 - h10).abs() < 1e-12);
}

#[test]
fn stiff_string_partials_keep_the_inharmonic_law_in_the_timbre() {
    // The timbre centroid moves up when the partials are stretched: a check that the
    // inharmonicity from the string module reaches the spectrum.
    let e = Pressure::new(200.0e9);
    let d = echo_core::units::Length::new(1.58e-3);
    let t = echo_core::units::Force::new(70.0);
    let l = echo_core::units::Length::new(0.650);
    let b = inharmonicity(e, d, t, l);
    let f1 = Frequency::new(287.82);
    let partials: Vec<f64> = (1..=10_u32)
        .map(|n| stiff_frequency(f1, b, n).expect("valid").value() / f1.value())
        .collect();
    let amps = sawtooth_amplitudes(10);
    let ideal_centroid = spectral_centroid_amplitude(f1, &amps).value();
    let stretched: f64 = partials.iter().zip(&amps).map(|(r, a)| r * a).sum::<f64>()
        / amps.iter().sum::<f64>()
        * f1.value();
    assert!(
        stretched > ideal_centroid,
        "stiff centroid {stretched} vs ideal {ideal_centroid}"
    );
    assert!(b > 0.0 && b < 0.05, "B = {b}");
}

#[test]
fn beat_frequency_envelope_and_depth_match_sampled_tones() {
    let f1 = 440.0;
    let f2 = 443.0;
    let (a1, a2) = (1.0_f64, 0.5_f64);
    let df = beat_frequency(Frequency::new(f1), Frequency::new(f2));
    assert!((df.value() - 3.0).abs() < 1e-12);
    let sr = 96_000.0;
    let n = sr as usize;
    let p: Vec<f64> = (0..n)
        .map(|i| {
            let t = i as f64 / sr;
            a1 * (2.0 * PI * f1 * t).cos() + a2 * (2.0 * PI * f2 * t).cos()
        })
        .collect();
    // Numerical envelope: maximum of |p| over one carrier period centred on t.
    let carrier_half = 0.5 / 441.5;
    // Returns (max |p| in the window, time of that maximum). At the carrier peak the
    // maximum equals the envelope at that time, so it is compared with E(t*), not E(t).
    let numeric_env = |t: f64| -> (f64, f64) {
        let lo = ((t - carrier_half) * sr).max(0.0) as usize;
        let hi = (((t + carrier_half) * sr) as usize).min(n - 1);
        let (idx, val) = (lo..=hi)
            .map(|i| (i, p[i].abs()))
            .fold(
                (lo, 0.0_f64),
                |best, cur| if cur.1 > best.1 { cur } else { best },
            );
        (val, idx as f64 / sr)
    };
    // The envelope peaks at multiples of 1/Δf and dips at half-integers.
    for k in 0..3 {
        let t_max = k as f64 / 3.0 + 0.1;
        let t_peak = (t_max * 3.0).round() / 3.0;
        let (got, _) = numeric_env(t_peak);
        let formula = beat_envelope(a1, a2, df, Time::new(t_peak));
        assert!(
            (got - (a1 + a2)).abs() < 2e-3,
            "peak at {t_peak}: numeric {got}"
        );
        assert!(
            (formula - (a1 + a2)).abs() < 1e-12,
            "formula peak {formula}"
        );
        let t_dip = t_peak + 0.5 / 3.0;
        let (got_dip, _) = numeric_env(t_dip);
        assert!(
            (got_dip - (a1 - a2)).abs() < 3e-3,
            "dip at {t_dip}: numeric {got_dip}"
        );
    }
    // Across random times the formula and the numeric envelope agree.
    for &t in &[0.11_f64, 0.27, 0.58, 0.83] {
        let (got, t_star) = numeric_env(t);
        let formula = beat_envelope(a1, a2, df, Time::new(t_star));
        assert!(
            (got - formula).abs() < 2e-3,
            "t = {t}: numeric {got} vs formula at {t_star} {formula}"
        );
    }
    assert!((beat_modulation_depth(a1, a2) - 0.5).abs() < 1e-12);
}

#[test]
fn beat_envelope_cannot_exceed_the_sum_or_fall_below_the_difference() {
    // Bounds that hold at every time, for any phase: |A1 − A2| ≤ E(t) ≤ A1 + A2.
    let df = Frequency::new(2.0);
    for i in 0..1000 {
        let t = Time::new(i as f64 * 0.0137);
        let e = beat_envelope(2.0, 0.7, df, t);
        assert!((1.3 - 1e-12..=2.7 + 1e-12).contains(&e), "E({t:?}) = {e}");
    }
}

#[test]
fn damping_and_driven_inputs_are_checked() {
    assert_eq!(
        decay_time(Frequency::new(440.0), 0.0),
        Err(InstrumentError::OutOfRange("damping ratio must be > 0"))
    );
    assert!(peak_ratio(1.2).is_err());
}

/// Writes listening samples under target/wave15-T0291/. Run once with --ignored.
#[test]
#[ignore = "writes WAV files to target/; run once with --ignored"]
fn write_listening_samples() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/wave15-T0291/");
    let sr = 44_100_u32;
    // Beats: 440 Hz and 443 Hz, 2 s.
    let beats: Vec<f64> = (0..(2 * sr as usize))
        .map(|i| {
            let t = i as f64 / sr as f64;
            0.5 * (2.0 * PI * 440.0 * t).cos() + 0.25 * (2.0 * PI * 443.0 * t).cos()
        })
        .collect();
    write_wav_mono16(
        std::path::Path::new(&format!("{dir}beats_440_443.wav")),
        sr,
        &beats,
    )
    .expect("write beats");
    // Plucked string: stiff partials from the card's string, 1/n amplitudes, ζ = 0.002 per partial.
    let e = Pressure::new(200.0e9);
    let d = Length::new(1.58e-3);
    let t = echo_core::units::Force::new(70.0);
    let l = Length::new(0.650);
    let b = inharmonicity(e, d, t, l);
    let f1 = Frequency::new(287.82);
    let dur = 2.0;
    let pluck: Vec<f64> = (0..((dur * sr as f64) as usize))
        .map(|i| {
            let tt = i as f64 / sr as f64;
            (1..=10_u32)
                .map(|n| {
                    let fnn = stiff_frequency(f1, b, n).expect("valid");
                    let tau = decay_time(fnn, 0.002).expect("ζ > 0").value();
                    (1.0 / f64::from(n)) * (-tt / tau).exp() * (2.0 * PI * fnn.value() * tt).cos()
                })
                .sum::<f64>()
                * 0.4
        })
        .collect();
    write_wav_mono16(
        std::path::Path::new(&format!("{dir}pluck_stiff_string.wav")),
        sr,
        &pluck,
    )
    .expect("write pluck");
}
