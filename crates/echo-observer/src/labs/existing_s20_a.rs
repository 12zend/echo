//! Labs of T-0448: instruments and cameras: noise, drift, dead time, information, exposure,
//! colour balance and tone, on the models `measurement`, `sensor`, `camera` and `output`.

use core::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::{Dimensionless, Quantity as Q};
use echo_lab::color::{planck, xyz_of, xyz_to_linear_srgb};
use echo_lab::quick::{
    analytic, at_pixels, converged, curve, fail, integrate, invariant, log_slope, luminance,
    measured,
};
use echo_lab::{ImageKind, Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

use crate::camera;
use crate::measurement::{
    attenuation, calibration, clock, deadtime, info, noise, resolution, response,
};
use crate::output::demosaic;
use crate::sensor::cfa::BayerPattern;
use crate::sensor::noise::NoiseSource;
use crate::sensor::readout::{SensorParams, read_frame};

fn instruments(p: &ParamSet) -> Result<LabOutput, LabError> {
    const N: &[&str] = &["PH-20-002"];
    const R: &[&str] = &["PH-20-003"];
    const C: &[&str] = &["PH-20-011"];
    const D: &[&str] = &["PH-20-012"];
    const T: &[&str] = &["PH-20-013"];
    const F: &[&str] = &["PH-20-016"];
    const K: &[&str] = &["PH-20-021"];
    let scatter = p.si_value("observer.existing_s20_a.reading_noise")?;
    let aging = p.si_value("observer.existing_s20_a.aging")?;
    let lag = p.si_value("observer.existing_s20_a.lag")?;
    let colour = p.si_value("observer.existing_s20_a.flicker")?;
    // Mean of more and more readings.
    let spread = |n: u32| {
        let s: f64 = (0..400)
            .map(|r| {
                let mut g = NoiseSource::new(Rng::new(20_002, 0), r, n);
                ((0..n).map(|_| g.standard_normal()).sum::<f64>() / f64::from(n)).powi(2)
            })
            .sum();
        (s / 400.0).sqrt()
    };
    // Scale checked against eleven known weights.
    let check = |scatter: f64| {
        let mut g = NoiseSource::new(Rng::new(20_011, 0), 0, 0);
        let xs: Vec<Dimensionless> = (0..11).map(|i| Q::new(f64::from(i))).collect();
        let ys: Vec<Dimensionless> = xs
            .iter()
            .map(|x| Q::new(0.3 + 1.05 * x.value() + scatter * g.standard_normal()))
            .collect();
        calibration::fit_linear(&xs, &ys).map_err(fail)
    };
    let fit = check(scatter)?;
    let test = check(0.05)?.calibration;
    let back = {
        let y = calibration::apply_linear(&test, Q::new(4.2)).map_err(fail)?;
        calibration::invert_linear(&test, y).map_err(fail)?.value()
    };
    let old = |rate: f64| {
        calibration::DriftModel::new(Q::new(0.0), Q::new(0.0), Q::new(1.0), Q::new(293.15))
            .and_then(|d| d.with_gain_rate(Q::new(rate / 86_400.0)))
            .map_err(fail)
    };
    let drift = old(aging)?;
    let year = old(0.01)?
        .reading(Q::new(10.0), Q::new(10.0 * 86_400.0), Q::new(293.15))
        .map_err(fail)?
        .value();
    let probe = response::FirstOrderResponse::new(Q::new(2.0)).map_err(fail)?;
    let follow = probe
        .simulate_rk4(|_| Q::new(1.0), Q::new(0.01), Q::new(0.0), 200)
        .map_err(fail)?;
    let mine = response::FirstOrderResponse::new(Q::new(lag)).map_err(fail)?;
    let hum = |power: f64, seed: u64| -> Result<Vec<f64>, LabError> {
        let spec = noise::PowerLawNoiseSpec {
            alpha: power,
            low_cutoff: Q::new(1.0 / 4096.0),
            high_cutoff: Q::new(0.5),
        };
        Ok(noise::synthesize_power_law_noise(
            Rng::new(seed, 0),
            4096,
            Q::new(1.0),
            spec,
            Q::new(1.0),
        )
        .map_err(fail)?
        .iter()
        .map(|v| v.value())
        .collect())
    };
    // Power in octaves of the frequency by a plain Fourier sum.
    let power = |v: &[f64], lo: usize, hi: usize| {
        let n = v.len() as f64;
        (lo..hi)
            .map(|k| {
                let (mut c, mut s) = (0.0, 0.0);
                for (i, x) in v.iter().enumerate() {
                    let a = 2.0 * PI * k as f64 * i as f64 / n;
                    c += x * a.cos();
                    s += x * a.sin();
                }
                (c * c + s * s) / n
            })
            .sum::<f64>()
            / (hi - lo) as f64
    };
    let shown = hum(colour, 4)?;
    let pink = hum(1.0, 5)?;
    let tilt = log_slope(&[
        (24.0, power(&pink, 16, 32)),
        (384.0, power(&pink, 256, 512)),
    ]);
    let ticks = |kind: clock::ClockNoiseType| -> Result<f64, LabError> {
        let v = clock::generate_clock_noise(Rng::new(20_021, 0), 65_536, kind, Q::new(1.0))
            .map_err(fail)?;
        let at = |n: usize| clock::allan_deviation(&v, n).map_or(f64::NAN, |d| d.value());
        Ok(log_slope(&[(4.0, at(4)), (256.0, at(256))]))
    };
    let dip = |x: f64| {
        let a = resolution::rayleigh_angle(Q::new(5.5e-7), Q::new(0.1))
            .map_err(fail)?
            .value();
        resolution::valley_depth(Q::new(x * a), Q::new(5.5e-7), Q::new(0.1))
            .map(|v| v.value())
            .map_err(fail)
    };
    Ok(LabOutput {
        series: vec![
            Series::new(
                "leftover_of_the_calibration",
                "known weight (1)",
                "reading minus line (1)",
                fit.residuals
                    .iter()
                    .enumerate()
                    .map(|(i, r)| (i as f64, r.value()))
                    .collect(),
            ),
            curve(
                "aging_scale",
                "time (days)",
                "reading of a weight of 10 (1)",
                (0.0, 60.0, 30),
                |d| {
                    drift
                        .reading(Q::new(10.0), Q::new(86_400.0 * d), Q::new(293.15))
                        .map_or(f64::NAN, |v| v.value())
                },
            ),
            curve(
                "slow_probe",
                "time (s)",
                "reading (1)",
                (0.0, 20.0, 40),
                |t| {
                    mine.step(Q::new(t), Q::new(0.0), Q::new(1.0))
                        .map_or(f64::NAN, |v| v.value())
                },
            ),
            Series::new(
                "slow_noise",
                "sample",
                "noise (1)",
                shown
                    .iter()
                    .take(512)
                    .enumerate()
                    .map(|(i, v)| (i as f64, *v))
                    .collect(),
            ),
        ],
        checks: vec![
            converged(
                "power of the number of readings in the error of their mean (1)",
                N,
                "-1/2",
                log_slope(&[(4.0, spread(4)), (256.0, spread(256))]),
                -0.5,
                0.03,
            ),
            measured(
                "dip between two stars at Rayleigh's distance (1)",
                R,
                "26.5 % below the peaks (Rayleigh 1879)",
                dip(1.0)?,
                0.265,
                0.01,
            ),
            converged(
                "slope found by the calibration (1)",
                C,
                "1.05 put in; standard error 0.005",
                test.gain.value(),
                1.05,
                0.02,
            ),
            invariant(
                "weight read back through the calibration (1)",
                C,
                "the inverse of the line",
                back,
                4.2,
                1e-9,
            ),
            analytic(
                "reading of a weight of 10 after ten days at 1 % a day (1)",
                D,
                "10 (1 + 0.1)",
                year,
                11.0,
                1e-9,
            ),
            converged(
                "reading after one time constant (1)",
                T,
                "1 - 1/e",
                follow[200].value(),
                1.0 - (-1.0_f64).exp(),
                1e-6,
            ),
            converged(
                "power of the frequency in the pink noise (1)",
                F,
                "-1: equal power in every octave",
                tilt,
                -1.0,
                0.15,
            ),
            converged(
                "power of the averaging time in a clock with white frequency noise (1)",
                K,
                "-1/2 (Allan 1966)",
                ticks(clock::ClockNoiseType::WhiteFrequency)?,
                -0.5,
                0.05,
            ),
            converged(
                "the same for a clock that wanders at random (1)",
                K,
                "+1/2",
                ticks(clock::ClockNoiseType::RandomWalkFrequency)?,
                0.5,
                0.12,
            ),
        ],
        ..LabOutput::default()
    })
}

fn counting(p: &ParamSet) -> Result<LabOutput, LabError> {
    const E: &[&str] = &["PH-20-004"];
    const D: &[&str] = &["PH-20-014"];
    let rate = p.si_value("observer.existing_s20_a.event_rate")?;
    let seen = |r: f64, m: deadtime::DeadTimeModel| {
        deadtime::observed_rate(Q::new(r), Q::new(5.0e-5), m).map_or(f64::NAN, |v| v.value())
    };
    let count = |r: f64, m: deadtime::DeadTimeModel| {
        deadtime::monte_carlo_rate(
            Rng::new(20_014, 0),
            Q::new(r),
            Q::new(5.0e-5),
            m,
            Q::new(10.0),
        )
        .map_or(f64::NAN, |v| v.value())
    };
    // Layer of a detector: what stops in it is seen, and only a part of that gives a pulse.
    let rng = Rng::new(20_004, 0);
    let caught = (0..200_000_u32)
        .filter(|i| {
            let depth = -rng.uniform_f64(*i, 0, 0).max(1e-300).ln() / 50.0;
            depth < 0.02 && rng.uniform_f64(*i, 0, 1) < 0.9
        })
        .count() as f64
        / 200_000.0;
    use deadtime::DeadTimeModel::{NonParalyzable, Paralyzable};
    Ok(LabOutput {
        series: vec![
            curve(
                "counted_nonparalysable",
                "particles per second",
                "counts per second",
                (0.0, rate, 40),
                |r| seen(r, NonParalyzable),
            ),
            curve(
                "counted_paralysable",
                "particles per second",
                "counts per second",
                (0.0, rate, 40),
                |r| seen(r, Paralyzable),
            ),
        ],
        checks: vec![
            converged(
                "share of the particles that a layer counts (1)",
                E,
                "stopped share 1 - exp(-1) times 0.9",
                caught,
                0.9 * (1.0 - (-1.0_f64).exp()),
                4e-3,
            ),
            converged(
                "counts at 20000 particles per second, dead for 50 us (1/s)",
                D,
                "n / (1 + n tau) = 10000",
                count(2.0e4, NonParalyzable),
                1.0e4,
                100.0,
            ),
            converged(
                "the same when every particle starts the pause anew (1/s)",
                D,
                "n exp(-n tau) = 7358",
                count(2.0e4, Paralyzable),
                2.0e4 * (-1.0_f64).exp(),
                100.0,
            ),
            invariant(
                "a strong source can read lower than a weak one (1)",
                D,
                "a counter that is paralysed: a danger with old instruments",
                f64::from(u8::from(
                    seen(2.0e5, Paralyzable) < seen(1.0e4, Paralyzable),
                )),
                1.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

fn messages(p: &ParamSet) -> Result<LabOutput, LabError> {
    const E: &[&str] = &["PH-20-006"];
    const I: &[&str] = &["PH-20-007"];
    const A: &[&str] = &["PH-20-008"];
    let cable = p.si_value("observer.existing_s20_a.cable")?;
    // Cable that keeps 1/e of the power every 500 m; noise a thousandth of the power sent.
    let left = |m: f64| {
        attenuation::beer_lambert_transmittance(Q::new(1.0 / 500.0), Q::new(m))
            .map_or(f64::NAN, |v| v.value())
    };
    let bits = |m: f64| {
        info::shannon_hartley_capacity(Q::new(3000.0), Q::new(left(m)), Q::new(1e-3))
            .unwrap_or(f64::NAN)
    };
    let dice = info::shannon_entropy_bits(&[1.0 / 6.0; 6]).map_err(fail)?;
    // Symbols sent over a channel that flips one in ten, counted.
    let rng = Rng::new(20_007, 0);
    let mut table = vec![vec![0.0; 2]; 2];
    let n = 200_000_u32;
    for i in 0..n {
        let x = usize::from(rng.uniform_f64(i, 0, 0) < 0.5);
        let y = if rng.uniform_f64(i, 0, 1) < 0.1 {
            1 - x
        } else {
            x
        };
        table[x][y] += 1.0 / f64::from(n);
    }
    let shared = info::mutual_information_bits(&table).map_err(fail)?;
    let capacity = info::binary_symmetric_capacity(0.1).map_err(fail)?;
    // Three-fold repetition with a vote: fewer errors for three times the symbols.
    let wrong = (0..n)
        .filter(|i| (0..3).filter(|d| rng.uniform_f64(*i, 1, *d) < 0.1).count() >= 2)
        .count() as f64
        / f64::from(n);
    Ok(LabOutput {
        series: vec![
            curve(
                "signal_left",
                "length (m)",
                "share of the power (1)",
                (0.0, cable, 40),
                left,
            ),
            curve(
                "bits_per_second",
                "length (m)",
                "largest rate (bit/s)",
                (0.0, cable, 40),
                bits,
            ),
        ],
        checks: vec![
            analytic(
                "news in one throw of a die (bit)",
                E,
                "log2 6",
                dice,
                6.0_f64.log2(),
                1e-12,
            ),
            converged(
                "news that gets through when one bit in ten flips (bit)",
                I,
                "1 - H(0.1) = 0.531 (Shannon 1948)",
                shared,
                capacity,
                4e-3,
            ),
            converged(
                "errors after sending every bit three times and voting (1)",
                I,
                "3 p^2 (1 - p) + p^3 = 0.028",
                wrong,
                0.028,
                1.5e-3,
            ),
            measured(
                "largest rate of a telephone line of 3 kHz with 30 dB (bit/s)",
                I,
                "29 900 (modems reached 28 800)",
                info::shannon_hartley_capacity(Q::new(3000.0), Q::new(1.0), Q::new(1e-3))
                    .map_err(fail)?,
                29_900.0,
                50.0,
            ),
            converged(
                "power after two cables in a row over the product of both (1)",
                A,
                "losses multiply",
                left(700.0) / (left(300.0) * left(400.0)),
                1.0,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

fn exposure(p: &ParamSet) -> Result<LabOutput, LabError> {
    const E: &[&str] = &["PH-28-001"];
    const N: &[&str] = &["PH-28-004"];
    const V: &[&str] = &["PH-28-007"];
    const D: &[&str] = &["PH-28-008"];
    const S: &[&str] = &["PH-20-015"];
    let light = p.si_value("observer.existing_s20_a.light")?;
    let field = p.si_value("observer.existing_s20_a.field")?;
    let chip = || SensorParams {
        pixel_area: Q::new(1.6e-11),
        exposure: Q::new(0.02),
        dark_rate: Q::new(0.1),
        full_well_e: 30_000.0,
        gain_e_per_dn: 2.0,
        read_noise_e_rms: 3.0,
        black_level_dn: 64,
        adc_bits: 14,
    };
    // Grey steps, a ball and fine lines, seen with a lens that darkens the corners.
    let (w, h) = (256_usize, 192_usize);
    let scene = |x: f64, y: f64| -> f64 {
        if y > 0.75 {
            0.02 * 1.7_f64.powf((x * 8.0).floor())
        } else if f64::hypot(x - 0.3, (y - 0.38) * 0.75) < 0.17 {
            let (u, v) = ((x - 0.3) / 0.17, (y - 0.38) * 0.75 / 0.17);
            0.1 + 0.8 * (0.6 * (1.0 - u * u - v * v).max(0.0).sqrt() - 0.5 * u + 0.4 * v).max(0.0)
        } else if x > 0.55 && ((x * 256.0 / (2.0 + 6.0 * y)) as usize) % 2 == 0 {
            0.7
        } else {
            0.35
        }
    };
    let fall = |x: f64, y: f64| {
        let r = f64::hypot(x - 0.5, (y - 0.5) * 0.75) / 0.625;
        (r * field.tan()).atan().cos().powi(4)
    };
    let hits: Vec<f64> = at_pixels(w, h, |x, y| light * scene(x, y) * fall(x, y));
    let raw = read_frame(&chip(), &hits, 28, 0).map_err(fail)?;
    let pixels: Vec<[f32; 3]> = raw
        .iter()
        .map(|d| {
            let v = ((f64::from(*d) - 64.0) * 2.0 / light) as f32;
            [v; 3]
        })
        .collect();
    let picture = LabImage {
        name: "dim_scene".into(),
        caption: "うす暗い所で撮った写真。上は明るさが 1.7 倍ずつの階段。粒々は光子の数のゆらぎ、周りの暗さはレンズの周辺減光".into(),
        kind: ImageKind::Camera,
        width: w,
        height: h,
        pixels,
    };
    let patch = |mean: f64| -> Result<(f64, f64), LabError> {
        let v = read_frame(&chip(), &vec![mean; 20_000], 5, 1).map_err(fail)?;
        let e: Vec<f64> = v.iter().map(|d| (f64::from(*d) - 64.0) * 2.0).collect();
        let m = e.iter().sum::<f64>() / 2e4;
        Ok((m, e.iter().map(|x| (x - m).powi(2)).sum::<f64>() / 2e4))
    };
    let (mean, var) = patch(1000.0)?;
    let full = patch(60_000.0)?;
    let on =
        |stop: f64| camera::camera_equation_irradiance(Q::new(100.0), 1.0, stop, 0.0, 0.0).value();
    // Light of an even wall through a round opening, added up over the opening.
    let own = {
        let half = (0.5_f64 / 8.0).atan();
        100.0 * 2.0 * PI * integrate(0.0, half, 2000, |t| t.sin() * t.cos())
    };
    let noise_to = |e: f64| e / (e + 9.0).sqrt();
    Ok(LabOutput {
        images: vec![picture],
        series: vec![
            curve(
                "signal_over_noise",
                "log10 of the photoelectrons",
                "signal over noise (1)",
                (0.0, light.log10() + 0.5, 40),
                |e| noise_to(10.0_f64.powf(e)),
            ),
            curve(
                "light_towards_the_corner",
                "field angle (rad)",
                "light over the middle (1)",
                (0.0, field, 30),
                |a| a.cos().powi(4),
            ),
        ],
        checks: vec![
            converged(
                "light on the sensor behind f/8 for a wall of 100 W/m^2/sr (W/m^2)",
                E,
                "added up over the opening: pi L / (4 N^2)",
                on(8.0),
                own,
                0.01 * own,
            ),
            invariant(
                "light at f/4 over f/5.6 (1)",
                E,
                "one stop doubles the light",
                on(4.0) / on(4.0 * 2.0_f64.sqrt()),
                2.0,
                0.02,
            ),
            converged(
                "variance of 1000 photoelectrons read out (electrons^2)",
                N,
                "photons 1000, read noise 9, rounding 4/12",
                var,
                1000.0 + 9.0 + 4.0 / 12.0,
                40.0,
            ),
            converged(
                "mean of those readings (electrons)",
                N,
                "the noise does not shift the mean",
                mean,
                1000.0,
                1.2,
            ),
            invariant(
                "reading of a pixel that gets twice its full well (electrons)",
                S,
                "it stays full",
                full.0,
                30_000.0,
                2.0,
            ),
            measured(
                "range from full well to read noise (stops)",
                D,
                "13.3: log2(30000 / 3)",
                (30_000.0_f64 / 3.0).log2(),
                13.3,
                0.05,
            ),
            analytic(
                "light at a field angle of 45 degrees over the middle (1)",
                V,
                "cos^4 = 1/4",
                camera::camera_equation_irradiance(Q::new(1.0), 1.0, 2.0, 0.0, 0.25 * PI).value()
                    / camera::camera_equation_irradiance(Q::new(1.0), 1.0, 2.0, 0.0, 0.0).value(),
                0.25,
                1e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

fn colours(p: &ParamSet) -> Result<LabOutput, LabError> {
    const W: &[&str] = &["PH-28-009"];
    const F: &[&str] = &["PH-28-010"];
    const T: &[&str] = &["PH-28-013"];
    let lamp = p.si_value("observer.existing_s20_a.lamp")?;
    let stripes = p.si_value("observer.existing_s20_a.stripes")?;
    let window = p.si_value("observer.existing_s20_a.window")?;
    // Six paints under a lamp: as recorded (top) and balanced on white (bottom).
    let paint = |k: usize, nm: f64| -> f64 {
        let band = |c: f64, w: f64| (-0.5 * ((nm - c) / w).powi(2)).exp();
        match k {
            0 => 0.9,
            1 => 0.06 + 0.7 / (1.0 + (-(nm - 600.0) / 12.0).exp()),
            2 => 0.06 + 0.55 * band(530.0, 35.0),
            3 => 0.05 + 0.6 * band(450.0, 35.0),
            4 => 0.06 + 0.75 / (1.0 + (-(nm - 520.0) / 12.0).exp()),
            _ => 0.35,
        }
    };
    let day = 6500.0;
    let seen = |k: usize, t: f64| xyz_of(|nm| planck(nm, t) * paint(k, nm));
    let white = |t: f64| xyz_of(|nm| planck(nm, t));
    let (lit, sun) = (white(lamp), white(day));
    let mut patches = Vec::new();
    for k in 0..6 {
        let raw = seen(k, lamp).map(|v| v / lit[1]);
        let fixed = echo_lab::color::white_balance(seen(k, lamp), lit);
        patches.push([xyz_to_linear_srgb(raw), xyz_to_linear_srgb(fixed)]);
    }
    let board: Vec<[f32; 3]> = at_pixels(240, 128, |x, y| {
        let k = ((x * 6.0) as usize).min(5);
        patches[k][usize::from(y < 0.5)].map(|v| v as f32)
    });
    let shift = {
        // Grey under the lamp after the balance: red minus blue.
        let g = xyz_to_linear_srgb(echo_lab::color::white_balance(
            seen(5, 2800.0),
            white(2800.0),
        ));
        (g[0] - g[2]).abs() / g[1]
    };
    let warm = {
        let g = xyz_to_linear_srgb(seen(5, 2800.0));
        g[0] / g[2]
    };
    let rust = {
        // Red paint: balanced lamp light against daylight.
        let a = echo_lab::color::white_balance(seen(1, 2800.0), white(2800.0));
        let b = echo_lab::color::white_balance(seen(1, day), sun);
        (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f64>().sqrt()
    };
    // Black and white stripes under the colour mosaic.
    let mosaic = |f: f64| -> Result<Vec<[f64; 3]>, LabError> {
        let (w, h) = (192, 128);
        let raw: Vec<f64> = (0..w * h)
            .map(|k| {
                let (x, y) = ((k % w) as f64, (k / w) as f64);
                0.5 + 0.5 * (2.0 * PI * f * (x + 0.08 * y)).sin()
            })
            .collect();
        let out = demosaic::bilinear(BayerPattern::Rggb, w, h, &raw).map_err(fail)?;
        Ok(out.into_iter().collect())
    };
    let cloth = mosaic(stripes)?;
    let false_share = |v: &[[f64; 3]]| {
        v.iter()
            .map(|c| c.iter().copied().fold(0.0, f64::max) - c.iter().copied().fold(1.0, f64::min))
            .sum::<f64>()
            / v.len() as f64
    };
    // Room with a window: one exposure against a curve that bends the highlights.
    let bend = |l: f64| l * (1.0 + l / (window * window)) / (1.0 + l);
    let view = |x: f64, y: f64| -> f64 {
        if (0.55..0.9).contains(&x) && (0.35..0.85).contains(&y) {
            window
                * if y > 0.6 {
                    1.0
                } else {
                    0.35 + 0.1 * (40.0 * x).sin()
                }
        } else {
            0.4 + 0.5 * (1.0 - x) * (0.3 + y)
        }
    };
    let room: Vec<[f32; 3]> = at_pixels(256, 128, |x, y| {
        let left = x < 0.5;
        let u = if left { 2.0 * x } else { 2.0 * x - 1.0 };
        let l = view(u, y);
        let v = if left { l.min(1.0) } else { bend(l) };
        [v as f32; 3]
    });
    let plain = |name: &str, caption: &str, w: usize, h: usize, pixels: Vec<[f32; 3]>| LabImage {
        name: name.into(),
        caption: caption.into(),
        kind: ImageKind::Camera,
        width: w,
        height: h,
        pixels,
    };
    let toned = plain(
        "room_with_window",
        "窓のある部屋。左は 1 つの露出のまま（窓が白く飛ぶ）、右は明るい側をなめらかに押さえた写真",
        256,
        128,
        room,
    );
    let sky = luminance(toned.pixels[40 * 256 + 128 + 92]);
    Ok(LabOutput {
        images: vec![
            plain(
                "paints_under_a_lamp",
                "電球の光で見た 6 つの色。上は記録したまま、下は白を白に合わせたもの",
                240,
                128,
                board,
            ),
            plain(
                "stripes_with_false_colour",
                "白黒の細かい縞を、色のモザイクのあるセンサーで撮った写真。ない色が出る",
                192,
                128,
                cloth.iter().map(|c| c.map(|v| v as f32)).collect(),
            ),
            toned,
        ],
        series: vec![
            curve(
                "tone_curve",
                "log10 of the scene light (1)",
                "display light (1)",
                (-2.0, window.log10(), 40),
                |l| bend(10.0_f64.powf(l)),
            ),
            curve(
                "false_colour",
                "stripes per pixel (1)",
                "mean colour error (1)",
                (0.02, stripes, 12),
                |f| mosaic(f).map_or(f64::NAN, |v| false_share(&v)),
            ),
        ],
        checks: vec![
            invariant(
                "red minus blue of a grey paint after the balance (1)",
                W,
                "grey is grey again",
                shift,
                0.0,
                0.01,
            ),
            invariant(
                "red over blue of the same paint before the balance is above five (1)",
                W,
                "a lamp of 2800 K is orange",
                warm.min(5.0),
                5.0,
                0.0,
            ),
            converged(
                "red paint under a balanced lamp against daylight (1)",
                W,
                "close but not equal: one factor per receptor cannot undo the spectrum",
                rust,
                0.05,
                0.05,
            ),
            invariant(
                "colour error of coarse stripes over fine ones (1)",
                F,
                "fine stripes beat with the mosaic",
                f64::from(u8::from(
                    false_share(&mosaic(0.02)?) < 0.2 * false_share(&mosaic(0.42)?),
                )),
                1.0,
                0.0,
            ),
            converged(
                "luminance of the sky in the window after the curve (1)",
                T,
                "read back from the picture: L (1 + L / Lw^2) / (1 + L) with L = Lw is 1 (Reinhard et al. 2002)",
                sky,
                bend(window),
                1e-6,
            ),
            invariant(
                "the curve never turns back (1)",
                T,
                "brighter stays brighter",
                (1..1000)
                    .map(|i| bend(0.1 * f64::from(i)) - bend(0.1 * f64::from(i - 1)))
                    .fold(f64::MAX, f64::min)
                    .min(0.0),
                0.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "observer.instruments",
            title: "測定ノイズ、分解能、校正、ドリフト、応答時間、1/f ノイズ、時計の安定度",
            terms: &[
                "PH-20-002",
                "PH-20-003",
                "PH-20-011",
                "PH-20-012",
                "PH-20-013",
                "PH-20-016",
                "PH-20-021",
            ],
            params: &[
                "observer.existing_s20_a.reading_noise",
                "observer.existing_s20_a.aging",
                "observer.existing_s20_a.lag",
                "observer.existing_s20_a.flicker",
            ],
            run: instruments,
        },
        Lab {
            id: "observer.counting",
            title: "検出効率と不感時間",
            terms: &["PH-20-004", "PH-20-014"],
            params: &["observer.existing_s20_a.event_rate"],
            run: counting,
        },
        Lab {
            id: "observer.messages",
            title: "情報エントロピー、情報伝達、信号減衰",
            terms: &["PH-20-006", "PH-20-007", "PH-20-008"],
            params: &["observer.existing_s20_a.cable"],
            run: messages,
        },
        Lab {
            id: "observer.exposure",
            title: "露出、センサーノイズ、周辺減光、ダイナミックレンジ、飽和",
            terms: &[
                "PH-20-015",
                "PH-28-001",
                "PH-28-004",
                "PH-28-007",
                "PH-28-008",
            ],
            params: &[
                "observer.existing_s20_a.light",
                "observer.existing_s20_a.field",
            ],
            run: exposure,
        },
        Lab {
            id: "observer.colours",
            title: "ホワイトバランス、偽色、トーンマッピング",
            terms: &["PH-28-009", "PH-28-010", "PH-28-013"],
            params: &[
                "observer.existing_s20_a.lamp",
                "observer.existing_s20_a.stripes",
                "observer.existing_s20_a.window",
            ],
            run: colours,
        },
    ]
}
