//! Labs of T-0395: struck bars and waves in solids, surface and plate waves, squeaks, flow tones
//! and howling.

use core::f64::consts::PI;

use echo_lab::quick::{
    analytic, converged, curve, invariant, log_slope, map, measured, root, solve,
};
use echo_lab::{Audio, Lab, LabError, LabOutput, Series};
use echo_params::ParamSet;

use crate::structure_sound as ss;

const RATE: u32 = 48_000;

fn audio(name: &str, samples: &[f64]) -> Audio {
    let peak = samples.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    Audio {
        name: name.into(),
        sample_rate: RATE,
        pressure_pa: samples.iter().map(|v| *v as f32).collect(),
        full_scale_pa: (1.2 * peak).max(1e-6) as f32,
    }
}

/// Strongest frequency of `s` in `lo..hi`, on a grid of 0.5 Hz around a coarse search.
fn loudest(s: &[f64], lo: f64, hi: f64) -> f64 {
    let power = |f: f64| {
        let (mut re, mut im) = (0.0, 0.0);
        let n = s.len() as f64;
        for (i, v) in s.iter().enumerate() {
            let w = 0.5 - 0.5 * (2.0 * PI * i as f64 / n).cos();
            let (a, b) = (2.0 * PI * f * i as f64 / f64::from(RATE)).sin_cos();
            re += w * v * b;
            im += w * v * a;
        }
        re.hypot(im)
    };
    let step = f64::from(RATE) / s.len() as f64;
    let search = |lo: f64, hi: f64, step: f64| {
        let mut best = (0.0, lo);
        let mut f = lo;
        while f <= hi {
            let v = power(f);
            if v > best.0 {
                best = (v, f);
            }
            f += step;
        }
        best.1
    };
    let rough = search(lo, hi, step);
    search(rough - step, rough + step, step / 20.0)
}

fn struck_bar(p: &ParamSet) -> Result<LabOutput, LabError> {
    const M: &[&str] = &["PH-17-023"];
    const S: &[&str] = &["PH-17-043"];
    const W: &[&str] = &["PH-17-048"];
    let length = p.si_value("acoustics.structure_sound.bar_length")?;
    let (young, rho, width) = (2.05e11_f64, 7850.0, 0.02);
    // Round steel rod: radius of gyration d / 4.
    let bar = (young / rho).sqrt();
    let mode = |n: u32| {
        let b = ss::free_bar_root(n) / length;
        b * b * bar * width / 4.0 / (2.0 * PI)
    };
    // The same constant from the beam equation w'''' = k^4 w integrated from one free end:
    // the determinant of the free conditions at the other end vanishes.
    let end = |k: f64| {
        let shoot = |y0: [f64; 4]| {
            solve(y0, 1e-3, 1000, |_, y| [y[1], y[2], y[3], k.powi(4) * y[0]])[1000].1
        };
        let (a, b) = (shoot([1.0, 0.0, 0.0, 0.0]), shoot([0.0, 1.0, 0.0, 0.0]));
        a[2] * b[3] - a[3] * b[2]
    };
    let shot = root(4.0, 5.5, end)?;
    // Struck at one fifth: modes with their displacement there, loss factor 3e-4.
    let shape = |n: u32, x: f64| {
        let k = ss::free_bar_root(n);
        let c = (k.cosh() - k.cos()) / (k.sinh() - k.sin());
        let z = k * x;
        z.cosh() + z.cos() - c * (z.sinh() + z.sin())
    };
    let samples: Vec<f64> = (0..RATE / 2)
        .map(|i| {
            let t = f64::from(i) / f64::from(RATE);
            (1..=5)
                .filter(|n| mode(*n) < 20_000.0)
                .map(|n| {
                    let f = mode(n);
                    0.02 * shape(n, 0.2)
                        * (-3e-4 * PI * f * t - 3.0 * t).exp()
                        * (2.0 * PI * f * t).sin()
                })
                .sum()
        })
        .collect();
    let heard = loudest(&samples[..12_000], 0.7 * mode(1), 1.4 * mode(1));
    let nu = 0.29;
    let longitudinal =
        |nu: f64| (young * (1.0 - nu) / (rho * (1.0 + nu) * (1.0 - 2.0 * nu))).sqrt();
    Ok(LabOutput {
        series: vec![
            curve(
                "mode_shape",
                "position over the length (1)",
                "displacement of the first mode (1)",
                (0.0, 1.0, 100),
                |x| shape(1, x) / 2.0,
            ),
            curve(
                "pitch_of_bars",
                "length (m)",
                "first bending frequency (Hz)",
                (0.6 * length, 1.6 * length, 40),
                |l| mode(1) * (length / l).powi(2),
            ),
        ],
        audio: vec![audio("struck_steel_bar", &samples)],
        checks: vec![
            converged(
                "first bending constant of a free bar (1)",
                M,
                "beam equation integrated from end to end, free conditions at both",
                ss::free_bar_root(1),
                shot,
                1e-6,
            ),
            analytic(
                "second over first partial of a bar (1)",
                M,
                "(7.8532 / 4.7300)^2 = 2.757",
                mode(2) / mode(1),
                2.757,
                1e-3,
            ),
            converged(
                "first partial heard in the sound (Hz)",
                S,
                "strongest line of the synthesized strike",
                heard,
                mode(1),
                0.004 * mode(1),
            ),
            measured(
                "longitudinal speed of sound in steel (m/s)",
                W,
                "5900-5960 m/s (ultrasonic tables)",
                longitudinal(nu),
                5930.0,
                100.0,
            ),
            measured(
                "speed of sound in a thin steel bar (m/s)",
                W,
                "about 5100 m/s (tables)",
                bar,
                5100.0,
                60.0,
            ),
            analytic(
                "sound energy that crosses from steel into air (1e-5)",
                W,
                "4 Z1 Z2 / (Z1 + Z2)^2, almost all of it stays in the solid",
                4.0 * rho * longitudinal(nu) * 413.0 / (rho * longitudinal(nu) + 413.0_f64).powi(2)
                    * 1e5,
                4.0 * 413.0 / (rho * longitudinal(nu)) * 1e5,
                1e-3,
            ),
        ],
        ..LabOutput::default()
    })
}

fn guided(p: &ParamSet) -> Result<LabOutput, LabError> {
    const R: &[&str] = &["PH-17-049"];
    const L: &[&str] = &["PH-17-050"];
    let nu = p.si_value("acoustics.structure_sound.poisson")?;
    let thickness = p.si_value("acoustics.structure_sound.plate_thickness")?;
    let (young, rho) = (2.05e11_f64, 7850.0);
    let ct = (young / (2.0 * rho * (1.0 + nu))).sqrt();
    let cl = ct * ((2.0 - 2.0 * nu) / (1.0 - 2.0 * nu)).sqrt();
    let h = 0.5 * thickness;
    // Phase speed of a fundamental plate mode at the angular frequency w, by bisection.
    let speed = |symmetric: bool, w: f64, lo: f64, hi: f64| {
        root(lo, hi, |c| {
            ss::lamb_residual(symmetric, w, w / c, h, cl, ct)
        })
    };
    let plate = (young / (rho * (1.0 - nu * nu))).sqrt();
    let low = 2.0 * PI * 0.01 * ct / thickness;
    let bending = (low * plate * thickness / 12.0_f64.sqrt()).sqrt();
    let a0_low = speed(false, low, 0.7 * bending, 1.3 * bending)?;
    let s0_low = speed(true, low, 0.95 * plate, 1.02 * plate)?;
    let high = 2.0 * PI * 5.0 * ct / thickness;
    let rayleigh = ss::rayleigh_ratio(nu) * ct;
    let a0_high = speed(false, high, 0.9 * rayleigh, 1.02 * rayleigh)?;
    let mut a0 = Vec::new();
    let mut guess = a0_low;
    for i in 0..=40 {
        let fd = 0.01 * 200.0_f64.powf(f64::from(i) / 40.0); // f d / ct
        // The bending mode stays below the Rayleigh speed; other modes lie above it.
        let top = (1.3 * guess).min(1.001 * rayleigh);
        guess = speed(false, 2.0 * PI * fd * ct / thickness, 0.8 * guess, top)?;
        a0.push((fd * ct / thickness * 1e-3, guess));
    }
    // Rayleigh wave under the surface: the vertical and horizontal motion with depth.
    let xi = ss::rayleigh_ratio(nu);
    let qa = (1.0 - (xi * ct / cl).powi(2)).sqrt();
    let sa = (1.0 - xi * xi).sqrt();
    let image = map(
        "rayleigh_wave",
        "表面を進むレイリー波の鉛直変位（表面の振幅で割った値 -1–1）。横 2 波長、縦は深さ 1.5 波長（上が表面）",
        (128, 96),
        (-1.0, 1.0),
        |x, y| {
            let z = 2.0 * PI * 1.5 * (1.0 - y);
            let w = |z: f64| qa * ((-qa * z).exp() - 2.0 / (1.0 + sa * sa) * (-sa * z).exp());
            w(z) / w(0.0) * (4.0 * PI * x).cos()
        },
    )?;
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            curve(
                "rayleigh_speed",
                "Poisson ratio",
                "Rayleigh over shear speed (1)",
                (0.0, 0.49, 49),
                ss::rayleigh_ratio,
            ),
            Series::new(
                "lamb_a0",
                "frequency (kHz)",
                "phase speed of the bending mode (m/s)",
                a0,
            ),
        ],
        checks: vec![
            analytic(
                "Rayleigh over shear speed for equal Lame constants (1)",
                R,
                "sqrt(2 - 2 / sqrt 3) = 0.9194 for nu = 1/4",
                ss::rayleigh_ratio(0.25),
                (2.0 - 2.0 / 3.0_f64.sqrt()).sqrt(),
                1e-9,
            ),
            measured(
                "Rayleigh wave speed in steel (m/s)",
                R,
                "about 2950-3000 m/s (nondestructive testing tables)",
                ss::rayleigh_ratio(0.29) * (2.05e11_f64 / (2.0 * 7850.0 * 1.29)).sqrt(),
                2960.0,
                60.0,
            ),
            analytic(
                "thin plate limit of the bending mode over Kirchhoff theory (1)",
                L,
                "c = sqrt(w) (D / rho h)^(1/4)",
                a0_low / bending,
                1.0,
                0.02,
            ),
            analytic(
                "thin plate limit of the stretching mode (m/s)",
                L,
                "sqrt(E / (rho (1 - nu^2)))",
                s0_low,
                plate,
                1e-3,
            ),
            analytic(
                "thick plate limit of the bending mode (m/s)",
                L,
                "each face carries its own Rayleigh wave",
                a0_high,
                rayleigh,
                2e-3,
            ),
        ],
        ..LabOutput::default()
    })
}

fn squeak(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-17-042"];
    let v = p.si_value("acoustics.structure_sound.belt_speed")?;
    // Hinge: 0.2 kg on 8e4 N/m, 100 N load, friction 0.3 at rest and 0.25 in motion.
    let (m, k, load, mus, muk) = (0.2_f64, 8.0e4_f64, 100.0, 0.30, 0.25);
    let w = (k / m).sqrt();
    let jump = (mus - muk) * load / k;
    let exact = ss::stick_slip_period(v, w, jump);
    let sub = 8;
    let h = 1.0 / f64::from(RATE * sub);
    let (mut x, mut u, mut stuck) = (muk * load / k, v, true);
    let mut slips = Vec::new();
    let mut samples = Vec::new();
    for i in 0..(RATE / 2 * sub) {
        let t = f64::from(i) * h;
        if stuck {
            x += v * h;
            u = v;
            if k * x > mus * load {
                stuck = false;
                slips.push(t);
            }
        } else {
            // Exact rotation about the kinetic equilibrium.
            let c = muk * load / k;
            let (s, co) = (w * h).sin_cos();
            let y = x - c;
            x = c + y * co + u / w * s;
            let next = -y * w * s + u * co;
            if next >= v && u < v && k * x.abs() <= mus * load {
                stuck = true;
            }
            u = next;
        }
        if i % sub == 0 {
            // Panel of 0.01 m^2 radiating at 1 m: rho S a / (2 pi r).
            let a = if stuck {
                0.0
            } else {
                -w * w * (x - muk * load / k)
            };
            samples.push(1.2 * 0.01 * a / (2.0 * PI));
        }
    }
    let n = slips.len();
    let period = (slips[n - 1] - slips[n / 2]) / (n - 1 - n / 2) as f64;
    Ok(LabOutput {
        series: vec![curve(
            "squeak_pitch",
            "speed (mm/s)",
            "stick-slip frequency (Hz)",
            (0.2 * v * 1e3, 4.0 * v * 1e3, 60),
            |mm| 1.0 / ss::stick_slip_period(mm * 1e-3, w, jump),
        )],
        audio: vec![audio("squeaking_hinge", &samples)],
        checks: vec![
            converged(
                "period of the simulated cycle (ms)",
                T,
                "closed form 2 a / v + 2 (pi - atan(a w / v)) / w",
                period * 1e3,
                exact * 1e3,
                2e-3 * exact * 1e3,
            ),
            analytic(
                "fast sliding limit of the frequency over the natural one (1)",
                T,
                "the sticking phase vanishes",
                2.0 * PI / (w * ss::stick_slip_period(1e3, w, jump)),
                1.0,
                1e-3,
            ),
            analytic(
                "slow limit of the period times the speed (m)",
                T,
                "twice the friction jump over the stiffness",
                ss::stick_slip_period(1e-7, w, jump) * 1e-7,
                2.0 * jump,
                1e-3,
            ),
        ],
        ..LabOutput::default()
    })
}

fn flow_tones(p: &ParamSet) -> Result<LabOutput, LabError> {
    const A: &[&str] = &["PH-17-040"];
    const N: &[&str] = &["PH-17-041"];
    const E: &[&str] = &["PH-17-034"];
    let wind = p.si_value("acoustics.structure_sound.wind_speed")?;
    let jet = p.si_value("acoustics.structure_sound.jet_speed")?;
    let nu = 1.5e-5;
    let wire = 5.0e-3;
    let f = |u: f64| ss::shedding_frequency(u, wire, nu);
    // Dipole of the oscillating lift on 1 m of wire heard 10 m downwind side: gusts of 20 %
    // at 0.7 Hz sweep the pitch.
    let mut phase = 0.0;
    let samples: Vec<f64> = (0..RATE)
        .map(|i| {
            let t = f64::from(i) / f64::from(RATE);
            let u = wind * (1.0 + 0.2 * (2.0 * PI * 0.7 * t).sin());
            phase += 2.0 * PI * f(u) / f64::from(RATE);
            let lift = 0.5 * 1.2 * u * u * wire * 0.3;
            lift * 2.0 * PI * f(u) / (4.0 * PI * 343.0 * 10.0) * phase.cos()
        })
        .collect();
    let steady: Vec<f64> = (0..12_000)
        .map(|i| (2.0 * PI * f(wind) * f64::from(i) / f64::from(RATE)).sin())
        .collect();
    let stages = [1.0, 2.3, 3.8, 5.4];
    let mut tones = Vec::new();
    for i in 0..=60 {
        let h = 0.004 + 0.0005 * f64::from(i);
        // The jet jumps to the next stage when the lower one falls below 0.8 u / 10 h.
        let j = stages[((h - 0.004) / 0.008) as usize % 4];
        tones.push((h * 1e3, ss::edge_tone(jet, h, j)));
    }
    let power = |u: f64| ss::jet_noise_power(u, 0.5, 1.2, 343.0);
    Ok(LabOutput {
        series: vec![
            curve(
                "aeolian_pitch",
                "wind speed (m/s)",
                "tone of a 5 mm wire (Hz)",
                (0.2 * wind, 2.0 * wind, 60),
                f,
            ),
            Series::new(
                "edge_tone",
                "distance of the edge (mm)",
                "frequency (Hz)",
                tones,
            ),
            curve(
                "jet_noise",
                "jet speed (m/s)",
                "sound power of a 0.5 m jet (dB re 1 pW)",
                (50.0, 300.0, 50),
                |u| 10.0 * (power(u) / 1e-12).log10(),
            ),
        ],
        audio: vec![audio("wire_in_gusts", &samples)],
        checks: vec![
            measured(
                "tone of a 1 mm wire at 10 m/s (Hz)",
                A,
                "Strouhal number 0.19-0.21 for Re 300-10^5: near 1.9 kHz",
                ss::shedding_frequency(10.0, 1e-3, nu),
                1950.0,
                100.0,
            ),
            converged(
                "line of a steady tone read from its samples (Hz)",
                A,
                "spectrum of a quarter second",
                loudest(&steady, 0.5 * f(wind), 1.5 * f(wind)),
                f(wind),
                0.5,
            ),
            analytic(
                "exponent of the jet noise with the speed (1)",
                N,
                "Lighthill: quadrupoles in free turbulence, eighth power",
                log_slope(&[(100.0, power(100.0)), (200.0, power(200.0))]),
                8.0,
                1e-9,
            ),
            measured(
                "share of the jet power that becomes sound over the fifth power of the Mach number (1e-4)",
                N,
                "about 1e-4 for cold subsonic jets (Lighthill 1954; order of magnitude)",
                power(200.0)
                    / (0.5 * 1.2 * 200.0_f64.powi(3) * PI * 0.0625)
                    / (200.0_f64 / 343.0).powi(5)
                    * 1e4,
                1.0,
                0.7,
            ),
            measured(
                "edge tone at 17.5 m/s and 10 mm, first stage (Hz)",
                E,
                "about 0.8 kHz (Brown 1937 apparatus; unverified)",
                ss::edge_tone(17.5, 0.010, 1.0),
                780.0,
                80.0,
            ),
            invariant(
                "tone of an edge farther than the jet stays laminar, 143 mm (Hz)",
                E,
                "the fitted law ends at 1 / h = 7 per metre",
                ss::edge_tone(20.0, 1.0 / 7.0, 1.0),
                0.0,
                1e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

fn howling(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-17-044"];
    let gain = p.si_value("acoustics.structure_sound.loop_gain")?;
    // Loudspeaker 3.43 m from the microphone; the amplifier passes a band around 1 kHz and
    // clips softly at 1 Pa.
    let delay = 480_usize;
    let f0 = 1000.0;
    let w = 2.0 * PI * f0 / f64::from(RATE);
    let quality = 2.0;
    // Second-order band-pass with unit gain and zero phase at its centre.
    let alpha = w.sin() / (2.0 * quality);
    let run = |g: f64, n: usize| {
        let mut y = vec![0.0_f64; n];
        let (mut x1, mut x2, mut s1, mut s2) = (0.0, 0.0, 0.0, 0.0);
        for i in 0..n {
            let back = if i >= delay { y[i - delay] } else { 0.0 };
            let x = g * back + if i == 0 { 1e-3 } else { 0.0 };
            let s = (alpha * (x - x2) + 2.0 * w.cos() * s1 - (1.0 - alpha) * s2) / (1.0 + alpha);
            (x2, x1) = (x1, x);
            (s2, s1) = (s1, s);
            y[i] = s.tanh();
        }
        y
    };
    let sound = run(gain, RATE as usize);
    let loud = |v: &[f64]| v.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    // Growth per round trip while the signal is small, from two windows.
    let probe = run(1.05, 48_000);
    let growth = (loud(&probe[38_400..38_880]) / loud(&probe[28_800..29_280])).powf(0.05);
    let trip = delay as f64 / f64::from(RATE);
    let ring = 2.0 * quality / (2.0 * PI * f0);
    let rate = root(0.0, 100.0, |s| {
        s * trip + (1.0 + s * ring).ln() - 1.05_f64.ln()
    })?;
    let expected = (rate * trip).exp();
    let pitch = loudest(&run(1.05, 48_000)[24_000..], 900.0, 1100.0);
    let quiet = run(0.8, 48_000);
    Ok(LabOutput {
        series: vec![Series::new(
            "howl_envelope",
            "time (s)",
            "sound pressure (Pa)",
            sound
                .chunks(480)
                .enumerate()
                .map(|(i, c)| (i as f64 * 0.01, loud(c)))
                .collect(),
        )],
        audio: vec![audio("microphone_howl", &sound)],
        checks: vec![
            converged(
                "growth per round trip with a loop gain of 1.05 (1)",
                T,
                "root of ln g = s T + ln(1 + s 2 Q / w): gain, delay and the ringing of the filter",
                growth,
                expected,
                0.004,
            ),
            converged(
                "pitch of the howl times the loop delay, distance to an integer (1)",
                T,
                "the phase around the loop is a whole number of turns",
                {
                    let turns = pitch * delay as f64 / f64::from(RATE);
                    turns - turns.round()
                },
                0.0,
                0.03,
            ),
            invariant(
                "level left after one second with a gain of 0.8 (Pa)",
                T,
                "a loop with gain below one dies out",
                loud(&quiet[47_000..]),
                0.0,
                1e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "acoustics.struck_bar",
            title: "棒の振動と打音、固体を伝わる音",
            terms: &["PH-17-023", "PH-17-043", "PH-17-048"],
            params: &["acoustics.structure_sound.bar_length"],
            run: struck_bar,
        },
        Lab {
            id: "acoustics.guided_waves",
            title: "レイリー波とラム波",
            terms: &["PH-17-049", "PH-17-050"],
            params: &[
                "acoustics.structure_sound.poisson",
                "acoustics.structure_sound.plate_thickness",
            ],
            run: guided,
        },
        Lab {
            id: "acoustics.squeak",
            title: "蝶番のきしみ（スティックスリップ）",
            terms: &["PH-17-042"],
            params: &["acoustics.structure_sound.belt_speed"],
            run: squeak,
        },
        Lab {
            id: "acoustics.flow_tones",
            title: "風切り音、エッジトーン、噴流の騒音",
            terms: &["PH-17-034", "PH-17-040", "PH-17-041"],
            params: &[
                "acoustics.structure_sound.wind_speed",
                "acoustics.structure_sound.jet_speed",
            ],
            run: flow_tones,
        },
        Lab {
            id: "acoustics.howling",
            title: "ハウリング",
            terms: &["PH-17-044"],
            params: &["acoustics.structure_sound.loop_gain"],
            run: howling,
        },
    ]
}
