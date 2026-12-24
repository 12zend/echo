//! Labs of T-0443: tones of strings, drums, plates and bottles, and sound that travels far, on
//! the models `instruments` and `propagation`.

use core::f64::consts::PI;

use echo_core::units::Quantity as Q;
use echo_lab::quick::{
    analytic, converged, curve, fail, integrate, invariant, log_slope, map, measured,
};
use echo_lab::{Audio, Lab, LabError, LabOutput, Series};
use echo_params::ParamSet;

use crate::instruments::{membrane, plate, string, tone, tube};
use crate::propagation::{absorption, gallery, refraction, sonic_boom, underwater};
use crate::waves::{Medium, transfer};

const C: f64 = 343.2;
const RATE: u32 = 16_000;

fn audio(name: &str, sound: &[f64]) -> Audio {
    let peak = sound.iter().fold(1e-12_f64, |m, v| m.max(v.abs()));
    Audio {
        name: name.into(),
        sample_rate: RATE,
        pressure_pa: sound.iter().map(|v| *v as f32).collect(),
        full_scale_pa: (1.1 * peak) as f32,
    }
}

/// Strength of the frequency `f` in a sound (Goertzel sum with a smooth window).
fn strength(sound: &[f64], f: f64) -> f64 {
    let n = sound.len() as f64;
    let (mut c, mut s) = (0.0, 0.0);
    for (i, v) in sound.iter().enumerate() {
        let a = 2.0 * PI * f * i as f64 / f64::from(RATE);
        let w = 1.0 - (2.0 * PI * (i as f64 + 0.5) / n).cos();
        c += v * w * a.cos();
        s += v * w * a.sin();
    }
    2.0 * f64::hypot(c, s) / n
}

fn strings(p: &ParamSet) -> Result<LabOutput, LabError> {
    const B: &[&str] = &["PH-17-025"];
    const S: &[&str] = &["PH-17-035"];
    const O: &[&str] = &["PH-17-038"];
    const T: &[&str] = &["PH-17-039"];
    let gap = p.si_value("acoustics.existing_s17_b.beat_gap")?;
    let thick = p.si_value("acoustics.existing_s17_b.string_thickness")?;
    // Steel string 0.62 m long tuned to 262 Hz.
    let (length, pitch) = (0.62_f64, 261.6);
    let mass = |d: f64| 7850.0 * PI * d * d / 4.0;
    let pull = |d: f64| mass(d) * (2.0 * length * pitch).powi(2);
    let stiff =
        |d: f64| string::inharmonicity(Q::new(2.0e11), Q::new(d), Q::new(pull(d)), Q::new(length));
    let over = |d: f64, n: u32| {
        string::stiff_frequency(Q::new(pitch), stiff(d), n).map_or(f64::NAN, |f| f.value())
    };
    // Struck at 1/8 of its length: overtones 1/n, silent where the hammer sits on a node.
    let pluck = |d: f64| -> Vec<f64> {
        let mut out = vec![0.0; RATE as usize];
        for n in 1..=24_u32 {
            let f = over(d, n);
            let a = (PI * f64::from(n) / 8.0).sin() / f64::from(n);
            for (i, v) in out.iter_mut().enumerate() {
                let t = i as f64 / f64::from(RATE);
                *v += 0.05 * a * (2.0 * PI * f * t).sin() * (-t * (1.5 + 0.0015 * f)).exp();
            }
        }
        out
    };
    let mine = pluck(thick);
    let test = pluck(0.001);
    // Fifth overtone of the stiff string from the solver.
    let solved = {
        let d = 0.001;
        let mut s = string::LeapfrogString::new(
            128,
            Q::new(length),
            string::wave_speed(Q::new(pull(d)), Q::new(mass(d))),
            string::bending_rate(Q::new(2.0e11), Q::new(d), Q::new(mass(d))),
            0.5,
            5,
        )
        .map_err(fail)?;
        let (mut last, mut rises) = (0.0, Vec::new());
        for _ in 0..40_000 {
            s.step();
            let v = s.displacement(13).value();
            if last < 0.0 && v >= 0.0 {
                rises.push(s.time().value() - s.time_step().value() * v / (v - last));
            }
            last = v;
        }
        (rises.len() - 1) as f64 / (rises[rises.len() - 1] - rises[0])
    };
    let pair: Vec<f64> = (0..3 * RATE)
        .map(|i| {
            let t = f64::from(i) / f64::from(RATE);
            0.02 * ((2.0 * PI * 440.0 * t).sin() + (2.0 * PI * (440.0 + gap) * t).sin())
        })
        .collect();
    // Hollows of the loudness: count the dips of the envelope of a pair 5 Hz apart.
    let dips = {
        let hull = |t: f64| tone::beat_envelope(1.0, 1.0, Q::new(5.0), Q::new(t));
        (1..20_000)
            .filter(|i| {
                let t = 1e-4 * f64::from(*i);
                hull(t) < hull(t - 1e-4) && hull(t) <= hull(t + 1e-4)
            })
            .count() as f64
            / 2.0
    };
    let saw = tone::sawtooth_amplitudes(20);
    let soft: Vec<f64> = saw
        .iter()
        .enumerate()
        .map(|(i, a)| a / (i as f64 + 1.0))
        .collect();
    let bright = |a: &[f64]| tone::spectral_centroid_amplitude(Q::new(pitch), a).value();
    Ok(LabOutput {
        series: vec![
            Series::new(
                "overtones",
                "overtone number",
                "frequency over the number times the lowest (1)",
                (1..=24)
                    .map(|n| (f64::from(n), over(thick, n) / (f64::from(n) * pitch)))
                    .collect(),
            ),
            curve(
                "beats",
                "time (s)",
                "loudness of both tones (1)",
                (0.0, 1.0, 200),
                |t| tone::beat_envelope(1.0, 1.0, Q::new(gap), Q::new(t)),
            ),
        ],
        audio: vec![audio("struck_string", &mine), audio("two_tones", &pair)],
        checks: vec![
            converged(
                "swells per second of two tones 5 Hz apart (1/s)",
                B,
                "difference of the frequencies",
                dips,
                5.0,
                0.01,
            ),
            converged(
                "fifth tone of a stiff steel string of 1 mm (Hz)",
                S,
                "solver for tension and bending against n f sqrt(1 + B n^2) (Fletcher 1964)",
                solved,
                over(0.001, 5),
                3.0,
            ),
            invariant(
                "eighth overtone of a string struck at 1/8 over its second (1)",
                O,
                "the hammer sits on a node: read back from the sound",
                strength(&test, over(0.001, 8)) / strength(&test, over(0.001, 2)),
                0.0,
                0.02,
            ),
            measured(
                "stiffness number B of a steel wire of 1 mm at middle C (1e-4)",
                O,
                "1-5 for piano strings in the middle (Fletcher and Rossing, unverified)",
                1e4 * stiff(0.001),
                3.0,
                2.5,
            ),
            invariant(
                "centre of the spectrum of a bright tone over a soft one (1)",
                T,
                "same pitch, stronger overtones: another timbre",
                f64::from(u8::from(bright(&saw) > 2.0 * bright(&soft))),
                1.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

fn surfaces(p: &ParamSet) -> Result<LabOutput, LabError> {
    const D: &[&str] = &["PH-17-036"];
    const P: &[&str] = &["PH-17-037"];
    const H: &[&str] = &["PH-17-033"];
    const F: &[&str] = &["PH-17-032"];
    let drive = p.si_value("acoustics.existing_s17_b.plate_drive")?;
    let radius = p.si_value("acoustics.existing_s17_b.drum_radius")?;
    let volume = p.si_value("acoustics.existing_s17_b.bottle_volume")?;
    let gap = p.si_value("acoustics.existing_s17_b.wall_gap")?;
    // Brass plate 24 cm square, 1 mm thick, shaken in the middle.
    let sheet = plate::FreeSquarePlate::solve(8, 0.35);
    let (d, m) = (
        1.0e11 * 1.0e-9 / (12.0 * (1.0 - 0.35 * 0.35)),
        8500.0 * 1.0e-3,
    );
    let count = sheet.lambda_sq.len().min(40);
    let tones: Vec<f64> = (0..count)
        .map(|k| {
            sheet
                .frequency(k, Q::new(0.24), Q::new(d), Q::new(m))
                .value()
        })
        .collect();
    let answer = |x: f64, y: f64| -> f64 {
        (0..count)
            .filter(|k| tones[*k] > 1.0)
            .map(|k| {
                let r = tones[k] / drive;
                sheet.deflection(k, 0.5, 0.5) * sheet.deflection(k, x, y) * (r * r - 1.0)
                    / ((r * r - 1.0).powi(2) + (0.02 * r).powi(2))
            })
            .sum()
    };
    let n = 97;
    let moved: Vec<f64> = (0..n * n)
        .map(|k| {
            let at = |k: usize| k as f64 / (n - 1) as f64;
            answer(at(k % n), at(k / n))
        })
        .collect();
    let mean = (moved.iter().map(|v| v * v).sum::<f64>() / moved.len() as f64).sqrt();
    // Sand walks off the shaking places and stays where the plate is at rest.
    let sand = |v: f64| (-(v / (0.18 * mean)).powi(2)).exp();
    let drum = |radius: f64, m: u32, k: u32| -> Result<f64, LabError> {
        let zero = membrane::bessel_zero(m, k).ok_or_else(|| LabError("no zero".into()))?;
        Ok(membrane::mode_frequency(Q::new(radius), Q::new(3000.0), Q::new(0.26), zero).value())
    };
    let ladder = [(0, 1), (1, 1), (2, 1), (0, 2), (1, 2)];
    let own = membrane::polar_eigen_estimates(1, 400, 1)[0];
    let neck = |inner: tube::EndKind| {
        tube::helmholtz_effective_neck_length(
            Q::new(0.05),
            Q::new(0.01),
            inner,
            tube::EndKind::Unflanged,
        )
    };
    let bottle = |volume: f64| {
        tube::helmholtz_frequency(
            Q::new(C),
            Q::new(volume),
            Q::new(PI * 1e-4),
            neck(tube::EndKind::Flanged),
        )
        .value()
    };
    // Mass of air on a spring of air, followed for a while.
    let swing = {
        let (area, l, v) = (PI * 1e-4, neck(tube::EndKind::Flanged).value(), 5.0e-4);
        let k = 1.204 * C * C * area * area / v;
        let m = 1.204 * area * l;
        let s = echo_lab::quick::solve([1.0, 0.0], 1e-5, 50_000, move |_, y| [y[1], -k / m * y[0]]);
        let r: Vec<f64> = s
            .windows(2)
            .filter(|w| w[0].1[0] < 0.0 && w[1].1[0] >= 0.0)
            .map(|w| w[0].0)
            .collect();
        (r.len() - 1) as f64 / (r[r.len() - 1] - r[0])
    };
    let flutter = |gap: f64| -> Vec<f64> {
        let mut out = vec![0.0; RATE as usize];
        for k in 0..400 {
            let t = (f64::from(k) + 0.5) * gap / C;
            let i = (t * f64::from(RATE)) as usize;
            if i < out.len() {
                out[i] += 0.92_f64.powi(k);
            }
        }
        out
    };
    let clap = flutter(gap);
    let known = flutter(5.0);
    let hits: Vec<usize> = (0..known.len()).filter(|i| known[*i] > 0.0).collect();
    Ok(LabOutput {
        images: vec![map(
            "chladni_figure",
            "まん中をゆらした真ちゅうの板（24 cm 四方、厚さ 1 mm）の上に残る砂（0–1）。明るい線が動かない所",
            (194, 194),
            (0.0, 1.0),
            |x, y| {
                let k = |v: f64| ((v * n as f64) as usize).min(n - 1);
                sand(moved[k(y) * n + k(x)])
            },
        )?],
        series: vec![
            curve(
                "bottle_tone",
                "volume (L)",
                "frequency (Hz)",
                (0.2e3 * volume, 1.0e3 * volume, 30),
                |v| bottle(v * 1e-3),
            ),
            Series::new(
                "tones_of_the_drum",
                "tone",
                "frequency (Hz)",
                ladder
                    .iter()
                    .enumerate()
                    .map(|(i, (m, k))| Ok((i as f64 + 1.0, drum(radius, *m, *k)?)))
                    .collect::<Result<_, LabError>>()?,
            ),
        ],
        audio: vec![audio("flutter_echo", &clap)],
        checks: vec![
            measured(
                "second tone of a drum over the first (1)",
                D,
                "1.594: not a whole number, a drum has no clear pitch",
                drum(radius, 1, 1)? / drum(radius, 0, 1)?,
                1.594,
                1e-3,
            ),
            converged(
                "second tone of the drum from rings (1)",
                D,
                "3.8317, first zero of J1",
                own,
                membrane::bessel_zero(1, 1).unwrap_or(f64::NAN),
                2e-3,
            ),
            measured(
                "lowest tone number of a free square plate (1)",
                P,
                "13.47 for a Poisson number of 0.3 (Leissa 1969); a little less at 0.35",
                {
                    let s = plate::FreeSquarePlate::solve(8, 0.3);
                    s.lambda_sq
                        .iter()
                        .copied()
                        .find(|l| *l > 1.0)
                        .unwrap_or(f64::NAN)
                },
                13.47,
                0.05,
            ),
            converged(
                "tone of a 500 mL bottle, air bouncing step by step (Hz)",
                H,
                "c / 2 pi sqrt(A / (V L))",
                swing,
                bottle(5.0e-4),
                0.05,
            ),
            measured(
                "tone of blowing over a 500 mL bottle (Hz)",
                H,
                "150-200 Hz (kitchen experience)",
                bottle(5.0e-4),
                175.0,
                30.0,
            ),
            converged(
                "echoes per second between walls 5 m apart (1/s)",
                F,
                "c / d for a listener half-way",
                (hits.len() - 1) as f64 / (hits[hits.len() - 1] - hits[0]) as f64 * f64::from(RATE),
                C / 5.0,
                0.05,
            ),
        ],
        ..LabOutput::default()
    })
}

fn far(p: &ParamSet) -> Result<LabOutput, LabError> {
    const U: &[&str] = &["PH-17-018"];
    const B: &[&str] = &["PH-17-026"];
    const A: &[&str] = &["PH-17-027"];
    const S: &[&str] = &["PH-17-029"];
    const W: &[&str] = &["PH-17-030"];
    const G: &[&str] = &["PH-17-031"];
    let sonar = p.si_value("acoustics.existing_s17_b.sonar")?;
    let mach = p.si_value("acoustics.existing_s17_b.jet_mach")?;
    let bend = p.si_value("acoustics.existing_s17_b.air_gradient")?;
    let dip = p.si_value("acoustics.existing_s17_b.sea_angle")?;
    let dome = p.si_value("acoustics.existing_s17_b.gallery")?;
    let air = absorption::Atmosphere::new(Q::new(293.15), Q::new(101_325.0), Q::new(0.5));
    // The standard stops at 10 kHz; ANSI S1.26 uses the same three terms up to 1 MHz.
    let (oxygen, nitrogen) = absorption::relaxation_frequencies(
        air.temperature,
        air.pressure,
        air.molar_humidity_percent(),
    );
    let above = |f: f64| {
        let slow =
            absorption::iso_classical_attenuation(Q::new(f), air.temperature, air.pressure).value();
        let relax = |a: f64, t: f64, r: f64| f * f * a * (-t / 293.15).exp() / (r + f * f / r);
        slow + relax(0.012_75, 2239.1, oxygen.value()) + relax(0.106_8, 3352.0, nitrogen.value())
    };
    let loss = |f: f64| {
        absorption::iso_9613_1_attenuation(Q::new(f), &air).map_or_else(
            |_| absorption::to_db_per_km(Q::new(above(f))),
            absorption::to_db_per_km,
        )
    };
    // Ultrasound echo from a wall 2 m away.
    let flight = 2.0 * 2.0 / C;
    // Boom: a jump that steepens keeps the area of its halves while it spreads.
    let wave = {
        let (n, dx) = (2000, 0.01);
        let mut u: Vec<f64> = (0..n)
            .map(|i| {
                let x = (f64::from(i) + 0.5) * dx - 10.0;
                if x.abs() < 1.0 { x } else { 0.0 }
            })
            .collect();
        let area = |u: &[f64]| u.iter().filter(|v| **v > 0.0).sum::<f64>() * dx;
        let first = area(&u);
        for _ in 0..2000 {
            sonic_boom::burgers_godunov_step(&mut u, Q::new(dx), Q::new(0.005)).map_err(fail)?;
        }
        let front = u.iter().rposition(|v| *v > 0.02).unwrap_or(0) as f64 * dx - 10.0;
        (first, area(&u), front)
    };
    let angle = |m: f64| sonic_boom::mach_angle(Q::new(m)).map_or(f64::NAN, |a| a.value());
    // Rays bent upwards over warm ground: first grazing ray from a horn 2 m high.
    let profile = |g: f64| refraction::LinearGradient {
        sound_speed_at_zero: Q::new(C),
        gradient: Q::new(g),
    };
    let shade = |g: f64| {
        refraction::shadow_boundary_distance(Q::new(2.0), Q::new(C), Q::new(g))
            .map_or(f64::NAN, |d| d.value())
    };
    let grazing = {
        // The ray that just touches the ground, followed backwards up to 2 m.
        let s = refraction::trace_ray(
            &profile(-0.1),
            refraction::RayState {
                x: Q::new(0.0),
                height: Q::new(0.0),
                angle: Q::new(1e-9),
            },
            Q::new(0.05),
            10_000,
        )
        .map_err(fail)?;
        s.iter()
            .find(|s| s.height.value() > 2.0)
            .map_or(f64::NAN, |s| s.x.value())
    };
    let sea = underwater::MunkProfile::standard();
    let dive = |angle: f64| {
        underwater::trace_munk_ray(&sea, Q::new(1300.0), Q::new(angle), Q::new(50.0), 2400)
            .map_err(fail)
    };
    let mine = dive(dip)?;
    let test = dive(0.1)?;
    let (deep, high) = test.iter().fold((0.0_f64, f64::MAX), |m, s| {
        (m.0.max(s.depth.value()), m.1.min(s.depth.value()))
    });
    let turn = underwater::turning_depths(&sea, sea.sound_speed(Q::new(1300.0)), Q::new(0.1))
        .map_err(fail)?;
    let whisper = |radius: f64, grazing: f64| -> Result<gallery::GalleryOrbit, LabError> {
        gallery::trace_circular_ray(Q::new(radius), Q::new(0.5 * PI - grazing), 40).map_err(fail)
    };
    let round = whisper(16.0, 0.1)?;
    let inner = round
        .vertices
        .windows(2)
        .map(|w| {
            f64::hypot(
                0.5 * (w[0][0].value() + w[1][0].value()),
                0.5 * (w[0][1].value() + w[1][1].value()),
            )
        })
        .fold(f64::MAX, f64::min);
    Ok(LabOutput {
        series: vec![
            curve(
                "loss_in_air",
                "log10 of the frequency (Hz)",
                "loss (dB/km)",
                (2.0, sonar.log10(), 40),
                |f| loss(10.0_f64.powf(f)),
            ),
            curve(
                "shadow",
                "height of the listener (m)",
                "distance of the edge of the shadow (m)",
                (0.0, 5.0, 20),
                |h| {
                    let one = |h: f64| {
                        refraction::shadow_boundary_distance(
                            Q::new(h.max(1e-6)),
                            Q::new(C),
                            Q::new(bend),
                        )
                        .map_or(f64::NAN, |d| d.value())
                    };
                    one(2.0) + one(h)
                },
            ),
            Series::new(
                "ray_in_the_sea",
                "distance (km)",
                "height over the sea floor at 5000 m (m)",
                mine.iter()
                    .step_by(8)
                    .map(|s| (1e-3 * s.range.value(), 5000.0 - s.depth.value()))
                    .collect(),
            ),
            curve(
                "boom_cone",
                "Mach number",
                "angle of the cone (degrees)",
                (1.01, mach, 40),
                |m| angle(m).to_degrees(),
            ),
            curve(
                "way_along_the_wall",
                "angle to the wall (rad)",
                "longer way than the straight line (m)",
                (0.02, 0.5, 20),
                |a| {
                    // Half-way round: along the chords against the diameter.
                    whisper(dome, a).map_or(f64::NAN, |o| {
                        o.path_length.value() / (40.0 * o.central_angle.value()) * PI - 2.0 * dome
                    })
                },
            ),
        ],
        checks: vec![
            measured(
                "time of an echo of ultrasound from 2 m (ms)",
                U,
                "11.7",
                1e3 * flight,
                11.66,
                0.02,
            ),
            measured(
                "loss of 40 kHz in air at 20 C and 50 % (dB/m)",
                U,
                "1.3 (ISO 9613-1): range sensors reach some metres",
                1e-3 * loss(4.0e4),
                1.3,
                0.1,
            ),
            measured(
                "loss of 1 kHz at 20 C and 50 % (dB/km)",
                A,
                "4.7 (ISO 9613-1, table)",
                loss(1000.0),
                4.7,
                0.15,
            ),
            converged(
                "power of the frequency in the loss at very high tones (1)",
                A,
                "2: friction and heat conduction",
                log_slope(&[(1e6, loss(1e6)), (4e6, loss(4e6))]),
                2.0,
                0.05,
            ),
            analytic(
                "angle of the cone at twice the speed of sound (degrees)",
                B,
                "30",
                angle(2.0).to_degrees(),
                30.0,
                1e-9,
            ),
            converged(
                "area of the front half of the boom after its travel (1)",
                B,
                "kept while the shocks spread apart",
                wave.1 / wave.0,
                1.0,
                0.01,
            ),
            converged(
                "place of the front shock (1)",
                B,
                "sqrt(1 + t) for an N-wave",
                wave.2,
                11.0_f64.sqrt(),
                0.05,
            ),
            converged(
                "distance from which a horn 2 m high is not heard on the ground (m)",
                S,
                "sqrt(2 h c / |dc/dz|)",
                grazing,
                shade(-0.1),
                0.5,
            ),
            converged(
                "deepest point of a ray sent 0.1 rad off the axis of the sea channel (m)",
                W,
                "where the speed of sound is c0 / cos(angle)",
                deep,
                turn.0.value().max(turn.1.value()),
                8.0,
            ),
            invariant(
                "the ray never touches the surface or the floor (1)",
                W,
                "it stays in the channel (Ewing and Worzel 1948)",
                f64::from(u8::from(high > 0.0 && deep < 5000.0)),
                1.0,
                0.0,
            ),
            converged(
                "nearest approach of a whisper to the middle of a round wall of 16 m (m)",
                G,
                "R cos(angle to the wall): the sound clings to the wall (Rayleigh 1910)",
                inner,
                16.0 * 0.1_f64.cos(),
                1e-6,
            ),
        ],
        ..LabOutput::default()
    })
}

fn ground_and_pane(p: &ParamSet) -> Result<LabOutput, LabError> {
    const E: &[&str] = &["PH-17-024"];
    const L: &[&str] = &["PH-17-051"];
    let soft = p.si_value("acoustics.existing_s17_b.soft_ground")?;
    let pane = p.si_value("acoustics.existing_s17_b.pane")?;
    // Soft ground (S waves 200 m/s, 1800 kg/m^3) over rock (800 m/s, 2300): shaking at the top
    // over that of bare rock.
    let gain = |f: f64, depth: f64| {
        let k = 2.0 * PI * f * depth / 200.0;
        let z = 1800.0 * 200.0 / (2300.0 * 800.0);
        1.0 / (k.cos().powi(2) + (z * k.sin()).powi(2)).sqrt()
    };
    // The same by marching the shear wave through the layer from the free surface down.
    let own = {
        let (w, rho, mu) = (2.0 * PI * 1.5, 1800.0, 1800.0 * 200.0 * 200.0_f64);
        let s = echo_lab::quick::solve([1.0, 0.0], 30.0 / 2000.0, 2000, move |_, y| {
            [y[1] / mu, -rho * w * w * y[0]]
        });
        let y = s[2000].1;
        // Up-going part in the rock: (u + i t / (w z)) / 2.
        let z = 2300.0 * 800.0 * w;
        1.0 / f64::hypot(y[0], y[1] / z)
    };
    let quake: Vec<f64> = (0..2 * RATE)
        .map(|i| {
            let t = f64::from(i) / f64::from(RATE);
            // Shaking speeded up 20 times to be heard, each frequency raised by the ground.
            (1..=30)
                .map(|k| {
                    let f = 0.4 * f64::from(k);
                    gain(f, soft) * (2.0 * PI * 20.0 * f * t + 1.7 * f64::from(k * k)).sin()
                        / f64::from(k)
                })
                .sum::<f64>()
                * (-2.0 * t).exp()
                * 0.01
        })
        .collect();
    let air = Medium::new(Q::new(1.204), Q::new(C));
    let single =
        |m: f64, f: f64| transfer::limp_panel_transmission_loss_db(Q::new(m), air, Q::new(f));
    let layers = |glass: f64, gap: f64, f: f64| {
        let sheet = || transfer::Layer {
            medium: Medium::new(Q::new(2500.0), Q::new(5500.0)),
            thickness: Q::new(0.5 * glass / 2500.0),
        };
        let space = transfer::Layer {
            medium: air,
            thickness: Q::new(gap),
        };
        -10.0
            * transfer::normal_incidence(air, &[sheet(), space, sheet()], air, Q::new(f))
                .transmission
                .abs2()
                .log10()
    };
    // Mass, air spring and mass swing against each other: the double pane is worse there.
    let weak = {
        let m = 5.0;
        (1.204 * C * C / 0.012 * 2.0 / m).sqrt() / (2.0 * PI)
    };
    let worst = (100..1200).map(f64::from).fold((0.0, f64::MAX), |b, f| {
        if layers(10.0, 0.012, f) < b.1 {
            (f, layers(10.0, 0.012, f))
        } else {
            b
        }
    });
    // All directions at once: average of the energy that passes over the half sphere.
    let field = |m: f64, f: f64| {
        let pass = integrate(0.0, 0.5 * PI, 4000, |t| {
            let a = PI * f * m * t.cos() / (1.204 * C);
            2.0 * t.sin() * t.cos() / (1.0 + a * a)
        });
        -10.0 * pass.log10()
    };
    Ok(LabOutput {
        series: vec![
            curve(
                "shaking_of_soft_ground",
                "frequency (Hz)",
                "shaking over that of rock (1)",
                (0.1, 10.0, 200),
                |f| gain(f, soft),
            ),
            curve(
                "single_pane",
                "log10 of the frequency (Hz)",
                "loss (dB)",
                (2.0, 3.6, 40),
                |f| single(pane, 10.0_f64.powf(f)),
            ),
            curve(
                "double_pane",
                "log10 of the frequency (Hz)",
                "loss (dB)",
                (2.0, 3.6, 80),
                |f| layers(pane, 0.012, 10.0_f64.powf(f)),
            ),
        ],
        audio: vec![audio("shaking_20_times_faster", &quake)],
        checks: vec![
            converged(
                "shaking at 1.5 Hz on 30 m of soft ground over rock (1)",
                E,
                "wave marched through the layer against the formula",
                gain(1.5, 30.0),
                own,
                1e-6,
            ),
            analytic(
                "strongest shaking of 30 m of soft ground over rock (1)",
                E,
                "ratio of the impedances at c / 4 H = 1.67 Hz",
                gain(200.0 / 120.0, 30.0),
                2300.0 * 800.0 / (1800.0 * 200.0),
                1e-9,
            ),
            converged(
                "frequency at which the double pane is weakest (Hz)",
                L,
                "mass, air spring and mass",
                worst.0,
                weak,
                15.0,
            ),
            invariant(
                "double pane over a single one of the same mass at 2 kHz (dB)",
                L,
                "better by 15 dB or more above the weak tone",
                (layers(10.0, 0.012, 2000.0) - single(10.0, 2000.0)).min(15.0),
                15.0,
                0.0,
            ),
            measured(
                "loss of 4 mm of glass at 500 Hz for sound from all sides (dB)",
                L,
                "24-28 (building tables; without the dip at high tones)",
                field(10.0, 500.0),
                25.0,
                3.0,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "acoustics.strings",
            title: "うなり、弦振動、倍音、音色",
            terms: &["PH-17-025", "PH-17-035", "PH-17-038", "PH-17-039"],
            params: &[
                "acoustics.existing_s17_b.beat_gap",
                "acoustics.existing_s17_b.string_thickness",
            ],
            run: strings,
        },
        Lab {
            id: "acoustics.drums_and_plates",
            title: "膜振動、クラドニ図形、ヘルムホルツ共鳴、フラッターエコー",
            terms: &["PH-17-032", "PH-17-033", "PH-17-036", "PH-17-037"],
            params: &[
                "acoustics.existing_s17_b.plate_drive",
                "acoustics.existing_s17_b.drum_radius",
                "acoustics.existing_s17_b.bottle_volume",
                "acoustics.existing_s17_b.wall_gap",
            ],
            run: surfaces,
        },
        Lab {
            id: "acoustics.far_travel",
            title: "超音波、ソニックブーム、音の吸収、音の影、水中の通り道、ささやきの回廊",
            terms: &[
                "PH-17-018",
                "PH-17-026",
                "PH-17-027",
                "PH-17-029",
                "PH-17-030",
                "PH-17-031",
            ],
            params: &[
                "acoustics.existing_s17_b.sonar",
                "acoustics.existing_s17_b.jet_mach",
                "acoustics.existing_s17_b.air_gradient",
                "acoustics.existing_s17_b.sea_angle",
                "acoustics.existing_s17_b.gallery",
            ],
            run: far,
        },
        Lab {
            id: "acoustics.ground_and_pane",
            title: "地震動と音響透過損失",
            terms: &["PH-17-024", "PH-17-051"],
            params: &[
                "acoustics.existing_s17_b.soft_ground",
                "acoustics.existing_s17_b.pane",
            ],
            run: ground_and_pane,
        },
    ]
}
