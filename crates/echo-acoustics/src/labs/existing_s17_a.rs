//! Labs of T-0442: sound waves, what they do at walls and openings, rooms, walls and passing
//! sirens, on the models `waves` and `propagation`.

use core::f64::consts::PI;

use echo_core::units::Quantity as Q;
use echo_lab::quick::{analytic, converged, curve, fail, invariant, map, measured};
use echo_lab::{Audio, Lab, LabError, LabOutput, Series};
use echo_params::ParamSet;

use crate::propagation::doppler;
use crate::waves::fdtd::Grid2d;
use crate::waves::{Medium, diffraction, radiation, room, transfer};

const C: f64 = 343.2;

fn air() -> Medium {
    Medium::new(Q::new(1.204), Q::new(C))
}

fn decibel(p: f64) -> f64 {
    20.0 * (p / 2.0e-5).log10()
}

fn audio(name: &str, rate: u32, sound: &[f64]) -> Audio {
    let peak = sound.iter().fold(1e-12_f64, |m, v| m.max(v.abs()));
    Audio {
        name: name.into(),
        sample_rate: rate,
        pressure_pa: sound.iter().map(|v| *v as f32).collect(),
        full_scale_pa: (1.1 * peak) as f32,
    }
}

/// Frequency from the upward passes through zero.
fn pitch(sound: &[f64], rate: f64) -> f64 {
    let rises: Vec<f64> = (1..sound.len())
        .filter(|i| sound[i - 1] < 0.0 && sound[*i] >= 0.0)
        .map(|i| i as f64 - sound[i] / (sound[i] - sound[i - 1]))
        .collect();
    if rises.len() < 2 {
        return f64::NAN;
    }
    (rises.len() - 1) as f64 / (rises[rises.len() - 1] - rises[0]) * rate
}

fn waves(p: &ParamSet) -> Result<LabOutput, LabError> {
    const W: &[&str] = &["PH-17-001"];
    const P: &[&str] = &["PH-17-002"];
    const V: &[&str] = &["PH-17-003"];
    const F: &[&str] = &["PH-17-004"];
    const A: &[&str] = &["PH-17-005"];
    const L: &[&str] = &["PH-17-006"];
    const I: &[&str] = &["PH-17-010"];
    const S: &[&str] = &["PH-17-011"];
    let tone = p.si_value("acoustics.existing_s17_a.tone")?;
    let loud = p.si_value("acoustics.existing_s17_a.loudness")?;
    let long = C / tone;
    // Pulse in a tube: solver against the speed of sound.
    let (n, h) = (1200_usize, 0.01);
    let mut tube = Grid2d::new(n, 4, Q::new(h), air(), 0.6).map_err(fail)?;
    tube.set_initial_pressure(|x, _| Q::new((-((x.value() - 3.0) / 0.1).powi(2)).exp()));
    let first = tube.energy().value();
    let place = |g: &Grid2d| {
        // The half that runs to the right.
        (300..n)
            .max_by(|a, b| {
                g.pressure(*a, 1)
                    .value()
                    .total_cmp(&g.pressure(*b, 1).value())
            })
            .unwrap_or(0) as f64
            * h
    };
    tube.run((0.006 / tube.dt().value()) as u64);
    let (t1, x1) = (tube.time().value(), place(&tube));
    tube.run((0.012 / tube.dt().value()) as u64);
    let speed = (place(&tube) - x1) / (tube.time().value() - t1);
    let kept = tube.energy().value() / first;
    // Closed tube driven with its third tone: pressure stays at zero at the nodes.
    let third = {
        let mut g = Grid2d::new(300, 4, Q::new(h), air(), 0.6).map_err(fail)?;
        g.set_initial_pressure(|x, _| Q::new((3.0 * PI * x.value() / 3.0).cos()));
        let mut node = 0.0_f64;
        for _ in 0..600 {
            g.step();
            node = node.max((0.5 * (g.pressure(49, 1).value() + g.pressure(50, 1).value())).abs());
        }
        node
    };
    // Two loudspeakers 1.5 m apart.
    let pair = |x: f64, y: f64| {
        radiation::two_source_intensity_ratio(Q::new(1.5), Q::new(long), Q::new(x), Q::new(y))
            .value()
    };
    let quiet = {
        // First silent direction: path difference of half a wave, at 440 Hz.
        let l = C / 440.0;
        radiation::two_source_intensity_ratio(
            Q::new(1.5),
            Q::new(l),
            Q::new(1e4 * (0.5 * l / 1.5)),
            Q::new(1e4 * (1.0 - (0.5 * l / 1.5).powi(2)).sqrt()),
        )
        .value()
    };
    let rate = 16_000_u32;
    let sound: Vec<f64> = (0..rate)
        .map(|i| {
            let t = f64::from(i) / f64::from(rate);
            2.0_f64.sqrt()
                * loud
                * (2.0 * PI * tone * t).sin()
                * (t / 0.02).min((1.0 - t) / 0.02).min(1.0)
        })
        .collect();
    let rms = (sound[2000..14_000].iter().map(|v| v * v).sum::<f64>() / 12_000.0).sqrt();
    Ok(LabOutput {
        images: vec![map(
            "two_loudspeakers",
            "同じ音を出す 2 つのスピーカー（下の端、間隔 1.5 m）の前 8 m 四方の音の強さ（最大を 1 とする）",
            (160, 160),
            (0.0, 1.0),
            |x, y| pair(8.0 * (x - 0.5), 8.0 * y + 0.05) / pair(0.0, 1e3).max(1e-9),
        )?],
        series: vec![
            Series::new(
                "tube",
                "place (m)",
                "pressure (Pa)",
                (0..n)
                    .step_by(6)
                    .map(|i| (i as f64 * h, tube.pressure(i, 1).value() * loud))
                    .collect(),
            ),
            curve(
                "wavelength",
                "frequency (Hz)",
                "wavelength (m)",
                (0.3 * tone, 2.0 * tone, 30),
                |f| C / f,
            ),
        ],
        audio: vec![audio("tone", rate, &sound)],
        checks: vec![
            converged(
                "speed of the pulse in the tube (m/s)",
                V,
                "speed of sound given to the solver",
                speed,
                C,
                0.8,
            ),
            measured(
                "speed of sound at 20 C from the gas law (m/s)",
                V,
                "343.2 (Cramer 1993)",
                (1.4 * 8.314_462_618 * 293.15 / 0.028_965_f64).sqrt(),
                343.2,
                0.3,
            ),
            invariant(
                "energy of the sound in the closed tube after over before (1)",
                W,
                "no losses",
                kept,
                1.0,
                3e-3,
            ),
            converged(
                "sound level of the tone from its samples (dB)",
                P,
                "20 log10(p / 20 uPa)",
                decibel(rms),
                decibel(loud),
                0.05,
            ),
            converged(
                "frequency counted in the sound (Hz)",
                F,
                "read back from the samples",
                pitch(&sound[1000..15_000], f64::from(rate)),
                tone,
                0.05,
            ),
            analytic(
                "ten times the amplitude is louder by (dB)",
                A,
                "20 dB",
                decibel(10.0 * loud) - decibel(loud),
                20.0,
                1e-9,
            ),
            measured(
                "wavelength of the concert pitch in air (m)",
                L,
                "0.78",
                C / 440.0,
                0.78,
                0.001,
            ),
            invariant(
                "sound in the first silent direction of two loudspeakers (1)",
                I,
                "half a wave of path difference: they cancel",
                quiet,
                0.0,
                1e-4,
            ),
            invariant(
                "largest pressure at a node of the third tone of a closed tube (1)",
                S,
                "a standing wave does not move its nodes",
                third,
                0.0,
                0.01,
            ),
        ],
        ..LabOutput::default()
    })
}

fn openings(p: &ParamSet) -> Result<LabOutput, LabError> {
    const R: &[&str] = &["PH-17-007"];
    const F: &[&str] = &["PH-17-008"];
    const D: &[&str] = &["PH-17-009"];
    let slit = p.si_value("acoustics.existing_s17_a.slit")?;
    // Plane wave of 0.4 m against a wall with an opening, 6 m x 6 m.
    let (n, h) = (200_usize, 0.03);
    let mut g = Grid2d::new(n, n, Q::new(h), air(), 0.6)
        .map_err(fail)?
        .with_sponge(20, 2500.0);
    let wall = 60;
    for j in 0..n {
        let y = (j as f64 + 0.5) * h - 3.0;
        if y.abs() > 0.5 * slit {
            g.block_x_face(wall, j);
        }
    }
    let dt = g.dt().value();
    let w = 2.0 * PI * C / 0.4;
    for s in 0..700 {
        let t = s as f64 * dt;
        for j in 22..n - 22 {
            g.inject_pressure(30, j, Q::new((w * t).sin() * (t / 0.002).min(1.0) * 0.6));
        }
        g.step();
    }
    let water = Medium::new(Q::new(998.0), Q::new(1482.0));
    let steel = Medium::new(Q::new(7850.0), Q::new(5900.0));
    let front =
        |a: Medium, b: Medium| transfer::oblique_interface_reflection(a, b, Q::new(0.0)).abs2();
    let critical = (0..10_000)
        .map(|i| 1e-4 * f64::from(i))
        .find(|s| {
            transfer::oblique_interface_reflection(air(), water, Q::new(*s)).abs2() > 0.999_999
        })
        .unwrap_or(f64::NAN);
    let beam = |width: f64, s: f64| {
        radiation::slit_intensity_ratio(Q::new(width), Q::new(0.4), Q::new(s)).value()
    };
    let own = |width: f64, s: f64| {
        radiation::slit_intensity_numeric(Q::new(width), Q::new(0.4), Q::new(s), 4000).value()
    };
    Ok(LabOutput {
        images: vec![map(
            "sound_through_an_opening",
            "左から来た音（波長 40 cm）が壁のすき間を抜けて広がる様子（圧力、±1）。6 m 四方",
            (200, 200),
            (-1.0, 1.0),
            |x, y| {
                let k = |v: f64| ((v * n as f64) as usize).min(n - 1);
                g.pressure(k(x), k(y)).value()
            },
        )?],
        series: vec![
            curve(
                "beam_behind_the_opening",
                "sine of the angle",
                "strength of the sound (1)",
                (-1.0, 1.0, 81),
                |s| beam(slit, s),
            ),
            curve(
                "barrier",
                "extra way over the edge (half waves)",
                "quieter by (dB)",
                (0.05, 10.0, 40),
                diffraction::barrier_insertion_loss_db,
            ),
        ],
        checks: vec![
            measured(
                "share of the sound energy that air passes into water (%)",
                R,
                "0.11 % (30 dB less)",
                100.0 * (1.0 - front(air(), water)),
                0.111,
                0.003,
            ),
            measured(
                "share reflected between water and steel (1)",
                R,
                "0.88",
                front(water, steel),
                0.88,
                0.01,
            ),
            converged(
                "sine of the angle beyond which no sound enters the water (1)",
                F,
                "Snell: speed in air over speed in water",
                critical,
                C / 1482.0,
                2e-4,
            ),
            converged(
                "sound at a sine of 0.3 behind an opening of 1 m (1)",
                D,
                "wavelets added up over the opening",
                beam(1.0, 0.3),
                own(1.0, 0.3),
                1e-4,
            ),
            invariant(
                "first silent direction behind an opening of 1 m, strength (1)",
                D,
                "sine = wavelength over width = 0.4",
                beam(1.0, 0.4),
                0.0,
                1e-12,
            ),
            measured(
                "quieter behind an edge that just touches the line of sight (dB)",
                D,
                "5-6 dB (Maekawa 1968)",
                diffraction::barrier_insertion_loss_db(1e-6),
                5.5,
                0.8,
            ),
        ],
        ..LabOutput::default()
    })
}

fn rooms(p: &ParamSet) -> Result<LabOutput, LabError> {
    const R: &[&str] = &["PH-17-012"];
    const A: &[&str] = &["PH-17-013"];
    const I: &[&str] = &["PH-17-014"];
    const T: &[&str] = &["PH-17-015"];
    const E: &[&str] = &["PH-17-016"];
    let soak = p.si_value("acoustics.existing_s17_a.absorption")?;
    let mass = p.si_value("acoustics.existing_s17_a.wall_mass")?;
    let hall =
        |soak: f64| room::RectRoom::new([Q::new(12.0), Q::new(8.0), Q::new(5.0)], Q::new(soak));
    // Echoes of a clap: every mirror image of the room sends one.
    let rate = 16_000_u32;
    let clap = |soak: f64, seconds: f64| -> Vec<f64> {
        let mut out = vec![0.0; (seconds * f64::from(rate)) as usize];
        let images = hall(soak).image_sources(
            [Q::new(3.1), Q::new(2.3), Q::new(1.4)],
            [Q::new(8.7), Q::new(5.2), Q::new(1.7)],
            Q::new(seconds * C),
        );
        for s in images {
            let k = (s.distance.value() / C * f64::from(rate)) as usize;
            if k < out.len() {
                // Pressure falls with the distance; the sign alternates so that images do not pile up.
                let sign = if (s.reflections + k as u32 * 7) % 2 == 0 {
                    1.0
                } else {
                    -1.0
                };
                out[k] += sign * s.weight.value().sqrt() / s.distance.value();
            }
        }
        out
    };
    // Time for 60 dB from the energy that is still to come (Schroeder 1965).
    let ring = |sound: &[f64]| {
        let mut left = vec![0.0; sound.len()];
        let mut sum = 0.0;
        for i in (0..sound.len()).rev() {
            sum += sound[i] * sound[i];
            left[i] = sum;
        }
        let level = |db: f64| {
            left.iter()
                .position(|e| *e < left[0] * 10.0_f64.powf(0.1 * db))
                .unwrap_or(0) as f64
                / f64::from(rate)
        };
        2.0 * (level(-35.0) - level(-5.0))
    };
    let here = clap(soak, 1.0);
    let test = ring(&clap(0.2, 2.0));
    let model = hall(0.2);
    let eyring =
        room::eyring_reverberation_time(model.volume(), model.surface(), Q::new(0.2)).value();
    // Lowest tone of the empty hall: a wave there and back along its length.
    let lowest = {
        let mut g = Grid2d::new(240, 4, Q::new(0.05), air(), 0.6).map_err(fail)?;
        g.set_initial_pressure(|x, _| Q::new((PI * x.value() / 12.0).cos()));
        let mut v = Vec::new();
        let dt = g.dt().value();
        for _ in 0..6000 {
            g.step();
            v.push(g.pressure(2, 1).value());
        }
        pitch(&v, 1.0 / dt)
    };
    let panel =
        |m: f64, f: f64| transfer::limp_panel_transmission_loss_db(Q::new(m), air(), Q::new(f));
    let layers = [transfer::Layer {
        medium: Medium::new(Q::new(800.0), Q::new(2500.0)),
        thickness: Q::new(0.0125),
    }];
    let exact = -10.0
        * transfer::normal_incidence(air(), &layers, air(), Q::new(500.0))
            .transmission
            .abs2()
            .log10();
    let shout = {
        // Straight sound and its echo from a cliff 60 m away.
        2.0 * 60.0 / C
    };
    Ok(LabOutput {
        series: vec![
            Series::new(
                "echoes",
                "time (s)",
                "pressure (relative)",
                here.iter()
                    .enumerate()
                    .take(4000)
                    .step_by(4)
                    .map(|(i, v)| (i as f64 / f64::from(rate), *v))
                    .collect(),
            ),
            curve(
                "reverberation",
                "absorption of the walls (1)",
                "time to fall by 60 dB (s)",
                (0.5 * soak, 0.9, 30),
                |a| {
                    let m = hall(a);
                    room::eyring_reverberation_time(m.volume(), m.surface(), Q::new(a)).value()
                },
            ),
            curve(
                "sound_insulation",
                "log10 of the frequency (Hz)",
                "quieter by (dB)",
                (1.8, 3.6, 30),
                |f| panel(mass, 10.0_f64.powf(f)),
            ),
        ],
        audio: vec![audio("clap_in_the_hall", rate, &here)],
        checks: vec![
            converged(
                "time to fall by 60 dB in the hall over Eyring's formula (1)",
                T,
                "echoes one by one; smooth walls keep sound going along the hall, so it lasts up to 1.5 times longer than in a mixed field",
                test / eyring,
                1.25,
                0.25,
            ),
            converged(
                "Sabine's time over Eyring's for little absorption (1)",
                A,
                "both agree when the walls take up little",
                room::sabine_reverberation_time(
                    model.volume(),
                    Q::new(0.01 * model.surface().value()),
                )
                .value()
                    / room::eyring_reverberation_time(
                        model.volume(),
                        model.surface(),
                        Q::new(0.01),
                    )
                    .value(),
                1.005,
                1e-3,
            ),
            converged(
                "lowest tone of the hall, 12 m long (Hz)",
                R,
                "c / 2 L",
                lowest,
                C / 24.0,
                0.02,
            ),
            converged(
                "insulation of a board of 10 kg/m^2 at 500 Hz (dB)",
                I,
                "layer with the density and stiffness of the board against the mass law",
                panel(10.0, 500.0),
                exact,
                0.1,
            ),
            converged(
                "twice the mass insulates better by (dB)",
                I,
                "6 dB",
                panel(200.0, 1000.0) - panel(100.0, 1000.0),
                6.02,
                0.02,
            ),
            measured(
                "delay of an echo from a cliff 60 m away (s)",
                E,
                "0.35 s: heard apart from the shout (more than 0.05-0.1 s)",
                shout,
                0.35,
                0.005,
            ),
            invariant(
                "first sound of the clap comes on the straight way (s)",
                E,
                "distance over the speed of sound",
                here.iter().position(|v| *v != 0.0).unwrap_or(0) as f64 / f64::from(rate)
                    - (5.6_f64.powi(2) + 2.9_f64.powi(2) + 0.3_f64.powi(2)).sqrt() / C,
                0.0,
                1.0 / f64::from(rate),
            ),
        ],
        ..LabOutput::default()
    })
}

fn passing(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-17-017"];
    let speed = p.si_value("acoustics.existing_s17_a.siren_speed")?;
    // Car with a horn of 600 Hz on a road 5 m away; sound that leaves at `s` arrives at s + r / c.
    let drive = |speed: f64, seconds: f64, rate: f64| -> Vec<f64> {
        let half = 0.5 * seconds;
        (0..(seconds * rate) as usize)
            .map(|i| {
                let t = i as f64 / rate - half;
                // Time of departure: s + sqrt((v s)^2 + b^2) / c = t, solved exactly.
                let (v2, c2) = (speed * speed, C * C);
                let q = c2 * t * t - 25.0;
                let s = (c2 * t - (c2 * c2 * t * t - (c2 - v2) * q).sqrt()) / (c2 - v2);
                let r = f64::hypot(speed * s, 5.0);
                0.1 / r * ((2.0 * PI * 600.0 * s).sin() + 0.5 * (2.0 * PI * 1200.0 * s).sin())
            })
            .collect()
    };
    let rate = 16_000_u32;
    let here = drive(speed, 4.0, f64::from(rate));
    // Far before and after the passing, at 20 m/s and without the overtone.
    let known = |from: f64| {
        let v = drive(20.0, 40.0, 16_000.0);
        let i = ((from + 20.0) * 16_000.0) as usize;
        pitch(&v[i..i + 16_000], 16_000.0)
    };
    let model = |v: f64| {
        doppler::doppler_collinear(Q::new(600.0), Q::new(C), Q::new(v), Q::new(0.0))
            .map_or(f64::NAN, |f| f.value())
    };
    let side = |t: f64, v: f64| {
        let r = f64::hypot(v * t, 5.0);
        doppler::doppler_stationary_observer_at_angle(
            Q::new(600.0),
            Q::new(C),
            Q::new(v),
            Q::new(-v * t / r),
        )
        .map_or(f64::NAN, |f| f.value())
    };
    Ok(LabOutput {
        series: vec![curve(
            "pitch_heard",
            "time of departure (s)",
            "frequency (Hz)",
            (-2.0, 2.0, 80),
            |t| side(t, speed),
        )],
        audio: vec![audio("passing_horn", rate, &here)],
        checks: vec![
            converged(
                "pitch of the coming car, counted in the sound (Hz)",
                T,
                "f / (1 - v / c)",
                known(-18.0),
                model(20.0),
                0.3,
            ),
            converged(
                "pitch of the leaving car, counted in the sound (Hz)",
                T,
                "f / (1 + v / c)",
                known(17.0),
                model(-20.0),
                0.3,
            ),
            invariant(
                "pitch of sound that left at the nearest point (Hz)",
                T,
                "no motion along the line of sight",
                side(0.0, speed),
                600.0,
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
            id: "acoustics.waves",
            title: "音波、音圧、音速、周波数、振幅、波長、干渉、定在波",
            terms: &[
                "PH-17-001",
                "PH-17-002",
                "PH-17-003",
                "PH-17-004",
                "PH-17-005",
                "PH-17-006",
                "PH-17-010",
                "PH-17-011",
            ],
            params: &[
                "acoustics.existing_s17_a.tone",
                "acoustics.existing_s17_a.loudness",
            ],
            run: waves,
        },
        Lab {
            id: "acoustics.openings",
            title: "音の反射、屈折、回折",
            terms: &["PH-17-007", "PH-17-008", "PH-17-009"],
            params: &["acoustics.existing_s17_a.slit"],
            run: openings,
        },
        Lab {
            id: "acoustics.rooms",
            title: "共鳴、吸音、遮音、残響、エコー",
            terms: &[
                "PH-17-012",
                "PH-17-013",
                "PH-17-014",
                "PH-17-015",
                "PH-17-016",
            ],
            params: &[
                "acoustics.existing_s17_a.absorption",
                "acoustics.existing_s17_a.wall_mass",
            ],
            run: rooms,
        },
        Lab {
            id: "acoustics.doppler",
            title: "ドップラー効果",
            terms: &["PH-17-017"],
            params: &["acoustics.existing_s17_a.siren_speed"],
            run: passing,
        },
    ]
}
