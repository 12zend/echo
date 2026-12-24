//! Labs of T-0420: swings that are pumped, springs that stiffen, tumbling bodies, stick-slip,
//! rows of balls, and contacts with and without a film, run on the models of `oscillation`,
//! `rigid` and `tribology`.

use core::f64::consts::PI;

use echo_core::units::Quantity as Q;
use echo_lab::quick::{
    analytic, converged, curve, fail, invariant, log_slope, map, measured, path_curve, rk4,
};
use echo_lab::{Audio, Lab, LabError, LabOutput, Series};
use echo_params::ParamSet;

use crate::oscillation::{CoupledOscillator, DuffingOscillator, MathieuOscillator};
use crate::oscillation::{StickSlipSystem, simulate_stick_slip};
use crate::rigid::body::{Material, RigidBody, Shape};
use crate::rigid::quat::Quat;
use crate::tribology::{ehl, flash, gw, heating, hertz, hydroplaning, reynolds, wet};

fn pumped(p: &ParamSet) -> Result<LabOutput, LabError> {
    const M: &[&str] = &["PH-03-047"];
    const D: &[&str] = &["PH-03-048"];
    let pump = p.si_value("mech.existing_s03_c.pumping")?;
    let hard = p.si_value("mech.existing_s03_c.hardening")?;
    // Natural frequency 1; the stiffness is pumped at twice that.
    let growth = |pump: f64, ratio: f64| {
        MathieuOscillator::new(Q::new(1.0), Q::new(pump), Q::new(ratio))
            .and_then(|m| m.floquet())
            .map_or(f64::NAN, |f| f.growth_rate.value())
    };
    let edge = |pump: f64| {
        let (mut lo, mut hi) = (2.0, 2.4);
        for _ in 0..40 {
            let mid = 0.5 * (lo + hi);
            if growth(pump, mid) > 1e-9 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    };
    let swing = {
        let m = MathieuOscillator::new(Q::new(1.0), Q::new(pump), Q::new(2.0)).map_err(fail)?;
        let mut s = (Q::new(0.01), Q::new(0.0));
        let mut out = Vec::new();
        for i in 0..6000 {
            let t = 0.01 * f64::from(i);
            if i % 20 == 0 {
                out.push((t, s.0.value()));
            }
            s = m.step(s.0, s.1, Q::new(t), Q::new(0.01)).map_err(fail)?;
        }
        out
    };
    // Stiffening spring: period from quarter swings against the energy integral.
    let spring =
        |hard: f64| DuffingOscillator::new(Q::new(1.0), Q::new(1.0), Q::new(hard)).map_err(fail);
    let watch = |hard: f64, a: f64| -> Result<f64, LabError> {
        let d = spring(hard)?;
        let h = 1e-4;
        let (mut x, mut v) = (Q::new(a), Q::new(0.0));
        for i in 0..200_000 {
            let n = d.verlet_step(x, v, Q::new(h));
            if n.0.value() <= 0.0 {
                let t = h * (f64::from(i) + x.value() / (x.value() - n.0.value()));
                return Ok(0.5 * PI / t);
            }
            (x, v) = n;
        }
        Err(LabError("no swing".into()))
    };
    // dt = dx / v with x = a sin s takes the edge out of the energy integral.
    let exact = |hard: f64, a: f64| {
        let t = echo_lab::quick::integrate(0.0, 0.5 * PI, 2000, |s| {
            1.0 / (1.0 + 0.5 * hard * a * a * (1.0 + s.sin().powi(2))).sqrt()
        });
        0.5 * PI / t
    };
    let mut line = Vec::new();
    for i in 1..=20 {
        let a = 0.1 * f64::from(i);
        line.push((a, watch(hard, a)?));
    }
    Ok(LabOutput {
        images: vec![map(
            "zones_of_growth",
            "励振の周波数（横、固有振動数の 0.5–2.5 倍）と強さ（縦、0–1）での増える速さ（0–0.25）。舌の形が揺れの育つ範囲",
            (160, 128),
            (0.0, 0.25),
            |x, y| growth(y, 0.5 + 2.0 * x).max(0.0),
        )?],
        series: vec![
            Series::new("pumped_swing", "time (1)", "position (1)", swing),
            Series::new("stiffening_spring", "amplitude (1)", "frequency (1)", line),
        ],
        checks: vec![
            converged(
                "growth rate at twice the natural frequency, pumping 0.05 (1)",
                M,
                "h / 4 for weak pumping (Landau and Lifshitz, Mechanics)",
                growth(0.05, 2.0),
                0.0125,
                2e-4,
            ),
            converged(
                "upper edge of the main zone for a pumping of 0.1 (1)",
                M,
                "2 + h / 2 to first order",
                edge(0.1),
                2.05,
                2e-3,
            ),
            converged(
                "frequency of the stiffening spring at amplitude 1 (1)",
                D,
                "energy integral",
                watch(0.5, 1.0)?,
                exact(0.5, 1.0),
                1e-5,
            ),
            converged(
                "rise of the frequency at a small amplitude over the first-order law (1)",
                D,
                "3/8 of the cubic term",
                (watch(0.5, 0.2)? - 1.0) / (0.375 * 0.5 * 0.04),
                1.0,
                0.01,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Free tumbling of a body with moments 1, 2, 3 kg m^2 that starts near one axis.
fn tumble(axis: usize, tilt: f64, seconds: f64) -> Vec<(f64, [f64; 3])> {
    let steel = Material {
        restitution: 0.0,
        mu_static: 0.0,
        mu_kinetic: 0.0,
    };
    let mut body = RigidBody::with_inertia(
        Shape::Sphere {
            radius: Q::new(1.0),
        },
        Q::new(1.0),
        [Q::new(1.0), Q::new(2.0), Q::new(3.0)],
        steel,
    );
    let mut w = [0.0; 3];
    w[axis] = 2.0 * PI * tilt.cos();
    w[(axis + 1) % 3] = 2.0 * PI * tilt.sin();
    body.set_state(
        [0.0; 3].map(Q::new),
        [0.0; 3].map(Q::new),
        Quat {
            w: 1.0,
            x: 0.0,
            y: 0.0,
            z: 0.0,
        },
        w.map(Q::new),
    );
    let h = 1e-3;
    (0..=(seconds / h) as usize)
        .map(|i| {
            if i > 0 {
                body.advance_rotation(h);
            }
            (
                i as f64 * h,
                body.angular_velocity_body().map(|v| v.value()),
            )
        })
        .collect()
}

fn tumbling(p: &ParamSet) -> Result<LabOutput, LabError> {
    const F: &[&str] = &["PH-03-049"];
    const H: &[&str] = &["PH-03-050"];
    let tilt = p.si_value("mech.existing_s03_c.tilt")?;
    let path = tumble(1, tilt, 12.0);
    let test = tumble(1, 0.01, 12.0);
    let slow = tumble(0, 0.01, 6.0);
    // Time between flips against the full period of the elliptic functions: here from the
    // growth rate and the size of the first tilt.
    let flips = test
        .windows(2)
        .filter(|w| w[0].1[1] * w[1].1[1] < 0.0)
        .count();
    let growth = {
        let near = tumble(1, 1e-5, 2.0);
        (near[2000].1[2] / near[1000].1[2]).ln()
    };
    let twist = |s: &[f64; 3]| s[0] * s[0] + 4.0 * s[1] * s[1] + 9.0 * s[2] * s[2];
    let energy = |s: &[f64; 3]| s[0] * s[0] + 2.0 * s[1] * s[1] + 3.0 * s[2] * s[2];
    let turns = slow
        .windows(2)
        .filter(|w| w[0].1[1] < 0.0 && w[1].1[1] >= 0.0)
        .count() as f64;
    let end = test[12_000].1;
    Ok(LabOutput {
        series: vec![
            path_curve(
                "spin_about_the_middle_axis",
                "time (s)",
                "angular speed (rad/s)",
                &path,
                1,
            ),
            Series::new(
                "path_of_the_axis_in_the_body",
                "about the first axis (rad/s)",
                "about the third axis (rad/s)",
                path.iter().step_by(20).map(|s| (s.1[0], s.1[2])).collect(),
            ),
        ],
        checks: vec![
            invariant(
                "flips of the middle axis in twelve seconds are at least two (1)",
                F,
                "turning about the middle axis is unstable (Dzhanibekov effect)",
                (flips as f64).min(2.0),
                2.0,
                0.0,
            ),
            converged(
                "growth of a small tilt about the middle axis (1/s)",
                F,
                "w sqrt((I2 - I1)(I3 - I2) / (I1 I3))",
                growth,
                2.0 * PI / 3.0_f64.sqrt(),
                0.05,
            ),
            converged(
                "turns of the axis in the body about the first axis in 6 s (1)",
                H,
                "w sqrt((I3 - I1)(I2 - I1) / (I2 I3)) / 2 pi per second",
                turns,
                6.0 * (2.0_f64 / 6.0).sqrt(),
                1.0,
            ),
            invariant(
                "angular momentum squared after twelve seconds over the start (1)",
                H,
                "no torque",
                twist(&end) / twist(&test[0].1),
                1.0,
                1e-8,
            ),
            invariant(
                "energy after twelve seconds over the start (1)",
                H,
                "no torque: the path is where the two ellipsoids meet",
                energy(&end) / energy(&test[0].1),
                1.0,
                1e-8,
            ),
        ],
        ..LabOutput::default()
    })
}

fn bowing(p: &ParamSet) -> Result<LabOutput, LabError> {
    const S: &[&str] = &["PH-03-052"];
    let speed = p.si_value("mech.existing_s03_c.rubbing_speed")?;
    // 1 g on a spring of 440 Hz, pressed with 1 N, friction 0.6 at rest and 0.3 sliding.
    let k = 1e-3 * (2.0 * PI * 440.0_f64).powi(2);
    let run = |speed: f64, end: f64| {
        let s = StickSlipSystem::new(
            Q::new(1e-3),
            Q::new(k),
            Q::new(1.0),
            Q::new(0.6),
            Q::new(0.3),
            Q::new(speed),
        )
        .map_err(fail)?;
        simulate_stick_slip(&s, Q::new(0.0), Q::new(0.0), Q::new(end))
            .map(|t| (s, t))
            .map_err(fail)
    };
    let (system, trace) = run(speed, 0.5)?;
    let rate = 16_000_u32;
    let mut at = 0;
    let sound: Vec<f64> = (0..rate / 2)
        .map(|i| {
            let t = f64::from(i) / f64::from(rate);
            while at + 1 < trace.segments.len() && trace.segments[at].end.time.value() < t {
                at += 1;
            }
            let v = system
                .state_at(&trace.segments[at], Q::new(t))
                .velocity
                .value();
            // A 1 cm^2 plate at 1 m: pressure from the rate of the volume flow.
            v * 0.02
        })
        .collect();
    let peak = sound.iter().fold(1e-9_f64, |m, v| m.max(v.abs()));
    let (test, slow) = run(0.05, 0.5)?;
    // Stick: the spring is loaded from -x to x at the speed of the belt; slip: part of a swing.
    let w = 2.0 * PI * 440.0;
    let jump = (0.6 - 0.3) / k;
    let stick = 2.0 * jump / 0.05;
    let slip = 2.0 * (PI - (jump * w / 0.05).atan()) / w;
    let cycles = {
        // Rises of the place through its mean.
        let n = 200_000;
        let mut seg = 0;
        let mean = 0.3 / k;
        let (mut last, mut c, mut first, mut end) = (f64::NAN, 0, 0.0, 0.0);
        for i in 0..n {
            let t = 0.1 + 0.4 * f64::from(i) / f64::from(n);
            while seg + 1 < slow.segments.len() && slow.segments[seg].end.time.value() < t {
                seg += 1;
            }
            let x = test
                .state_at(&slow.segments[seg], Q::new(t))
                .position
                .value()
                - mean;
            if last < 0.0 && x >= 0.0 {
                if c == 0 {
                    first = t;
                }
                end = t;
                c += 1;
            }
            last = x;
        }
        (end - first) / f64::from(c - 1)
    };
    let balance = {
        let e = |s: &crate::oscillation::StickSlipState| {
            test.mechanical_energy(s.position, s.velocity).value()
        };
        (slow.belt_work.value() - slow.dissipation.value() - e(&slow.final_state))
            / slow.belt_work.value()
    };
    Ok(LabOutput {
        series: vec![Series::new(
            "place_of_the_rubbed_mass",
            "time (s)",
            "place (m)",
            trace
                .segments
                .iter()
                .take_while(|s| s.start.time.value() < 0.03)
                .flat_map(|s| {
                    let (a, b) = (s.start.time.value(), s.end.time.value());
                    (0..12)
                        .map(move |i| a + (b - a) * f64::from(i) / 12.0)
                        .map(|t| (t, system.state_at(s, Q::new(t)).position.value()))
                })
                .collect(),
        )],
        audio: vec![Audio {
            name: "squeak".into(),
            sample_rate: rate,
            pressure_pa: sound.iter().map(|v| *v as f32).collect(),
            full_scale_pa: (1.1 * peak) as f32,
        }],
        checks: vec![
            converged(
                "time of one stick and slip (ms)",
                S,
                "loading at the belt speed plus part of a free swing",
                cycles * 1e3,
                (stick + slip) * 1e3,
                2e-3,
            ),
            invariant(
                "work of the belt minus heat and stored energy (relative)",
                S,
                "energy balance",
                balance,
                0.0,
                1e-6,
            ),
        ],
        ..LabOutput::default()
    })
}

fn chains(p: &ParamSet) -> Result<LabOutput, LabError> {
    const C: &[&str] = &["PH-03-055"];
    const M: &[&str] = &["PH-03-057"];
    let coupling = p.si_value("mech.existing_s03_c.coupling")?;
    let knock = p.si_value("mech.existing_s03_c.knock_speed")?;
    // Row of seven steel balls of 0.1 kg that touch: force by Hertz's law, 1e9 N/m^1.5.
    let row = |knock: f64| -> Vec<f64> {
        const N: usize = 7;
        let mut y = [0.0; 2 * N];
        y[N] = knock;
        let f = |_: f64, y: &[f64; 2 * N]| {
            let mut d = [0.0; 2 * N];
            d[..N].copy_from_slice(&y[N..]);
            for i in 0..N - 1 {
                let push = 1e9 * (y[i] - y[i + 1]).max(0.0).powf(1.5) / 0.1;
                d[N + i] -= push;
                d[N + i + 1] += push;
            }
            d
        };
        for _ in 0..40_000 {
            y = rk4(0.0, y, 1e-7, &f);
        }
        y[N..].to_vec()
    };
    let after = row(knock);
    let one = row(1.0);
    // Two equal masses on springs with a weak spring between them.
    let pair = |c: f64| {
        CoupledOscillator::new(
            vec![Q::new(1.0), Q::new(1.0)],
            vec![
                vec![Q::new(1.0 + c), Q::new(-c)],
                vec![Q::new(-c), Q::new(1.0 + c)],
            ],
        )
        .map_err(fail)
    };
    let modes = pair(0.1)?.modes().map_err(fail)?;
    let mut tones: Vec<f64> = modes.frequencies.iter().map(|f| f.value()).collect();
    tones.sort_by(f64::total_cmp);
    let trade = |c: f64, end: usize| -> Result<Vec<(f64, f64, f64)>, LabError> {
        let s = pair(c)?;
        let mut x = [Q::new(1.0), Q::new(0.0)];
        let mut v = [Q::new(0.0), Q::new(0.0)];
        let mut out = Vec::new();
        for i in 0..end {
            out.push((0.01 * i as f64, x[0].value(), x[1].value()));
            s.verlet_step(&mut x, &mut v, Q::new(0.01)).map_err(fail)?;
        }
        Ok(out)
    };
    let swap = trade(0.1, 8000)?;
    // The swing of the second mass is largest after half a beat.
    let beat = 2.0 * PI / (1.2_f64.sqrt() - 1.0);
    let near = |t: f64| {
        let i = (t / 0.01) as usize;
        swap[i - 330..i + 330]
            .iter()
            .map(|s| s.2.abs())
            .fold(0.0, f64::max)
    };
    let shown = trade(coupling, 8000)?;
    Ok(LabOutput {
        series: vec![
            Series::new(
                "speeds_after_the_knock",
                "ball",
                "speed (m/s)",
                after
                    .iter()
                    .enumerate()
                    .map(|(i, v)| (i as f64 + 1.0, *v))
                    .collect(),
            ),
            Series::new(
                "first_mass",
                "time (1)",
                "place (1)",
                shown.iter().step_by(20).map(|s| (s.0, s.1)).collect(),
            ),
            Series::new(
                "second_mass",
                "time (1)",
                "place (1)",
                shown.iter().step_by(20).map(|s| (s.0, s.2)).collect(),
            ),
        ],
        checks: vec![
            invariant(
                "momentum of the row after the knock (1)",
                C,
                "one ball at 1 m/s came in",
                one.iter().sum(),
                1.0,
                1e-9,
            ),
            measured(
                "speed of the last ball (m/s)",
                C,
                "almost all of it, 0.98-1.0: a cradle passes the knock on (Hutzler et al. 2004, unverified)",
                one[6],
                0.985,
                0.015,
            ),
            invariant(
                "energy of the row after the knock (1)",
                C,
                "elastic contacts",
                one.iter().map(|v| v * v).sum(),
                1.0,
                1e-6,
            ),
            analytic(
                "higher over lower frequency of the pair (1)",
                M,
                "sqrt(1 + 2 c)",
                tones[1] / tones[0],
                1.2_f64.sqrt(),
                1e-9,
            ),
            converged(
                "swing of the second mass after half a beat (1)",
                M,
                "all of the motion has moved over",
                near(0.5 * beat),
                1.0,
                0.02,
            ),
        ],
        ..LabOutput::default()
    })
}

fn touching(p: &ParamSet) -> Result<LabOutput, LabError> {
    const A: &[&str] = &["PH-25-001"];
    const H: &[&str] = &["PH-25-002"];
    let load = p.si_value("mech.existing_s03_c.load")?;
    let steel = hertz::ElasticBody {
        youngs_modulus: Q::new(2.1e11),
        poisson_ratio: 0.3,
    };
    let ball = |load: f64| {
        hertz::sphere_on_plane(Q::new(load), Q::new(0.005), [steel, steel]).map_err(fail)
    };
    let ten = ball(10.0)?;
    // Rough surface: heights scatter by 1 um, 1e10 tips per square metre of 10 um radius.
    let surface = || gw::GwSurface {
        asperity_density: Q::new(1e10),
        asperity_radius: Q::new(1e-5),
        reduced_modulus: Q::new(1.15e11),
        nominal_area: Q::new(1e-4),
    };
    let sigma = 1e-6;
    let bell = move |z: f64| (-0.5 * (z / sigma).powi(2)).exp() / (sigma * (2.0 * PI).sqrt());
    let touch = |gap: f64| {
        let c = gw::gw_contact(
            surface(),
            bell,
            Q::new(gap * sigma),
            Q::new(8.0 * sigma),
            4000,
        );
        (c.load.value(), c.real_area.value())
    };
    let find = |load: f64| {
        let (mut lo, mut hi) = (-1.0, 6.0);
        for _ in 0..50 {
            let mid = 0.5 * (lo + hi);
            if touch(mid).0 > load {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        touch(0.5 * (lo + hi)).1
    };
    let (light, heavy) = (find(1.0), find(10.0));
    Ok(LabOutput {
        series: vec![
            curve(
                "true_contact_area",
                "load (N)",
                "share of the surface that touches (1)",
                (0.1 * load, 2.0 * load, 20),
                |f| find(f) / 1e-4,
            ),
            curve(
                "contact_spot_of_a_ball",
                "load (N)",
                "radius of the contact (m)",
                (0.1 * load, 2.0 * load, 30),
                |f| ball(f).map_or(f64::NAN, |c| c.contact_radius.value()),
            ),
        ],
        checks: vec![
            analytic(
                "contact radius of a 10 mm steel ball under 10 N (um)",
                H,
                "cube root of 3 F R / (4 E*)",
                ten.contact_radius.value() * 1e6,
                1e6 * (0.75_f64 * 10.0 * 0.005 / (2.1e11 / (2.0 * 0.91))).cbrt(),
                1e-6,
            ),
            invariant(
                "mean pressure over the largest (1)",
                H,
                "2/3 for the half-ellipsoid of Hertz",
                ten.mean_pressure.value() / ten.max_pressure.value(),
                2.0 / 3.0,
                1e-9,
            ),
            converged(
                "power of the load in the true contact area (1)",
                A,
                "close to 1: friction does not depend on the area (Greenwood and Williamson 1966)",
                log_slope(&[(1.0, light), (10.0, heavy)]),
                1.0,
                0.08,
            ),
            invariant(
                "power of the load in the area of one smooth ball (1)",
                A,
                "2/3: many tips are needed for the law of friction",
                log_slope(&[
                    (1.0, ball(1.0)?.contact_radius.value().powi(2)),
                    (10.0, ten.contact_radius.value().powi(2)),
                ]),
                2.0 / 3.0,
                1e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

fn films(p: &ParamSet) -> Result<LabOutput, LabError> {
    const L: &[&str] = &["PH-25-003"];
    const E: &[&str] = &["PH-25-004"];
    const H: &[&str] = &["PH-25-009"];
    const T: &[&str] = &["PH-25-011"];
    const W: &[&str] = &["PH-25-012"];
    let speed = p.si_value("mech.existing_s03_c.sliding_speed")?;
    let roll = p.si_value("mech.existing_s03_c.rolling_speed")?;
    let tyre = p.si_value("mech.existing_s03_c.tyre_pressure")?;
    // Wedge of oil, 50 mm long, 40 um closing to 20 um, 0.05 Pa s.
    let wedge = |speed: f64| {
        reynolds::solve_reynolds_1d(
            |x| Q::new(4e-5 - 2e-5 * x.value() / 0.05),
            Q::new(0.05),
            Q::new(0.05),
            (Q::new(speed), Q::new(0.0)),
            401,
        )
        .map_err(fail)
    };
    let film = wedge(speed)?;
    let test = wedge(1.0)?;
    // Closed form for a plane slider with the ratio k = 2 of the gaps.
    let closed = 6.0 * 0.05 * 1.0 * 0.0025 / (2e-5_f64).powi(2) * (2.0_f64.ln() - 2.0 / 3.0);
    let bearing = |roll: f64| {
        let e = ehl::plane_strain_modulus(Q::new(1.15e11));
        let g = ehl::ehl_groups(
            Q::new(0.05),
            Q::new(roll),
            Q::new(2.0e-8),
            e,
            Q::new(0.005),
            Q::new(50.0),
        );
        ehl::hamrock_dowson_min_film(g, Q::new(0.005), 1.0).value()
    };
    let iron = heating::Solid {
        conductivity: Q::new(45.0),
        volumetric_heat_capacity: Q::new(3.6e6),
    };
    let wood = heating::Solid {
        conductivity: Q::new(0.15),
        volumetric_heat_capacity: Q::new(1.2e6),
    };
    let hot = |speed: f64| {
        let q = heating::friction_heat_flux(Q::new(0.3), Q::new(1e6), Q::new(speed));
        heating::interface_temperature_rise(q, Q::new(1.0), iron, wood).value()
    };
    // Heat into both bodies by conduction in thin layers, with the same surface temperature.
    let layers = {
        let (n, dt) = (400, 1e-4);
        let cell = |s: &heating::Solid| {
            let h = (s.diffusivity() * dt / 0.4).sqrt();
            (
                h,
                s.volumetric_heat_capacity.value() * h / dt,
                s.conductivity.value() / h,
            )
        };
        let (a, b) = (cell(&iron), cell(&wood));
        let (mut ta, mut tb) = (vec![0.0_f64; n], vec![0.0_f64; n]);
        for _ in 0..10_000 {
            let (oa, ob) = (ta.clone(), tb.clone());
            // Surface node: half a cell of each body, fed with 3e5 W/m^2.
            let gain = 3e5 - a.2 * (oa[0] - oa[1]) - b.2 * (ob[0] - ob[1]);
            let s = oa[0] + gain / (0.5 * (a.1 + b.1));
            ta[0] = s;
            tb[0] = s;
            for i in 1..n - 1 {
                ta[i] += 0.4 * (oa[i - 1] - 2.0 * oa[i] + oa[i + 1]);
                tb[i] += 0.4 * (ob[i - 1] - 2.0 * ob[i] + ob[i + 1]);
            }
        }
        ta[0]
    };
    let source = |speed: f64| flash::MovingSource {
        flux: Q::new(1e8),
        conductivity: Q::new(45.0),
        diffusivity: Q::new(1.25e-5),
        speed: Q::new(speed),
    };
    let still = flash::moving_disc_temperature(
        &source(1e-9),
        Q::new(1e-4),
        Q::new(0.0),
        Q::new(0.0),
        200,
        60,
    )
    .value();
    let skid = |p: f64| hydroplaning::horne_dreher_speed(Q::new(p)).value() * 3.6;
    // Wet floor: friction from the thickness of the water film over the roughness.
    let curve_of = wet::StribeckCurve::new(vec![
        (Q::new(1e-10), Q::new(0.5)),
        (Q::new(1e-9), Q::new(0.35)),
        (Q::new(1e-8), Q::new(0.06)),
        (Q::new(1e-7), Q::new(0.03)),
        (Q::new(1e-6), Q::new(0.08)),
    ])
    .map_err(|_| LabError("bad friction table".into()))?;
    let slip = |v: f64| {
        curve_of
            .friction(wet::hersey_number(Q::new(1e-3), Q::new(v), Q::new(1e5)))
            .value()
    };
    Ok(LabOutput {
        series: vec![
            Series::new(
                "pressure_in_the_oil",
                "place (m)",
                "pressure (Pa)",
                film.positions
                    .iter()
                    .zip(&film.pressure)
                    .map(|(x, p)| (x.value(), p.value()))
                    .collect(),
            ),
            curve(
                "bearing_film",
                "rolling speed (m/s)",
                "thinnest film (m)",
                (0.1 * roll, roll, 20),
                bearing,
            ),
            curve(
                "frictional_heating",
                "sliding speed (m/s)",
                "warming after 1 s (K)",
                (0.0, speed, 20),
                hot,
            ),
            curve(
                "wet_floor",
                "log10 of the sliding speed (m/s)",
                "friction (1)",
                (-2.0, speed.log10().max(-1.9), 40),
                |v| slip(10.0_f64.powf(v)),
            ),
            curve(
                "aquaplaning",
                "tyre pressure (kPa)",
                "speed at which the tyre floats (km/h)",
                (0.5e-3 * tyre, 1.5e-3 * tyre, 20),
                |k| skid(1e3 * k),
            ),
        ],
        checks: vec![
            converged(
                "load carried by the oil wedge (kN per metre)",
                L,
                "Reynolds: 6 eta U L^2 / h^2 (ln k - 2 (k-1)/(k+1)) / (k-1)^2 with k = 2",
                test.load_per_width.value() * 1e-3,
                closed * 1e-3,
                0.02,
            ),
            converged(
                "power of the rolling speed in the film thickness (1)",
                E,
                "0.68 (Hamrock and Dowson 1977)",
                log_slope(&[(1.0, bearing(1.0)), (10.0, bearing(10.0))]),
                0.68,
                1e-6,
            ),
            measured(
                "film in a ball bearing at 5 m/s (um)",
                E,
                "0.1-1 um in practice (unverified)",
                bearing(5.0) * 1e6,
                0.5,
                0.4,
            ),
            converged(
                "warming of iron rubbed on wood for a second (K)",
                H,
                "conduction in thin layers against 2 q sqrt(t / pi) / (e1 + e2)",
                layers,
                hot(1.0),
                0.02,
            ),
            converged(
                "hottest point under a resting hot disc (K)",
                H,
                "q a / k",
                still,
                1e8 * 1e-4 / 45.0,
                0.01 * 222.0,
            ),
            measured(
                "speed at which a car tyre of 220 kPa floats (km/h)",
                T,
                "about 90-100 km/h (Horne and Dreher 1963)",
                skid(2.2e5),
                94.0,
                4.0,
            ),
            invariant(
                "friction on a wet floor at 1 m/s over that at 1 cm/s (1)",
                W,
                "a film of water carries part of the load at higher speed",
                f64::from(u8::from(slip(1.0) < 0.3 * slip(0.01))),
                1.0,
                0.0,
            ),
        ],
        warnings: vec!["ぬれた床の摩擦の表は代表的な形で、測定値ではない".into()],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "mech.pumped_and_stiff",
            title: "パラメトリック励振と非線形振動",
            terms: &["PH-03-047", "PH-03-048"],
            params: &[
                "mech.existing_s03_c.pumping",
                "mech.existing_s03_c.hardening",
            ],
            run: pumped,
        },
        Lab {
            id: "mech.tumbling",
            title: "中間軸定理と自由回転の章動",
            terms: &["PH-03-049", "PH-03-050"],
            params: &["mech.existing_s03_c.tilt"],
            run: tumbling,
        },
        Lab {
            id: "mech.stick_slip",
            title: "スティックスリップ（きしむ音）",
            terms: &["PH-03-052"],
            params: &["mech.existing_s03_c.rubbing_speed"],
            run: bowing,
        },
        Lab {
            id: "mech.chains",
            title: "多体衝突とばね・質量系の振動",
            terms: &["PH-03-055", "PH-03-057"],
            params: &[
                "mech.existing_s03_c.coupling",
                "mech.existing_s03_c.knock_speed",
            ],
            run: chains,
        },
        Lab {
            id: "mech.contact_area",
            title: "真実接触面積とヘルツ接触",
            terms: &["PH-25-001", "PH-25-002"],
            params: &["mech.existing_s03_c.load"],
            run: touching,
        },
        Lab {
            id: "mech.films",
            title: "潤滑、摩擦発熱、ハイドロプレーニング、ぬれた面",
            terms: &[
                "PH-25-003",
                "PH-25-004",
                "PH-25-009",
                "PH-25-011",
                "PH-25-012",
            ],
            params: &[
                "mech.existing_s03_c.sliding_speed",
                "mech.existing_s03_c.rolling_speed",
                "mech.existing_s03_c.tyre_pressure",
            ],
            run: films,
        },
    ]
}
