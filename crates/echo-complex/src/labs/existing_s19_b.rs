//! Labs of T-0447: walks and useful noise, memory and folds, the road to chaos, oscillators that
//! hold or lose their step, sand piles and spiral waves, on the models `dynamics`, `collective`,
//! `statistical` and `reaction_diffusion`.

use core::f64::consts::PI;
use std::sync::OnceLock;

use echo_core::rng::Rng;
use echo_core::units::Quantity as Q;
use echo_lab::quick::{
    analytic, converged, curve, fail, invariant, log_slope, map, measured, root,
};
use echo_lab::{Lab, LabError, LabOutput, Series};
use echo_params::ParamSet;

use crate::collective::adler::Adler;
use crate::collective::chimera::{Chimera, ChimeraParams};
use crate::dynamics::noise::{DoubleWell, EscapeSettings, standard_normal};
use crate::dynamics::ode::VanDerPol;
use crate::dynamics::{bifurcation, hysteresis::PrandtlIshlinskii, map as maps};
use crate::reaction_diffusion::{Barkley, Grid, ReactionDiffusion};
use crate::statistical::sandpile::{Boundary, Sandpile};
use crate::statistical::{noise_induced, random_walk};

fn noise(p: &ParamSet) -> Result<LabOutput, LabError> {
    const W: &[&str] = &["PH-19-019"];
    const N: &[&str] = &["PH-19-020"];
    const R: &[&str] = &["PH-19-021"];
    let walked = p.si_value("complex.existing_s19_b.steps_walked")? as u32;
    let level = p.si_value("complex.existing_s19_b.noise_level")?;
    let far = |steps: u32| {
        random_walk::lattice_random_walk_msd_2d(4000, steps, Q::new(1.0), 3)
            .map_or(f64::NAN, |v| v.value())
    };
    let rng = Rng::new(19_019, 0);
    let mut at = (0_i32, 0_i32);
    let path: Vec<(f64, f64)> = (0..walked)
        .map(|i| {
            match (4.0 * rng.uniform_f64(i, 0, 0)) as u32 {
                0 => at.0 += 1,
                1 => at.0 -= 1,
                2 => at.1 += 1,
                _ => at.1 -= 1,
            }
            (f64::from(at.0), f64::from(at.1))
        })
        .collect();
    // Two valleys x^4/4 - x^2/2: noise carries the ball over the ridge.
    let well = DoubleWell::new(Q::new(1.0), Q::new(1.0)).map_err(fail)?;
    let shown = {
        let mut x = -1.0;
        let mut out = Vec::new();
        for i in 0..40_000_u32 {
            let g = standard_normal(&rng, i, 1, 0);
            x = well
                .euler_maruyama_step(Q::new(x), Q::new(0.01), Q::new(level), g)
                .map_err(fail)?
                .value();
            if i % 100 == 0 {
                out.push((0.01 * f64::from(i), x));
            }
        }
        out
    };
    static ESCAPE: OnceLock<f64> = OnceLock::new();
    let waited = match ESCAPE.get() {
        Some(t) => *t,
        None => {
            let m = well
                .measure_escape_time(&EscapeSettings {
                    initial_x: Q::new(-1.0),
                    absorbing_x: Q::new(1.0),
                    dt: Q::new(0.01),
                    noise_intensity: Q::new(0.06),
                    max_time: Q::new(5000.0),
                    trials: 400,
                    seed: 8,
                })
                .map_err(fail)?;
            *ESCAPE.get_or_init(|| m.mean_time.value())
        }
    };
    let kramers = 1.0
        / well
            .kramers_escape_rate(Q::new(0.06))
            .map_err(fail)?
            .value();
    // Mean time to cross from the exact double integral for one dimension.
    let exact = {
        let v = |x: f64| x.powi(4) / 4.0 - x * x / 2.0;
        let (d, h) = (0.06, 0.005);
        let (mut inner, mut sum) = (0.0, 0.0);
        let mut x = -3.0;
        while x < 1.0 {
            inner += h * (-v(x + 0.5 * h) / d).exp();
            x += h;
            if x > -1.0 {
                sum += h * (v(x) / d).exp() * inner / d;
            }
        }
        sum
    };
    // A weak beat that alone never moves the ball over the ridge.
    static HEARD: OnceLock<[f64; 3]> = OnceLock::new();
    let snr = |d: f64| {
        noise_induced::stochastic_resonance_snr(
            Q::new(d),
            Q::new(0.12),
            Q::new(0.05),
            800,
            30,
            24,
            6,
        )
        .map_or(f64::NAN, |v| v.value())
    };
    let heard = *HEARD.get_or_init(|| [0.03, 0.12, 0.8].map(snr));
    Ok(LabOutput {
        series: vec![
            Series::new(
                "random_walk",
                "x (steps)",
                "y (steps)",
                path.iter()
                    .step_by(1 + path.len() / 1000)
                    .copied()
                    .collect(),
            ),
            Series::new("ball_between_two_valleys", "time (1)", "place (1)", shown),
        ],
        checks: vec![
            converged(
                "mean squared distance after 400 steps (steps^2)",
                W,
                "one per step",
                far(400),
                400.0,
                20.0,
            ),
            converged(
                "power of the number of steps in the distance (1)",
                W,
                "1/2",
                0.5 * log_slope(&[(50.0, far(50)), (800.0, far(800))]),
                0.5,
                0.015,
            ),
            converged(
                "mean time to cross the ridge at a noise of 0.06 (1)",
                N,
                "double integral of the exact theory",
                waited,
                exact,
                0.16 * exact,
            ),
            converged(
                "Kramers' formula over the exact time to reach the other valley (1)",
                N,
                "close when the ridge is much higher than the noise (Kramers 1940)",
                kramers / exact,
                0.95,
                0.2,
            ),
            invariant(
                "a middle noise passes the weak beat on best (1)",
                R,
                "less noise: no jumps; more noise: jumps at random (Benzi et al. 1981)",
                f64::from(u8::from(heard[1] > heard[0] && heard[1] > heard[2])),
                1.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

fn folds(p: &ParamSet) -> Result<LabOutput, LabError> {
    const H: &[&str] = &["PH-19-022"];
    const M: &[&str] = &["PH-19-023"];
    const B: &[&str] = &["PH-19-024"];
    let field = p.si_value("complex.existing_s19_b.drive_field")?;
    let control = p.si_value("complex.existing_s19_b.control")?;
    // Slow drive of a thing with two resting places: x' = x - x^3 + h.
    let sweep = |top: f64| -> Vec<(f64, f64)> {
        let mut x = -1.0;
        let mut out = Vec::new();
        for i in 0..4000 {
            let h = -top * (2.0 * PI * f64::from(i) / 2000.0).cos();
            for _ in 0..200 {
                x += 0.05 * (x - x * x * x + h);
            }
            if i >= 2000 && i % 10 == 0 {
                out.push((h, x));
            }
        }
        out
    };
    let mine = sweep(field);
    let wide = sweep(1.0);
    let jump = wide
        .windows(2)
        .find(|w| w[0].1 < 0.0 && w[1].1 > 0.0)
        .map_or(f64::NAN, |w| w[1].0);
    let fold = 2.0 / (3.0 * 3.0_f64.sqrt());
    let area = |loop_: &[(f64, f64)]| {
        loop_
            .windows(2)
            .map(|w| 0.5 * (w[1].1 + w[0].1) * (w[1].0 - w[0].0))
            .sum::<f64>()
            .abs()
    };
    // Play operators remember the last turning point: minor loops close (Madelung).
    let closes = {
        let mut m = PrandtlIshlinskii::new(
            &[0.1, 0.3, 0.6].map(Q::new),
            &[1.0, 0.7, 0.4].map(Q::new),
            Some(&[0.0; 3].map(Q::new)),
        )
        .map_err(fail)?;
        for h in [1.0, -0.2] {
            m.apply(Q::new(h));
        }
        let a = m.apply(Q::new(0.4)).value();
        for h in [0.1, 0.4] {
            m.apply(Q::new(h));
        }
        m.apply(Q::new(0.4)).value() - a
    };
    let rest = bifurcation::pitchfork_equilibria(Q::new(control));
    let test = bifurcation::pitchfork_equilibria(Q::new(0.5));
    let stable: Vec<f64> = test
        .iter()
        .filter(|e| e.is_stable())
        .map(|e| e.state.value())
        .collect();
    let cycle = bifurcation::hopf_limit_cycle(Q::new(0.3), Q::new(2.0))
        .map_err(fail)?
        .map_or(f64::NAN, |c| c.radius.value());
    let settled = {
        let f = |y: &[f64; 2]| {
            bifurcation::hopf_rhs([Q::new(y[0]), Q::new(y[1])], Q::new(0.3), Q::new(2.0))
                .map(|v| v.value())
        };
        let path = crate::dynamics::ode::integrate_rk4(f, [0.05, 0.0], Q::new(0.01), Q::new(80.0))
            .map_err(fail)?;
        path.last().map_or(f64::NAN, |y| f64::hypot(y[0], y[1]))
    };
    Ok(LabOutput {
        series: vec![
            Series::new("loop_of_memory", "field (1)", "state (1)", mine.clone()),
            Series::new(
                "resting_places",
                "control (1)",
                "state (1)",
                (-20..=40)
                    .map(|i| f64::from(i) * 0.05 * control.abs().max(0.1))
                    .flat_map(|m| {
                        bifurcation::pitchfork_equilibria(Q::new(m))
                            .into_iter()
                            .map(move |e| (m, e.state.value()))
                    })
                    .chain(rest.iter().map(|e| (control, e.state.value())))
                    .collect(),
            ),
        ],
        checks: vec![
            converged(
                "field at which the state jumps (1)",
                H,
                "end of the fold: 2 / (3 sqrt 3) = 0.385, a little later for a finite speed",
                jump,
                fold,
                0.03,
            ),
            invariant(
                "output after a small loop inside a large one (1)",
                H,
                "the small loop closes: the last turning point is remembered",
                closes,
                0.0,
                1e-12,
            ),
            invariant(
                "a weak field makes a much smaller loop than a strong one (1)",
                M,
                "without a jump the thing stays in its valley",
                f64::from(u8::from(area(&sweep(0.2)) < 0.02 * area(&wide))),
                1.0,
                0.0,
            ),
            invariant(
                "number of stable resting places above the branching point (1)",
                M,
                "two valleys, one ridge",
                stable.len() as f64,
                2.0,
                0.0,
            ),
            analytic(
                "distance of the valleys from the middle at a control of 0.5 (1)",
                B,
                "sqrt(control)",
                stable.iter().copied().fold(0.0, f64::max),
                0.5_f64.sqrt(),
                1e-9,
            ),
            converged(
                "size of the oscillation born beyond a Hopf point (1)",
                B,
                "sqrt(control) = sqrt 0.3, reached from a small push",
                settled,
                cycle,
                1e-6,
            ),
        ],
        ..LabOutput::default()
    })
}

fn doubling(p: &ParamSet) -> Result<LabOutput, LabError> {
    const A: &[&str] = &["PH-19-027"];
    const D: &[&str] = &["PH-19-028"];
    const I: &[&str] = &["PH-19-029"];
    let r = p.si_value("complex.existing_s19_b.growth")?;
    let next = |r: f64, x: f64| maps::logistic_map(Q::new(r), Q::new(x)).value();
    // Where the numbers go for every growth rate.
    let (w, h) = (256_usize, 192_usize);
    static TREE: OnceLock<Vec<f64>> = OnceLock::new();
    let tree = TREE.get_or_init(|| {
        let mut hits = vec![0.0_f64; w * h];
        for i in 0..w {
            let r = 2.8 + 1.2 * (i as f64 + 0.5) / w as f64;
            let mut x = 0.4;
            for k in 0..3000 {
                x = next(r, x);
                if k > 500 {
                    hits[((x * h as f64) as usize).min(h - 1) * w + i] += 1.0;
                }
            }
        }
        hits.iter().map(|c| (1.0 + c).ln()).collect()
    });
    let steps = maps::logistic_bifurcation_sequence(6).map_err(fail)?;
    let marks: Vec<_> = steps.iter().map(|s| s.parameter).collect();
    let ratios = maps::feigenbaum_ratios(&marks).map_err(fail)?;
    let grow = |r: f64| {
        maps::logistic_lyapunov(Q::new(r), Q::new(0.3), 1000, 20_000)
            .map_or(f64::NAN, |v| v.value())
    };
    // Pairs closer than e on the strange attractor of Henon's map: correlation dimension.
    static SIZE: OnceLock<f64> = OnceLock::new();
    let size = *SIZE.get_or_init(|| {
        let mut y = [0.1_f64, 0.1];
        let mut points = Vec::new();
        for i in 0..5000 {
            y = [1.0 - 1.4 * y[0] * y[0] + y[1], 0.3 * y[0]];
            if i >= 1000 {
                points.push(y);
            }
        }
        let pairs = |e: f64| {
            let mut n = 0_u64;
            for (i, a) in points.iter().enumerate() {
                for b in &points[..i] {
                    n += u64::from((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) < e * e);
                }
            }
            n as f64
        };
        log_slope(&[(0.01, pairs(0.01)), (0.1, pairs(0.1))])
    });
    // Calm stretches just before a window of order opens.
    let calm = |e: f64| {
        maps::IntermittencyMap::new(Q::new(e), Q::new(0.3))
            .and_then(|m| m.mean_laminar_length(Q::new(0.1), 200, 2000))
            .map_or(f64::NAN, |v| v.value())
    };
    let mut x = 0.3;
    let track: Vec<(f64, f64)> = (0..300)
        .map(|i| {
            x = next(r, x);
            (f64::from(i), x)
        })
        .collect();
    Ok(LabOutput {
        images: vec![map(
            "tree_of_doubling",
            "増え方 r（横、2.8–4）ごとの、数の落ち着く先（縦、0–1）。明るさは訪れる回数の対数",
            (w, h),
            (0.0, 5.0),
            |x, y| {
                tree[((y * h as f64) as usize).min(h - 1) * w
                    + ((x * w as f64) as usize).min(w - 1)]
            },
        )?],
        series: vec![
            Series::new("numbers_in_time", "step", "value (1)", track),
            curve(
                "growth_of_differences",
                "growth rate r (1)",
                "Lyapunov exponent (1)",
                (2.9, r.max(2.95), 80),
                grow,
            ),
        ],
        checks: vec![
            measured(
                "size of the attractor of Henon's map: correlation dimension (1)",
                A,
                "1.21-1.25 (Grassberger and Procaccia 1983): between a line and a plane",
                size,
                1.22,
                0.05,
            ),
            converged(
                "growth of differences at r = 4 (1)",
                A,
                "ln 2",
                grow(4.0),
                2.0_f64.ln(),
                0.01,
            ),
            converged(
                "ratio of the steps between doublings (1)",
                D,
                "4.6692 (Feigenbaum 1978)",
                ratios.last().map_or(f64::NAN, |v| v.value()),
                maps::FEIGENBAUM_DELTA,
                0.02,
            ),
            analytic(
                "second doubling of the logistic map (1)",
                D,
                "1 + sqrt 6",
                marks[1].value(),
                1.0 + 6.0_f64.sqrt(),
                1e-6,
            ),
            converged(
                "power of the distance to the window in the length of calm stretches (1)",
                I,
                "-1/2 (Pomeau and Manneville 1980)",
                log_slope(&[(1e-5, calm(1e-5)), (1e-3, calm(1e-3))]),
                -0.5,
                0.04,
            ),
        ],
        ..LabOutput::default()
    })
}

fn clocks(p: &ParamSet) -> Result<LabOutput, LabError> {
    const V: &[&str] = &["PH-19-025"];
    const S: &[&str] = &["PH-19-026"];
    const E: &[&str] = &["PH-19-032"];
    const C: &[&str] = &["PH-19-033"];
    let push = p.si_value("complex.existing_s19_b.push_strength")?;
    let gap = p.si_value("complex.existing_s19_b.mismatch")?;
    let lag = p.si_value("complex.existing_s19_b.phase_lag")?;
    let pulse = |mu: f64| VanDerPol::new(Q::new(mu)).map_err(fail);
    let size = |mu: f64, x: f64| -> Result<f64, LabError> {
        Ok(pulse(mu)?
            .amplitude_numerical([Q::new(x), Q::new(0.0)], Q::new(0.005), Q::new(120.0))
            .map_err(fail)?
            .value())
    };
    let period = |mu: f64| -> Result<f64, LabError> {
        Ok(pulse(mu)?
            .period_numerical([Q::new(2.0), Q::new(0.0)], Q::new(0.002), Q::new(400.0))
            .map_err(fail)?
            .value())
    };
    let wave = pulse(push)?;
    let shown = crate::dynamics::ode::integrate_rk4(
        move |y: &[f64; 2]| [y[1], wave.mu.value() * (1.0 - y[0] * y[0]) * y[1] - y[0]],
        [0.1, 0.0],
        Q::new(0.01),
        Q::new(60.0),
    )
    .map_err(fail)?;
    // Phase between a clock and the beat that pulls it.
    let slip = |gap: f64| -> Result<Vec<(f64, f64)>, LabError> {
        let a = Adler::new(Q::new(gap), Q::new(1.0)).map_err(fail)?;
        let mut phi = 0.0;
        (0..400)
            .map(|i| {
                let out = (0.1 * f64::from(i), phi);
                phi = a.integrate(phi, Q::new(0.01), 10).map_err(fail)?;
                Ok(out)
            })
            .collect()
    };
    let rate = {
        let a = Adler::new(Q::new(1.25), Q::new(1.0)).map_err(fail)?;
        a.integrate(0.0, Q::new(0.005), 160_000).map_err(fail)? / 800.0
    };
    let held = Adler::new(Q::new(0.5), Q::new(1.0))
        .map_err(fail)?
        .integrate(1.0, Q::new(0.01), 5000)
        .map_err(fail)?;
    // Ring of equal clocks: one part keeps step, the other does not (Kuramoto and Battogtokh).
    let ring = |lag: f64, steps: usize| -> Result<Vec<f64>, LabError> {
        let n = 200;
        let rng = Rng::new(19_033, 0);
        let phases = (0..n)
            .map(|i| {
                let x = (i as f64 / n as f64 - 0.5) * 2.0;
                6.0 * (rng.uniform_f64(i as u32, 0, 0) - 0.5) * (-7.5 * x * x).exp()
            })
            .collect();
        let mut c = Chimera::new(
            ChimeraParams {
                oscillators: n,
                coupling_radius: 70,
                phase_lag: lag,
                angular_frequency: Q::new(0.0),
                dt: Q::new(0.05),
            },
            phases,
        )
        .map_err(fail)?;
        c.integrate(steps).map_err(fail)?;
        let mut mean = vec![0.0; n];
        for _ in 0..40 {
            c.integrate(20).map_err(fail)?;
            for (m, v) in mean.iter_mut().zip(c.local_order(5).map_err(fail)?) {
                *m += v.value() / 40.0;
            }
        }
        Ok(mean)
    };
    let mine = ring(lag, 2000)?;
    static KNOWN: OnceLock<[f64; 2]> = OnceLock::new();
    let known = match KNOWN.get() {
        Some(v) => *v,
        None => {
            let r = ring(1.46, 4000)?;
            let pair = [
                r.iter().copied().fold(0.0, f64::max),
                r.iter().copied().fold(1.0, f64::min),
            ];
            *KNOWN.get_or_init(|| pair)
        }
    };
    Ok(LabOutput {
        series: vec![
            Series::new(
                "self_kept_beat",
                "time (1)",
                "displacement (1)",
                shown
                    .iter()
                    .enumerate()
                    .step_by(10)
                    .map(|(i, y)| (0.01 * i as f64, y[0]))
                    .collect(),
            ),
            Series::new("phase_to_the_beat", "time (1)", "phase (rad)", slip(gap)?),
            Series::new(
                "order_along_the_ring",
                "clock",
                "order of its neighbours (1)",
                mine.iter()
                    .enumerate()
                    .map(|(i, v)| (i as f64, *v))
                    .collect(),
            ),
        ],
        checks: vec![
            converged(
                "size of the beat from a small and from a large start (1)",
                V,
                "the same cycle: energy comes from inside",
                size(1.0, 0.1)? / size(1.0, 4.0)?,
                1.0,
                1e-3,
            ),
            measured(
                "period of the van der Pol oscillator of strength 1 (1)",
                V,
                "6.6633 (tables, e.g. Strogatz)",
                period(1.0)?,
                6.6633,
                0.003,
            ),
            converged(
                "mean slipping just beyond the locking range, gap 1.25 (1)",
                S,
                "sqrt(gap^2 - 1) = 0.75",
                rate,
                0.75,
                5e-3,
            ),
            converged(
                "phase kept to the beat inside the locking range, gap 0.5 (rad)",
                E,
                "asin(0.5) (Adler 1946)",
                held.rem_euclid(2.0 * PI)
                    .min(PI - held.rem_euclid(2.0 * PI))
                    .abs(),
                0.5_f64.asin(),
                1e-6,
            ),
            invariant(
                "one part of the ring keeps step while another does not (1)",
                C,
                "equal clocks, equal links: chimera state",
                f64::from(u8::from(known[0] > 0.99 && known[1] < 0.8)),
                1.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

fn piles(p: &ParamSet) -> Result<LabOutput, LabError> {
    const S: &[&str] = &["PH-19-030"];
    const W: &[&str] = &["PH-19-031"];
    let grains = p.si_value("complex.existing_s19_b.grains")? as usize;
    let hard = p.si_value("complex.existing_s19_b.threshold")?;
    // All grains on one spot: the pile sorts itself into a figure.
    let side = 121;
    let mut pile = Sandpile::new(side, Boundary::Open).map_err(fail)?;
    for _ in 0..grains {
        pile.add_grain(side / 2, side / 2).map_err(fail)?;
    }
    static SLIDES: OnceLock<(f64, f64)> = OnceLock::new();
    let (slope, balance) = match SLIDES.get() {
        Some(v) => *v,
        None => {
            let mut s = Sandpile::new(50, Boundary::Open).map_err(fail)?;
            s.add_random_grains(8000, 1).map_err(fail)?;
            let before = s.total_grains() + s.lost_grains();
            let slides: Vec<f64> = s
                .add_random_grains(40_000, 2)
                .map_err(fail)?
                .into_iter()
                .map(|v| v as f64)
                .filter(|v| (2.0..300.0).contains(v))
                .collect();
            // Between 2 and 300 the sizes follow a power law cut on both sides.
            let mean = slides.iter().map(|v| v.ln()).sum::<f64>() / slides.len() as f64;
            let slope = root(1.0001, 3.0, |a| {
                let (mut z, mut l) = (0.0, 0.0);
                for k in 2..300 {
                    let k = f64::from(k);
                    z += k.powf(-a);
                    l += k.ln() * k.powf(-a);
                }
                l / z - mean
            })?;
            let after = s.total_grains() + s.lost_grains();
            let v = (slope, after as f64 - before as f64 - 40_000.0);
            *SLIDES.get_or_init(|| v)
        }
    };
    // Medium that fires, rests, and fires again.
    let sheet = |b: f64, steps: usize| -> Result<ReactionDiffusion<Barkley>, LabError> {
        let g = Grid::new(100, 100, Q::new(0.4)).map_err(fail)?;
        let mut m = ReactionDiffusion::new(
            g,
            Q::new(1.0),
            Q::new(0.0),
            Barkley {
                a: 0.75,
                b,
                eps: 0.02,
            },
        );
        for j in 0..100 {
            for i in 0..100 {
                m.set(
                    i,
                    j,
                    [
                        f64::from(u8::from(i < 50)),
                        if j < 50 { 0.375 } else { 0.0 },
                    ],
                );
            }
        }
        for _ in 0..steps {
            m.step(Q::new(0.005));
        }
        Ok(m)
    };
    let now = sheet(hard, 3600)?;
    static TURNS: OnceLock<[f64; 2]> = OnceLock::new();
    let turns = match TURNS.get() {
        Some(v) => *v,
        None => {
            // Beats at one place long after the start, and the same with a much harder medium.
            let count = |b: f64| -> Result<f64, LabError> {
                let mut m = sheet(b, 3000)?;
                let (mut last, mut n) = (m.field(0).get(20, 20), 0.0);
                for _ in 0..4000 {
                    m.step(Q::new(0.005));
                    let v = m.field(0).get(20, 20);
                    if last < 0.5 && v >= 0.5 {
                        n += 1.0;
                    }
                    last = v;
                }
                Ok(n)
            };
            let v = [count(0.01)?, count(0.3)?];
            *TURNS.get_or_init(|| v)
        }
    };
    let heights = pile.heights().to_vec();
    let symmetric = (0..side * side)
        .filter(|k| heights[*k] != heights[(k % side) * side + k / side])
        .count() as f64;
    Ok(LabOutput {
        images: vec![
            map(
                "pile_of_sand",
                "1 か所に落とし続けた砂の山（各マスの粒の数 0–3）。4 粒になるとくずれて隣へ配る",
                (242, 242),
                (0.0, 3.0),
                |x, y| {
                    let k = |v: f64| ((v * side as f64) as usize).min(side - 1);
                    f64::from(heights[k(y) * side + k(x)])
                },
            )?,
            map(
                "spiral",
                "興奮する媒質の渦巻き波（0–1）",
                (200, 200),
                (0.0, 1.0),
                |x, y| {
                    now.field(0).get(
                        ((x * 100.0) as usize).min(99),
                        ((y * 100.0) as usize).min(99),
                    )
                },
            )?,
        ],
        series: vec![Series::new(
            "heights_across_the_pile",
            "place",
            "grains",
            (0..side)
                .map(|i| (i as f64, f64::from(heights[side / 2 * side + i])))
                .collect(),
        )],
        checks: vec![
            measured(
                "power of the size in the number of slides (1)",
                S,
                "0.98 in the first paper with small piles (Bak, Tang and Wiesenfeld 1987); 1.1-1.3 for large ones",
                slope,
                1.05,
                0.1,
            ),
            invariant(
                "grains in the pile and over the edge minus grains dropped (1)",
                S,
                "sand is kept",
                balance,
                0.0,
                0.0,
            ),
            invariant(
                "places where the figure differs from its mirror image (1)",
                S,
                "the rule treats all directions alike",
                symmetric,
                0.0,
                0.0,
            ),
            invariant(
                "beats in twenty time units, spiral medium (1)",
                W,
                "the spiral keeps turning by itself: three or more",
                turns[0].min(3.0),
                3.0,
                0.0,
            ),
            invariant(
                "beats when the medium is hard to excite (1)",
                W,
                "the wave dies out",
                turns[1],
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
            id: "complex.useful_noise",
            title: "ランダムウォーク、ノイズ誘起現象、確率共鳴",
            terms: &["PH-19-019", "PH-19-020", "PH-19-021"],
            params: &[
                "complex.existing_s19_b.steps_walked",
                "complex.existing_s19_b.noise_level",
            ],
            run: noise,
        },
        Lab {
            id: "complex.memory_and_branching",
            title: "ヒステリシス、多安定性、分岐",
            terms: &["PH-19-022", "PH-19-023", "PH-19-024"],
            params: &[
                "complex.existing_s19_b.drive_field",
                "complex.existing_s19_b.control",
            ],
            run: folds,
        },
        Lab {
            id: "complex.road_to_chaos",
            title: "ストレンジアトラクタ、周期倍分岐、間欠性",
            terms: &["PH-19-027", "PH-19-028", "PH-19-029"],
            params: &["complex.existing_s19_b.growth"],
            run: doubling,
        },
        Lab {
            id: "complex.clocks",
            title: "自己励起振動、同期崩壊、引き込み、キメラ状態",
            terms: &["PH-19-025", "PH-19-026", "PH-19-032", "PH-19-033"],
            params: &[
                "complex.existing_s19_b.push_strength",
                "complex.existing_s19_b.mismatch",
                "complex.existing_s19_b.phase_lag",
            ],
            run: clocks,
        },
        Lab {
            id: "complex.piles_and_spirals",
            title: "自己組織化臨界とスパイラル波",
            terms: &["PH-19-030", "PH-19-031"],
            params: &[
                "complex.existing_s19_b.grains",
                "complex.existing_s19_b.threshold",
            ],
            run: piles,
        },
    ]
}
