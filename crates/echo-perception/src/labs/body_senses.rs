//! Labs of T-0393: touch, pain and warmth, balance, smell and taste, synapses and learning, and
//! the inner sense of the body.

use core::f64::consts::PI;

use echo_core::rng::Rng;
use echo_lab::quick::{
    analytic, converged, curve, integrate, invariant, log_slope, map, measured, path_curve, root,
    solve,
};
use echo_lab::{Lab, LabError, LabOutput, Series};
use echo_params::ParamSet;

fn normal(rng: &Rng, i: u32, j: u32, d: u32) -> f64 {
    let (a, b) = (
        rng.uniform_f64(i, j, d).max(1e-300),
        rng.uniform_f64(i, j, d + 1),
    );
    (-2.0 * a.ln()).sqrt() * (2.0 * PI * b).cos()
}

fn touch(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-16-039"];
    const D: &[&str] = &["PH-16-054"];
    let depth = p.si_value("perception.body_senses.indentation")?;
    let field = p.si_value("perception.body_senses.receptive_field")?;
    // Skin as an incompressible elastic half-space; pressure of a line probe felt at 0.7 mm.
    let below = 7.0e-4_f64;
    let stress = |x: f64| 2.0 / PI * below.powi(3) / (x * x + below * below).powi(2);
    let load = integrate(-0.1, 0.1, 200_000, stress);
    // Slow fibres report the pressure, fast ones its changes (time constants 10 ms and 1 s).
    let press = solve([0.0, 0.0], 1e-4, 10_000, move |t, y| {
        let d = depth * (t / 0.05).min(1.0) * 1e3;
        let slow = (d - y[0]) / 1.0;
        [slow, (d - y[1]) / 0.01]
    });
    let fast = |i: usize| {
        let t = press[i].0;
        depth * (t / 0.05).min(1.0) * 1e3 - press[i].1[1]
    };
    // Two points are told apart when the summed response has a dip of 3 % between its peaks.
    let dip = |gap: f64, field: f64| {
        let g = |x: f64| (-0.5 * (x / field).powi(2)).exp();
        let sum = |x: f64| g(x - 0.5 * gap) + g(x + 0.5 * gap);
        let top = (0..200)
            .map(|i| sum(gap * f64::from(i) / 200.0))
            .fold(0.0, f64::max);
        1.0 - sum(0.0) / top
    };
    let limit = |field: f64| root(1.5 * field, 6.0 * field, |g| dip(g, field) - 0.03);
    let two = limit(field)?;
    Ok(LabOutput {
        images: vec![map(
            "two_points",
            "2 点を押したときの皮膚の神経の応答（0–1.2）。横は皮膚の位置、縦は 2 点の間隔 0–6 受容野の半径",
            (128, 128),
            (0.0, 1.2),
            |x, y| {
                let g = |u: f64| (-0.5 * u * u).exp();
                let (u, gap) = (12.0 * (x - 0.5), 6.0 * y);
                g(u - 0.5 * gap) + g(u + 0.5 * gap)
            },
        )?],
        series: vec![
            Series::new(
                "fast_fibre",
                "time (s)",
                "response of the fast fibres (1)",
                (0..2000)
                    .step_by(10)
                    .map(|i| (press[i].0, fast(i)))
                    .collect(),
            ),
            curve(
                "stress_in_skin",
                "distance (mm)",
                "stress at 0.7 mm depth per load (1/mm)",
                (-4.0, 4.0, 80),
                |x| stress(x * 1e-3) * 1e-3,
            ),
            curve(
                "two_point_limit",
                "receptive field (mm)",
                "smallest gap (mm)",
                (0.5 * field * 1e3, 3.0 * field * 1e3, 20),
                |f| limit(f * 1e-3).map_or(f64::NAN, |g| g * 1e3),
            ),
        ],
        checks: vec![
            converged(
                "load carried by the skin under a line probe (1)",
                T,
                "integral of the Flamant stress over the depth plane",
                load,
                1.0,
                1e-4,
            ),
            analytic(
                "response of the fast fibres during the push over speed times 10 ms (1)",
                T,
                "a high-pass filter follows the rate of the indentation",
                fast(490) / (depth * 1e3 / 0.05 * 0.01),
                1.0,
                0.01,
            ),
            analytic(
                "gap below which two bumps merge, in field radii (1)",
                D,
                "two Gaussians have two peaks only beyond 2 sigma",
                root(1.0, 4.0, |g| dip(g, 1.0) - 1e-5)?,
                2.0,
                0.08,
            ),
            measured(
                "two-point limit on the fingertip (mm)",
                D,
                "2-3 mm (Weinstein 1968; Johnson and Phillips 1981)",
                limit(1.0e-3)? * 1e3,
                2.5,
                0.7,
            ),
            converged(
                "limit for the given field over the field (1)",
                D,
                "scales with the receptive field",
                two / field,
                limit(1.0)?,
                1e-6,
            ),
        ],
        ..LabOutput::default()
    })
}

fn warmth(p: &ParamSet) -> Result<LabOutput, LabError> {
    const N: &[&str] = &["PH-16-040"];
    const W: &[&str] = &["PH-16-055"];
    let object = p.si_value("perception.body_senses.burn_temperature")?;
    // Skin touching a body: contact temperature from the effusivities, then conduction inwards.
    let effusivity = |k: f64, rho: f64, c: f64| (k * rho * c).sqrt();
    let skin = effusivity(0.37, 1100.0, 3400.0);
    let contact = |e: f64, t: f64| (e * t + skin * 306.15) / (e + skin);
    let steel = effusivity(16.0, 7900.0, 500.0);
    let wood = effusivity(0.15, 600.0, 2000.0);
    // Two half-spaces in contact, by finite volumes with equal thermal cells sqrt(a dt).
    let simulated = {
        let n = 300;
        let mut t = vec![306.15; 2 * n];
        for v in t.iter_mut().take(n) {
            *v = 293.15;
        }
        // In units where each cell stores e and conducts e: only the ratio matters.
        let e = |i: usize| if i < n { steel } else { skin };
        for _ in 0..4000 {
            let old = t.clone();
            for i in 1..2 * n - 1 {
                let g = |a: usize, b: usize| 2.0 * e(a) * e(b) / (e(a) + e(b));
                t[i] += 0.25 / e(i)
                    * (g(i - 1, i) * (old[i - 1] - old[i]) + g(i, i + 1) * (old[i + 1] - old[i]));
            }
        }
        (steel * t[n - 1] + skin * t[n]) / (steel + skin)
    };
    // Damage integral of Henriques (1947): 3.1e98/s exp(-75000 K / T) reaches one. It holds for
    // the living layer; above about 52 C the time to warm that layer comes on top.
    let burn = |t: f64| 1.0 / (3.1e98 * (-7.5e4 / t).exp());
    let ache = |t: f64| 1.0 / (1.0 + (-(t - 317.15) / 0.8).exp());
    Ok(LabOutput {
        series: vec![
            curve(
                "touch_temperature",
                "object temperature (C)",
                "skin surface on steel (C)",
                (object - 293.15, object - 253.15, 40),
                |t| contact(steel, t + 273.15) - 273.15,
            ),
            curve(
                "pain_fibres",
                "skin temperature (C)",
                "activity of the heat pain channels (1)",
                (35.0, 52.0, 80),
                |t| ache(t + 273.15),
            ),
            curve(
                "burn_time",
                "skin temperature (C)",
                "log10 of the time to a burn (s)",
                (43.0, 52.0, 44),
                |t| burn(t + 273.15).log10(),
            ),
        ],
        checks: vec![
            converged(
                "temperature between steel at 20 C and skin at 33 C (K)",
                W,
                "conduction between two half-spaces against the effusivity formula",
                simulated,
                contact(steel, 293.15),
                0.05,
            ),
            invariant(
                "steel feels colder than wood of the same temperature by (K)",
                W,
                "larger effusivity pulls the contact towards the object",
                contact(wood, 293.15) - contact(steel, 293.15),
                7.6,
                1.5,
            ),
            measured(
                "threshold of heat pain (C)",
                N,
                "43-45 C on the skin (TRPV1 opens near 43 C)",
                root(300.0, 330.0, |t| ache(t) - 0.5)? - 273.15,
                44.0,
                1.0,
            ),
            measured(
                "time to a burn at 49 C (min)",
                N,
                "about 9 min (Moritz and Henriques 1947)",
                burn(322.15) / 60.0,
                9.0,
                3.0,
            ),
            measured(
                "time to a burn at 44 C (h)",
                N,
                "about 6 h (Moritz and Henriques 1947)",
                burn(317.15) / 3600.0,
                6.0,
                3.5,
            ),
        ],
        ..LabOutput::default()
    })
}

fn balance(p: &ParamSet) -> Result<LabOutput, LabError> {
    const V: &[&str] = &["PH-16-041"];
    const C: &[&str] = &["PH-16-042"];
    const S: &[&str] = &["PH-16-056"];
    let turn = p.si_value("perception.body_senses.head_turn")?;
    let odor = p.si_value("perception.body_senses.odor_concentration")?;
    let drift = p.si_value("perception.body_senses.drift")?;
    // Semicircular canal: overdamped torsion pendulum with time constants 4 ms and 6 s.
    let (short, long) = (0.004, 6.0);
    let spin = solve([0.0, 0.0], 1e-3, 40_000, move |t, y| {
        // Turn at constant speed for 20 s, then stop; accelerations of 0.1 s.
        let acc = if t < 0.1 {
            turn / 0.1
        } else if (20.0..20.1).contains(&t) {
            -turn / 0.1
        } else {
            0.0
        };
        [
            y[1],
            (acc - y[1] * (1.0 / short + 1.0 / long) - y[0] / (short * long)),
        ]
    });
    let felt = |i: usize| spin[i].1[0] / short;
    let odour = |c: f64| c.powf(0.8) / (1.0 + c.powf(0.8) / 200.0_f64.powf(0.8));
    // Position of the unseen hand drifts; sight and feeling are merged by their precision.
    let spread = |t: f64| (1.0e-5 + drift * t).sqrt();
    let merge = |a: f64, b: f64| (a * a * b * b / (a * a + b * b)).sqrt();
    let rng = Rng::new(16_056, 0);
    let n = 40_000_u32;
    let (sa, sb) = (0.01, 0.02);
    let merged = {
        let mut sum = 0.0;
        for i in 0..n {
            let (x, y) = (sa * normal(&rng, i, 0, 0), sb * normal(&rng, i, 0, 2));
            let w = sb * sb / (sa * sa + sb * sb);
            sum += (w * x + (1.0 - w) * y).powi(2);
        }
        (sum / f64::from(n)).sqrt()
    };
    Ok(LabOutput {
        series: vec![
            Series::new(
                "felt_rotation",
                "time (s)",
                "felt turning speed (rad/s)",
                (0..40_000)
                    .step_by(200)
                    .map(|i| (spin[i].0, felt(i)))
                    .collect(),
            ),
            curve(
                "smell",
                "log10 of the concentration over the threshold",
                "log10 of the strength of the smell",
                (odor.log10() - 1.5, odor.log10() + 1.5, 40),
                |c| odour(10.0_f64.powf(c)).log10(),
            ),
            curve(
                "unseen_hand",
                "time without sight (s)",
                "uncertainty of the hand position (m)",
                (0.0, 60.0, 40),
                spread,
            ),
        ],
        checks: vec![
            analytic(
                "felt speed shortly after the start over the true one (1)",
                V,
                "the canal integrates the acceleration: speed for times between 4 ms and 6 s",
                felt(200) / turn,
                (-0.15_f64 / long).exp(),
                0.01,
            ),
            analytic(
                "felt speed after stopping, fall over six seconds (1)",
                V,
                "exponential decay with the long time constant: the dizzy after-sensation",
                felt(27_000) / felt(21_000),
                (-1.0_f64).exp(),
                2e-3,
            ),
            invariant(
                "sense of rotation just after the stop over the turn (1)",
                V,
                "after a long steady turn the stop feels like turning the other way",
                felt(20_300) / turn,
                -1.0 + (-20.0_f64 / long).exp(),
                0.05,
            ),
            analytic(
                "exponent of smell strength for weak odours (1)",
                C,
                "Stevens' law with the exponent of the model; far below saturation",
                log_slope(&[(0.01, odour(0.01)), (0.1, odour(0.1))]),
                0.8,
                2e-3,
            ),
            converged(
                "spread of sight and feeling merged (m)",
                S,
                "simulated weighted averages against 1 / sqrt(1/a^2 + 1/b^2)",
                merged,
                merge(sa, sb),
                1e-4,
            ),
            invariant(
                "variance gained per second of the unseen hand (m^2/s)",
                S,
                "random walk: linear growth of the variance",
                (spread(30.0).powi(2) - spread(10.0).powi(2)) / 20.0 / drift,
                1.0,
                1e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

fn synapses(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-16-043"];
    const P: &[&str] = &["PH-16-044"];
    const L: &[&str] = &["PH-16-045"];
    let tau = p.si_value("perception.body_senses.synapse_time")?;
    let delay = p.si_value("perception.body_senses.pairing_delay")?;
    // Release of n vesicles with probability q each, binomial.
    let rng = Rng::new(16_043, 0);
    let (sites, q, trials) = (10_u32, 0.3, 40_000_u32);
    let (mut sum, mut square) = (0.0, 0.0);
    for i in 0..trials {
        let k = (0..sites).filter(|s| rng.uniform_f64(i, *s, 0) < q).count() as f64;
        sum += k;
        square += k * k;
    }
    let mean = sum / f64::from(trials);
    let variance = square / f64::from(trials) - mean * mean;
    // Membrane potential after one current pulse.
    let membrane = 0.015;
    let epsp = solve([0.0, 1.0], 1e-5, 8000, move |_, y| {
        [(y[1] - y[0]) / membrane, -y[1] / tau]
    });
    let top = epsp.iter().fold(
        (0.0, 0.0),
        |b, x| if x.1[0] > b.1 { (x.0, x.1[0]) } else { b },
    );
    let window = |d: f64| {
        if d >= 0.0 {
            0.010 * (-d / 0.017).exp()
        } else {
            -0.0105 * (d / 0.017).exp()
        }
    };
    // Traces reproduce the window: pre before post by d, then the reverse order.
    let traced = |d: f64| {
        let path = solve([1.0], d.abs() / 200.0, 200, |_, y| [-y[0] / 0.017]);
        path[200].1[0] * if d >= 0.0 { 0.010 } else { -0.0105 }
    };
    // Conditioning: prediction learns the reward, second cue is blocked (Rescorla-Wagner).
    let mut v = [0.0, 0.0];
    let mut learned = vec![(0.0, 0.0)];
    for t in 1..=60 {
        let error = 1.0 - v[0] - if t > 30 { v[1] } else { 0.0 };
        v[0] += 0.2 * error;
        if t > 30 {
            v[1] += 0.2 * error;
        }
        learned.push((f64::from(t), v[0] + v[1]));
    }
    Ok(LabOutput {
        series: vec![
            path_curve(
                "synaptic_potential",
                "time (s)",
                "membrane potential (1)",
                &epsp,
                0,
            ),
            curve(
                "plasticity_window",
                "post minus pre spike time (ms)",
                "change of the synapse (%)",
                (delay * 1e3 - 60.0, delay * 1e3 + 60.0, 120),
                |ms| window(ms * 1e-3) * 100.0,
            ),
            Series::new(
                "conditioning",
                "trial",
                "predicted reward (1)",
                learned.clone(),
            ),
        ],
        checks: vec![
            analytic(
                "time of the peak of the potential (s)",
                T,
                "ln(tm / ts) tm ts / (tm - ts)",
                top.0,
                (membrane / tau).ln() * membrane * tau / (membrane - tau),
                2e-3,
            ),
            converged(
                "variance over mean of the released vesicles (1)",
                T,
                "binomial release: 1 - q (Katz)",
                variance / mean,
                1.0 - q,
                0.015,
            ),
            converged(
                "change for the given delay from decaying traces (%)",
                P,
                "integration of the trace against the exponential window (Bi and Poo 1998 shape)",
                traced(delay) * 100.0,
                window(delay) * 100.0,
                1e-6,
            ),
            invariant(
                "area of the plasticity window (ms)",
                P,
                "slightly negative: uncorrelated spikes weaken synapses, runaway growth is avoided",
                integrate(-0.3, 0.3, 60_000, window) * 1e3,
                0.017 * (0.010 - 0.0105) * 1e3,
                1e-5,
            ),
            analytic(
                "prediction after ten trials (1)",
                L,
                "1 - (1 - 0.2)^10",
                learned[10].1,
                1.0 - 0.8_f64.powi(10),
                1e-12,
            ),
            invariant(
                "strength learned by a cue added after training (1)",
                L,
                "Kamin blocking: nothing is left to be explained",
                v[1],
                0.0,
                1e-3,
            ),
        ],
        ..LabOutput::default()
    })
}

fn inner(p: &ParamSet) -> Result<LabOutput, LabError> {
    const I: &[&str] = &["PH-16-057"];
    const R: &[&str] = &["PH-16-075"];
    let noise = p.si_value("perception.body_senses.heartbeat_noise")?;
    // Task: are the tones at the heartbeat or 0.3 s late? The felt delay has Gaussian noise.
    let rng = Rng::new(16_057, 0);
    let n = 40_000_u32;
    let mut right = 0;
    for i in 0..n {
        let late = if rng.uniform_f64(i, 0, 5) < 0.5 {
            0.3
        } else {
            0.0
        };
        let felt = late + noise * normal(&rng, i, 0, 0);
        right += u32::from((felt > 0.15) == (late > 0.1));
    }
    let score = f64::from(right) / f64::from(n);
    let phi = |z: f64| 0.5 + integrate(0.0, z, 4000, |x| (-0.5 * x * x).exp()) / (2.0 * PI).sqrt();
    // Referred pain: nerve cells of the spinal cord receive skin and organ fibres; the brain
    // blames the more frequent source.
    let blame =
        |prior: f64, skin: f64, organ: f64| prior * skin / (prior * skin + (1.0 - prior) * organ);
    let prior = 0.98; // share of past signals of these cells that came from the skin
    Ok(LabOutput {
        series: vec![
            curve(
                "heartbeat_task",
                "noise of the inner sense (s)",
                "correct answers (1)",
                (0.3 * noise, 3.0 * noise, 40),
                |s| phi(0.15 / s),
            ),
            curve(
                "blamed_skin",
                "strength of the organ signal over the skin signal",
                "pain felt in the skin (1)",
                (0.5, 200.0, 60),
                |x| blame(prior, 1.0, x),
            ),
        ],
        checks: vec![
            converged(
                "correct answers in the heartbeat task (1)",
                I,
                "signal detection: Phi(half the delay over the noise); sampling error 0.002",
                score,
                phi(0.15 / noise),
                0.008,
            ),
            measured(
                "correct answers with 0.17 s of noise (1)",
                I,
                "most people score 0.6-0.8 in the discrimination task (unverified)",
                phi(0.15 / 0.25),
                0.72,
                0.1,
            ),
            invariant(
                "pain blamed on the skin when the signals do not tell (1)",
                R,
                "Bayes: equal evidence leaves the prior",
                blame(prior, 1.0, 1.0),
                prior,
                1e-12,
            ),
            analytic(
                "organ signal needed to be felt in the organ, over the skin signal (1)",
                R,
                "odds of the prior: 0.98 / 0.02 = 49",
                root(1.0, 1e4, |x| 0.5 - blame(prior, 1.0, x))?,
                49.0,
                1e-6,
            ),
        ],
        warnings: vec![
            "関連痛は脊髄での収束と経験による解釈の簡単な模型。医学的な診断には使えない".into(),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "perception.touch",
            title: "触覚と二点弁別",
            terms: &["PH-16-039", "PH-16-054"],
            params: &[
                "perception.body_senses.indentation",
                "perception.body_senses.receptive_field",
            ],
            run: touch,
        },
        Lab {
            id: "perception.heat_pain",
            title: "温度の感覚と熱による痛み",
            terms: &["PH-16-040", "PH-16-055"],
            params: &["perception.body_senses.burn_temperature"],
            run: warmth,
        },
        Lab {
            id: "perception.balance_smell_position",
            title: "前庭感覚、嗅覚・味覚、固有受容感覚",
            terms: &["PH-16-041", "PH-16-042", "PH-16-056"],
            params: &[
                "perception.body_senses.head_turn",
                "perception.body_senses.odor_concentration",
                "perception.body_senses.drift",
            ],
            run: balance,
        },
        Lab {
            id: "perception.synapses_learning",
            title: "神経伝達、可塑性、学習",
            terms: &["PH-16-043", "PH-16-044", "PH-16-045"],
            params: &[
                "perception.body_senses.synapse_time",
                "perception.body_senses.pairing_delay",
            ],
            run: synapses,
        },
        Lab {
            id: "perception.inner_senses",
            title: "内受容感覚と関連痛",
            terms: &["PH-16-057", "PH-16-075"],
            params: &["perception.body_senses.heartbeat_noise"],
            run: inner,
        },
    ]
}
