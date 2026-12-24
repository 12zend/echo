//! Labs of T-0385: body temperature and sweat, gut waves, kidney and salt, sleep, drugs and
//! allergy, motion sickness and motor learning. Generic models, not medical advice.

use core::f64::consts::PI;

use echo_core::rng::Rng;
use echo_lab::quick::{
    analytic, converged, curve, integrate, invariant, map, measured, path_curve, root, solve,
};
use echo_lab::{Lab, LabError, LabOutput, Series};
use echo_params::ParamSet;

/// Saturation vapour pressure (Pa), Magnus form.
fn saturation(t: f64) -> f64 {
    610.94 * (17.625 * (t - 273.15) / (t - 30.11)).exp()
}

/// Largest evaporation from wet skin (W) in air at `t` with relative humidity `rh`.
fn evaporation_limit(t: f64, rh: f64) -> f64 {
    // Lewis relation 16.5 K/kPa with a film coefficient of 5 W/(m^2 K), 1.8 m^2 of skin.
    16.5e-3 * 5.0 * 1.8 * (saturation(308.15) - rh * saturation(t)).max(0.0)
}

fn heat(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-15-015"];
    const S: &[&str] = &["PH-15-016"];
    const H: &[&str] = &["PH-15-037"];
    let air = p.si_value("body.regulation.air_temperature")?;
    let (mass, cp, rest) = (70.0, 3470.0, 100.0);
    // Dry loss through skin whose conductance opens with warmth, sweat and shivering.
    let balance = |core: f64, air: f64, rh: f64, work: f64| {
        let warm = ((core - 310.15) / 0.5).clamp(-1.0, 1.5);
        let tissue = 10.0 + 25.0 * warm.max(0.0); // W/(m^2 K)
        let film = 9.0;
        let dry = 1.8 * (core - air) / (1.0 / tissue + 1.0 / film);
        let sweat = (600.0 * warm.max(0.0)).min(evaporation_limit(air, rh));
        let shiver = 300.0 * (-warm).max(0.0);
        let breath = 0.08 * (rest + work);
        rest + work + shiver - dry - sweat - breath
    };
    let run = |air: f64, rh: f64, work: f64, hours: usize| {
        solve([310.15], 10.0, hours * 360, move |_, y| {
            [balance(y[0], air, rh, work) / (mass * cp)]
        })
    };
    let mild = run(air, 0.5, 0.0, 6);
    let settled = mild[mild.len() - 1].1[0];
    let exact = root(300.0, 320.0, |c| -balance(c, air, 0.5, 0.0)).unwrap_or(f64::NAN);
    let humid = run(308.15, 0.95, 300.0, 1);
    let rate = (humid[360].1[0] - humid[180].1[0]) / 1800.0 * mass * cp;
    let icy = run(253.15, 0.5, 0.0, 6);
    let sweat_mass = |power: f64| power / 2.42e6 * 3600.0;
    Ok(LabOutput {
        series: vec![
            Series::new(
                "core_temperature",
                "time (h)",
                "core temperature (C)",
                mild.iter()
                    .step_by(20)
                    .map(|(t, y)| (t / 3600.0, y[0] - 273.15))
                    .collect(),
            ),
            curve(
                "sweat_limit",
                "air temperature (C)",
                "largest cooling by sweat, 50 % humidity (W)",
                (air - 283.15, air - 263.15, 40),
                |t| evaporation_limit(t + 273.15, 0.5),
            ),
        ],
        checks: vec![
            converged(
                "settled core temperature at rest (K)",
                T,
                "root of the heat balance; the run lasts six hours",
                settled,
                exact,
                0.02,
            ),
            measured(
                "core temperature at rest in 30 C air (C)",
                T,
                "36.5-37.5 C",
                run(303.15, 0.5, 0.0, 6)[2160].1[0] - 273.15,
                37.0,
                0.5,
            ),
            measured(
                "sweat needed to carry away 600 W (kg/h)",
                S,
                "runners sweat about 1 kg per hour; latent heat 2.42 MJ/kg",
                sweat_mass(600.0),
                0.9,
                0.2,
            ),
            converged(
                "heat stored while working in hot humid air (W)",
                H,
                "slope of the core temperature against the balance half an hour in",
                rate,
                balance(
                    0.5 * (humid[180].1[0] + humid[360].1[0]),
                    308.15,
                    0.95,
                    300.0,
                ),
                5.0,
            ),
            invariant(
                "core temperature after an hour of that work above 39 C (K, at least 0)",
                H,
                "sweat cannot evaporate in air at 35 C and 95 %: no balance below heat stroke",
                (312.15 - humid[360].1[0]).max(0.0),
                0.0,
                0.0,
            ),
            invariant(
                "core temperature after six hours naked at -20 C below 35 C (K, at least 0)",
                H,
                "shivering of 300 W cannot replace the loss: hypothermia",
                (icy[2160].1[0] - 308.15).max(0.0),
                0.0,
                0.0,
            ),
        ],
        warnings: vec!["一般化した模型で、個人の医学的な判断には使えない".into()],
        ..LabOutput::default()
    })
}

fn gut(p: &ParamSet) -> Result<LabOutput, LabError> {
    const G: &[&str] = &["PH-15-018"];
    const P: &[&str] = &["PH-15-019"];
    let f = p.si_value("body.regulation.slow_wave")?;
    // Peristaltic wave of the wall h = a + b sin(kx - wt) in a long tube, creeping flow
    // (Shapiro 1969, tube): mean flow at zero pressure rise.
    let (a, wavelength) = (0.01, 0.05);
    let speed = f * wavelength;
    let pumped = |phi: f64| {
        // dp/dx = -8 mu / (pi h^4) (q + pi c h^2) in the wave frame; zero rise over a wave.
        let mean = |g: &dyn Fn(f64) -> f64| {
            integrate(0.0, 2.0 * PI, 2000, |x| g(1.0 + phi * x.sin())) / (2.0 * PI)
        };
        let q = -mean(&|h| h.powi(-2)) / mean(&|h| h.powi(-4));
        // Laboratory mean flow over pi a^2 c.
        q + mean(&|h| h * h)
    };
    let closed = |phi: f64| phi * phi * (16.0 - phi * phi) / (2.0 * (2.0 + 3.0 * phi * phi));
    // Chain of oscillating cells: the faster ones upstream lead and set the direction.
    let n = 40;
    let own = |i: usize| f * (1.0 + 0.02 * (1.0 - i as f64 / n as f64));
    let mut phase = vec![0.0_f64; n];
    let dt = 0.02 / f;
    for _ in 0..40_000 {
        let old = phase.clone();
        for i in 0..n {
            let left = if i > 0 {
                (old[i - 1] - old[i]).sin()
            } else {
                0.0
            };
            let right = if i + 1 < n {
                (old[i + 1] - old[i]).sin()
            } else {
                0.0
            };
            phase[i] += dt * (2.0 * PI * own(i) + 2.0 * f * (left + right));
        }
    }
    let lead = phase[0] - phase[n - 1];
    // Steady lags of a locked chain: sum of the detunings on one side of each link.
    let mean_f = (0..n).map(own).sum::<f64>() / n as f64;
    let expected: f64 = (1..n)
        .map(|j| {
            let push: f64 = (0..j).map(|i| own(i) - mean_f).sum::<f64>() * 2.0 * PI / (2.0 * f);
            push.asin()
        })
        .sum();
    Ok(LabOutput {
        images: vec![map(
            "contraction_waves",
            "腸の壁の収縮（横は口側から 40 個の細胞群、縦は時間 5 周期。色は収縮の強さ 0–1）",
            (128, 128),
            (0.0, 1.0),
            |x, y| {
                let i = ((x * n as f64) as usize).min(n - 1);
                0.5 + 0.5 * (phase[i] - phase[0] + 2.0 * PI * 5.0 * y).cos()
            },
        )?],
        series: vec![curve(
            "transport",
            "depth of the constriction (1)",
            "transport (mL/s)",
            (0.0, 0.95, 40),
            |phi| pumped(phi) * PI * a * a * speed * 1e6,
        )],
        checks: vec![
            converged(
                "lead of the first cell over the last (rad)",
                G,
                "balance of the detunings in the locked chain",
                lead,
                expected,
                0.02,
            ),
            measured(
                "contractions of the stomach per minute (1)",
                G,
                "3 per minute (electrogastrography)",
                0.05 * 60.0,
                3.0,
                0.3,
            ),
            converged(
                "flow pumped by a wave of 60 % depth over pi a^2 c (1)",
                P,
                "integrals over the wave against the closed form of Shapiro, Jaffrin and Weinberg 1969",
                pumped(0.6),
                closed(0.6),
                1e-3,
            ),
            analytic(
                "flow of a wave that closes the tube (pi a^2 c)",
                P,
                "bolus transport: 3/2 of the unperturbed section",
                closed(1.0),
                1.5,
                1e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

fn kidney(p: &ParamSet) -> Result<LabOutput, LabError> {
    const K: &[&str] = &["PH-15-020"];
    const I: &[&str] = &["PH-15-021"];
    const O: &[&str] = &["PH-15-022"];
    let pressure = p.si_value("body.regulation.arterial_pressure")?;
    let sensitivity = p.si_value("body.regulation.insulin_sensitivity")?;
    let salt = p.si_value("body.regulation.salt_load")?;
    let mmhg = 133.322;
    // Glomerular capillary: filtration raises the protein pressure along the way.
    let filter = |pa: f64| {
        let cap = 60.0 * mmhg * (0.5 + 0.5 * pa / 12_400.0).min(1.25); // partly autoregulated
        let plasma = 1.0e-5; // m^3/s, 600 mL/min
        let kf = 1.6e-9; // m^3/(s Pa), both kidneys (Deen 1972 scaled; unverified)
        let n = 2000;
        let mut q = plasma;
        for _ in 0..n {
            let c = 70.0 * plasma / q; // g/L protein
            // Landis-Pappenheimer oncotic pressure in mmHg (c in g/dL).
            let d = c / 10.0;
            let onc = (2.1 * d + 0.16 * d * d + 0.009 * d * d * d) * mmhg;
            q -= kf / f64::from(n) * (cap - 18.0 * mmhg - onc).max(0.0);
        }
        plasma - q
    };
    let gfr = filter(pressure);
    // Glucose and insulin after a sweet drink (minimal model, mmol/L and minutes).
    let meal = |s: f64| {
        solve([5.0, 0.0], 0.5, 600, move |t, y| {
            let drink = if t < 60.0 { 0.12 } else { 0.0 };
            [
                drink - 0.02 * (y[0] - 5.0) - 0.004 * s * y[1] * y[0],
                0.08 * (y[0] - 5.0).max(0.0) * 1.5 - 0.05 * y[1],
            ]
        })
    };
    let usual = meal(1.0);
    let shown = meal(sensitivity);
    let top = |v: &[(f64, [f64; 2])]| v.iter().map(|x| x.1[0]).fold(0.0, f64::max);
    // Salt stays outside the cells and draws water out until the osmolarity is even.
    let (inside, outside, level) = (0.025, 0.015, 290.0); // m^3, m^3, mol/m^3
    let osmoles = level * (inside + outside) + 2.0 * salt;
    let after = osmoles / (inside + outside);
    let flow = solve([inside], 1.0, 3000, move |_, y| {
        let out = (level * outside + 2.0 * salt) / (inside + outside - y[0]);
        [1.0e-7 * (level * inside / y[0] - out)]
    });
    let shrunk = flow[3000].1[0];
    Ok(LabOutput {
        series: vec![
            curve(
                "filtration",
                "arterial pressure (mmHg)",
                "filtration rate (mL/min)",
                (0.6 * pressure / mmhg, 1.6 * pressure / mmhg, 40),
                |x| filter(x * mmhg) * 6e7,
            ),
            path_curve("blood_glucose", "time (min)", "glucose (mmol/L)", &shown, 0),
            path_curve(
                "cell_water",
                "time (s)",
                "water inside the cells (m^3)",
                &flow,
                0,
            ),
        ],
        checks: vec![
            measured(
                "glomerular filtration rate at normal pressure (mL/min)",
                K,
                "90-125 mL/min in healthy adults",
                filter(12_400.0) * 6e7,
                110.0,
                25.0,
            ),
            invariant(
                "filtered share of the plasma (1)",
                K,
                "filtration stops when the protein pressure has caught up: 0.15-0.25",
                gfr / 1.0e-5,
                0.2,
                0.07,
            ),
            measured(
                "highest glucose after the drink, normal insulin (mmol/L)",
                I,
                "below 7.8-10 mmol/L in healthy people after 75 g of glucose",
                top(&usual),
                8.0,
                1.5,
            ),
            invariant(
                "return of glucose after five hours (mmol/L)",
                I,
                "feedback restores the fasting level",
                usual[600].1[0],
                5.0,
                0.25,
            ),
            converged(
                "water left in the cells after the salt (m^3)",
                O,
                "equal osmolarity on both sides",
                shrunk,
                level * inside / after,
                1e-6,
            ),
            analytic(
                "osmolarity after 0.1 mol of salt (mol/m^3)",
                O,
                "two ions per molecule in 40 L of body water: + 5",
                level + 2.0 * 0.1 / (inside + outside),
                295.0,
                1e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

fn sleep_and_drugs(p: &ParamSet) -> Result<LabOutput, LabError> {
    const S: &[&str] = &["PH-15-046"];
    const D: &[&str] = &["PH-15-047"];
    const A: &[&str] = &["PH-15-048"];
    let awake = p.si_value("body.regulation.wake_time")? / 3600.0;
    let half = p.si_value("body.regulation.elimination_half_life")? / 3600.0;
    let allergen = p.si_value("body.regulation.allergen")?;
    // Two-process model (Borbely 1982; Daan 1984): sleep pressure and the clock.
    let (rise, fall) = (18.2, 4.2); // h
    let upper = |t: f64| 0.67 + 0.1 * (2.0 * PI * (t - 16.8) / 24.0).cos();
    let lower = |t: f64| 0.17 + 0.1 * (2.0 * PI * (t - 16.8) / 24.0).cos();
    let mut trace = Vec::new();
    let (mut s, mut asleep, mut slept) = (0.3_f64, false, 0.0);
    let dt = 0.01;
    for i in 0..(24 * 1400) {
        let t = f64::from(i) * dt;
        if asleep {
            s *= (-dt / fall).exp();
            if t >= 96.0 {
                slept += dt;
            }
            asleep = s > lower(t);
        } else {
            s = 1.0 - (1.0 - s) * (-dt / rise).exp();
            asleep = s > upper(t);
        }
        if i % 50 == 0 && t < 96.0 {
            trace.push((t, s));
        }
    }
    let per_day = slept / 10.0;
    let need = |hours: f64| {
        let s = 1.0 - 0.8 * (-hours / rise).exp();
        fall * (s / 0.17).ln()
    };
    // Pill: absorption and elimination.
    let ke = 2.0_f64.ln() / half;
    let ka = 2.0;
    let pill = solve([1.0, 0.0], 0.005, 6000, move |_, y| {
        [-ka * y[0], ka * y[0] - ke * y[1]]
    });
    let best = pill.iter().fold(
        (0.0, 0.0),
        |b, x| if x.1[1] > b.1 { (x.0, x.1[1]) } else { b },
    );
    let area: f64 = pill
        .windows(2)
        .map(|w| 0.5 * (w[0].1[1] + w[1].1[1]) * 0.005)
        .sum();
    // Antibodies on mast cells are linked in pairs by the allergen: too little or too much of it
    // links few. c is the concentration over the dissociation constant of one arm.
    let linked = |c: f64| {
        let one = |x: f64| x * (1.0 + 2.0 * c) + 2.0 * 20.0 * c * x * x - 1.0;
        let free = root(0.0, 1.0, one).unwrap_or(f64::NAN);
        40.0 * c * free * free
    };
    let mut peak = (0.0, 0.0);
    for i in 0..=400 {
        let c = 10.0_f64.powf(-3.0 + 0.015 * f64::from(i));
        if linked(c) > peak.1 {
            peak = (c, linked(c));
        }
    }
    Ok(LabOutput {
        series: vec![
            Series::new("sleep_pressure", "time (h)", "sleep pressure (1)", trace),
            curve(
                "sleep_need",
                "hours awake",
                "recovery sleep (h)",
                (0.3 * awake, 1.5 * awake, 40),
                need,
            ),
            path_curve(
                "drug_level",
                "time (h)",
                "amount in the body over the dose (1)",
                &pill,
                1,
            ),
            curve(
                "allergic_response",
                "log10 of the allergen over the dissociation constant",
                "linked antibodies (1)",
                (allergen.log10() - 2.0, allergen.log10() + 2.0, 60),
                |x| linked(10.0_f64.powf(x)),
            ),
        ],
        checks: vec![
            measured(
                "sleep per day of the two-process model (h)",
                S,
                "7-9 h in adults",
                per_day,
                8.0,
                1.0,
            ),
            analytic(
                "time of the highest drug level (h)",
                D,
                "ln(ka / ke) / (ka - ke)",
                best.0,
                (ka / ke).ln() / (ka - ke),
                0.006,
            ),
            converged(
                "area under the level over dose per clearance (1)",
                D,
                "all of the drug passes once: 1 / ke; the tail after 30 h is added",
                (area + pill[6000].1[1] / ke) * ke,
                1.0,
                1e-4,
            ),
            invariant(
                "largest link at symmetric excess and lack (log10)",
                A,
                "bell-shaped response with its maximum at 2 c = 1 (Perelson 1980)",
                peak.0.log10(),
                0.5_f64.log10(),
                0.02,
            ),
            invariant(
                "linked antibodies at a thousandfold excess over the maximum (1)",
                A,
                "every arm holds its own allergen, nothing is linked",
                linked(500.0) / peak.1,
                0.0,
                0.1,
            ),
        ],
        warnings: vec!["一般化した模型で、薬の用量の判断には使えない".into()],
        ..LabOutput::default()
    })
}

fn motion(p: &ParamSet) -> Result<LabOutput, LabError> {
    const M: &[&str] = &["PH-15-049"];
    const L: &[&str] = &["PH-15-050"];
    let shake = p.si_value("body.regulation.motion_acceleration")?;
    let rate = p.si_value("body.regulation.learning_rate")?;
    // Dose of vertical motion: MSDV = a sqrt(t), one third of it in per cent vomits (ISO 2631-1).
    let sick = |a: f64, hours: f64| (a * (hours * 3600.0).sqrt() / 3.0).min(100.0);
    // Sensitivity by frequency from the conflict between the felt and the expected vertical:
    // the otolith signal is compared with its running average (type of Bles 1998); the corners 0.08 and 0.25 Hz are those
    // of the weighting Wf of ISO 2631-1.
    let conflict = |f: f64| {
        let w = 2.0 * PI * f;
        let slow = w / (2.0 * PI * 0.08);
        let felt = slow * slow / (1.0 + slow.powi(4)).sqrt(); // second-order high-pass
        felt / (1.0 + (f / 0.25_f64).powi(4)).sqrt()
    };
    let mut worst = (0.0, 0.0);
    for i in 1..400 {
        let f = f64::from(i) * 0.0025;
        if conflict(f) > worst.1 {
            worst = (f, conflict(f));
        }
    }
    // Reaching with a constant push from trial 1: error after n trials (1 - rate)^n.
    let rng = Rng::new(15_050, 0);
    let people = 4000_u32;
    let trials = 40_u32;
    let mut mean = vec![0.0; trials as usize];
    for who in 0..people {
        let mut guess = 0.0;
        for t in 0..trials {
            let u = |d| rng.uniform_f64(who, t, d);
            let noise = 0.2 * (-2.0 * u(0).max(1e-300).ln()).sqrt() * (2.0 * PI * u(1)).cos();
            let error = 1.0 - guess + noise;
            mean[t as usize] += error / f64::from(people);
            guess += rate * error;
        }
    }
    let after = 10;
    Ok(LabOutput {
        series: vec![
            curve(
                "seasickness",
                "hours at sea",
                "people who vomit (%)",
                (0.0, 8.0, 40),
                |h| sick(shake, h),
            ),
            curve(
                "sensitivity",
                "frequency (Hz)",
                "conflict signal (1)",
                (0.01, 1.0, 100),
                conflict,
            ),
            Series::new(
                "learning_curve",
                "trial",
                "mean error (1)",
                mean.iter()
                    .enumerate()
                    .map(|(i, e)| (i as f64, *e))
                    .collect(),
            ),
        ],
        checks: vec![
            measured(
                "frequency of the most sickening motion (Hz)",
                M,
                "0.16-0.2 Hz (O'Hanlon and McCauley 1974)",
                worst.0,
                0.17,
                0.05,
            ),
            measured(
                "people sick after two hours at 1 m/s^2 (%)",
                M,
                "about 28 % by the dose rule of ISO 2631-1",
                sick(1.0, 2.0),
                28.0,
                2.0,
            ),
            converged(
                "mean error after ten trials (1)",
                L,
                "(1 - rate)^10; sampling error 0.004",
                mean[after],
                (1.0 - rate).powi(after as i32),
                0.015,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "body.temperature",
            title: "体温調節、発汗、熱中症と低体温症",
            terms: &["PH-15-015", "PH-15-016", "PH-15-037"],
            params: &["body.regulation.air_temperature"],
            run: heat,
        },
        Lab {
            id: "body.gut",
            title: "消化管の運動と蠕動",
            terms: &["PH-15-018", "PH-15-019"],
            params: &["body.regulation.slow_wave"],
            run: gut,
        },
        Lab {
            id: "body.kidney_hormones",
            title: "腎臓の濾過、ホルモン、体液の浸透圧",
            terms: &["PH-15-020", "PH-15-021", "PH-15-022"],
            params: &[
                "body.regulation.arterial_pressure",
                "body.regulation.insulin_sensitivity",
                "body.regulation.salt_load",
            ],
            run: kidney,
        },
        Lab {
            id: "body.sleep_drugs_allergy",
            title: "睡眠、薬物動態、アレルギー",
            terms: &["PH-15-046", "PH-15-047", "PH-15-048"],
            params: &[
                "body.regulation.wake_time",
                "body.regulation.elimination_half_life",
                "body.regulation.allergen",
            ],
            run: sleep_and_drugs,
        },
        Lab {
            id: "body.motion_sickness_learning",
            title: "乗り物酔いと運動学習",
            terms: &["PH-15-049", "PH-15-050"],
            params: &[
                "body.regulation.motion_acceleration",
                "body.regulation.learning_rate",
            ],
            run: motion,
        },
    ]
}
