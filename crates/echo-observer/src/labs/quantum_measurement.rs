//! Labs of T-0401: what a measurement does to the measured thing, from a thermometer in a cup to
//! a qubit.

use core::f64::consts::{LN_2, PI};

use echo_core::rng::Rng;
use echo_lab::quick::{
    analytic, converged, curve, integrate, invariant, log_slope, measured, path_curve, root, solve,
};
use echo_lab::{Lab, LabError, LabOutput, Series};
use echo_params::ParamSet;

const H: f64 = 6.626_070_15e-34;
const HBAR: f64 = H / (2.0 * PI);
const C: f64 = 299_792_458.0;
const KB: f64 = 1.380_649e-23;

/// Complex number.
type Z = (f64, f64);

fn mul(a: Z, b: Z) -> Z {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

fn norm2(a: Z) -> f64 {
    a.0 * a.0 + a.1 * a.1
}

fn disturbance(p: &ParamSet) -> Result<LabOutput, LabError> {
    const M: &[&str] = &["PH-20-001"];
    const D: &[&str] = &["PH-20-022"];
    let light = p.si_value("observer.quantum_measurement.probe_irradiance")?;
    let probe = p.si_value("observer.quantum_measurement.probe_heat_capacity")?;
    // A photon bounces straight back from an electron at rest: energy and momentum are conserved.
    let mass = 9.109_383_701_5e-31;
    let recoil = |lambda: f64| -> Result<f64, LabError> {
        let e = H * C / lambda;
        let rest = mass * C * C;
        root(1.0, 1.0 + 1e4 * e / rest, |r| {
            let e2 = e / r;
            let pc = e + e2;
            pc * pc / (((pc * pc + rest * rest).sqrt()) + rest) - (e - e2)
        })
        .map(|r| lambda * (r - 1.0))
    };
    let shift = recoil(7.1e-11)?;
    // A 1 cm^2, 10 mg mirror and a black plate in the light for a minute (no friction).
    let area = 1e-4;
    let push = |reflect: f64| light * area * (1.0 + reflect) / C;
    let path = solve([0.0, 0.0], 0.1, 600, move |_, y| [y[1], push(1.0) / 1e-5]);
    // Thermometer at 20 C put in 50 mL of water at 60 C.
    let cup = 209.0;
    let mix = move |probe: f64| {
        solve([60.0, 20.0], 0.02 * probe.min(5.0), 6000, move |_, y| {
            let q = (y[0] - y[1]) / 5.0;
            [-q / cup, q / probe]
        })
    };
    let bath = mix(probe);
    let last = bath[bath.len() - 1].1;
    let error = |probe: f64| 40.0 * probe / (cup + probe);
    Ok(LabOutput {
        series: vec![
            path_curve(
                "mirror_speed",
                "time (s)",
                "speed of the lit mirror (m/s)",
                &path,
                1,
            ),
            path_curve("cup", "time (s)", "water (C)", &bath, 0),
            path_curve("thermometer", "time (s)", "thermometer (C)", &bath, 1),
            curve(
                "reading_error",
                "heat capacity of the thermometer (J/K)",
                "reading below the undisturbed water (K)",
                (0.1, 40.0, 40),
                error,
            ),
        ],
        checks: vec![
            analytic(
                "wavelength shift of light turned back by an electron (m)",
                M,
                "Compton: 2 h / (m c), the light loses what the electron gains",
                shift,
                2.0 * H / (mass * C),
                1e-6,
            ),
            measured(
                "pressure of sunlight on a black surface (uPa)",
                M,
                "4.5 uPa at 1 AU (Lebedew 1901; Nichols and Hull 1903 confirmed P/c)",
                1361.0 / C * 1e6,
                4.54,
                0.05,
            ),
            analytic(
                "momentum of the mirror after a minute over the light energy times 2/c (1)",
                M,
                "reflected light gives twice its momentum",
                path[600].1[1] * 1e-5 / (2.0 * light * area * 60.0 / C),
                1.0,
                1e-9,
            ),
            converged(
                "final reading (C)",
                D,
                "both bodies end at the mean weighted by the heat capacities",
                last[1],
                (cup * 60.0 + probe * 20.0) / (cup + probe),
                0.02,
            ),
            invariant(
                "heat lost by the water minus heat gained by the thermometer (J)",
                D,
                "energy conservation",
                cup * (60.0 - last[0]) - probe * (last[1] - 20.0),
                0.0,
                1e-8,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Rotation of a qubit about x by the angle `a`, by integrating the Schroedinger equation.
fn rotate(state: [Z; 2], a: f64) -> [Z; 2] {
    let y0 = [state[0].0, state[0].1, state[1].0, state[1].1];
    // i d psi / dt = (a / 2) sigma_x psi.
    let y = solve(y0, 1.0 / 40.0, 40, move |_, y| {
        let h = 0.5 * a;
        [h * y[3], -h * y[2], h * y[1], -h * y[0]]
    })[40]
        .1;
    [(y[0], y[1]), (y[2], y[3])]
}

fn qubit(p: &ParamSet) -> Result<LabOutput, LabError> {
    const B: &[&str] = &["PH-20-005"];
    const Q: &[&str] = &["PH-20-018"];
    const N: &[&str] = &["PH-20-019"];
    let theta = p.si_value("observer.quantum_measurement.state_angle")?;
    let drive = p.si_value("observer.quantum_measurement.drive_angle")?;
    let rng = Rng::new(20_005, 0);
    let shots = 200_000_u32;
    let state = [(0.5 * theta).cos(), (0.5 * theta).sin()];
    let ups = (0..shots)
        .filter(|i| rng.uniform_f64(*i, 0, 0) < state[0] * state[0])
        .count();
    let seen = ups as f64 / f64::from(shots);
    // Measure twice; between the two the state precesses about z (commutes) or x (does not).
    let again = |a: f64| norm2(rotate([(1.0, 0.0), (0.0, 0.0)], a)[0]);
    let precess = |a: f64| {
        let turn = |s: f64| ((s * 0.5 * a).cos(), (s * 0.5 * a).sin());
        norm2(mul((1.0, 0.0), turn(-1.0)))
    };
    // N looks during the drive; the chance to be found in the first state every time.
    let kept = |n: u32| again(drive / f64::from(n)).powi(n as i32);
    // The same by single runs with random outcomes, state changes included.
    let runs = 20_000_u32;
    let stay = again(drive / 8.0);
    let flips = (0..runs)
        .filter(|r| {
            let mut up = true;
            for k in 0..8 {
                let same = rng.uniform_f64(*r, k, 1) < stay;
                up = up == same;
            }
            up
        })
        .count() as f64
        / f64::from(runs);
    let averaged = 0.5 * (1.0 + (drive / 8.0).cos().powi(8));
    Ok(LabOutput {
        series: vec![
            curve(
                "born_rule",
                "angle of the state (rad)",
                "share of the result 'up' (1)",
                (0.0, PI, 40),
                |a| {
                    let q = (0.5 * a).cos().powi(2);
                    (0..2000).filter(|i| rng.uniform_f64(*i, 1, 2) < q).count() as f64 / 2000.0
                },
            ),
            Series::new(
                "watched_qubit",
                "number of looks",
                "chance of never being found changed (1)",
                (1..=64).map(|n| (f64::from(n), kept(n))).collect(),
            ),
            Series::new("running_share", "shot", "share of 'up' so far (1)", {
                let mut up = 0.0;
                (0..500)
                    .map(|i| {
                        up += f64::from(u8::from(rng.uniform_f64(i, 0, 0) < state[0] * state[0]));
                        (f64::from(i + 1), up / f64::from(i + 1))
                    })
                    .collect()
            }),
        ],
        checks: vec![
            converged(
                "share of the result 'up' (1)",
                B,
                "Born rule cos^2(theta / 2); sampling error 0.0011",
                seen,
                0.5 * (1.0 + theta.cos()),
                5e-3,
            ),
            invariant(
                "norm after the turn (1)",
                B,
                "unitary evolution between the measurements",
                {
                    let s = rotate([(state[0], 0.0), (0.0, state[1])], drive);
                    norm2(s[0]) + norm2(s[1])
                },
                1.0,
                1e-6,
            ),
            invariant(
                "chance of the same result when the measured quantity is conserved (1)",
                Q,
                "non-demolition: the measured quantity commutes with the evolution",
                precess(drive),
                1.0,
                1e-14,
            ),
            converged(
                "chance of the same result when it is not conserved (1)",
                Q,
                "(1 + cos a) / 2",
                again(drive),
                0.5 * (1.0 + drive.cos()),
                1e-6,
            ),
            converged(
                "chance to stay for 32 looks (1)",
                N,
                "cos^2(a / 2 N)^N (Misra and Sudarshan 1977)",
                kept(32),
                (0.5 * drive / 32.0).cos().powi(64),
                1e-6,
            ),
            converged(
                "found in the first state at the end of eight looks (1)",
                N,
                "(1 + cos(a / 8)^8) / 2 against single random histories",
                flips,
                averaged,
                0.015,
            ),
        ],
        warnings: vec!["測定の規則（Born 則と射影）だけを使い、その解釈には立ち入らない".into()],
        ..LabOutput::default()
    })
}

/// Teleportation of `psi` with the Pauli error `error` on the shared pair. Returns, for the four
/// results of the Bell measurement, the chance and the overlap with the sent state.
fn teleport(psi: [Z; 2], error: usize) -> [(f64, f64); 4] {
    let r = core::f64::consts::FRAC_1_SQRT_2;
    let pauli = |k: usize, s: [Z; 2]| -> [Z; 2] {
        match k {
            0 => s,
            1 => [s[1], s[0]],
            2 => [s[0], (-s[1].0, -s[1].1)],
            _ => [(-s[1].0, -s[1].1), s[0]],
        }
    };
    // state[q][a][b]: sent qubit, sender's half, receiver's half.
    let mut state = [[[(0.0, 0.0); 2]; 2]; 2];
    for q in 0..2 {
        for a in 0..2 {
            let mut half = [(0.0, 0.0); 2];
            half[a] = (r, 0.0);
            let half = pauli(error, half);
            for b in 0..2 {
                state[q][a][b] = mul(psi[q], half[b]);
            }
        }
    }
    // Bell states |00>+|11>, |01>+|10>, |00>-|11>, |01>-|10>, corrected by 1, X, Z, XZ.
    core::array::from_fn(|k| {
        let (flip, sign) = (k % 2, if k < 2 { 1.0 } else { -1.0 });
        let out: [Z; 2] = core::array::from_fn(|b| {
            let (u, v) = (state[0][flip][b], state[1][1 - flip][b]);
            (r * (u.0 + sign * v.0), r * (u.1 + sign * v.1))
        });
        let fixed = match k {
            0 => out,
            1 => pauli(1, out),
            2 => pauli(2, out),
            _ => pauli(2, pauli(1, out)),
        };
        let chance = norm2(fixed[0]) + norm2(fixed[1]);
        let conj = |z: Z| (z.0, -z.1);
        let (x, y) = (mul(conj(psi[0]), fixed[0]), mul(conj(psi[1]), fixed[1]));
        (chance, norm2((x.0 + y.0, x.1 + y.1)) / chance)
    })
}

fn teleportation(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-20-020"];
    let pair = p.si_value("observer.quantum_measurement.bell_fidelity")?;
    let sent = |theta: f64, phi: f64| -> [Z; 2] {
        let (c, s) = ((0.5 * theta).cos(), (0.5 * theta).sin());
        [(c, 0.0), (s * phi.cos(), s * phi.sin())]
    };
    // Six states along the axes average exactly like the whole sphere.
    let six = [
        sent(0.0, 0.0),
        sent(PI, 0.0),
        sent(0.5 * PI, 0.0),
        sent(0.5 * PI, PI),
        sent(0.5 * PI, 0.5 * PI),
        sent(0.5 * PI, 1.5 * PI),
    ];
    let mean = |f: f64| {
        six.iter()
            .map(|psi| {
                (0..4)
                    .map(|e| {
                        let w = if e == 0 { f } else { (1.0 - f) / 3.0 };
                        w * teleport(*psi, e).iter().map(|r| r.0 * r.1).sum::<f64>()
                    })
                    .sum::<f64>()
            })
            .sum::<f64>()
            / 6.0
    };
    let any = teleport(sent(1.1, 0.7), 0);
    let worst = any.iter().map(|r| (r.1 - 1.0).abs()).fold(0.0, f64::max);
    let uneven = any.iter().map(|r| (r.0 - 0.25).abs()).fold(0.0, f64::max);
    Ok(LabOutput {
        series: vec![curve(
            "arrival_fidelity",
            "fidelity of the shared pair (1)",
            "fidelity of the arrived state (1)",
            (0.25, pair, 30),
            mean,
        )],
        checks: vec![
            invariant(
                "largest error over the four measurement results (1)",
                T,
                "ideal protocol (Bennett et al. 1993)",
                worst,
                0.0,
                1e-12,
            ),
            invariant(
                "largest deviation of the four chances from 1/4 (1)",
                T,
                "the two classical bits tell nothing about the state",
                uneven,
                0.0,
                1e-12,
            ),
            analytic(
                "fidelity with the given pair (1)",
                T,
                "(2 F + 1) / 3 (Horodecki et al. 1999)",
                mean(pair),
                (2.0 * pair + 1.0) / 3.0,
                1e-12,
            ),
            invariant(
                "fidelity with an unentangled pair, F = 1/2 (1)",
                T,
                "2/3, the best possible without entanglement",
                mean(0.5),
                2.0 / 3.0,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

fn limit(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-20-017"];
    let photons = p.si_value("observer.quantum_measurement.photon_number")?;
    // Interferometer at half fringe: every photon chooses one of two exits.
    let rng = Rng::new(20_017, 0);
    let spread = |n: u32, stream: u32| {
        let runs = 1200_u32;
        let phi = 0.5 * PI;
        let mut sum = 0.0;
        for r in 0..runs {
            let k = (0..n)
                .filter(|i| rng.uniform_f64(*i, r, stream) < 0.5 * (1.0 + phi.cos()))
                .count() as f64;
            let guess = (2.0 * k / f64::from(n) - 1.0).clamp(-1.0, 1.0).acos();
            sum += (guess - phi).powi(2);
        }
        (sum / f64::from(runs)).sqrt()
    };
    // Position of a free 40 kg mirror over 10 ms: counting error against radiation kicks.
    let (mass, time, k) = (40.0, 0.01, 2.0 * PI / 1.064e-6);
    let error = |n: f64| {
        let counting = 1.0 / (2.0 * k * n.sqrt());
        let kick = 2.0 * HBAR * k * n.sqrt() * time / mass;
        f64::hypot(counting, kick)
    };
    let best = (0..4000)
        .map(|i| error(10.0_f64.powf(15.0 + 0.0025 * f64::from(i))))
        .fold(f64::INFINITY, f64::min);
    Ok(LabOutput {
        series: vec![
            curve(
                "phase_error",
                "log10 of the photon number",
                "log10 of the phase error (rad)",
                (photons.log10() - 1.0, photons.log10() + 1.0, 20),
                |e| -0.5 * e,
            ),
            curve(
                "mirror_position",
                "log10 of the photon number",
                "log10 of the position error (m)",
                (16.0, 24.0, 60),
                |e| error(10.0_f64.powf(e)).log10(),
            ),
        ],
        checks: vec![
            converged(
                "phase error with 400 photons (rad)",
                T,
                "1 / sqrt N; the scatter is known to 2 %",
                spread(400, 0),
                0.05,
                3.5e-3,
            ),
            converged(
                "power of the photon number in the error (1)",
                T,
                "independent photons",
                log_slope(&[(100.0, spread(100, 1)), (1600.0, spread(1600, 2))]),
                -0.5,
                0.03,
            ),
            analytic(
                "best position error of a free mirror (m)",
                T,
                "sqrt(2 * hbar t / 2 m * 2) = sqrt(2 hbar t / m) for straight reflection with these definitions",
                best,
                (2.0 * HBAR * time / mass).sqrt(),
                1e-4,
            ),
        ],
        ..LabOutput::default()
    })
}

fn heat(p: &ParamSet) -> Result<LabOutput, LabError> {
    const D: &[&str] = &["PH-20-009"];
    const L: &[&str] = &["PH-20-010"];
    let r = p.si_value("observer.quantum_measurement.resistance")?;
    let duration = p.si_value("observer.quantum_measurement.erasure_time")?;
    // A charged capacitor (1 uF, 5 V) discharges through the resistor.
    let cap = 1e-6;
    let tau = r * cap;
    let decay = solve([5.0, 0.0], tau / 200.0, 3000, move |_, y| {
        [-y[0] / tau, y[0] * y[0] / r]
    });
    // Its voltage never rests: thermal noise of the resistor keeps kT/2 on the capacitor.
    let rng = Rng::new(20_009, 0);
    let (mut v, mut sum, n) = (0.0_f64, 0.0, 400_000_u32);
    let step = 0.05_f64;
    for i in 0..n {
        let (a, b) = (
            rng.uniform_f64(i, 0, 0).max(1e-300),
            rng.uniform_f64(i, 0, 1),
        );
        let g = (-2.0 * a.ln()).sqrt() * (2.0 * PI * b).cos();
        // Units of sqrt(kT/C); drag -v and a kick of strength sqrt(2) balance.
        v += -v * step + (2.0 * step).sqrt() * g;
        sum += v * v;
    }
    let noise = sum / f64::from(n) * (1.0 - 0.5 * step);
    // Erasing a bit: the energy of one of two states is raised to 20 kT, hopping keeps mixing.
    let erase = |time: f64| {
        let top = 20.0;
        let n = 20_000;
        let h = 1.0 / f64::from(n);
        let (mut up, mut work) = (0.5_f64, 0.0);
        for i in 0..n {
            let e = top * (f64::from(i) + 0.5) * h;
            let rest = 1.0 / (1.0 + e.exp());
            let next = rest + (up - rest) * (-time * h).exp();
            work += 0.5 * (up + next) * top * h;
            up = next;
        }
        work
    };
    Ok(LabOutput {
        series: vec![
            path_curve("discharge", "time (s)", "voltage (V)", &decay, 0),
            path_curve(
                "heat_released",
                "time (s)",
                "heat in the resistor (J)",
                &decay,
                1,
            ),
            curve(
                "cost_of_erasing",
                "log10 of the duration over the relaxation time",
                "work per bit (kT)",
                (duration.log10() - 1.0, duration.log10() + 1.0, 30),
                |e| erase(10.0_f64.powf(e)),
            ),
        ],
        checks: vec![
            analytic(
                "heat from the discharge (J)",
                D,
                "all of C V^2 / 2",
                decay[3000].1[1],
                0.5 * cap * 25.0,
                1e-6,
            ),
            converged(
                "mean square noise voltage over kT/C (1)",
                D,
                "fluctuation and dissipation balance: equipartition",
                noise,
                1.0,
                0.03,
            ),
            converged(
                "work to erase a bit very slowly (kT)",
                L,
                "ln 2 (Landauer 1961); experiments approach it (Berut et al. 2012)",
                erase(1e5),
                LN_2,
                1e-3,
            ),
            invariant(
                "excess work times the duration, long over longer (1)",
                L,
                "the excess falls as the inverse of the duration",
                (erase(4000.0) - LN_2) * 4000.0 / ((erase(8000.0) - LN_2) * 8000.0),
                1.0,
                0.02,
            ),
            analytic(
                "Landauer limit at 300 K (J)",
                L,
                "integral of kT dV / V over a halving of the volume",
                KB * 300.0 * integrate(0.5, 1.0, 10_000, |v| 1.0 / v),
                2.871e-21,
                2e-4,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "observer.disturbance",
            title: "測定が対象を変える（光の圧力と温度計）",
            terms: &["PH-20-001", "PH-20-022"],
            params: &[
                "observer.quantum_measurement.probe_irradiance",
                "observer.quantum_measurement.probe_heat_capacity",
            ],
            run: disturbance,
        },
        Lab {
            id: "observer.qubit",
            title: "量子測定、非破壊測定、ゼノン効果",
            terms: &["PH-20-005", "PH-20-018", "PH-20-019"],
            params: &[
                "observer.quantum_measurement.state_angle",
                "observer.quantum_measurement.drive_angle",
            ],
            run: qubit,
        },
        Lab {
            id: "observer.teleportation",
            title: "量子テレポーテーション",
            terms: &["PH-20-020"],
            params: &["observer.quantum_measurement.bell_fidelity"],
            run: teleportation,
        },
        Lab {
            id: "observer.quantum_limit",
            title: "標準量子限界",
            terms: &["PH-20-017"],
            params: &["observer.quantum_measurement.photon_number"],
            run: limit,
        },
        Lab {
            id: "observer.dissipation",
            title: "散逸とランダウアー原理",
            terms: &["PH-20-009", "PH-20-010"],
            params: &[
                "observer.quantum_measurement.resistance",
                "observer.quantum_measurement.erasure_time",
            ],
            run: heat,
        },
    ]
}
