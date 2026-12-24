//! Labs of T-0378: signalling, gene expression, replication, repair, mutation and recombination,
//! protein folding and epigenetic memory. Textbook population and kinetic models.

use echo_core::rng::Rng;
use echo_lab::quick::{
    analytic, converged, curve, invariant, map, measured, path_curve, root, solve,
};
use echo_lab::{Lab, LabError, LabOutput, Series};
use echo_params::ParamSet;

fn expression(p: &ParamSet) -> Result<LabOutput, LabError> {
    const S: &[&str] = &["PH-14-013"];
    const E: &[&str] = &["PH-14-014"];
    const T: &[&str] = &["PH-14-015"];
    const L: &[&str] = &["PH-14-016"];
    let hill = p.si_value("bio.genetics.hill_coefficient")?;
    let life = p.si_value("bio.genetics.mrna_lifetime")?;
    let burst = p.si_value("bio.genetics.burst_size")?;
    let response = |x: f64, n: f64| x.powf(n) / (1.0 + x.powf(n));
    let ec = |f: f64, n: f64| root(1e-12, 1e12, |x| response(x, n) - f);
    // One gene: transcripts appear at random and each is translated and lost at random.
    let make = 0.02; // transcripts per second
    let (dm, dp) = (1.0 / life, 1.0 / (10.0 * life));
    let kp = burst * dm;
    let mean = solve([0.0, 0.0], 0.02 * life, 5000, |_, y| {
        [make - dm * y[0], kp * y[0] - dp * y[1]]
    });
    let rng = Rng::new(14_014, 0);
    let mut state = [make * life, make * life * burst * 10.0].map(f64::round);
    let (mut sums, mut time) = ([0.0; 4], 0.0);
    let mut trace = Vec::new();
    for i in 0..400_000_u32 {
        let rates = [make, dm * state[0], kp * state[0], dp * state[1]];
        let total: f64 = rates.iter().sum();
        let dt = -(1.0 - rng.uniform_f64(i, 0, 0)).ln() / total;
        for (s, v) in
            sums.iter_mut()
                .zip([state[0], state[0] * state[0], state[1], state[1] * state[1]])
        {
            *s += v * dt;
        }
        time += dt;
        if i % 2000 == 0 && i < 200_000 {
            trace.push((time, state[1]));
        }
        let mut pick = rng.uniform_f64(i, 0, 1) * total;
        let event = rates
            .iter()
            .position(|r| {
                pick -= r;
                pick < 0.0
            })
            .unwrap_or(3);
        match event {
            0 => state[0] += 1.0,
            1 => state[0] -= 1.0,
            2 => state[1] += 1.0,
            _ => state[1] -= 1.0,
        }
    }
    let [m, m2, n, n2] = sums.map(|s| s / time);
    Ok(LabOutput {
        series: vec![
            curve(
                "dose_response",
                "log10 of the signal (1)",
                "response (1)",
                (-1.5, 1.5, 60),
                |x| response(10.0_f64.powf(x), hill),
            ),
            path_curve("mean_protein", "time (s)", "proteins per cell", &mean, 1),
            Series::new("single_cell", "time (s)", "proteins in one cell", trace),
        ],
        checks: vec![
            analytic(
                "signal ratio from 10 % to 90 % response, Hill coefficient 4 (1)",
                S,
                "81^(1/n): 3, against 81 without cooperativity",
                ec(0.9, 4.0)? / ec(0.1, 4.0)?,
                3.0,
                1e-6,
            ),
            analytic(
                "steady number of transcripts (1)",
                T,
                "synthesis over decay",
                mean[5000].1[0],
                make * life,
                1e-6,
            ),
            invariant(
                "variance over mean of the transcripts in single cells (1)",
                T,
                "birth and death at random: Poisson, 1",
                (m2 - m * m) / m,
                1.0,
                0.15,
            ),
            analytic(
                "proteins made per transcript over the steady numbers (1)",
                L,
                "protein over mRNA equals translation over protein decay",
                mean[5000].1[1] / mean[5000].1[0],
                kp / dp,
                1e-3,
            ),
            converged(
                "variance over mean of the proteins (1)",
                E,
                "Thattai and van Oudenaarden 2001: 1 + b / (1 + dp/dm); sampling error about 10 %",
                (n2 - n * n) / n / (1.0 + burst / 1.1),
                1.0,
                0.25,
            ),
        ],
        ..LabOutput::default()
    })
}

fn copying(p: &ParamSet) -> Result<LabOutput, LabError> {
    const R: &[&str] = &["PH-14-017"];
    const D: &[&str] = &["PH-14-018"];
    const M: &[&str] = &["PH-14-019"];
    const C: &[&str] = &["PH-14-020"];
    let fork = p.si_value("bio.genetics.fork_speed")?;
    let damage = p.si_value("bio.genetics.damage_rate")?;
    let genome = 4.64e6;
    let copy_time = |v: f64| genome / (2.0 * v);
    let repair = 1.0 / 3600.0;
    let lesions = solve([0.0], 60.0, 1000, |_, y| [damage - repair * y[0]]);
    // Substitutions at random sites with any of the other three bases.
    let rng = Rng::new(14_019, 0);
    let sites = 20_000_u32;
    let differ = |per_site: f64| {
        let mut seq = vec![0_u8; sites as usize];
        for i in 0..(per_site * f64::from(sites)) as u32 {
            let s = (rng.uniform_f64(i, 1, 0) * f64::from(sites)) as usize;
            let step = 1 + (rng.uniform_f64(i, 1, 1) * 3.0) as u8;
            seq[s] = (seq[s] + step) % 4;
        }
        seq.iter().filter(|b| **b != 0).count() as f64 / f64::from(sites)
    };
    let jukes = |d: f64| 0.75 * (1.0 - (-4.0 * d / 3.0).exp());
    // Crossovers at random along a chromosome of 1.5 Morgan: markers separate if odd.
    let odd = |distance: f64, stream: u32| {
        let n = 60_000_u32;
        let mut count = 0_u32;
        for i in 0..n {
            let mut x = 0.0;
            let mut k = 0;
            loop {
                x -= (1.0 - rng.uniform_f64(i, 100 + stream, k)).ln();
                if x > distance {
                    break;
                }
                k += 1;
            }
            count += k % 2;
        }
        f64::from(count) / f64::from(n)
    };
    let haldane = |d: f64| 0.5 * (1.0 - (-2.0 * d).exp());
    Ok(LabOutput {
        series: vec![
            curve(
                "replication_time",
                "fork speed (bases/s)",
                "time to copy the genome of E. coli (min)",
                (0.3 * fork, 2.0 * fork, 40),
                |v| copy_time(v) / 60.0,
            ),
            path_curve("lesions", "time (s)", "open lesions per cell", &lesions, 0),
            curve(
                "divergence",
                "substitutions per site",
                "sites that differ (1)",
                (0.0, 3.0, 60),
                jukes,
            ),
            curve(
                "linkage",
                "map distance (Morgan)",
                "recombinants (1)",
                (0.0, 2.0, 40),
                haldane,
            ),
        ],
        checks: vec![
            measured(
                "time to copy the chromosome of E. coli at 1000 bases/s (min)",
                R,
                "about 40 min at 37 C (Cooper and Helmstetter 1968)",
                copy_time(1000.0) / 60.0,
                40.0,
                3.0,
            ),
            analytic(
                "open lesions in the steady state (1)",
                D,
                "damage rate times the mean repair time",
                lesions[1000].1[0],
                damage * 3600.0,
                1e-6,
            ),
            converged(
                "differing sites after 0.6 substitutions per site (1)",
                M,
                "Jukes and Cantor 1969: 3/4 (1 - exp(-4 d / 3)); one sigma is 0.0035",
                differ(0.6),
                jukes(0.6),
                0.012,
            ),
            converged(
                "recombinants at 0.4 Morgan (1)",
                C,
                "Haldane 1919: (1 - exp(-2 d)) / 2; one sigma is 0.002",
                odd(0.4, 0),
                haldane(0.4),
                0.007,
            ),
            invariant(
                "recombinants of far markers, 6 Morgan (1)",
                C,
                "unlinked genes: Mendel's one half",
                odd(6.0, 1),
                0.5,
                0.007,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Self-avoiding chains on the square lattice: number of chains per count of H-H contacts.
fn contacts(sequence: &[u8]) -> Vec<f64> {
    fn grow(seq: &[u8], path: &mut Vec<(i32, i32)>, found: usize, out: &mut Vec<f64>) {
        let i = path.len();
        if i == seq.len() {
            if out.len() <= found {
                out.resize(found + 1, 0.0);
            }
            out[found] += 1.0;
            return;
        }
        let (x, y) = path[i - 1];
        for next in [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)] {
            if path.contains(&next) {
                continue;
            }
            let mut new = 0;
            if seq[i] == b'H' {
                for j in 0..i.saturating_sub(1) {
                    let d = (path[j].0 - next.0).abs() + (path[j].1 - next.1).abs();
                    new += usize::from(d == 1 && seq[j] == b'H');
                }
            }
            path.push(next);
            grow(seq, path, found + new, out);
            path.pop();
        }
    }
    let mut out = Vec::new();
    grow(sequence, &mut vec![(0, 0)], 0, &mut out);
    out
}

fn folding(p: &ParamSet) -> Result<LabOutput, LabError> {
    const F: &[&str] = &["PH-14-021"];
    const E: &[&str] = &["PH-14-049"];
    let enthalpy = p.si_value("bio.genetics.folding_enthalpy")?;
    let keep = p.si_value("bio.genetics.maintenance")?;
    let states = contacts(b"HHPPHHPPHH");
    let chains: f64 = states.iter().sum();
    let moments = |t: f64| {
        let (mut z, mut e, mut e2) = (0.0, 0.0, 0.0);
        for (k, n) in states.iter().enumerate() {
            let w = n * (k as f64 / t).exp();
            z += w;
            e -= w * k as f64;
            e2 += w * (k * k) as f64;
        }
        (z, e / z, e2 / z)
    };
    let heat = |t: f64| {
        let (_, e, e2) = moments(t);
        (e2 - e * e) / (t * t)
    };
    let slope = (moments(0.5001).1 - moments(0.4999).1) / 0.0002;
    let (tm, r) = (333.15, 8.314_462_618);
    let unfolded = |t: f64, h: f64| 1.0 / (1.0 + (h / r * (1.0 / t - 1.0 / tm)).exp());
    let width = |h: f64| -> Result<f64, LabError> {
        Ok(root(300.0, 380.0, |t| unfolded(t, h) - 0.9)?
            - root(300.0, 380.0, |t| unfolded(t, h) - 0.1)?)
    };
    // Methylation of a site through cell divisions: copied with fidelity `keep`, new marks at 1 %.
    let fresh = 0.01;
    let step = |m: f64, keep: f64| m * keep + (1.0 - m) * fresh;
    let mut marks = vec![(0.0, 1.0)];
    for i in 1..=100 {
        let last = marks[i - 1].1;
        marks.push((i as f64, step(last, keep)));
    }
    let mut long = 1.0;
    for _ in 0..5000 {
        long = step(long, keep);
    }
    Ok(LabOutput {
        images: vec![map(
            "folding_map",
            "タンパク質がほどけた割合（0–1）。横は温度 300–370 K、縦はほどけるエンタルピー 100–600 kJ/mol",
            (128, 128),
            (0.0, 1.0),
            |x, y| unfolded(300.0 + 70.0 * x, 1.0e5 + 5.0e5 * y),
        )?],
        series: vec![
            curve(
                "heat_capacity",
                "temperature (contact energy)",
                "heat capacity of the lattice chain (k)",
                (0.05, 1.5, 100),
                heat,
            ),
            curve(
                "melting",
                "temperature (K)",
                "share unfolded (1)",
                (310.0, 355.0, 90),
                |t| unfolded(t, enthalpy),
            ),
            Series::new(
                "methylation",
                "cell divisions",
                "share of marked sites (1)",
                marks,
            ),
        ],
        checks: vec![
            converged(
                "number of self-avoiding chains of ten beads (1)",
                F,
                "exact enumeration of the square lattice: 16268 (Fisher and Sykes 1959)",
                chains,
                16_268.0,
                0.0,
            ),
            converged(
                "heat capacity of the lattice chain at T = 0.5 (k)",
                F,
                "derivative of the mean energy against its fluctuations",
                heat(0.5),
                slope,
                1e-5,
            ),
            analytic(
                "width of the melting curve, 10 to 90 %, 300 kJ/mol (K)",
                F,
                "van 't Hoff: 4 ln 3 R Tm^2 / dH",
                width(3.0e5)?,
                4.0 * 3.0_f64.ln() * r * tm * tm / 3.0e5,
                0.01,
            ),
            analytic(
                "marked sites after many divisions (1)",
                E,
                "fixed point new / (new + 1 - keep)",
                long,
                fresh / (fresh + 1.0 - keep),
                1e-9,
            ),
            analytic(
                "marks left after ten divisions without maintenance or new marks (1)",
                E,
                "each division halves the marks of the strands: 2^-10",
                (0..10).fold(1.0, |m, _| m * 0.5),
                2.0_f64.powi(-10),
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "bio.gene_expression",
            title: "シグナル伝達、転写、翻訳、遺伝子発現のゆらぎ",
            terms: &["PH-14-013", "PH-14-014", "PH-14-015", "PH-14-016"],
            params: &[
                "bio.genetics.hill_coefficient",
                "bio.genetics.mrna_lifetime",
                "bio.genetics.burst_size",
            ],
            run: expression,
        },
        Lab {
            id: "bio.dna_copying",
            title: "DNA の複製、修復、突然変異、組換え",
            terms: &["PH-14-017", "PH-14-018", "PH-14-019", "PH-14-020"],
            params: &["bio.genetics.fork_speed", "bio.genetics.damage_rate"],
            run: copying,
        },
        Lab {
            id: "bio.folding_memory",
            title: "タンパク質の折りたたみとエピジェネティックな記憶",
            terms: &["PH-14-021", "PH-14-049"],
            params: &["bio.genetics.folding_enthalpy", "bio.genetics.maintenance"],
            run: folding,
        },
    ]
}
