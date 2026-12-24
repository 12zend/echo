//! Labs of T-0405: surfactants, gels, entangled chains, polymer crystals, liquid crystals,
//! depletion and membranes.

use core::f64::consts::PI;

use echo_core::rng::Rng;
use echo_lab::color::{planck, xyz_of};
use echo_lab::quick::{
    analytic, at_pixels, converged, curve, integrate, invariant, log_slope, luminance, map,
    measured, root,
};
use echo_lab::{Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

const KB: f64 = 1.380_649e-23;
const GAS: f64 = 8.314_462_618;

fn surfactant(p: &ParamSet) -> Result<LabOutput, LabError> {
    const M: &[&str] = &["PH-23-004"];
    const A: &[&str] = &["PH-23-005"];
    let c0 = p.si_value("soft.polymers_membranes.surfactant")?;
    let tail = p.si_value("soft.polymers_membranes.tail_carbons")?;
    // Tail volume and length (Tanford 1980): nm^3 and nm.
    let volume = |n: f64| 0.0274 + 0.0269 * n;
    let length = |n: f64| 0.154 + 0.1265 * n;
    let sphere = |n: f64| 4.0 / 3.0 * PI * length(n).powi(3) / volume(n);
    let packing = |head: f64| volume(tail) / (head * length(tail));
    // Micelles by mass action: monomers c1 with N of them in one micelle, onset at 8 mol/m^3.
    let (cmc, group) = (8.0, 60.0);
    let free = |total: f64| -> f64 {
        root(0.0, (1.001 * total).min(2.0 * cmc), |c| {
            c + cmc * (c / cmc).powf(group) - total
        })
        .unwrap_or(f64::NAN)
    };
    // Langmuir layer: 3.2e-6 mol/m^2 when full, half full at 1 mol/m^3; ions count twice.
    let (full, half, temp) = (3.2e-6, 1.0, 298.15);
    let layer = |c: f64| full * c / (half + c);
    let tension = |c: f64| {
        let c = free(c);
        0.072 - 2.0 * GAS * temp * full * (1.0 + c / half).ln()
    };
    // Gibbs: d gamma = -2 R T Gamma d ln c, integrated from a very dilute solution.
    let gibbs = 0.072
        - 2.0 * GAS * temp * integrate((1e-9_f64).ln(), (4.0_f64).ln(), 20_000, |u| layer(u.exp()));
    // Diffusion to an empty surface: what arrives in the first millisecond.
    let d = 4.0e-10;
    let arrived = {
        let (n, h) = (400, 2.5e-8);
        let mut c = vec![c0; n];
        let dt = 0.4 * h * h / d;
        let steps = (1e-3 / dt) as usize;
        let mut sum = 0.0;
        for _ in 0..steps {
            let old = c.clone();
            // The surface sits half a cell in front of the first cell.
            let flux = d * old[0] / (0.5 * h);
            sum += flux * dt;
            c[0] += dt / h * (d * (old[1] - old[0]) / h - flux);
            for i in 1..n - 1 {
                c[i] += d * dt / (h * h) * (old[i - 1] - 2.0 * old[i] + old[i + 1]);
            }
        }
        sum / (2.0 * c0 * (d * steps as f64 * dt / PI).sqrt())
    };
    Ok(LabOutput {
        series: vec![
            curve(
                "surface_tension",
                "concentration (mol/m^3)",
                "surface tension (N/m)",
                (0.05 * c0, 3.0 * c0, 60),
                tension,
            ),
            curve(
                "monomers",
                "concentration (mol/m^3)",
                "single molecules (mol/m^3)",
                (0.05 * c0, 3.0 * c0, 60),
                free,
            ),
            curve(
                "packing",
                "area per head (nm^2)",
                "packing parameter: below 1/3 spheres, 1/2 rods, 1 sheets",
                (0.2, 0.9, 30),
                packing,
            ),
        ],
        checks: vec![
            measured(
                "molecules in a spherical micelle of dodecyl sulfate (1)",
                M,
                "about 60 (Turro and Yekta 1978: 62)",
                sphere(12.0),
                60.0,
                8.0,
            ),
            analytic(
                "packing parameter of a sphere at the head area it needs (1)",
                M,
                "a ball of radius l: volume over area times l",
                {
                    let head = 4.0 * PI * length(tail).powi(2) / sphere(tail);
                    packing(head)
                },
                1.0 / 3.0,
                1e-12,
            ),
            converged(
                "single molecules at ten times the onset (mol/m^3)",
                M,
                "stays near the critical concentration; (9 to 10)^(1/60) above it",
                free(80.0) / cmc,
                1.038,
                0.003,
            ),
            converged(
                "surface tension at 4 mol/m^3 from the Gibbs equation (N/m)",
                A,
                "Szyszkowski equation, the closed form for a Langmuir layer",
                gibbs,
                0.072 - 2.0 * GAS * temp * full * 5.0_f64.ln(),
                1e-6,
            ),
            converged(
                "amount arriving by diffusion over the short-time law (1)",
                A,
                "2 c sqrt(D t / pi) (Ward and Tordai 1946)",
                arrived,
                1.0,
                0.02,
            ),
            measured(
                "lowest surface tension (N/m)",
                A,
                "0.035-0.040 for dodecyl sulfate above the onset (unverified)",
                tension(20.0),
                0.038,
                0.004,
            ),
        ],
        warnings: vec!["吸着の定数 2 つは典型的な値に合わせた仮の値".into()],
        ..LabOutput::default()
    })
}

/// Units with three hands, a share `p` of which is joined at random. Largest cluster share.
fn gel(units: usize, p: f64) -> f64 {
    let rng = Rng::new(23_009, 0);
    let mut hands: Vec<usize> = (0..3 * units).collect();
    for i in (1..hands.len()).rev() {
        let k = (rng.uniform_f64(i as u32, 0, 0) * (i + 1) as f64) as usize;
        hands.swap(i, k.min(i));
    }
    let mut parent: Vec<usize> = (0..units).collect();
    fn top(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    for pair in hands[..(p * 3.0 * units as f64) as usize].chunks_exact(2) {
        let (a, b) = (top(&mut parent, pair[0] / 3), top(&mut parent, pair[1] / 3));
        parent[a] = b;
    }
    let mut size = vec![0_u32; units];
    for i in 0..units {
        size[top(&mut parent, i)] += 1;
    }
    f64::from(size.into_iter().max().unwrap_or(0)) / units as f64
}

fn gelation(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-23-009"];
    let conversion = p.si_value("soft.polymers_membranes.conversion")?;
    let theory = |p: f64| {
        if p <= 0.5 {
            0.0
        } else {
            1.0 - ((1.0 - p) / p).powi(3)
        }
    };
    let n = 60_000;
    // Where the largest cluster first holds 2 % of the units.
    let (mut lo, mut hi) = (0.3, 0.7);
    for _ in 0..12 {
        let mid = 0.5 * (lo + hi);
        if gel(n, mid) > 0.02 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Ok(LabOutput {
        series: vec![
            curve(
                "gel_fraction",
                "share of joined hands (1)",
                "share in the gel (1)",
                (0.1, 0.95, 35),
                |p| gel(20_000, p),
            ),
            curve(
                "near_this_state",
                "share of joined hands (1)",
                "share in the gel (1)",
                (0.9 * conversion, conversion, 5),
                |p| gel(20_000, p),
            ),
        ],
        checks: vec![
            converged(
                "share in the gel (1)",
                T,
                "Flory and Stockmayer: 1 - ((1 - p) / p)^3 for three hands",
                gel(n, 0.7),
                theory(0.7),
                0.01,
            ),
            converged("gel point (1)", T, "1 / (f - 1) = 1/2", hi, 0.5, 0.012),
            invariant(
                "largest cluster below the gel point (1)",
                T,
                "no gel",
                gel(n, 0.4),
                0.0,
                3e-3,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Snake motion in a tube of `z` segments: share of the first tube left after each sweep of
/// `z^2` steps, averaged over many chains.
fn reptate(z: usize, sweeps: usize, chains: u32) -> Vec<f64> {
    let rng = Rng::new(23_011, z as u32);
    let mut left = vec![0.0; sweeps + 1];
    for c in 0..chains {
        // The chain moves as a whole along the tube; ends that leave it forget it.
        let (mut at, mut lo, mut hi) = (0_i64, 0_i64, 0_i64);
        left[0] += 1.0;
        for (s, l) in left.iter_mut().enumerate().skip(1) {
            for k in 0..z * z {
                let up = rng.uniform_f64(c, (s * z * z + k) as u32, 0) < 0.5;
                at += if up { 1 } else { -1 };
                lo = lo.min(at);
                hi = hi.max(at);
            }
            *l += (z as f64 - (hi - lo) as f64).max(0.0) / z as f64;
        }
    }
    left.iter().map(|v| v / f64::from(chains)).collect()
}

/// Remaining stress of the tube model (Doi and Edwards); time in disengagement times.
fn tube(t: f64) -> f64 {
    (0..200)
        .map(|k| {
            let q = f64::from(2 * k + 1);
            8.0 / (PI * PI * q * q) * (-q * q * t).exp()
        })
        .sum()
}

fn chains(p: &ParamSet) -> Result<LabOutput, LabError> {
    const E: &[&str] = &["PH-23-010"];
    const R: &[&str] = &["PH-23-011"];
    let z = p.si_value("soft.polymers_membranes.chain_length")?;
    // One step has the variance 1, so the curvilinear diffusion is 1/2 per step and the
    // disengagement time is z^2 / (pi^2 / 2) steps: 2 / pi^2 sweeps.
    let sim = reptate(40, 5, 600);
    let worst = (1..=4)
        .map(|s| (sim[s] - tube(s as f64 * PI * PI / 2.0)).abs())
        .fold(0.0, f64::max);
    let early = reptate(60, 1, 400)[1] - tube(PI * PI / 2.0);
    // Viscosity: friction grows with the length; below one entanglement it is all there is.
    let viscosity = |z: f64| {
        if z < 1.0 {
            z
        } else {
            // Plateau modulus times the area under the relaxation, tau_d = 3 z^3 in units of
            // the entanglement time, matched to the free chain at one entanglement length.
            z.powi(3)
        }
    };
    let relax = 3.0 * z.powi(3);
    let area = integrate(0.0, 12.0, 60_000, tube);
    // Plateau modulus of polystyrene: 970 kg/m^3 at 443 K, 17 kg/mol between entanglements.
    let plateau = |me: f64| 0.8 * 970.0 * GAS * 443.0 / me;
    Ok(LabOutput {
        series: vec![
            curve(
                "stress_left",
                "log10 of the time over the entanglement time",
                "share of the plateau stress (1)",
                (0.0, 6.5, 60),
                |t| tube(10.0_f64.powf(t) / relax),
            ),
            curve(
                "viscosity",
                "log10 of the length over the entanglement length",
                "log10 of the viscosity (1)",
                (-1.0, z.log10(), 30),
                |l| viscosity(10.0_f64.powf(l)).log10(),
            ),
        ],
        checks: vec![
            converged(
                "largest gap between moving chains and the tube formula (1)",
                R,
                "sum of 8 / (pi q)^2 exp(-q^2 t) over odd q (Doi and Edwards 1986)",
                worst,
                0.0,
                0.02,
            ),
            converged(
                "the same for a longer chain after one sweep (1)",
                R,
                "same curve in units of the disengagement time",
                early,
                0.0,
                0.02,
            ),
            analytic(
                "area under the relaxation over the disengagement time (1)",
                E,
                "pi^2 / 12: viscosity = pi^2 / 12 G tau",
                area,
                PI * PI / 12.0,
                1e-3,
            ),
            measured(
                "plateau modulus of polystyrene (MPa)",
                E,
                "about 0.2 MPa (Fetters et al. 1994, unverified)",
                plateau(17.0) * 1e-6,
                0.2,
                0.04,
            ),
            invariant(
                "power of the length in the viscosity of long chains (1)",
                E,
                "3 in the pure tube model; experiments give 3.4",
                log_slope(&[(10.0, viscosity(10.0)), (100.0, viscosity(100.0))]),
                3.0,
                1e-9,
            ),
        ],
        warnings: vec![
            "粘度の指数は管モデルの 3。実測の 3.4 は管の長さのゆらぎを足さないと出ない".into(),
        ],
        ..LabOutput::default()
    })
}

fn crystals(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-23-012"];
    let seeds = p.si_value("soft.polymers_membranes.seeds")?;
    let rng = Rng::new(23_012, 0);
    // Seeds at random in a periodic square of side 1; all discs grow at the speed 1.
    let put = |count: u32, run: u32| -> Vec<[f64; 2]> {
        (0..count)
            .map(|i| [rng.uniform_f64(i, run, 0), rng.uniform_f64(i, run, 1)])
            .collect()
    };
    let nearest = |s: &[[f64; 2]], x: f64, y: f64| {
        let wrap = |d: f64| d - d.round();
        s.iter()
            .map(|c| {
                (
                    f64::hypot(wrap(x - c[0]), wrap(y - c[1])),
                    wrap(x - c[0]),
                    wrap(y - c[1]),
                )
            })
            .fold(
                (f64::INFINITY, 0.0, 0.0),
                |b, v| if v.0 < b.0 { v } else { b },
            )
    };
    let filled = |count: u32, t: f64, runs: u32| {
        let side = 48;
        let mut hit = 0;
        for r in 0..runs {
            let s = put(count, r);
            hit += at_pixels(side, side, |x, y| nearest(&s, x, y).0 < t)
                .into_iter()
                .filter(|v| *v)
                .count();
        }
        hit as f64 / (side * side) as f64 / f64::from(runs)
    };
    let avrami = |count: f64, t: f64| 1.0 - (-count * PI * t * t).exp();
    let now = (2.0 * core::f64::consts::LN_2 / (PI * seeds)).sqrt();
    let shown = put(seeds as u32, 0);
    let slope = |t: f64| -(1.0 - filled(200, t, 12)).ln();
    Ok(LabOutput {
        images: vec![map(
            "spherulites",
            "交差した偏光板の間で見た球晶（明るさ 0–1）。各結晶に、核を中心とする十字の暗い線が出る",
            (256, 256),
            (0.0, 1.0),
            |x, y| {
                let (r, dx, dy) = nearest(&shown, x, y);
                if r < now {
                    (2.0 * dy.atan2(dx)).sin().powi(2)
                } else {
                    0.0
                }
            },
        )?],
        series: vec![curve(
            "crystal_share",
            "time (1)",
            "crystal share (1)",
            (0.0, 3.0 * now, 40),
            |t| avrami(seeds, t),
        )],
        checks: vec![
            converged(
                "crystal share of growing discs (1)",
                T,
                "Avrami: 1 - exp(-n pi (v t)^2)",
                filled(100, 0.05, 30),
                avrami(100.0, 0.05),
                0.015,
            ),
            converged(
                "Avrami exponent (1)",
                T,
                "2 for discs from seeds that are all there at the start",
                log_slope(&[(0.02, slope(0.02)), (0.05, slope(0.05))]),
                2.0,
                0.08,
            ),
            invariant(
                "crystal share at the half time (1)",
                T,
                "(ln 2 / (n pi))^(1/2)",
                avrami(seeds, (core::f64::consts::LN_2 / (PI * seeds)).sqrt()),
                0.5,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

const EPS0: f64 = 8.854_187_812_8e-12;

/// Tilt of the molecules across a layer (rad) under the voltage, by relaxation.
/// One elastic constant; dielectric anisotropy 11.5.
fn director(voltage: f64, k: f64) -> Vec<f64> {
    let n = 60;
    let h = 1.0 / n as f64;
    let force = EPS0 * 11.5 * voltage * voltage / k;
    let mut a: Vec<f64> = (0..=n).map(|i| 0.02 * (PI * i as f64 * h).sin()).collect();
    // Relaxation towards a'' + force sin a cos a = 0 with fixed ends.
    let dt = 0.4 * h * h;
    for _ in 0..60_000 {
        let old = a.clone();
        let mut change = 0.0_f64;
        for i in 1..n {
            let lap = (old[i - 1] - 2.0 * old[i] + old[i + 1]) / (h * h);
            let d = dt * (lap + force * old[i].sin() * old[i].cos());
            a[i] += d;
            change = change.max(d.abs());
        }
        if change < 1e-9 {
            break;
        }
    }
    a
}

/// Birefringence times thickness over the thickness, for light along the normal.
fn retardation(tilt: &[f64]) -> f64 {
    let (no, ne) = (1.53_f64, 1.71_f64);
    let n = tilt.len() - 1;
    tilt.iter()
        .enumerate()
        .map(|(i, t)| {
            let e = no * ne / ((ne * t.sin()).powi(2) + (no * t.cos()).powi(2)).sqrt();
            (e - no) * if i == 0 || i == n { 0.5 } else { 1.0 }
        })
        .sum::<f64>()
        / n as f64
}

fn liquid_crystal(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-23-013"];
    let voltage = p.si_value("soft.polymers_membranes.voltage")?;
    let k = p.si_value("soft.polymers_membranes.splay_constant")?;
    let threshold = |k: f64| PI * (k / (EPS0 * 11.5)).sqrt();
    let top = |v: f64| director(v, k)[30];
    // From the tilt well above the start: a^2 grows linearly with the excess voltage.
    let c = threshold(k);
    let (a1, a2) = (top(1.04 * c).powi(2), top(1.08 * c).powi(2));
    let found = 1.04 * c - a1 * 0.04 * c / (a2 - a1);
    // A wedge cell, 2-8 um thick from bottom to top; voltage from 0 to the given one.
    let (w, h) = (160_usize, 128_usize);
    let across: Vec<f64> = (0..w)
        .map(|i| retardation(&director(voltage * (i as f64 + 0.5) / w as f64, k)))
        .collect();
    let sun = xyz_of(|nm| planck(nm, 5772.0));
    // Colour depends on the path difference only.
    let table: Vec<[f64; 3]> = (0..=800)
        .map(|i| {
            let path = 2.0 * f64::from(i);
            xyz_of(|nm| planck(nm, 5772.0) * 0.5 * (PI * path / nm).sin().powi(2))
        })
        .collect();
    let path =
        |x: f64, y: f64| across[((x * w as f64) as usize).min(w - 1)] * (2000.0 + 6000.0 * y);
    let xyz: Vec<[f64; 3]> = at_pixels(w, h, |x, y| {
        table[((0.5 * path(x, y)).round() as usize).min(800)].map(|v| 2.0 * v)
    });
    let picture = LabImage::from_xyz_balanced(
        "wedge_cell",
        "直交した偏光板にはさんだくさび形の液晶。横は電圧（0 から設定値）、縦は厚さ 2–8 µm",
        w,
        h,
        &xyz,
        sun,
    )?;
    let shown = luminance(picture.pixels[(h - 1) * w]);
    let first = path(0.5 / w as f64, 0.5 / h as f64);
    let expected = xyz_of(|nm| planck(nm, 5772.0) * (PI * first / nm).sin().powi(2))[1] / sun[1];
    Ok(LabOutput {
        images: vec![picture],
        series: vec![
            Series::new(
                "tilt",
                "depth (1)",
                "tilt of the molecules (rad)",
                director(voltage, k)
                    .iter()
                    .enumerate()
                    .map(|(i, a)| (i as f64 / 60.0, *a))
                    .collect(),
            ),
            Series::new(
                "birefringence",
                "voltage (V)",
                "mean birefringence (1)",
                across
                    .iter()
                    .enumerate()
                    .map(|(i, r)| (voltage * (i as f64 + 0.5) / w as f64, *r))
                    .collect(),
            ),
        ],
        checks: vec![
            converged(
                "voltage at which the molecules start to turn (V)",
                T,
                "Freedericksz: pi sqrt(K / (eps0 d_eps))",
                found / c,
                1.0,
                0.01,
            ),
            measured(
                "threshold of 5CB (V)",
                T,
                "0.7-0.8 V (unverified)",
                threshold(6.2e-12),
                0.76,
                0.06,
            ),
            invariant(
                "tilt in the middle below the threshold (rad)",
                T,
                "the surfaces hold the layer",
                top(0.8 * c),
                0.0,
                1e-3,
            ),
            converged(
                "luminance of the thinnest corner without voltage (1)",
                T,
                "read back from the picture: sin^2(pi dn d / lambda) over the spectrum",
                shown,
                expected,
                0.02,
            ),
        ],
        warnings: vec!["分子の弾性定数は一つに簡単化した。界面の液晶の並びは平行".into()],
        ..LabOutput::default()
    })
}

/// Volume of the overlap of two balls of radius `r` whose centres are `d` apart.
fn lens_volume(r: f64, d: f64) -> f64 {
    if d >= 2.0 * r {
        0.0
    } else {
        PI / 12.0 * (4.0 * r + d) * (2.0 * r - d).powi(2)
    }
}

fn depletion(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-23-016"];
    let share = p.si_value("soft.polymers_membranes.polymer_share")?;
    // Colloids of radius 1, polymer coils of radius q. Pressure of the coils: ideal.
    let depth = |share: f64, q: f64, gap: f64| {
        share / (4.0 / 3.0 * PI * q.powi(3)) * lens_volume(1.0 + q, 2.0 + gap)
    };
    let q = 0.1;
    // Free volume by random points: 0.1 radius apart, coils of 0.2.
    let rng = Rng::new(23_016, 0);
    let (r, d, n) = (1.2, 2.1, 1_000_000_u32);
    let both = (0..n)
        .filter(|i| {
            let x = [0.0, 1.0, 2.0].map(|k| 2.0 * r * (rng.uniform_f64(*i, 0, k as u32) - 0.5));
            let s = x[1] * x[1] + x[2] * x[2];
            x[0] * x[0] + s < r * r && (x[0] - d).powi(2) + s < r * r
        })
        .count() as f64
        / f64::from(n)
        * (2.0 * r).powi(3);
    Ok(LabOutput {
        series: vec![curve(
            "attraction",
            "gap over the size of a coil (1)",
            "potential (kT)",
            (0.0, 2.5, 50),
            |g| -depth(share, q, g * q),
        )],
        checks: vec![
            converged(
                "shared excluded volume (1)",
                T,
                "random points against the lens formula (Asakura and Oosawa 1954)",
                both,
                lens_volume(r, d),
                5e-3,
            ),
            converged(
                "attraction at contact over the Derjaguin value (1)",
                T,
                "pi R Pi (2 r)^2 / 2 for small coils",
                depth(0.1, 0.01, 0.0)
                    / (0.1 / (4.0 / 3.0 * PI * 1e-6) * 0.5 * PI * 0.02_f64.powi(2)),
                1.0,
                0.02,
            ),
            invariant(
                "attraction when a coil fits between (kT)",
                T,
                "nothing left to gain",
                depth(share, q, 2.0 * q),
                0.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Bending energy over kappa and total Gaussian curvature of a spheroid with half-axes a, a, c.
fn spheroid(a: f64, c: f64) -> (f64, f64) {
    let at = |t: f64| {
        let w = ((a * t.cos()).powi(2) + (c * t.sin()).powi(2)).sqrt();
        let (k1, k2) = (a * c / w.powi(3), c / (a * w));
        (k1, k2, 2.0 * PI * a * t.sin() * w)
    };
    (
        integrate(0.0, PI, 4000, |t| {
            let (k1, k2, s) = at(t);
            0.5 * (k1 + k2).powi(2) * s
        }),
        integrate(0.0, PI, 4000, |t| {
            let (k1, k2, s) = at(t);
            k1 * k2 * s
        }),
    )
}

fn membrane(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-23-017"];
    let kappa = p.si_value("soft.polymers_membranes.bending_rigidity")?;
    let kt = KB * 300.0;
    // A lattice sheet with the energy (k / 2) sum (laplacian h)^2, moved point by point.
    let side = 12_usize;
    let rng = Rng::new(23_017, 0);
    let mut h = vec![0.0_f64; side * side];
    let at = |i: usize, j: usize| (j % side) * side + i % side;
    let local = |h: &[f64], i: usize, j: usize| {
        let lap = |i: usize, j: usize| {
            h[at(i + 1, j)] + h[at(i + side - 1, j)] + h[at(i, j + 1)] + h[at(i, j + side - 1)]
                - 4.0 * h[at(i, j)]
        };
        0.5 * (lap(i, j).powi(2)
            + lap(i + 1, j).powi(2)
            + lap(i + side - 1, j).powi(2)
            + lap(i, j + 1).powi(2)
            + lap(i, j + side - 1).powi(2))
    };
    let wave = |m: f64, h: &[f64]| {
        let (mut c, mut s) = (0.0, 0.0);
        for (k, v) in h.iter().enumerate() {
            let a = 2.0 * PI * m * (k % side) as f64 / side as f64;
            c += v * a.cos();
            s += v * a.sin();
        }
        (c * c + s * s) / (side * side) as f64
    };
    let (sweeps, mut seen) = (60_000_u32, [0.0; 2]);
    for s in 0..sweeps {
        for k in 0..side * side {
            let (i, j) = (k % side, k / side);
            let before = local(&h, i, j);
            let old = h[k];
            h[k] += 1.2 * (rng.uniform_f64(k as u32, s, 0) - 0.5);
            if rng.uniform_f64(k as u32, s, 1) >= (before - local(&h, i, j)).exp() {
                h[k] = old;
            }
        }
        if s >= 2000 {
            seen[0] += wave(1.0, &h) / f64::from(sweeps - 2000);
            seen[1] += wave(3.0, &h) / f64::from(sweeps - 2000);
        }
    }
    let stiff = |m: f64| (2.0 - 2.0 * (2.0 * PI * m / side as f64).cos()).powi(2);
    // Shape of a free patch of 1 um: independent waves with the variance kT / (kappa q^4 A).
    let mut waves = Vec::new();
    for m in 0..12_u32 {
        for n in 0..12_u32 {
            if m + n == 0 {
                continue;
            }
            let q = 2.0 * PI * f64::from(m * m + n * n).sqrt() / 1e-6;
            let size = (4.0 * kt / kappa).sqrt() / (q * q * 1e-6);
            let g = (-rng.uniform_f64(m, n, 2).max(1e-12).ln()).sqrt();
            waves.push((m, n, size * g, 2.0 * PI * rng.uniform_f64(m, n, 3)));
        }
    }
    let rough: f64 = waves.iter().map(|w| 0.5 * w.2 * w.2).sum::<f64>().sqrt();
    let image = map(
        "membrane_height",
        "1 µm 四方の膜の熱ゆらぎの高さ（±30 nm）",
        (128, 128),
        (-30.0, 30.0),
        |x, y| {
            waves
                .iter()
                .map(|(m, n, a, f)| {
                    a * 1e9 * (2.0 * PI * (f64::from(*m) * x + f64::from(*n) * y) + f).cos()
                })
                .sum()
        },
    )?;
    let ball = spheroid(1.0, 1.0);
    let egg = spheroid(1.0, 1.8);
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "roughness",
                "size of the patch (m)",
                "typical height of the ripples (m)",
                (1..=10)
                    .map(|i| (1e-7 * f64::from(i), rough * 0.1 * f64::from(i)))
                    .collect(),
            ),
            curve(
                "vesicle_energy",
                "length over width (1)",
                "bending energy (J)",
                (0.5, 3.0, 25),
                |c| kappa * spheroid(1.0, c).0,
            ),
        ],
        checks: vec![
            converged(
                "bending energy of a sphere over 8 pi (1)",
                T,
                "8 pi kappa, whatever its size (Helfrich 1973)",
                ball.0 / (8.0 * PI),
                1.0,
                1e-5,
            ),
            invariant(
                "total Gaussian curvature of an egg minus that of a sphere (1)",
                T,
                "Gauss and Bonnet: 4 pi for every closed shape without holes",
                egg.1 - 4.0 * PI,
                0.0,
                1e-4,
            ),
            converged(
                "size of the third wave in the moving sheet over kT / (kappa q^4) (1)",
                T,
                "equipartition",
                seen[1] * stiff(3.0),
                1.0,
                0.05,
            ),
            converged(
                "size of the longest wave over kT / (kappa q^4) (1)",
                T,
                "equipartition; the slowest wave is sampled least",
                seen[0] * stiff(1.0),
                1.0,
                0.15,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "soft.surfactant",
            title: "自己集合と界面活性作用",
            terms: &["PH-23-004", "PH-23-005"],
            params: &[
                "soft.polymers_membranes.surfactant",
                "soft.polymers_membranes.tail_carbons",
            ],
            run: surfactant,
        },
        Lab {
            id: "soft.gelation",
            title: "ゲル化",
            terms: &["PH-23-009"],
            params: &["soft.polymers_membranes.conversion"],
            run: gelation,
        },
        Lab {
            id: "soft.entangled_chains",
            title: "高分子鎖の絡み合いとレプテーション",
            terms: &["PH-23-010", "PH-23-011"],
            params: &["soft.polymers_membranes.chain_length"],
            run: chains,
        },
        Lab {
            id: "soft.polymer_crystals",
            title: "高分子の結晶化（球晶）",
            terms: &["PH-23-012"],
            params: &["soft.polymers_membranes.seeds"],
            run: crystals,
        },
        Lab {
            id: "soft.liquid_crystal",
            title: "液晶の配向と電圧",
            terms: &["PH-23-013"],
            params: &[
                "soft.polymers_membranes.voltage",
                "soft.polymers_membranes.splay_constant",
            ],
            run: liquid_crystal,
        },
        Lab {
            id: "soft.depletion",
            title: "枯渇引力",
            terms: &["PH-23-016"],
            params: &["soft.polymers_membranes.polymer_share"],
            run: depletion,
        },
        Lab {
            id: "soft.membrane",
            title: "膜の曲げ弾性",
            terms: &["PH-23-017"],
            params: &["soft.polymers_membranes.bending_rigidity"],
            run: membrane,
        },
    ]
}
