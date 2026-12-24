//! Labs of T-0439: reaction rates and equilibrium, acids, patterns that oscillate and travel, and
//! the wasting of metals, on the models `kinetics`, `reactions` and `electrochemistry`.

use core::f64::consts::PI;

use echo_core::units::Quantity as Q;
use echo_lab::color::{planck, xyz_of};
use echo_lab::quick::{
    analytic, at_pixels, converged, curve, fail, invariant, log_slope, luminance, map, measured,
    path_curve, root, solve,
};
use echo_lab::{Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

use crate::electrochemistry::constants::{FARADAY, GAS_CONSTANT};
use crate::electrochemistry::diffusion::limiting_current_density;
use crate::electrochemistry::kinetics::ButlerVolmer;
use crate::kinetics::equilibrium::{ProtolyteSystem, solve_ph, titrate};
use crate::kinetics::gibbs::{Phase, SpeciesThermo, equilibrium};
use crate::kinetics::mechanism::{Mechanism, RateLaw, Reaction, Species};
use crate::kinetics::ode::StepOptions;
use crate::kinetics::{chain, reactor};

fn rates(p: &ParamSet) -> Result<LabOutput, LabError> {
    const R: &[&str] = &["PH-11-007"];
    const V: &[&str] = &["PH-11-008"];
    const A: &[&str] = &["PH-11-009"];
    const I: &[&str] = &["PH-11-037"];
    const C: &[&str] = &["PH-11-038"];
    const E: &[&str] = &["PH-11-033"];
    let temp = p.si_value("chem.existing_s12_a.temperature")?;
    let start = p.si_value("chem.existing_s12_a.initiation")?;
    // Two shapes of one molecule: forwards 80 kJ/mol, backwards 85 kJ/mol.
    let law = |energy: f64| RateLaw::Arrhenius {
        pre_exponential: 1.0e13,
        activation_energy: Q::new(energy),
    };
    let shapes = Mechanism::new(
        &["X"],
        vec![Species::new("cis", &[1]), Species::new("trans", &[1])],
        vec![
            Reaction::new(&[(0, 1)], &[(1, 1)], law(8.0e4)),
            Reaction::new(&[(1, 1)], &[(0, 1)], law(8.5e4)),
        ],
    )
    .map_err(fail)?;
    let gas = GAS_CONSTANT.value();
    let k = |energy: f64, t: f64| 1.0e13 * (-energy / (gas * t)).exp();
    let run = |t: f64| -> Result<Vec<(f64, f64)>, LabError> {
        let end = 9.0 / k(8.0e4, t);
        let times: Vec<_> = (0..=60)
            .map(|i| Q::new(end * f64::from(i) / 60.0))
            .collect();
        let c = shapes
            .solve(
                Q::new(t),
                &[Q::new(1.0), Q::new(0.0)],
                &times,
                &StepOptions::default(),
            )
            .map_err(fail)?;
        Ok(times
            .iter()
            .zip(c)
            .map(|(t, c)| (t.value(), c[1].value()))
            .collect())
    };
    let here = run(temp)?;
    let test = run(298.15)?;
    let ratio = (5000.0 / (gas * 298.15)).exp();
    let whole = k(8.0e4, 298.15) + k(8.5e4, 298.15);
    // Chain: every start makes two radicals, each links many molecules before two of them meet.
    let link = |start: f64| -> Result<Vec<Vec<f64>>, LabError> {
        let m = chain::radical_chain(start, 0.35, 3.0e4).map_err(fail)?;
        let times: Vec<_> = (0..=50).map(|i| Q::new(720.0 * f64::from(i))).collect();
        let c = m
            .solve(
                Q::new(333.0),
                &[
                    Q::new(10.0),
                    Q::new(0.0),
                    Q::new(8700.0),
                    Q::new(0.0),
                    Q::new(0.0),
                ],
                &times,
                &StepOptions::default(),
            )
            .map_err(fail)?;
        Ok(c.into_iter()
            .map(|c| c.iter().map(|v| v.value()).collect())
            .collect())
    };
    let mine = link(start)?;
    let known = link(1e-5)?;
    let steady = chain::bodenstein_radical(1e-5, known[25][0], 3.0e4);
    // Ammonia from the elements at 700 K: Gibbs energy of the mixture at its lowest.
    let thermo = |name: &str, atoms: &[u32], h: f64, s: f64, cp: f64| {
        SpeciesThermo::new(name, Phase::Gas, atoms, Q::new(h), Q::new(s), Q::new(cp))
    };
    let species = [
        thermo("N2", &[2, 0], 0.0, 191.6, 29.5),
        thermo("H2", &[0, 2], 0.0, 130.7, 29.1),
        thermo("NH3", &[1, 3], -45_900.0, 192.8, 40.0),
    ];
    let ammonia = |pressure: f64| -> Result<f64, LabError> {
        let s = equilibrium(
            &species,
            2,
            &[Q::new(1.0), Q::new(3.0), Q::new(0.0)],
            Q::new(700.0),
            Q::new(pressure),
        )
        .map_err(fail)?;
        let n: Vec<f64> = s.moles.iter().map(|n| n.value()).collect();
        Ok(n[2] / n.iter().sum::<f64>())
    };
    let by_mass_action = |pressure: f64| -> Result<f64, LabError> {
        let g = |i: usize| species[i].gibbs(Q::new(700.0)).value();
        let k = (-(2.0 * g(2) - g(0) - 3.0 * g(1)) / (gas * 700.0)).exp();
        let x = root(1e-9, 0.999, |x| {
            let (n, h, a) = (1.0 - x, 3.0 * (1.0 - x), 2.0 * x);
            let t = n + h + a;
            let q = pressure / 1.0e5 / t;
            (a * a / (n * h.powi(3))).ln() - 2.0 * q.ln() - k.ln()
        })?;
        Ok(2.0 * x / (4.0 - 2.0 * x))
    };
    Ok(LabOutput {
        series: vec![
            Series::new(
                "change_of_shape",
                "time (s)",
                "share in the second shape (1)",
                here,
            ),
            curve(
                "rate",
                "temperature (C)",
                "log10 of the rate (1/s)",
                (0.0, temp - 233.15, 30),
                |t| k(8.0e4, t + 273.15).log10(),
            ),
            Series::new(
                "chain_reaction",
                "time (s)",
                "share of the molecules linked (1)",
                mine.iter()
                    .enumerate()
                    .map(|(i, c)| (720.0 * i as f64, c[3] / 8700.0))
                    .collect(),
            ),
        ],
        checks: vec![
            invariant(
                "matter in both shapes (1)",
                R,
                "atoms are kept",
                shapes.element_totals(&[1.0 - test[60].1, test[60].1])[0],
                1.0,
                1e-9,
            ),
            converged(
                "share of the second shape after one relaxation time over the end (1)",
                V,
                "first order both ways: 1 - exp(-(k1 + k2) t)",
                test[10].1 / (ratio / (1.0 + ratio)),
                1.0 - (-whole * test[10].0).exp(),
                1e-4,
            ),
            analytic(
                "rate at 35 C over that at 25 C for 53 kJ/mol (1)",
                A,
                "about 2: the rule of van 't Hoff",
                k(5.29e4, 308.15) / k(5.29e4, 298.15),
                2.0,
                2e-2,
            ),
            converged(
                "ratio of the two shapes in the end (1)",
                I,
                "exp(5 kJ/mol / RT) = 7.5",
                {
                    let x = test[60].1;
                    x / (1.0 - x)
                },
                ratio,
                0.05,
            ),
            converged(
                "radicals during the chain over the steady value (1)",
                C,
                "Bodenstein: starts balance the meetings of two radicals",
                known[25][1] / steady,
                1.0,
                1e-3,
            ),
            converged(
                "ammonia at 700 K and 100 bar, share of the gas (1)",
                E,
                "lowest Gibbs energy against the law of mass action",
                ammonia(1.0e7)?,
                by_mass_action(1.0e7)?,
                1e-6,
            ),
            invariant(
                "more pressure makes more ammonia (1)",
                E,
                "Le Chatelier: four molecules become two",
                f64::from(u8::from(ammonia(1.0e7)? > 5.0 * ammonia(1.0e5)?)),
                1.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

fn acids(p: &ParamSet) -> Result<LabOutput, LabError> {
    const A: &[&str] = &["PH-11-014"];
    const N: &[&str] = &["PH-11-015"];
    const H: &[&str] = &["PH-11-035"];
    const B: &[&str] = &["PH-11-041"];
    let strength = p.si_value("chem.existing_s12_a.acid")?;
    let middle = p.si_value("chem.existing_s12_a.acidity")?;
    // Acetic acid, pKa 4.76; water 14.
    let ph = |total: f64, base: f64| -> Result<f64, LabError> {
        let s = ProtolyteSystem::new(&[Q::new(4.76)], Q::new(total)).map_err(fail)?;
        Ok(solve_ph(&s, Q::new(base), Q::new(14.0))
            .map_err(fail)?
            .ph
            .value())
    };
    let volumes: Vec<_> = (0..=100).map(|i| Q::new(4.0e-7 * f64::from(i))).collect();
    let drip = titrate(
        &[Q::new(4.76)],
        Q::new(strength),
        Q::new(2.5e-5),
        Q::new(strength),
        &volumes,
        Q::new(14.0),
    )
    .map_err(fail)?;
    // Charge balance solved here on its own: h + net base = acetate + hydroxide (mol/L).
    let own = |total: f64, base: f64| {
        root(0.0, 14.0, |ph| {
            let h = 10.0_f64.powf(-ph);
            let ka = 10.0_f64.powf(-4.76);
            h + base - total * ka / (ka + h) - 1e-14 / h
        })
    };
    // Bromothymol blue in twelve tubes: yellow below and blue above pH 7.1.
    let dye = |ph: f64, nm: f64| {
        let blue = 1.0 / (1.0 + 10.0_f64.powf(7.1 - ph));
        let band = |c: f64, w: f64| (-0.5 * ((nm - c) / w).powi(2)).exp();
        1.6 * ((1.0 - blue) * band(433.0, 38.0)
            + 2.0 * blue * band(616.0, 36.0)
            + 0.35 * blue * band(400.0, 25.0))
    };
    let sun = |nm: f64| planck(nm, 5772.0);
    let tubes: Vec<[f64; 3]> = (0..9)
        .map(|i| {
            let ph = middle + 0.5 * (f64::from(i) - 4.0);
            xyz_of(|nm| 0.9 * sun(nm) * 10.0_f64.powf(-dye(ph, nm)))
        })
        .collect();
    let wall = xyz_of(|nm| 0.9 * sun(nm));
    let picture = LabImage::from_xyz_balanced(
        "indicator_tubes",
        "指示薬（ブロモチモールブルー）を入れた 9 本の試験管。左から右へ pH が 0.5 ずつ上がる",
        270,
        128,
        &at_pixels(270, 128, |x, y| {
            let k = ((x * 9.0) as usize).min(8);
            let inside = ((x * 9.0).fract() - 0.5).abs() < 0.32 && (0.08..0.85).contains(&y);
            if inside { tubes[k] } else { wall }
        }),
        xyz_of(sun),
    )?;
    let (left, right) = (
        picture.pixels[64 * 270 + 15],
        picture.pixels[64 * 270 + 255],
    );
    let bluish = |c: [f32; 3]| f64::from(c[2]) - f64::from(c[0]);
    let seen = luminance(picture.pixels[64 * 270 + 15]);
    let expected = tubes[0][1] / xyz_of(sun)[1];
    let shift = bluish(right) - bluish(left);
    let warm = reactor::adiabatic_temperature_rise(Q::new(-55_800.0), Q::new(0.05), Q::new(418.0))
        .map_err(fail)?
        .value();
    Ok(LabOutput {
        images: vec![picture],
        series: vec![
            Series::new(
                "titration",
                "sodium hydroxide added (mL)",
                "pH",
                drip.iter()
                    .map(|t| (t.titrant_volume.value() * 1e6, t.ph.value()))
                    .collect(),
            ),
            curve(
                "acid_alone",
                "log10 of the concentration (mol/m^3)",
                "pH",
                (0.0, strength.log10(), 20),
                |c| ph(10.0_f64.powf(c), 0.0).unwrap_or(f64::NAN),
            ),
        ],
        checks: vec![
            measured(
                "pH of vinegar acid, 0.1 mol/L",
                A,
                "2.88 (tables)",
                ph(100.0, 0.0)?,
                2.88,
                0.01,
            ),
            converged(
                "pH with a third of the acid neutralised",
                A,
                "charge balance solved separately",
                ph(100.0, 33.0)?,
                own(0.1, 0.033)?,
                1e-6,
            ),
            measured(
                "warming when 50 mL each of 1 mol/L acid and base are mixed (K)",
                N,
                "6.7 K: 55.8 kJ/mol for every acid and base",
                warm.abs(),
                6.67,
                0.05,
            ),
            measured(
                "pH of a solution of sodium acetate, 0.1 mol/L",
                H,
                "8.88: the salt takes protons from the water",
                ph(100.0, 100.0)?,
                8.88,
                0.01,
            ),
            converged(
                "pH of the half-neutralised acid",
                B,
                "equals the pKa (Henderson and Hasselbalch)",
                ph(100.0, 50.0)?,
                4.76,
                2e-3,
            ),
            invariant(
                "change of pH by 1 mmol/L of base: buffer over plain water (1)",
                B,
                "a buffer hardly moves",
                f64::from(u8::from(
                    (ph(100.0, 51.0)? - ph(100.0, 50.0)?)
                        < 0.01 * (ph(1e-9, 1.0)? - ph(1e-9, 0.0)?),
                )),
                1.0,
                0.0,
            ),
            converged(
                "luminance of the first tube (1)",
                A,
                "read back from the picture",
                seen,
                expected,
                0.01,
            ),
            invariant(
                "the indicator turns from yellow to blue (1)",
                A,
                "read back from the picture",
                f64::from(u8::from(shift > 0.3)),
                1.0,
                0.0,
            ),
        ],
        warnings: vec!["指示薬の吸収の形は未照合の丸めた値".into()],
        ..LabOutput::default()
    })
}

fn patterns(p: &ParamSet) -> Result<LabOutput, LabError> {
    const O: &[&str] = &["PH-11-032"];
    const W: &[&str] = &["PH-11-030"];
    let feed = p.si_value("chem.existing_s12_a.feed")?;
    let calm = p.si_value("chem.existing_s12_a.excitability")?;
    // Brusselator with A = 1.
    let run = |b: f64, end: f64| {
        solve([1.2, b], 0.005, (end / 0.005) as usize, move |_, y| {
            let r = y[0] * y[0] * y[1];
            [1.0 + r - (b + 1.0) * y[0], b * y[0] - r]
        })
    };
    let here = run(feed, 60.0);
    let swing = |b: f64| {
        let s = run(b, 400.0);
        let v = &s[60_000..];
        let (lo, hi) = v.iter().fold((f64::MAX, f64::MIN), |m, y| {
            (m.0.min(y.1[0]), m.1.max(y.1[0]))
        });
        hi - lo
    };
    let beat = {
        let s = run(2.05, 600.0);
        let rises: Vec<f64> = s[80_000..]
            .windows(2)
            .filter(|w| w[0].1[0] < 1.0 && w[1].1[0] >= 1.0)
            .map(|w| w[0].0)
            .collect();
        (rises[rises.len() - 1] - rises[0]) / (rises.len() - 1) as f64
    };
    // Barkley's model of a medium that fires, rests and fires again.
    let (n, h, dt) = (128_usize, 0.35, 0.0125);
    let (a, eps) = (0.75, 0.02);
    let mut u: Vec<f64> = (0..n * n)
        .map(|k| f64::from(u8::from(k % n < n / 2)))
        .collect();
    let mut v: Vec<f64> = (0..n * n)
        .map(|k| if k / n < n / 2 { 0.5 * a } else { 0.0 })
        .collect();
    for _ in 0..1600 {
        let old = u.clone();
        for j in 0..n {
            for i in 0..n {
                let k = j * n + i;
                let at = |i: usize, j: usize| old[j * n + i];
                let near = at(if i == 0 { 1 } else { i - 1 }, j)
                    + at(if i == n - 1 { n - 2 } else { i + 1 }, j)
                    + at(i, if j == 0 { 1 } else { j - 1 })
                    + at(i, if j == n - 1 { n - 2 } else { j + 1 });
                let x = old[k];
                // Reaction implicit in the stable factor (Barkley 1991).
                let limit = (v[k] + calm) / a;
                let react = if x < limit {
                    x / (1.0 - dt / eps * (1.0 - x) * (x - limit))
                } else {
                    let q = dt / eps * x * (x - limit);
                    (x + q) / (1.0 + q)
                };
                u[k] = react + dt / (h * h) * (near - 4.0 * x);
                v[k] += dt * (x - v[k]);
            }
        }
    }
    // Front into rested medium with the slow part held at zero.
    let front = {
        let (m, h) = (2000, 0.02);
        let dt = 0.2 * h * h;
        let mut w: Vec<f64> = (0..m).map(|i| if i < 200 { 1.0 } else { 0.0 }).collect();
        let place = |w: &[f64]| {
            let i = w.iter().position(|x| *x < 0.5).unwrap_or(0);
            h * (i as f64 - (0.5 - w[i]) / (w[i - 1] - w[i]))
        };
        let steps = (4.0 / dt) as usize;
        let mut first = 0.0;
        for s in 0..steps {
            let old = w.clone();
            for i in 1..m - 1 {
                let x = old[i];
                w[i] += dt
                    * ((old[i - 1] - 2.0 * x + old[i + 1]) / (h * h)
                        + x * (1.0 - x) * (x - 0.02 / a) / eps);
            }
            if s == steps / 2 {
                first = place(&w);
            }
        }
        (place(&w) - first) / 2.0
    };
    Ok(LabOutput {
        images: vec![map(
            "spiral_wave",
            "浅い皿の中の反応の波（活性な成分、0–1）。渦を巻く波が自分で回り続ける",
            (256, 256),
            (0.0, 1.0),
            |x, y| {
                let k = |v: f64| ((v * n as f64) as usize).min(n - 1);
                u[k(y) * n + k(x)]
            },
        )?],
        series: vec![path_curve(
            "oscillating_reaction",
            "time (1)",
            "concentration (1)",
            &here,
            0,
        )],
        checks: vec![
            invariant(
                "swing below the threshold, feed 1.8 (1)",
                O,
                "settles: B < 1 + A^2 = 2",
                swing(1.8),
                0.0,
                1e-6,
            ),
            invariant(
                "swing above the threshold, feed 2.6 (1)",
                O,
                "keeps oscillating by itself (Prigogine and Lefever 1968)",
                f64::from(u8::from(swing(2.6) > 1.0)),
                1.0,
                0.0,
            ),
            converged(
                "period just above the threshold (1)",
                O,
                "2 pi / A",
                beat,
                2.0 * PI,
                0.05,
            ),
            converged(
                "speed of a front into the rested medium (1)",
                W,
                "(1 - 2 b / a) / sqrt(2 eps) for this cubic law",
                front,
                (1.0 - 2.0 * 0.02 / a) / (2.0 * eps).sqrt(),
                0.04,
            ),
        ],
        ..LabOutput::default()
    })
}

fn wasting(p: &ParamSet) -> Result<LabOutput, LabError> {
    const O: &[&str] = &["PH-11-012"];
    const C: &[&str] = &["PH-11-028"];
    const G: &[&str] = &["PH-11-051"];
    const N: &[&str] = &["PH-11-050"];
    let time = p.si_value("chem.existing_s12_a.oxide_time")?;
    let areas = p.si_value("chem.existing_s12_a.area_ratio")?;
    let volts = p.si_value("chem.existing_s12_a.film_growth")?;
    // Silicon in dry oxygen at 1000 C (Deal and Grove 1965): x^2 + A x = B (t + tau), hours, um.
    let (a, b, tau) = (0.165, 0.0117, 0.37);
    let closed = |hours: f64| 0.5 * ((a * a + 4.0 * b * (hours + tau)).sqrt() - a);
    let grow = |hours: f64| {
        solve([closed(0.0)], hours / 2000.0, 2000, move |_, y| {
            [b / (2.0 * y[0] + a)]
        })
    };
    let film = grow(time / 3600.0);
    // Iron in water with air: oxygen has to diffuse through half a millimetre of still water.
    let supply = limiting_current_density(4, Q::new(0.25), Q::new(2.0e-9), Q::new(5.0e-4))
        .map_err(fail)?
        .value();
    // Loss of iron, m/s for a current density in A/m^2.
    let loss = |i: f64| i * 0.055_845 / (2.0 * FARADAY.value() * 7874.0);
    let year = 3.155_76e7;
    // Iron and copper joined: iron dissolves, oxygen is used up on both.
    let iron = ButlerVolmer::new(Q::new(1.0e-3), 0.5, 0.5, 2, Q::new(298.15)).map_err(fail)?;
    let joined = |ratio: f64| -> Result<(f64, f64), LabError> {
        // Potential of the pair against iron at rest, where the currents cancel.
        let oxygen = |e: f64| {
            // Charge transfer 0.6 V above, never more than what diffusion brings.
            let free = 1.0e-3 * ((0.6 - e) / 0.0514).exp();
            (1.0 + ratio) / (1.0 / free + 1.0 / supply)
        };
        let e = root(0.0, 0.59, |e| {
            iron.current_density(Q::new(e)).value() - oxygen(e)
        })?;
        Ok((e, iron.current_density(Q::new(e)).value()))
    };
    let alone = joined(0.0)?;
    let pair = joined(1.0)?;
    // Passive film: ions pulled through by the field, slowly dissolved on the outside.
    let skin = |volts: f64, seconds: f64| {
        // Time needed to reach a thickness, added up in small steps of the thickness.
        let rate = |x: f64| 4.0e-26 * ((3.9e-8 * volts / x).min(600.0).exp() - 30.0_f64.exp());
        let full = 3.9e-8 * volts / 30.0;
        let step = full / 20_000.0;
        let (mut x, mut t) = (0.05 * full, 0.0);
        while t < seconds && x < 0.9999 * full {
            t += step / rate(x + 0.5 * step);
            x += step;
        }
        x
    };
    let balance = |volts: f64| 3.9e-8 * volts / 30.0;
    Ok(LabOutput {
        series: vec![
            path_curve("oxide_thickness", "time (h)", "thickness (um)", &film, 0),
            curve(
                "iron_joined_to_copper",
                "area of copper over iron (1)",
                "loss of iron (mm per year)",
                (0.0, areas, 20),
                |r| joined(r).map_or(f64::NAN, |j| loss(j.1) * year * 1e3),
            ),
            curve(
                "passive_film",
                "potential (V)",
                "thickness of the film (nm)",
                (0.2 * volts, volts, 20),
                |v| 1e9 * skin(v, 1e4),
            ),
        ],
        checks: vec![
            converged(
                "oxide after ten hours at 1000 C (um)",
                O,
                "closed form of the linear-parabolic law",
                grow(10.0)[2000].1[0],
                closed(10.0),
                1e-8,
            ),
            converged(
                "power of the time in thick oxide (1)",
                O,
                "1/2: oxygen has to diffuse through the oxide",
                log_slope(&[(1e4, closed(1e4)), (1e6, closed(1e6))]),
                0.5,
                0.01,
            ),
            measured(
                "iron lost at 1 uA/cm^2 (um per year)",
                C,
                "11.6 (ASTM G102)",
                loss(0.01) * year * 1e6,
                11.6,
                0.1,
            ),
            measured(
                "loss of bare iron in still aerated water (mm per year)",
                C,
                "0.1-0.5 (handbooks)",
                loss(alone.1) * year * 1e3,
                0.35,
                0.2,
            ),
            converged(
                "loss of iron joined to as much copper over iron alone (1)",
                G,
                "2: all oxygen that reaches the copper costs iron as well",
                pair.1 / alone.1,
                2.0,
                0.06,
            ),
            converged(
                "film at 1 V after a few hours over the balance (1)",
                N,
                "thickness proportional to the potential",
                skin(1.0, 1e4) / balance(1.0),
                1.0,
                0.02,
            ),
            measured(
                "thickness per volt (nm)",
                N,
                "1.3-1.4 on aluminium (anodising ratio)",
                1e9 * balance(1.0),
                1.35,
                0.08,
            ),
        ],
        warnings: vec!["不動態の膜の係数はアルミニウムの 1 V あたりの厚さに合わせた値".into()],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "chem.rates_and_equilibrium",
            title: "化学反応、反応速度、活性化エネルギー、化学平衡、異性化、連鎖反応",
            terms: &[
                "PH-11-007",
                "PH-11-008",
                "PH-11-009",
                "PH-11-033",
                "PH-11-037",
                "PH-11-038",
            ],
            params: &[
                "chem.existing_s12_a.temperature",
                "chem.existing_s12_a.initiation",
            ],
            run: rates,
        },
        Lab {
            id: "chem.acids",
            title: "酸塩基反応、中和、加水分解、緩衝作用",
            terms: &["PH-11-014", "PH-11-015", "PH-11-035", "PH-11-041"],
            params: &["chem.existing_s12_a.acid", "chem.existing_s12_a.acidity"],
            run: acids,
        },
        Lab {
            id: "chem.oscillating_and_travelling",
            title: "振動反応と反応拡散系",
            terms: &["PH-11-030", "PH-11-032"],
            params: &[
                "chem.existing_s12_a.feed",
                "chem.existing_s12_a.excitability",
            ],
            run: patterns,
        },
        Lab {
            id: "chem.wasting_metal",
            title: "酸化、腐食、不動態化、ガルバニック腐食",
            terms: &["PH-11-012", "PH-11-028", "PH-11-050", "PH-11-051"],
            params: &[
                "chem.existing_s12_a.oxide_time",
                "chem.existing_s12_a.area_ratio",
                "chem.existing_s12_a.film_growth",
            ],
            run: wasting,
        },
    ]
}
