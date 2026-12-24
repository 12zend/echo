//! Labs of T-0446: chaos, patterns, synchrony, flocks, jams, critical points and rough shapes, on
//! the models `dynamics`, `reaction_diffusion`, `collective` and `statistical`.

use core::f64::consts::PI;
use std::sync::OnceLock;

use echo_core::rng::Rng;
use echo_core::units::Quantity as Q;
use echo_lab::quick::{
    analytic, converged, curve, fail, invariant, log_slope, map, measured, root, solve,
};
use echo_lab::{Lab, LabError, LabOutput, Series};
use echo_params::ParamSet;

use crate::collective::kuramoto::{self, FrequencyDistribution, KuramotoSystem};
use crate::collective::traffic::{IdmParams, IdmRing};
use crate::collective::vicsek::{Vicsek, VicsekParams};
use crate::dynamics::ode::{Lorenz, Pendulum};
use crate::reaction_diffusion::{GrayScott, Grid, ReactionDiffusion, linear};
use crate::statistical::{critical, fractal, percolation, powerlaw, selfsim, stochastic};

fn chaos(p: &ParamSet) -> Result<LabOutput, LabError> {
    const N: &[&str] = &["PH-19-001"];
    const C: &[&str] = &["PH-19-002"];
    const S: &[&str] = &["PH-19-003"];
    let release = p.si_value("complex.existing_s19_a.release_angle")?;
    let rho = p.si_value("complex.existing_s19_a.heating")?;
    let bob = Pendulum::new(Q::new(1.0), Q::new(9.806_65)).map_err(fail)?;
    let small = bob.small_amplitude_period().value();
    let period = |a: f64| {
        bob.period_elliptic(Q::new(a))
            .map_or(f64::NAN, |t| t.value())
    };
    let watched = bob
        .period_numerical(Q::new(2.5), Q::new(1e-4))
        .map_err(fail)?
        .value();
    let run = |rho: f64, shift: f64| {
        solve([1.0 + shift, 1.0, 20.0], 0.005, 8000, move |_, y| {
            [
                10.0 * (y[1] - y[0]),
                y[0] * (rho - y[2]) - y[1],
                y[0] * y[1] - 8.0 / 3.0 * y[2],
            ]
        })
    };
    let (path, near) = (run(rho, 0.0), run(rho, 1e-8));
    let gap = |i: usize| {
        (0..3)
            .map(|k| (path[i].1[k] - near[i].1[k]).powi(2))
            .sum::<f64>()
            .sqrt()
            .max(1e-16)
    };
    let spectrum = Lorenz::standard()
        .lyapunov_spectrum(
            [Q::new(1.0), Q::new(1.0), Q::new(20.0)],
            Q::new(0.01),
            Q::new(20.0),
            Q::new(400.0),
        )
        .map_err(fail)?
        .map(|v| v.value());
    let calm = run(10.0, 0.0);
    // Growth of a tiny difference before it is as large as the orbit.
    let (a, b) = (run(28.0, 0.0), run(28.0, 1e-8));
    let part = |i: usize| {
        (0..3)
            .map(|k| (a[i].1[k] - b[i].1[k]).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let spread = (part(3000) / part(200)).ln() / 14.0;
    Ok(LabOutput {
        series: vec![
            curve(
                "period_over_swing",
                "angle of release (rad)",
                "period over that of small swings (1)",
                (0.01, release, 40),
                |a| period(a) / small,
            ),
            Series::new(
                "butterfly",
                "x (1)",
                "z (1)",
                path.iter().step_by(8).map(|s| (s.1[0], s.1[2])).collect(),
            ),
            Series::new(
                "two_nearly_equal_starts",
                "time (1)",
                "log10 of their distance (1)",
                (0..8000)
                    .step_by(40)
                    .map(|i| (path[i].0, gap(i).log10()))
                    .collect(),
            ),
        ],
        checks: vec![
            converged(
                "period of a pendulum released at 2.5 rad, step by step (s)",
                N,
                "elliptic integral; 1.7 times that of small swings",
                watched,
                period(2.5),
                1e-3,
            ),
            measured(
                "largest growth rate of small differences in Lorenz's model (1)",
                C,
                "0.906 (Sprott 2003)",
                spectrum[0],
                0.906,
                0.03,
            ),
            invariant(
                "sum of the three growth rates (1)",
                C,
                "volume shrinks by -(sigma + 1 + beta) = -13.667",
                spectrum.iter().sum(),
                -41.0 / 3.0,
                1e-3,
            ),
            converged(
                "resting place for weak heating, rho = 10 (1)",
                C,
                "x = sqrt(beta (rho - 1)): no chaos there",
                calm[8000].1[0].abs(),
                24.0_f64.sqrt(),
                1e-6,
            ),
            converged(
                "growth rate seen between two starts 1e-8 apart (1)",
                S,
                "on average the largest exponent; one path scatters",
                spread,
                0.906,
                0.25,
            ),
        ],
        ..LabOutput::default()
    })
}

fn patterns(p: &ParamSet) -> Result<LabOutput, LabError> {
    const P: &[&str] = &["PH-19-006"];
    const T: &[&str] = &["PH-19-007"];
    let feed = p.si_value("complex.existing_s19_a.feed")?;
    let grid = Grid::new(128, 128, Q::new(1.0)).map_err(fail)?;
    // Gray and Scott with a few seeds in the middle.
    let rng = Rng::new(19_006, 0);
    let mut soup = ReactionDiffusion::new(
        grid,
        Q::new(0.16),
        Q::new(0.08),
        GrayScott { feed, kill: 0.06 },
    );
    for j in 0..128 {
        for i in 0..128 {
            let seeded = (0..12).any(|k| {
                let u = |d: u32| 128.0 * rng.uniform_f64(k, 0, d);
                f64::hypot(i as f64 - u(0), j as f64 - u(1)) < 4.0
            });
            soup.set(i, j, if seeded { [0.5, 0.25] } else { [1.0, 0.0] });
        }
    }
    for _ in 0..3500 {
        soup.step(Q::new(1.0));
    }
    // Turing's instability: linear growth against a small wave in the full equations.
    let (a, b, d) = (0.1, 0.9, [1.0, 40.0]);
    let kinetics = || crate::reaction_diffusion::Schnakenberg { a, b };
    let rest = kinetics().steady_state();
    let jac = [
        [2.0 * rest[0] * rest[1] - 1.0, rest[0] * rest[0]],
        [-2.0 * rest[0] * rest[1], -rest[0] * rest[0]],
    ];
    let line = Grid::new(64, 4, Q::new(0.25)).map_err(fail)?;
    let grown = |mode: usize| -> f64 {
        let mut s = ReactionDiffusion::new(line, Q::new(d[0]), Q::new(d[1]), kinetics());
        for j in 0..4 {
            for i in 0..64 {
                let w = 1e-6 * (2.0 * PI * mode as f64 * i as f64 / 64.0).cos();
                s.set(i, j, [rest[0] + w, rest[1] - 0.3 * w]);
            }
        }
        let size = |s: &ReactionDiffusion<crate::reaction_diffusion::Schnakenberg>| {
            (0..64)
                .map(|i| {
                    (s.field(0).get(i, 0) - rest[0])
                        * (2.0 * PI * mode as f64 * i as f64 / 64.0).cos()
                })
                .sum::<f64>()
                .abs()
        };
        let dt = 3e-4;
        for _ in 0..16_000 {
            s.step(Q::new(dt));
        }
        let first = size(&s);
        for _ in 0..10_000 {
            s.step(Q::new(dt));
        }
        (size(&s) / first).ln() / 3.0
    };
    static GROWN: OnceLock<f64> = OnceLock::new();
    let grown_wave = *GROWN.get_or_init(|| grown(2));
    let predicted = linear::growth_rate(jac, d, linear::discrete_mu(&line, 2, 0));
    let best = linear::most_unstable_wavenumber(jac, d, 3.0, 6000).map_or(f64::NAN, |b| b.0);
    // Edges of the band of growing waves: determinant zero.
    let edge = |lo: f64, hi: f64| {
        root(lo, hi, |k| {
            let m = k * k;
            (jac[0][0] - m * d[0]) * (jac[1][1] - m * d[1]) - jac[0][1] * jac[1][0]
        })
    };
    let (low, high) = (edge(0.0, best)?, edge(best, 3.0)?);
    let (first, last) = (
        soup.field(1).total(),
        (0..128 * 128)
            .map(|k| soup.field(1).get(k % 128, k / 128))
            .fold(0.0, f64::max),
    );
    Ok(LabOutput {
        images: vec![map(
            "spots_and_stripes",
            "2 つの物質の反応と拡散でひとりでにできる模様（2 つめの物質の濃度、0–0.4）",
            (256, 256),
            (0.0, 0.4),
            |x, y| {
                soup.field(1).get(
                    ((x * 128.0) as usize).min(127),
                    ((y * 128.0) as usize).min(127),
                )
            },
        )?],
        series: vec![curve(
            "growth_of_waves",
            "wavenumber (1)",
            "growth rate (1)",
            (0.0, 1.5, 80),
            |k| linear::growth_rate(jac, d, k * k),
        )],
        checks: vec![
            invariant(
                "the pattern lives: largest over mean concentration above two (1)",
                P,
                "an even mixture would give one",
                f64::from(u8::from(last > 2.0 * first / 16_384.0)),
                1.0,
                0.0,
            ),
            converged(
                "growth rate of a wave of eight units in the full equations (1)",
                T,
                "eigenvalue of the linear problem (Turing 1952)",
                grown_wave,
                predicted,
                2e-3,
            ),
            invariant(
                "the same mixture without diffusion rests (1)",
                T,
                "trace negative, determinant positive: diffusion makes the pattern",
                f64::from(u8::from(
                    jac[0][0] + jac[1][1] < 0.0 && linear::growth_rate(jac, d, 0.0) < 0.0,
                )),
                1.0,
                0.0,
            ),
            converged(
                "fastest wave lies inside the band of growing waves (1)",
                T,
                "band from the zeros of the determinant",
                f64::from(u8::from(low < best && best < high)),
                1.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

fn together(p: &ParamSet) -> Result<LabOutput, LabError> {
    const S: &[&str] = &["PH-19-008"];
    const M: &[&str] = &["PH-19-009"];
    const F: &[&str] = &["PH-19-010"];
    const J: &[&str] = &["PH-19-011"];
    let pull = p.si_value("complex.existing_s19_a.coupling")?;
    let noise = p.si_value("complex.existing_s19_a.flock_noise")?;
    let crowd = p.si_value("complex.existing_s19_a.cars")?;
    // Oscillators with different speeds; the threshold is twice the half width of the speeds.
    let spread = FrequencyDistribution::lorentzian(Q::new(0.5)).map_err(fail)?;
    let edge = spread.critical_coupling().map_err(fail)?.value();
    let rng = Rng::new(19_008, 0);
    let order = |pull: f64| -> Result<Vec<(f64, f64)>, LabError> {
        let speeds = spread.sample(1500, &rng).map_err(fail)?;
        let mut s = KuramotoSystem::new_random(speeds, 5).map_err(fail)?;
        let mut out = Vec::new();
        for i in 0..80 {
            out.push((0.5 * f64::from(i), s.order_parameter().value()));
            s.integrate(Q::new(pull * edge), Q::new(0.05), 10)
                .map_err(fail)?;
        }
        Ok(out)
    };
    let here = order(pull)?;
    let known = order(2.0)?;
    let late = known[50..].iter().map(|v| v.1).sum::<f64>() / 30.0;
    let theory = kuramoto::lorentzian_stationary_order(Q::new(0.5), Q::new(2.0 * edge))
        .map_err(fail)?
        .value();
    let flock = |noise: f64| -> Result<(Vicsek, f64), LabError> {
        let mut v = Vicsek::new(
            VicsekParams {
                count: 400,
                box_length: Q::new(7.0),
                speed: Q::new(0.03),
                interaction_radius: Q::new(1.0),
                noise_amplitude: noise * 2.0 * PI,
                dt: Q::new(1.0),
            },
            19_010,
        )
        .map_err(fail)?;
        let mut sum = 0.0;
        for i in 0..500 {
            v.step();
            if i >= 300 {
                sum += v.order_parameter().value() / 200.0;
            }
        }
        Ok((v, sum))
    };
    let (birds, _) = flock(noise)?;
    // Runs that do not depend on the parameters are done once per process.
    static FLOCKS: OnceLock<[f64; 2]> = OnceLock::new();
    let [tight, loose] = match FLOCKS.get() {
        Some(v) => *v,
        None => *FLOCKS.get_or_init(|| [0.05, 1.0].map(|n| flock(n).map_or(f64::NAN, |f| f.1))),
    };
    let spots = birds.positions();
    // Cars on a ring of 1 km that follow each other; one brakes a little at the start.
    let drivers = IdmParams {
        desired_speed: Q::new(30.0),
        time_headway: Q::new(1.0),
        min_gap: Q::new(2.0),
        max_acceleration: Q::new(0.6),
        comfortable_deceleration: Q::new(1.5),
        vehicle_length: Q::new(5.0),
        exponent: Q::new(4.0),
    };
    let drive = |crowd: f64| -> Result<(Vec<Vec<f64>>, f64), LabError> {
        let n = ((1000.0 * crowd).round() as usize).max(2);
        let space = 1000.0 / n as f64;
        let start: Vec<_> = (0..n)
            .map(|i| {
                Q::new(
                    space * i as f64
                        + if i == 0 {
                            0.3 * (space - 5.0).min(3.0)
                        } else {
                            0.0
                        },
                )
            })
            .collect();
        // Everybody starts with the speed that fits the gap.
        let fit = root(0.0, 29.99, |v| {
            drivers
                .acceleration(Q::new(v), Q::new(space - 5.0), Q::new(0.0))
                .map_or(f64::NAN, |a| a.value())
        })
        .unwrap_or(0.0);
        let mut ring =
            IdmRing::new(drivers, Q::new(1000.0), start, vec![Q::new(fit); n]).map_err(fail)?;
        let mut rows = Vec::new();
        for i in 0..6000 {
            if i % 25 == 0 {
                let mut row = vec![f64::NAN; 200];
                for (x, v) in ring.positions().iter().zip(ring.speeds()) {
                    row[((x.value() / 5.0) as usize).min(199)] = v.value();
                }
                // Colour the road behind each car with its speed.
                let mut last = row
                    .iter()
                    .rev()
                    .copied()
                    .find(|v| !v.is_nan())
                    .unwrap_or(0.0);
                for v in row.iter_mut().rev() {
                    if v.is_nan() {
                        *v = last;
                    } else {
                        last = *v;
                    }
                }
                rows.push(row);
            }
            ring.step(Q::new(0.1)).map_err(fail)?;
        }
        let v: Vec<f64> = ring.speeds().iter().map(|v| v.value()).collect();
        let mean = v.iter().sum::<f64>() / n as f64;
        Ok((
            rows,
            (v.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / n as f64).sqrt(),
        ))
    };
    let (rows, _) = drive(crowd)?;
    let (_, dense) = drive(0.05)?;
    let (_, thin) = drive(0.012)?;
    Ok(LabOutput {
        images: vec![map(
            "stop_and_go_waves",
            "輪になった 1 km の道路（横）と 10 分間（上へ）。その場所の車の速さ（0–20 m/s、暗い所が止まった車の列）",
            (200, 240),
            (0.0, 20.0),
            |x, y| rows[((y * 240.0) as usize).min(239)][((x * 200.0) as usize).min(199)],
        )?],
        series: vec![
            Series::new("synchrony", "time (1)", "share in step (1)", here),
            Series::new(
                "flock",
                "x (1)",
                "y (1)",
                spots.iter().map(|s| (s.0.value(), s.1.value())).collect(),
            ),
        ],
        checks: vec![
            analytic(
                "coupling needed for synchrony over the half width of the speeds (1)",
                S,
                "2 (Kuramoto 1975)",
                edge / 0.5,
                2.0,
                1e-9,
            ),
            converged(
                "share in step at twice the threshold (1)",
                S,
                "sqrt(1 - Kc / K) = 0.707",
                late,
                theory,
                0.04,
            ),
            invariant(
                "common heading with little noise (1)",
                F,
                "local copying is enough for a flock",
                f64::from(u8::from(tight > 0.9)),
                1.0,
                0.0,
            ),
            invariant(
                "common heading with complete noise (1)",
                M,
                "random walkers: about sqrt(pi / N) / 2 = 0.044",
                loose,
                0.044,
                0.015,
            ),
            invariant(
                "a small push grows to waves in dense traffic and dies in thin traffic (1)",
                J,
                "jams out of nothing (Sugiyama et al. 2008 with real cars on a ring)",
                f64::from(u8::from(dense > 1.0 && thin < 0.1)),
                1.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

fn thresholds(p: &ParamSet) -> Result<LabOutput, LabError> {
    const P: &[&str] = &["PH-19-013"];
    const C: &[&str] = &["PH-19-014"];
    const L: &[&str] = &["PH-19-015"];
    let open = p.si_value("complex.existing_s19_a.open_share")?;
    let heat = p.si_value("complex.existing_s19_a.spin_temperature")?;
    let side = 128;
    let clusters =
        percolation::site_clusters_2d(side, Q::new((open + 0.05).min(0.99)), 7).map_err(fail)?;
    let biggest = clusters.sizes.iter().copied().max().unwrap_or(1);
    let limit = percolation::estimate_bond_threshold_2d(48, 400, 3)
        .map_err(fail)?
        .value();
    let cross = |p: f64| {
        percolation::bond_spanning_probability_2d(24, Q::new(p), 120, 11)
            .map_or(f64::NAN, |v| v.value())
    };
    // Magnet of 24 x 24 spins; energies in units of J.
    let kb = critical::BOLTZMANN_CONSTANT;
    let magnet =
        |t: f64| critical::wolff_ising_2d(24, Q::new(kb), Q::new(t), 400, 1500, 9).map_err(fail);
    let cold = magnet(2.0)?;
    let exact = critical::onsager_yang_magnetization(Q::new(kb), Q::new(2.0))
        .map_err(fail)?
        .value();
    let energy = critical::onsager_energy_per_site(Q::new(kb), Q::new(2.0))
        .map_err(fail)?
        .value()
        / kb;
    let order = |t: f64| {
        critical::onsager_yang_magnetization(Q::new(kb), Q::new(t)).map_or(0.0, |m| m.value())
    };
    let edge = critical::critical_temperature_reduced().value();
    let power = log_slope(&[
        (1e-5, order(edge * (1.0 - 1e-5))),
        (1e-4, order(edge * (1.0 - 1e-4))),
    ]);
    let sample = powerlaw::pareto_sample(20_000, Q::new(2.5), 1.0, 4).map_err(fail)?;
    let fit = powerlaw::mle_alpha(&sample, 1.0)
        .map_err(fail)?
        .alpha
        .value();
    Ok(LabOutput {
        images: vec![map(
            "clusters",
            "でたらめに開いた点のつながり。明るいほど大きなかたまり（最大のかたまりに対する大きさの対数、閉じた点は 0）",
            (256, 256),
            (0.0, 1.0),
            |x, y| {
                let k = |v: f64| ((v * side as f64) as usize).min(side - 1);
                let label = clusters.labels[k(y) * side + k(x)] as usize;
                if label == 0 {
                    0.0
                } else {
                    (f64::from(clusters.sizes[label - 1]) + 1.0).ln()
                        / (f64::from(biggest) + 1.0).ln()
                }
            },
        )?],
        series: vec![
            curve(
                "chance_to_cross",
                "open share of the links (1)",
                "chance of a way through (1)",
                (open - 0.15, open + 0.15, 13),
                cross,
            ),
            curve(
                "magnetisation",
                "temperature kT/J",
                "order (1)",
                (0.5 * heat, 1.2 * heat, 60),
                order,
            ),
        ],
        checks: vec![
            converged(
                "open share at which a way through appears (1)",
                P,
                "1/2 for links of a square net (Kesten 1980)",
                limit,
                0.5,
                0.015,
            ),
            converged(
                "order of 24 x 24 spins at kT/J = 2 (1)",
                C,
                "exact solution (Onsager 1944; Yang 1952)",
                cold.abs_magnetization.value(),
                exact,
                0.012,
            ),
            converged(
                "energy per spin at kT/J = 2 (J)",
                C,
                "exact solution",
                cold.energy_per_site.value() / kb,
                energy,
                0.02,
            ),
            analytic(
                "temperature at which the order vanishes (kT/J)",
                C,
                "2 / ln(1 + sqrt 2)",
                edge,
                2.0 / (1.0 + 2.0_f64.sqrt()).ln(),
                1e-12,
            ),
            converged(
                "power with which the order vanishes (1)",
                L,
                "1/8",
                power,
                0.125,
                1e-3,
            ),
            converged(
                "exponent found from 20000 samples of a power law (1)",
                L,
                "maximum likelihood gives back 2.5; standard error 0.011",
                fit,
                2.5,
                0.04,
            ),
        ],
        ..LabOutput::default()
    })
}

fn rough(p: &ParamSet) -> Result<LabOutput, LabError> {
    const S: &[&str] = &["PH-19-016"];
    const F: &[&str] = &["PH-19-017"];
    const R: &[&str] = &["PH-19-018"];
    let hurst = p.si_value("complex.existing_s19_a.roughness")?;
    let back = p.si_value("complex.existing_s19_a.restoring")?;
    let (n, side) = (3000, 257);
    let cluster = fractal::dla_2d(n, 17).map_err(fail)?;
    let far = cluster
        .positions
        .iter()
        .map(|q| {
            f64::hypot(
                q.0 as f64 - cluster.center.0 as f64,
                q.1 as f64 - cluster.center.1 as f64,
            )
        })
        .fold(0.0, f64::max);
    let size = fractal::mass_radius_dimension(&cluster, 0.12 * far, 0.6 * far)
        .map_err(fail)?
        .value();
    let ridge = |h: f64| selfsim::fbm_spectral_synthesis(256, Q::new(h), 5).map_err(fail);
    let mine = ridge(hurst)?;
    let known = ridge(0.8)?;
    let step =
        |f: &[f64], lag: usize| selfsim::structure_function(f, lag).map_or(f64::NAN, |v| v.value());
    // A thing pulled back to zero and kicked about: spread at rest D / gamma.
    let walk = |back: f64| {
        stochastic::ou_euler_maruyama(
            Q::new(back),
            Q::new(0.5),
            Q::new(3.0),
            Q::new(0.005),
            1600,
            3000,
            21,
        )
        .map_err(fail)
    };
    let ends: Vec<f64> = walk(1.0)?.iter().map(|v| v.value()).collect();
    let spread = |v: &[f64]| {
        let m = v.iter().sum::<f64>() / v.len() as f64;
        v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len() as f64
    };
    let shown: Vec<f64> = walk(back)?.iter().map(|v| v.value()).collect();
    let share = |v: &[f64], x: f64| {
        v.iter().filter(|a| (**a - x).abs() < 0.15).count() as f64 / v.len() as f64 / 0.3
    };
    Ok(LabOutput {
        images: vec![map(
            "grown_cluster",
            "ふらふら歩いてきた粒がくっついて育った樹枝（粒のある所が 1）",
            (side, side),
            (0.0, 1.0),
            |x, y| {
                let at = |v: f64, c: usize| (c as f64 + (v - 0.5) * 2.1 * far) as isize;
                let (i, j) = (at(x, cluster.center.0), at(y, cluster.center.1));
                let l = cluster.l as isize;
                if (0..l).contains(&i) && (0..l).contains(&j) {
                    f64::from(u8::from(cluster.occupied[(j * l + i) as usize]))
                } else {
                    0.0
                }
            },
        )?],
        series: vec![
            Series::new(
                "rough_ridge",
                "place (1)",
                "height (1)",
                mine[..256]
                    .iter()
                    .enumerate()
                    .map(|(i, v)| (i as f64, *v))
                    .collect(),
            ),
            curve(
                "spread_of_the_pulled_walk",
                "place (1)",
                "probability density (1)",
                (-2.5, 2.5, 41),
                |x| share(&shown, x),
            ),
        ],
        checks: vec![
            converged(
                "power of the distance in the height differences (1)",
                S,
                "H = 0.8: the surface looks the same at every scale",
                0.5 * log_slope(&[(1.0, step(&known, 1)), (4.0, step(&known, 4))]),
                0.8,
                0.08,
            ),
            measured(
                "dimension of the grown cluster (1)",
                F,
                "1.71 (Witten and Sander 1981); small clusters scatter by 0.1",
                size,
                1.71,
                0.12,
            ),
            converged(
                "spread of the pulled walk at rest (1)",
                R,
                "D / gamma = 0.5",
                spread(&ends),
                0.5,
                0.05,
            ),
            converged(
                "mean of the pulled walk after 8 time units (1)",
                R,
                "3 exp(-8): the start is forgotten",
                ends.iter().sum::<f64>() / ends.len() as f64,
                0.0,
                0.05,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "complex.chaos",
            title: "非線形応答、カオス、初期値鋭敏性",
            terms: &["PH-19-001", "PH-19-002", "PH-19-003"],
            params: &[
                "complex.existing_s19_a.release_angle",
                "complex.existing_s19_a.heating",
            ],
            run: chaos,
        },
        Lab {
            id: "complex.patterns",
            title: "パターン形成とチューリングパターン",
            terms: &["PH-19-006", "PH-19-007"],
            params: &["complex.existing_s19_a.feed"],
            run: patterns,
        },
        Lab {
            id: "complex.together",
            title: "同期、集団運動、群れ、渋滞",
            terms: &["PH-19-008", "PH-19-009", "PH-19-010", "PH-19-011"],
            params: &[
                "complex.existing_s19_a.coupling",
                "complex.existing_s19_a.cars",
                "complex.existing_s19_a.flock_noise",
            ],
            run: together,
        },
        Lab {
            id: "complex.thresholds",
            title: "パーコレーション、臨界現象、べき乗則",
            terms: &["PH-19-013", "PH-19-014", "PH-19-015"],
            params: &[
                "complex.existing_s19_a.open_share",
                "complex.existing_s19_a.spin_temperature",
            ],
            run: thresholds,
        },
        Lab {
            id: "complex.rough_shapes",
            title: "自己相似、フラクタル、確率過程",
            terms: &["PH-19-016", "PH-19-017", "PH-19-018"],
            params: &[
                "complex.existing_s19_a.roughness",
                "complex.existing_s19_a.restoring",
            ],
            run: rough,
        },
    ]
}
