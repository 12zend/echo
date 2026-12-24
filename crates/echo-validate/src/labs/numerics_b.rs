//! Labs of T-0415: model error and uncertainty, coupling and stiffness, scales, conservation and
//! the CFL condition, symplectic integration, contacts, adaptive grids and turbulence closures.

use core::f64::consts::PI;

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::units::{Acceleration, Length, Mass, Time, Velocity};
use echo_lab::quick::{analytic, converged, curve, invariant, log_slope};
use echo_lab::{Lab, LabError, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::numerics_b as nb;

const G: Acceleration = Acceleration::new(9.806_65);

fn uncertainty(p: &ParamSet) -> Result<LabOutput, LabError> {
    const M: &[&str] = &["PH-30-017"];
    const U: &[&str] = &["PH-30-018"];
    let amplitude = p.si_value("validate.numerics_b.amplitude")?;
    let sw = p.si_value("validate.numerics_b.width_sigma")?;
    let l = Length::new(1.0);
    let small = nb::small_angle_period(l, G).map_err(lab_err)?.value();
    let error =
        |a: f64| nb::exact_pendulum_period(l, G, a).map_or(f64::NAN, |t| 1.0 - small / t.value());
    // Integrated swing, independent of the elliptic integral.
    let k = G.value();
    let path = echo_lab::quick::solve([amplitude, 0.0], 1e-3, 6000, |_, y| [y[1], -k * y[0].sin()]);
    let i = path
        .windows(2)
        .position(|w| w[0].1[0] > 0.0 && w[1].1[0] <= 0.0)
        .ok_or_else(|| LabError("no crossing".into()))?;
    let (a, b) = (path[i], path[i + 1]);
    let period = 4.0 * (a.0 + 1e-3 * a.1[0] / (a.1[0] - b.1[0]));
    let sh = 0.01;
    let linear = nb::linear_area_variance(2.0, 1.0, sw, sh);
    let (_, sampled, _) = nb::monte_carlo_area(2.0, 1.0, sw, sh, 200_000, 7).map_err(lab_err)?;
    Ok(LabOutput {
        series: vec![
            curve(
                "small_angle_error",
                "amplitude (rad)",
                "error of the small-angle period (1)",
                (0.02, 1.5 * amplitude, 60),
                error,
            ),
            curve(
                "area_uncertainty",
                "uncertainty of the width (m)",
                "uncertainty of the area (m^2)",
                (0.0, 2.0 * sw, 40),
                |s| nb::linear_area_variance(2.0, 1.0, s, sh).sqrt(),
            ),
        ],
        checks: vec![
            converged(
                "model error at the chosen amplitude (1)",
                M,
                "period timed from an integration of the full equation",
                error(amplitude),
                1.0 - small / period,
                2e-5,
            ),
            analytic(
                "leading term of the model error (1/rad^2)",
                M,
                "series of the elliptic integral: theta^2 / 16",
                error(0.05) / 0.0025,
                1.0 / 16.0,
                2e-3,
            ),
            converged(
                "variance of the area, propagation over sampling (1)",
                U,
                "200 000 samples of independent normal errors; one sigma is 0.3 %",
                linear / sampled,
                1.0,
                0.012,
            ),
        ],
        ..LabOutput::default()
    })
}

fn coupling(p: &ParamSet) -> Result<LabOutput, LabError> {
    const C: &[&str] = &["PH-30-019"];
    const S: &[&str] = &["PH-30-021"];
    let k = p.si_value("validate.numerics_b.exchange_rate")?;
    let fast = p.si_value("validate.numerics_b.fast_rate")?;
    let (a, b) = (0.5, 2.0);
    // Reference: Runge-Kutta solution of the unsplit system.
    let exact = echo_lab::quick::solve([1.0, 0.0], 1e-3, 1000, |_, y| {
        [
            -a * y[0] - k * y[0] + k * y[1],
            -b * y[1] + k * y[0] - k * y[1],
        ]
    })[1000]
        .1;
    let error = |steps: usize| {
        let y = nb::strang_coupled_solution([1.0, 0.0], a, b, k, 1.0 / steps as f64, steps);
        (y[0] - exact[0]).hypot(y[1] - exact[1])
    };
    let points: Vec<(f64, f64)> = [4, 8, 16, 32]
        .iter()
        .map(|n| (1.0 / f64::from(*n), error(*n as usize)))
        .collect();
    let slow = 1.0;
    let ratio = nb::stiffness_ratio(&[-slow, -fast]).map_err(lab_err)?;
    let dt = 0.05;
    let implicit = nb::backward_euler_decay(-fast, 1.0, Time::new(dt), 20).map_err(lab_err)?;
    let explicit =
        nb::explicit_euler_decay(-fast, 1.0, Time::new(2.02 / fast), 400).map_err(lab_err)?;
    let inside =
        nb::explicit_euler_decay(-fast, 1.0, Time::new(1.98 / fast), 400).map_err(lab_err)?;
    let grown = |v: &[f64]| v.last().map_or(f64::NAN, |x| x.abs().log10());
    Ok(LabOutput {
        series: vec![
            Series::new(
                "splitting_error",
                "log10 of the step (s)",
                "log10 of the error",
                points.iter().map(|(h, e)| (h.log10(), e.log10())).collect(),
            ),
            curve(
                "implicit_damping",
                "step times fast rate (1)",
                "factor of the fast part per implicit step (1)",
                (0.0, dt * fast, 50),
                |z| 1.0 / (1.0 + z),
            ),
        ],
        checks: vec![
            converged(
                "order of the split coupling (1)",
                C,
                "symmetric splitting is second order; reference is the unsplit system",
                log_slope(&points),
                2.0,
                0.06,
            ),
            invariant(
                "change of the total through the exchange step (1)",
                C,
                "the exchange process only moves the quantity between the parts",
                nb::coupled_sum_drift(k, 0.1, 200).abs(),
                0.0,
                1e-12,
            ),
            analytic(
                "stiffness ratio (1)",
                S,
                "fastest over slowest decay rate",
                ratio,
                fast / slow,
                1e-12,
            ),
            analytic(
                "fast part after one implicit step (1)",
                S,
                "1 / (1 + rate dt), stable for any step",
                implicit[1],
                1.0 / (1.0 + fast * dt),
                1e-12,
            ),
            analytic(
                "growth of the explicit scheme 1 % past its limit (decades in 400 steps)",
                S,
                "amplification |1 - rate dt| = 1.02",
                grown(&explicit),
                400.0 * 1.02_f64.log10(),
                1e-9,
            ),
            analytic(
                "decay of the explicit scheme 1 % inside its limit (decades in 400 steps)",
                S,
                "amplification 0.98",
                grown(&inside),
                400.0 * 0.98_f64.log10(),
                1e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

fn conservation(p: &ParamSet) -> Result<LabOutput, LabError> {
    const M: &[&str] = &["PH-30-020"];
    const C: &[&str] = &["PH-30-022"];
    const F: &[&str] = &["PH-30-024"];
    let courant = p.si_value("validate.numerics_b.courant")?;
    // Gas-like particles binned into cells: mass and momentum must survive the change of scale.
    let rng = Rng::new(415, 0);
    let mut particles =
        nb::uniform_lattice(12, Length::new(1.0), Mass::new(2.0)).map_err(lab_err)?;
    let mut momentum = [0.0; 3];
    for (i, q) in particles.iter_mut().enumerate() {
        let v = |d| nb::normal_sample(&rng, i as u32, 0, d);
        q.velocity_m_s = Vec3::new(v(0) + 3.0, v(2), v(4));
        momentum[0] += q.mass.value() * q.velocity_m_s.x;
        momentum[1] += q.mass.value() * q.velocity_m_s.y;
        momentum[2] += q.mass.value() * q.velocity_m_s.z;
    }
    let cells = nb::coarse_grain_particles(&particles, 3, Length::new(1.0)).map_err(lab_err)?;
    let mass: f64 = cells.iter().map(|c| c.mass.value()).sum();
    let px: f64 = cells.iter().map(|c| c.momentum.x).sum();
    let py: f64 = cells.iter().map(|c| c.momentum.y).sum();
    let pz: f64 = cells.iter().map(|c| c.momentum.z).sum();
    let run = |n: usize| {
        nb::advect_gaussian_fv(
            Velocity::new(1.0),
            Length::new(1.0),
            n,
            Time::new(0.4),
            courant,
            Length::new(0.08),
        )
        .map_err(lab_err)
    };
    let l1 = |n: usize| -> Result<f64, LabError> {
        let r = run(n)?;
        let (dx, dt) = (r.dx.value(), r.dt.value());
        let steps = (0.4 / dt).ceil();
        Ok(r.final_profile
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let x = (i as f64 + 0.5) * dx;
                let e = nb::translated_gaussian(
                    x,
                    Length::new(1.0),
                    Velocity::new(1.0),
                    steps * dt,
                    Length::new(0.08),
                );
                (v - e).abs() * dx
            })
            .sum())
    };
    let r = run(200)?;
    let sum = |v: &[f64]| v.iter().sum::<f64>() * r.dx.value();
    // Shortest wave: upwind amplification |1 - 2 C|, one at C = 1.
    let limit = nb::critical_courant(49, 100, 100).map_err(lab_err)?;
    let fine = l1(1600)?;
    let order = if fine > 1e-9 {
        (l1(800)? / fine).log2()
    } else {
        1.0 // exact shift at C = 1
    };
    Ok(LabOutput {
        series: vec![
            Series::new(
                "advected_pulse",
                "x (m)",
                "value (1)",
                r.final_profile
                    .iter()
                    .enumerate()
                    .map(|(i, v)| ((i as f64 + 0.5) * r.dx.value(), *v))
                    .collect(),
            ),
            curve(
                "upwind_amplification",
                "Courant number",
                "factor of the shortest wave per step (1)",
                (0.0, 1.5, 60),
                |c| (1.0 - 2.0 * c).abs(),
            ),
        ],
        checks: vec![
            invariant(
                "mass lost by coarse graining (kg)",
                M,
                "sums over cells and over particles",
                mass - 2.0 * particles.len() as f64,
                0.0,
                1e-9,
            ),
            invariant(
                "momentum lost by coarse graining (kg m/s)",
                M,
                "sums over cells and over particles, all components",
                (px - momentum[0]).abs() + (py - momentum[1]).abs() + (pz - momentum[2]).abs(),
                0.0,
                1e-8,
            ),
            converged(
                "largest stable Courant number found by growth (1)",
                C,
                "von Neumann analysis of the upwind scheme: 1",
                limit,
                1.0,
                1e-3,
            ),
            invariant(
                "change of the advected total (1)",
                F,
                "what leaves a cell enters its neighbour",
                sum(&r.final_profile) - sum(&r.initial),
                0.0,
                1e-12,
            ),
            converged(
                "order of the upwind error for a smooth pulse (1)",
                F,
                "first-order scheme, 800 and 1600 cells",
                order,
                1.0,
                0.08,
            ),
        ],
        ..LabOutput::default()
    })
}

fn motion(p: &ParamSet) -> Result<LabOutput, LabError> {
    const S: &[&str] = &["PH-30-023"];
    const D: &[&str] = &["PH-30-025"];
    const R: &[&str] = &["PH-30-026"];
    let per = p.si_value("validate.numerics_b.steps_per_period")?;
    let mu = p.si_value("validate.numerics_b.friction")?;
    let omega = 2.0 * PI;
    let h = 1.0 / per;
    let steps = (1000.0 * per) as usize;
    let (x, v) = nb::verlet_oscillator(omega, 1.0, Time::new(h), steps).map_err(lab_err)?;
    let energy = |x: f64, v: f64| (v * v + (omega * x).powi(2)) / (omega * omega);
    let tail = steps - per as usize..steps;
    let swing = |r: core::ops::Range<usize>| {
        r.map(|i| (energy(x[i], v[i]) - 1.0).abs())
            .fold(0.0, f64::max)
    };
    let (early, late) = (swing(0..per as usize), swing(tail));
    // Phase after many periods: the scheme rotates by acos(1 - (w h)^2 / 2) per step.
    let phase = (1.0 - 0.5 * (omega * h).powi(2)).acos();
    let reversal = nb::verlet_reversal_error(omega, 1.0, Time::new(h), 2000).map_err(lab_err)?;

    let rng = Rng::new(416, 0);
    let boxes: Vec<nb::Aabb> = (0..400)
        .map(|i| {
            let u = |d| rng.uniform_f64(i, 0, d);
            let min = Vec3::new(u(0), u(1), u(2));
            let s = 0.02 + 0.08 * u(3);
            nb::Aabb {
                min,
                max: min + Vec3::new(s, s, s),
            }
        })
        .collect();
    let slow = nb::brute_force_pairs(&boxes);
    let quick = nb::sweep_and_prune_pairs(&boxes);
    let differ = slow.iter().filter(|x| !quick.contains(x)).count()
        + quick.iter().filter(|x| !slow.contains(x)).count();
    let ball = |x: f64, r: f64| nb::Sphere {
        center: Vec3::new(x, 0.0, 0.0),
        radius: r,
    };
    let contact =
        nb::solve_resting_contact(Mass::new(2.0), G, Time::new(1e-3), 50).map_err(lab_err)?;
    let slide = nb::critical_incline_angle(mu, G, Time::new(1e-3), 200).map_err(lab_err)?;
    let after = nb::inelastic_collision(
        Mass::new(1.0),
        Velocity::new(3.0),
        Mass::new(2.0),
        Velocity::new(0.0),
    )
    .map_err(lab_err)?;
    Ok(LabOutput {
        series: vec![
            Series::new(
                "verlet_energy",
                "period",
                "energy over the initial energy (1)",
                (0..(3.0 * per) as usize)
                    .map(|i| (i as f64 * h, energy(x[i], v[i])))
                    .collect(),
            ),
            curve(
                "incline",
                "slope angle (rad)",
                "speed after 0.2 s (m/s)",
                (0.0, 1.2, 60),
                |a| nb::incline_speed(a, mu, G, Time::new(1e-3), 200),
            ),
        ],
        checks: vec![
            invariant(
                "energy error after 1000 periods over that of the first (1)",
                S,
                "a symplectic scheme keeps the energy error bounded",
                late / early,
                1.0,
                0.05,
            ),
            analytic(
                "position after 1000 periods (1)",
                S,
                "exact discrete rotation by acos(1 - (w h)^2 / 2) per step",
                x[steps],
                (phase * steps as f64).cos(),
                1e-6,
            ),
            invariant(
                "error after running back with reversed velocity (1)",
                S,
                "time reversibility",
                reversal,
                0.0,
                1e-9,
            ),
            invariant(
                "pairs that differ between the sweep and the full search (1)",
                D,
                "both searches answer the same question for 400 boxes",
                differ as f64,
                0.0,
                0.0,
            ),
            analytic(
                "overlap of two spheres of radius 1 and 0.5 at distance 1.2 (m)",
                D,
                "sum of the radii minus the distance",
                ball(0.0, 1.0).penetration(&ball(1.2, 0.5)),
                0.3,
                1e-12,
            ),
            analytic(
                "contact force of a resting body (N)",
                R,
                "balance with its weight",
                contact.normal_force.value(),
                2.0 * G.value(),
                1e-9,
            ),
            analytic(
                "slope at which the block starts to slide (rad)",
                R,
                "Coulomb: tan(angle) = mu",
                slide,
                mu.atan(),
                1e-6,
            ),
            analytic(
                "common speed after a plastic collision (m/s)",
                R,
                "conservation of momentum: 3 / (1 + 2)",
                after.value(),
                1.0,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

fn grids(p: &ParamSet) -> Result<LabOutput, LabError> {
    const A: &[&str] = &["PH-30-027"];
    const T: &[&str] = &["PH-30-028"];
    let threshold = p.si_value("validate.numerics_b.refine_threshold")?;
    let cs = p.si_value("validate.numerics_b.smagorinsky")?;
    // A steep front: refinement should gather at it.
    let front = |x: f64| 0.5 * (1.0 + ((x - 0.5) / 0.02).tanh());
    let mut cells = nb::uniform_cells(32, 1.0, front).map_err(lab_err)?;
    let mut size = Vec::new();
    let mut before = Vec::new();
    for _ in 0..4 {
        before.push(nb::total_integral(&cells));
        cells = nb::refine_cells(&cells, threshold);
        before.push(nb::total_integral(&cells));
        for c in &mut cells {
            c.value = front(0.5 * (c.x_left + c.x_right));
        }
    }
    let drift = before
        .chunks(2)
        .map(|w| (w[1] - w[0]).abs())
        .fold(0.0, f64::max);
    for c in &cells {
        size.push((0.5 * (c.x_left + c.x_right), c.x_right - c.x_left));
    }
    let finest = size.iter().map(|x| x.1).fold(1.0, f64::min);
    let at_front = size
        .iter()
        .filter(|x| (x.1 - finest).abs() < 1e-12)
        .map(|x| (x.0 - 0.5).abs())
        .fold(0.0, f64::max);
    let sine = |n: usize| -> Result<f64, LabError> {
        let mut c = nb::uniform_cells(n, 1.0, |x| x).map_err(lab_err)?;
        for c in &mut c {
            c.value = nb::sin_cell_average(c.x_left, c.x_right);
        }
        Ok(nb::sin_l1_error(&c))
    };
    let order = (sine(64)? / sine(128)?).log2();
    let shear = [[0.0, 100.0, 0.0], [0.0; 3], [0.0; 3]];
    let nu = nb::smagorinsky_nu_t(cs, 0.01, &shear).map_err(lab_err)?;
    let turn = [[0.0, 50.0, 0.0], [-50.0, 0.0, 0.0], [0.0; 3]];
    let slope = nb::kolmogorov_slope(5, 1024, 20).map_err(lab_err)?;
    // Lilly: the closure must dissipate the inertial-range flux at the cutoff pi / Delta.
    let lilly = (2.0 / (3.0 * 1.5_f64)).powf(0.75) / PI;
    Ok(LabOutput {
        series: vec![
            Series::new("cell_size", "x (m)", "cell size (m)", size),
            curve(
                "eddy_viscosity",
                "filter width (m)",
                "eddy viscosity at 100 1/s shear (m^2/s)",
                (5e-4, 0.02, 39),
                |d| nb::smagorinsky_nu_t(cs, d, &shear).unwrap_or(f64::NAN),
            ),
        ],
        checks: vec![
            invariant(
                "change of the integral when cells are split (1)",
                A,
                "children inherit the content of the parent",
                drift,
                0.0,
                1e-12,
            ),
            invariant(
                "farthest finest cell from the front (m)",
                A,
                "refinement follows the jump of a front 0.02 m wide",
                at_front,
                0.0,
                0.08,
            ),
            converged(
                "order of the piecewise constant reconstruction (1)",
                A,
                "first order for a smooth function",
                order,
                1.0,
                0.02,
            ),
            analytic(
                "eddy viscosity in simple shear (m^2/s)",
                T,
                "(Cs Delta)^2 times the shear rate",
                nu,
                (cs * 0.01).powi(2) * 100.0,
                1e-9,
            ),
            invariant(
                "eddy viscosity in rigid rotation (m^2/s)",
                T,
                "no strain, no dissipation",
                nb::smagorinsky_nu_t(cs, 0.01, &turn).map_err(lab_err)?,
                0.0,
                1e-15,
            ),
            converged(
                "spectral slope of the synthetic velocity field (1)",
                T,
                "Kolmogorov 1941: -5/3",
                slope,
                -5.0 / 3.0,
                0.08,
            ),
            analytic(
                "Smagorinsky constant from the inertial range (1)",
                T,
                "Lilly 1967: (2 / 3 C_K)^(3/4) / pi with C_K = 1.5 supports the default 0.17",
                0.17,
                lilly,
                0.03,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "validate.model_error",
            title: "モデル誤差とパラメータの不確かさ",
            terms: &["PH-30-017", "PH-30-018"],
            params: &[
                "validate.numerics_b.amplitude",
                "validate.numerics_b.width_sigma",
            ],
            run: uncertainty,
        },
        Lab {
            id: "validate.coupling_stiffness",
            title: "分割による連成と剛性",
            terms: &["PH-30-019", "PH-30-021"],
            params: &[
                "validate.numerics_b.exchange_rate",
                "validate.numerics_b.fast_rate",
            ],
            run: coupling,
        },
        Lab {
            id: "validate.scales_conservation",
            title: "スケールの移し替え、CFL 条件、保存型の移流",
            terms: &["PH-30-020", "PH-30-022", "PH-30-024"],
            params: &["validate.numerics_b.courant"],
            run: conservation,
        },
        Lab {
            id: "validate.motion_contact",
            title: "シンプレクティック積分、衝突検出、接触",
            terms: &["PH-30-023", "PH-30-025", "PH-30-026"],
            params: &[
                "validate.numerics_b.steps_per_period",
                "validate.numerics_b.friction",
            ],
            run: motion,
        },
        Lab {
            id: "validate.adaptive_turbulence",
            title: "適応格子と乱流モデル",
            terms: &["PH-30-027", "PH-30-028"],
            params: &[
                "validate.numerics_b.refine_threshold",
                "validate.numerics_b.smagorinsky",
            ],
            run: grids,
        },
    ]
}
