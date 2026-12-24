//! Labs of T-0413: open problems. Every hypothesis is a parameter whose default leaves only
//! what is established. The checks test the established part, never a hypothesis.

use core::f64::consts::PI;

use echo_core::rng::Rng;
use echo_lab::quick::{
    analytic, converged, curve, integrate, invariant, log_slope, measured, path_curve, root, solve,
};
use echo_lab::{Lab, LabError, LabOutput};
use echo_params::ParamSet;

const G: f64 = 6.674_30e-11;
const C: f64 = 299_792_458.0;
const HBAR: f64 = 1.054_571_817e-34;
const KB: f64 = 1.380_649e-23;
const EV: f64 = 1.602_176_634e-19;
const SUN: f64 = 1.988_41e30;
const PC: f64 = 3.085_677_581_5e16;

fn normal(rng: &Rng, i: u32, j: u32) -> f64 {
    let (a, b) = (
        rng.uniform_f64(i, j, 0).max(1e-300),
        rng.uniform_f64(i, j, 1),
    );
    (-2.0 * a.ln()).sqrt() * (2.0 * PI * b).cos()
}

fn open(text: &str) -> Vec<String> {
    vec![format!("未解明：{text}")]
}

fn gravity(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-29-001"];
    let quantum = p.si_value("hypotheses.open_problems.quantum_correction")?;
    let fifth = p.si_value("hypotheses.open_problems.fifth_force")?;
    // Mercury: u'' + u = 1/l + 3 m u^2 with lengths in the semi-latus rectum.
    let (a, e) = (5.790_905e10_f64, 0.205_63_f64);
    let l = a * (1.0 - e * e);
    let m = G * SUN / (C * C) / l;
    let turn = {
        // Integrate until the second perihelion: slope of u crosses zero from above.
        let h = 1e-3;
        let n = (2.0 * PI / h) as usize + 40;
        let path = solve([1.0 + e, 0.0], h, n, move |_, y| {
            [y[1], 1.0 - y[0] + 3.0 * m * y[0] * y[0]]
        });
        // The same orbit without the relativistic term takes out the error of the steps.
        let plain = solve([1.0 + e, 0.0], h, n, |_, y| [y[1], 1.0 - y[0]]);
        let zero = |p: &[(f64, [f64; 2])]| {
            let i = (n - 80..n)
                .find(|i| p[*i].1[1] > 0.0 && p[*i + 1].1[1] <= 0.0)
                .unwrap_or(0);
            p[i].0 + h * p[i].1[1] / (p[i].1[1] - p[i + 1].1[1])
        };
        zero(&path) - zero(&plain)
    };
    let century = 36_525.0 / 87.969;
    let seconds = turn * century * 180.0 / PI * 3600.0;
    let planck = (HBAR * G / C.powi(3)).sqrt();
    Ok(LabOutput {
        series: vec![
            curve(
                "force_near_the_planck_length",
                "log10 of the distance over the Planck length",
                "force over Newton's force (1)",
                (0.0, 3.0, 40),
                |x| 1.0 + 3.0 * quantum * 41.0 / (10.0 * PI) * 10.0_f64.powf(-2.0 * x),
            ),
            curve(
                "force_below_a_millimetre",
                "log10 of the distance (m)",
                "force over Newton's force (1)",
                (-5.0, -2.0, 40),
                |x| {
                    let r = 10.0_f64.powf(x) / 1e-4;
                    1.0 + fifth * (1.0 + r) * (-r).exp()
                },
            ),
        ],
        checks: vec![
            measured(
                "extra turn of the orbit of Mercury (arc seconds per century)",
                T,
                "42.98 +- 0.04 (observed after planetary effects; Clemence 1947, later radar)",
                seconds,
                42.98,
                0.1,
            ),
            analytic(
                "the same from the weak-field formula (1)",
                T,
                "6 pi G M / (c^2 a (1 - e^2)) per orbit",
                turn,
                6.0 * PI * m,
                2e-3,
            ),
            measured(
                "Planck length (1e-35 m)",
                T,
                "1.616e-35 m (CODATA 2018)",
                planck * 1e35,
                1.616_3,
                1e-3,
            ),
        ],
        warnings: open("重力の量子論。補正の係数と余分な力は仮説で、観測で確かめられていない"),
        ..LabOutput::default()
    })
}

fn dark_matter(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-29-002"];
    let halo = p.si_value("hypotheses.open_problems.halo_share")?;
    let modified = p.si_value("hypotheses.open_problems.modified_gravity")?;
    let kpc = 1e3 * PC;
    // Galaxy like ours: 6e10 suns of stars and gas with a 3 kpc scale, NFW halo of 1e12 suns.
    let visible = |r: f64| {
        let x = r / (3.0 * kpc);
        6e10 * SUN * (1.0 - (1.0 + x) * (-x).exp())
    };
    let nfw = |x: f64| (1.0 + x).ln() - x / (1.0 + x);
    let dark = |r: f64| 1e12 * SUN * nfw(r / (20.0 * kpc)) / nfw(10.0);
    let speed = |r: f64, halo: f64, change: f64| {
        let newton = G * (visible(r) + halo * dark(r)) / (r * r);
        let a0 = 1.2e-10 * change;
        // Simple interpolation of modified dynamics; a0 = 0 gives Newton back.
        let g = 0.5 * newton + (0.25 * newton * newton + newton * a0).sqrt();
        (g * r).sqrt() / 1e3
    };
    // Mass of the halo by adding shells.
    let shells = {
        let rho = |x: f64| x / (1.0 + x).powi(2);
        integrate(0.0, 10.0, 200_000, rho)
    };
    Ok(LabOutput {
        series: vec![
            curve(
                "rotation",
                "distance from the centre (kpc)",
                "speed of rotation (km/s)",
                (1.0, 40.0, 78),
                |r| speed(r * kpc, halo, modified),
            ),
            curve(
                "visible_mass_only",
                "distance from the centre (kpc)",
                "speed of rotation (km/s)",
                (1.0, 40.0, 78),
                |r| speed(r * kpc, 0.0, 0.0),
            ),
        ],
        checks: vec![
            measured(
                "speed at 20 kpc with the standard halo (km/s)",
                T,
                "our galaxy: 210-225 km/s (Eilers et al. 2019, unverified)",
                speed(20.0 * kpc, 1.0, 0.0),
                215.0,
                20.0,
            ),
            converged(
                "slope of the speed beyond the visible disc, visible mass only (1)",
                T,
                "Kepler: -1/2, which is not observed",
                log_slope(&[
                    (30.0, speed(30.0 * kpc, 0.0, 0.0)),
                    (40.0, speed(40.0 * kpc, 0.0, 0.0)),
                ]),
                -0.5,
                0.01,
            ),
            converged(
                "mass of the halo by shells (1)",
                T,
                "ln(1 + c) - c / (1 + c)",
                shells,
                nfw(10.0),
                1e-6,
            ),
        ],
        warnings: open(
            "暗黒物質の粒子の正体。重力の変更は銀河では似た曲線を出すが、銀河団や宇宙背景放射では合わない",
        ),
        ..LabOutput::default()
    })
}

fn dark_energy(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-29-003"];
    let w0 = p.si_value("hypotheses.open_problems.w_now")?;
    let wa = p.si_value("hypotheses.open_problems.w_change")?;
    let (h0, matter) = (67.4e3 / (1e6 * PC), 0.315);
    let density =
        |a: f64, w0: f64, wa: f64| a.powf(-3.0 * (1.0 + w0 + wa)) * (-3.0 * wa * (1.0 - a)).exp();
    let rate = move |a: f64, m: f64, w0: f64, wa: f64| {
        (m * a.powi(-3) + (1.0 - m) * density(a, w0, wa)).sqrt()
    };
    let year = 3.155_76e7_f64;
    let age = |m: f64, w0: f64, wa: f64| {
        integrate(0.0, 1.0, 20_000, |a| 1.0 / (a * rate(a, m, w0, wa))) / h0 / year / 1e9
    };
    let far = move |z: f64, m: f64, w0: f64, wa: f64| {
        let d = integrate(0.0, z, 2000, |z| 1.0 / rate(1.0 / (1.0 + z), m, w0, wa));
        (1.0 + z) * C / h0 * d
    };
    let modulus =
        |z: f64, m: f64, w0: f64, wa: f64| 5.0 * (far(z, m, w0, wa) / (10.0 * PC)).log10();
    // Dilution of the dark energy by its own equation of motion.
    let diluted = solve([0.0], 1e-3, 1000, |t, _| {
        // t runs from ln a = -1 to 0 backwards in size: d ln rho / d ln a = -3 (1 + w).
        let a = (-t).exp();
        [3.0 * (1.0 - 0.9 + 0.2 * (1.0 - a))]
    })[1000]
        .1[0];
    Ok(LabOutput {
        series: vec![
            curve(
                "supernova_brightness",
                "redshift",
                "fainter than in a universe that only brakes (mag)",
                (0.05, 1.5, 30),
                |z| modulus(z, matter, w0, wa) - modulus(z, 1.0, -1.0, 0.0),
            ),
            curve(
                "acceleration",
                "size of the universe (today = 1)",
                "acceleration (H0^2)",
                (0.3, 1.0, 36),
                |a| {
                    let w = w0 + wa * (1.0 - a);
                    -0.5 * (matter * a.powi(-2)
                        + (1.0 - matter) * (1.0 + 3.0 * w) * density(a, w0, wa) * a)
                },
            ),
        ],
        checks: vec![
            measured(
                "age of the universe (Gyr)",
                T,
                "13.80 +- 0.02 (Planck 2018)",
                age(matter, -1.0, 0.0),
                13.80,
                0.03,
            ),
            analytic(
                "age without dark energy times H0 (1)",
                T,
                "2/3 for matter only",
                age(1.0, -1.0, 0.0) * 1e9 * year * h0,
                2.0 / 3.0,
                1e-4,
            ),
            converged(
                "growth of a changing dark energy density back to ln a = -1 (1)",
                T,
                "a^(-3 (1 + w0 + wa)) exp(-3 wa (1 - a)) for w0 = -0.9, wa = 0.2",
                diluted.exp(),
                density((-1.0_f64).exp(), -0.9, 0.2),
                1e-3,
            ),
            measured(
                "supernovae at redshift 0.5 fainter than without dark energy (mag)",
                T,
                "about 0.4-0.5 against matter only (Riess et al. 1998; Perlmutter et al. 1999)",
                modulus(0.5, matter, -1.0, 0.0) - modulus(0.5, 1.0, -1.0, 0.0),
                0.45,
                0.08,
            ),
        ],
        warnings: open("加速膨張の原因。宇宙定数は観測に合う最小の記述で、説明ではない"),
        ..LabOutput::default()
    })
}

fn asymmetry(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-29-004"];
    let given = p.si_value("hypotheses.open_problems.initial_asymmetry")?;
    let violation = p.si_value("hypotheses.open_problems.cp_violation")?;
    let photons = |t: f64| {
        let x3 = integrate(0.0, 60.0, 60_000, |x| x * x / x.exp_m1().max(1e-300));
        x3 / (PI * PI) * (KB * t / (HBAR * C)).powi(3)
    };
    // Pairs annihilate until they no longer meet: n sigma v = H. Per photon, x = m / T.
    let (mass, planck) = (0.938, 1.22e19); // GeV
    let sigma = 1.0 / (0.14 * 0.14); // GeV^-2: cross-section times speed, 1 / pion mass^2
    let pairs = |x: f64| {
        let t = mass / x;
        4.0 * (mass * t / (2.0 * PI)).powf(1.5) * (-x).exp()
    };
    let meet = |x: f64| {
        let t = mass / x;
        pairs(x) * sigma - 1.66 * 10.75_f64.sqrt() * t * t / planck
    };
    let stop = root(5.0, 100.0, meet)?;
    let relic = {
        let t = mass / stop;
        // Electrons annihilate later and add photons by a factor 11/4.
        pairs(stop) / (0.2436 * t.powi(3)) * 4.0 / 11.0
    };
    // Hypothesis: heavy particles decay out of balance; a hundredth survives the washing out
    // and is diluted by a hundred kinds of particles.
    let made = |e: f64| 7.04 * e * 0.01 * 0.01 * 0.5;
    let total = given + made(violation);
    Ok(LabOutput {
        series: vec![
            curve(
                "matter_left",
                "share of the CP violation of this run (1)",
                "protons per photon (1)",
                (0.0, 1.0, 10),
                |s| given + made(s * violation),
            ),
            curve(
                "baryon_density",
                "temperature of the radiation (K)",
                "protons and neutrons (1/m^3)",
                (2.7255, 10.0, 20),
                |t| total * photons(t),
            ),
        ],
        checks: vec![
            measured(
                "photons of the background radiation (1/cm^3)",
                T,
                "410.7 (2.7255 K; Particle Data Group)",
                photons(2.7255) * 1e-6,
                410.7,
                0.4,
            ),
            measured(
                "ordinary matter over the critical density, times h^2 (1)",
                T,
                "0.0224 (Planck 2018); 0.0217 from deuterium (Cooke et al. 2018)",
                6.12e-10 * photons(2.7255) * 1.6726e-27 / 1.878e-26,
                0.0224,
                3e-4,
            ),
            measured(
                "log10 of the matter left if there had been no excess (1)",
                T,
                "textbook estimate 1e-18 to 1e-19 per photon: far below the observed 6e-10",
                relic.log10(),
                -18.3,
                1.0,
            ),
        ],
        warnings: open("物質が反物質より多い理由。標準模型の CP の破れだけでは足りない"),
        ..LabOutput::default()
    })
}

/// Mean of `f` over the directions in the plane.
fn around(f: impl Fn(f64) -> f64) -> f64 {
    integrate(0.0, 0.5 * PI, 60, |a| f(2.0 * a)) / (0.5 * PI)
}

/// Shape of the gap: even (nodes = 0) or cos(2 a) scaled (nodes = 1).
fn shape(nodes: f64, a: f64) -> f64 {
    (1.0 - nodes) + nodes * 2.0_f64.sqrt() * a.cos()
}

/// Gap (in units of kTc) at the temperature `t` (in Tc) from the weak-coupling gap equation.
fn gap(t: f64, nodes: f64) -> f64 {
    // Difference of the equations at t and at Tc: free of the coupling and of the cut-off.
    let excess = |d: f64| {
        let norm = around(|a| shape(nodes, a).powi(2));
        around(|a| {
            let s = shape(nodes, a);
            let g = d * s;
            s * s
                * integrate(0.0, 1.0, 400, |v| {
                    // Energies from 0 to 60 on a stretched axis.
                    let x = 60.0 * v * v;
                    let e = f64::hypot(x, g).max(1e-9);
                    let one = (0.5 * e / t).tanh() / e;
                    let two = if x < 1e-6 { 0.5 } else { (0.5 * x).tanh() / x };
                    (one - two) * 120.0 * v
                })
        }) / norm
    };
    root(1e-4, 4.0, excess).unwrap_or(0.0)
}

fn superconductor(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-29-005"];
    let nodes = p.si_value("hypotheses.open_problems.gap_nodes")?;
    let glue = p.si_value("hypotheses.open_problems.glue_energy")?;
    // Share of electrons that no longer flow without loss, from the excitations.
    let normal_share = |t: f64, nodes: f64| {
        let d = gap(t, nodes);
        around(|a| {
            let g = d * shape(nodes, a);
            integrate(0.0, 60.0 * t, 800, |x| {
                let e = f64::hypot(x, g);
                0.5 / t / (0.5 * e / t).cosh().powi(2)
            })
        })
    };
    let even = 2.0 * gap(0.02, 0.0);
    let peak = 2.0 * gap(0.02, 1.0) * 2.0_f64.sqrt();
    let flux = 6.626_070_15e-34 / (2.0 * EV);
    // Field that enters a superconductor, solved with walls at 0 and 10 lengths.
    let depth = {
        let path = solve([0.0, 1.0], 1e-3, 10_000, |_, y| [y[1], y[0]]);
        path[9000].1[0] / path[10_000].1[0]
    };
    Ok(LabOutput {
        series: vec![
            curve(
                "loss_of_supercurrent",
                "temperature (Tc)",
                "share of normal electrons (1)",
                (0.05, 0.95, 18),
                |t| normal_share(t, nodes),
            ),
            curve(
                "transition_temperature",
                "strength of the coupling (1)",
                "transition temperature (K)",
                (0.2, 1.0, 40),
                |l| 1.134 * glue * (-1.0 / l).exp(),
            ),
        ],
        checks: vec![
            measured(
                "gap over kTc for even pairs (1)",
                T,
                "3.528 (Bardeen, Cooper and Schrieffer 1957); aluminium 3.4, tin 3.5",
                even,
                3.528,
                0.02,
            ),
            converged(
                "largest gap over kTc with nodes (1)",
                T,
                "4.28 (Won and Maki 1994), weak coupling",
                peak,
                4.28,
                0.03,
            ),
            converged(
                "growth of the normal share at low temperature, power (1)",
                T,
                "with nodes linear in T, as seen in cuprates (Hardy et al. 1993)",
                log_slope(&[
                    (0.05, normal_share(0.05, 1.0)),
                    (0.1, normal_share(0.1, 1.0)),
                ]),
                1.0,
                0.05,
            ),
            analytic(
                "field one length behind the surface (1)",
                T,
                "London: exp(-1)",
                depth,
                (-1.0_f64).exp(),
                1e-4,
            ),
            measured(
                "flux quantum (1e-15 Wb)",
                T,
                "2.0678 (Deaver and Fairbank 1961; SI 2019); also seen in cuprates",
                flux * 1e15,
                2.067_8,
                1e-3,
            ),
        ],
        warnings: open(
            "銅酸化物で電子の対を作る仕組み。対の形（d 波）は確立しているが、仲立ちは決まっていない",
        ),
        ..LabOutput::default()
    })
}

fn turbulence(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-29-006"];
    let mu = p.si_value("hypotheses.open_problems.intermittency")?;
    // Exponents of the velocity differences: Kolmogorov (1962) with the intermittency mu.
    let power = |q: f64, mu: f64| q / 3.0 - mu * q * (q - 3.0) / 18.0;
    // Random cascade: at every halving the dissipation is multiplied by a random factor.
    let rng = Rng::new(29_006, 0);
    let sampled = |q: f64, mu: f64| {
        let levels = 6_u32;
        let n = 400_000_u32;
        // Log-normal factor with mean one and <w^2> = 2^mu.
        let s2 = mu * core::f64::consts::LN_2;
        let sum: f64 = (0..n)
            .map(|i| {
                let e: f64 = (0..levels)
                    .map(|l| s2.sqrt() * normal(&rng, i, l) - 0.5 * s2)
                    .sum();
                // du = (eps r)^(1/3)
                (q / 3.0 * (e - f64::from(levels) * core::f64::consts::LN_2)).exp()
            })
            .sum::<f64>()
            / f64::from(n);
        -sum.log2() / f64::from(levels)
    };
    Ok(LabOutput {
        series: vec![
            curve(
                "structure_exponents",
                "order (1)",
                "exponent (1)",
                (1.0, 10.0, 19),
                |q| power(q, mu),
            ),
            curve(
                "energy_spectrum",
                "log10 of the wavenumber (1/m)",
                "log10 of the energy density (m^3/s^2, 1 W/kg)",
                (0.0, 4.0, 20),
                |k| 1.5_f64.log10() - (1.0 + power(2.0, mu)) * k,
            ),
        ],
        checks: vec![
            invariant(
                "exponent of the third order (1)",
                T,
                "exactly 1 from the Navier-Stokes equations (Kolmogorov's 4/5 law)",
                power(3.0, mu),
                1.0,
                1e-12,
            ),
            converged(
                "exponent of the sixth order in a random cascade (1)",
                T,
                "2 - mu for mu = 0.25",
                sampled(6.0, 0.25),
                1.75,
                0.02,
            ),
            measured(
                "exponent of the second order (1)",
                T,
                "0.70 +- 0.01 (Anselmet et al. 1984; Benzi et al. 1993)",
                power(2.0, 0.25),
                0.70,
                0.012,
            ),
            measured(
                "exponent of the sixth order (1)",
                T,
                "1.78 +- 0.04 (Anselmet et al. 1984; Benzi et al. 1993)",
                power(6.0, 0.25),
                1.78,
                0.05,
            ),
        ],
        warnings: open(
            "間欠性を方程式から導くこと。指数 μ は測定に合わせた値で、高い次数では合わなくなる",
        ),
        ..LabOutput::default()
    })
}

fn ball(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-29-007"];
    let burning = p.si_value("hypotheses.open_problems.ball_burning")?;
    let plasma = p.si_value("hypotheses.open_problems.ball_plasma")?;
    let sigma = 5.670_374_419e-8;
    // Ball of air, 0.1 m radius, at one atmosphere; thin glow with emissivity 0.02.
    let r = 0.1_f64;
    let area = 4.0 * PI * r * r;
    let loss = move |t: f64| {
        0.02 * sigma * area * (t.powi(4) - 300.0_f64.powi(4)) + 10.0 * area * (t - 300.0)
    };
    let heat = 353.0 / 1200.0 * 1100.0 * 4.0 / 3.0 * PI * r.powi(3);
    let run = move |start: f64, burning: f64, plasma: f64| {
        solve([start, plasma, 0.0], 0.01, 1500, move |_, y| {
            // Stored ionisation leaks out within three seconds.
            let leak = y[1] / 3.0;
            let out = loss(y[0]);
            [(burning + leak - out) / heat, -leak, out]
        })
    };
    let now = run(300.0, burning, plasma);
    let hot = run(2000.0, 0.0, 0.0);
    let gone = hot
        .iter()
        .find(|s| s.1[0] < 800.0)
        .map_or(f64::NAN, |s| s.0);
    let steady = run(300.0, 100.0, 0.0);
    let full = integrate(1e-7, 1e-3, 400_000, |l| {
        let x = 6.626_070_15e-34 * C / (l * KB * 2000.0);
        2.0 * PI * 6.626_070_15e-34 * C * C / (l.powi(5) * x.exp_m1())
    });
    Ok(LabOutput {
        series: vec![
            path_curve(
                "temperature",
                "time (s)",
                "temperature of the ball (K)",
                &now,
                0,
            ),
            path_curve(
                "cooling_of_hot_air",
                "time (s)",
                "temperature without a source (K)",
                &hot,
                0,
            ),
        ],
        checks: vec![
            converged(
                "black-body power at 2000 K from the spectrum (kW/m^2)",
                T,
                "Stefan and Boltzmann",
                full * 1e-3,
                sigma * 2000.0_f64.powi(4) * 1e-3,
                0.5,
            ),
            invariant(
                "heat of the ball and heat given off (J)",
                T,
                "energy conservation",
                heat * (hot[1500].1[0] - 2000.0) + hot[1500].1[2],
                0.0,
                1e-6,
            ),
            converged(
                "heat given off in the end by a ball heated with 100 W (W)",
                T,
                "steady balance",
                loss(steady[1500].1[0]),
                100.0,
                1.0,
            ),
            invariant(
                "time in which hot air alone fades below 800 K (s)",
                T,
                "shorter than most reports: hot air alone does not explain them",
                gone,
                2.5,
                2.0,
            ),
        ],
        warnings: open(
            "球電の正体。既定では何も光らない。燃焼と電離の 2 つの仮説はどちらも確かめられていない",
        ),
        ..LabOutput::default()
    })
}

fn mpemba(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-29-008"];
    let start = p.si_value("hypotheses.open_problems.hot_start")? - 273.15;
    let open_top = p.si_value("hypotheses.open_problems.evaporation")?;
    let extra = p.si_value("hypotheses.open_problems.cold_supercooling")?;
    // 0.1 kg of water in a freezer at -18 C. State: temperature, mass, heat to the air, vapour.
    let cool = move |start: f64, open_top: f64| {
        solve([start, 0.1, 0.0], 2.0, 9000, move |_, y| {
            let q = 15.0 * 0.02 * (y[0] + 18.0);
            let e = |t: f64| 611.2 * (17.62 * t / (243.12 + t)).exp();
            let m = open_top * 7.0e-8 * 0.005 * 1.5 * (e(y[0]) - e(-18.0)).max(0.0);
            [-(q + 2.45e6 * m) / (y[1] * 4186.0), -m, q]
        })
    };
    // Time to reach the temperature at which ice starts, then to freeze what is left.
    let freeze = |start: f64, open_top: f64, below: f64| {
        let path = cool(start, open_top);
        let k = path
            .iter()
            .position(|s| s.1[0] <= -below)
            .unwrap_or(path.len() - 1);
        path[k].0 + (path[k].1[1] * 3.337e5 - path[k].1[1] * 4186.0 * below) / (15.0 * 0.02 * 18.0)
    };
    let lead = |hot: f64, open_top: f64, extra: f64| {
        freeze(25.0, open_top, 1.0 + extra) - freeze(hot, open_top, 1.0)
    };
    let path = cool(80.0, 0.0);
    let tau = 0.1 * 4186.0 / (15.0 * 0.02_f64);
    let wet = cool(80.0, 1.0);
    let lost = 0.1 - wet[1000].1[1];
    let spent = integrate(0.0, 1000.0, 1000, |i| {
        let y = wet[i as usize].1;
        let z = wet[i as usize + 1].1;
        -0.5 * (y[1] + z[1]) * 4186.0 * (z[0] - y[0])
    });
    Ok(LabOutput {
        series: vec![
            curve(
                "lead_of_the_hot_water",
                "start of the hot water (C)",
                "frozen earlier than water from 25 C by (s)",
                (30.0, start.max(31.0), 12),
                |t| lead(t, open_top, extra),
            ),
            path_curve(
                "cooling",
                "time (s)",
                "temperature of the hot water (C)",
                &cool(start, open_top)[..4000],
                0,
            ),
        ],
        checks: vec![
            analytic(
                "excess over the freezer after an hour (K)",
                T,
                "Newton's law: exponential decay",
                path[1800].1[0] + 18.0,
                98.0 * (-3600.0 / tau).exp(),
                1e-8,
            ),
            converged(
                "heat of vapour over water lost, open pot (MJ/kg)",
                T,
                "energy balance: heat of the water minus heat to the air",
                (spent - wet[1000].1[2]) / lost * 1e-6,
                2.45,
                0.01,
            ),
            invariant(
                "sign of the lead of the hot water without any hypothesis (1)",
                T,
                "cooling curves of the same water never cross",
                lead(80.0, 0.0, 0.0).signum(),
                -1.0,
                0.0,
            ),
        ],
        warnings: open(
            "効果が再現するかどうか。Burridge and Linden (2016) は、注意深い測定では見られないと報告した",
        ),
        ..LabOutput::default()
    })
}

fn earthquakes(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-29-009"];
    let b = p.si_value("hypotheses.open_problems.b_value")?;
    let sign = p.si_value("hypotheses.open_problems.precursor")?;
    let rng = Rng::new(29_009, 0);
    // Magnitudes above 3 from the Gutenberg-Richter law; maximum likelihood gives b back.
    let n = 100_000_u32;
    let size = |i: u32, b: f64| 3.0 - rng.uniform_f64(i, 0, 0).max(1e-300).log10() / b;
    let found = |b: f64| {
        let mean = (0..n).map(|i| size(i, b)).sum::<f64>() / f64::from(n);
        core::f64::consts::LOG10_E / (mean - 3.0)
    };
    // Alarm on days with a signal. Days: 5 % carry a signal by chance; the hypothesis adds a
    // signal before a share of the great quakes.
    let missed = |alarm: f64, sign: f64| (1.0 - sign) * (1.0 - alarm);
    let trial = {
        let (days, mut hit, mut quakes) = (400_000_u32, 0_u32, 0_u32);
        for d in 0..days {
            if rng.uniform_f64(d, 1, 0) < 0.02 {
                quakes += 1;
                hit += u32::from(rng.uniform_f64(d, 1, 1) < 0.3);
            }
        }
        1.0 - f64::from(hit) / f64::from(quakes)
    };
    // Energy: each step of the magnitude carries 10^1.5 times more.
    let share = |b: f64| {
        let top = 9.0;
        let e = |lo: f64, hi: f64| {
            let c = 1.5 - b;
            integrate(lo, hi, 20_000, |m| 10.0_f64.powf(c * (m - top)))
        };
        e(8.0, top) / e(3.0, top)
    };
    Ok(LabOutput {
        series: vec![
            curve(
                "frequency",
                "magnitude",
                "log10 of the share at least so large (1)",
                (3.0, 7.0, 17),
                |m| {
                    let c = (0..n).filter(|i| size(*i, b) >= m).count().max(1);
                    (c as f64 / f64::from(n)).log10()
                },
            ),
            curve(
                "missed_quakes",
                "share of the time under alarm (1)",
                "missed quakes (1)",
                (0.0, 1.0, 20),
                |a| missed(a, sign),
            ),
        ],
        checks: vec![
            converged(
                "b value from the magnitudes (1)",
                T,
                "maximum likelihood (Aki 1965); standard error 0.003",
                found(1.0),
                1.0,
                0.012,
            ),
            converged(
                "missed quakes with random alarms 30 % of the time (1)",
                T,
                "Molchan's diagonal: 1 - alarm share, no skill",
                trial,
                missed(0.3, 0.0),
                0.02,
            ),
            analytic(
                "share of the energy in the largest unit of magnitude (1)",
                T,
                "(1 - 10^-(1.5-b)) / (1 - 10^-6(1.5-b)) for b = 1",
                share(1.0),
                (1.0 - 10.0_f64.powf(-0.5)) / (1.0 - 10.0_f64.powi(-3)),
                1e-6,
            ),
        ],
        warnings: open(
            "個々の地震の予知。再現性のある前兆は見つかっていない。地震の予測には使えない",
        ),
        ..LabOutput::default()
    })
}

fn cosmic_rays(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-29-010"];
    let distance = p.si_value("hypotheses.open_problems.source_distance")? / (1e6 * PC);
    let limit: f64 = p.si_value("hypotheses.open_problems.source_limit")? / EV / 1e18;
    let (proton, pion) = (938.272e6, 134.977e6);
    // Head-on meeting of a proton with a photon of energy e: enough for a proton and a pion.
    let threshold = |e: f64| {
        // Invariant mass squared m^2 + 2 E e (1 + beta), found by bisection on E.
        root(1e18, 1e22, |energy| {
            let beta = (1.0 - (proton / energy).powi(2)).sqrt();
            proton * proton + 2.0 * energy * e * (1.0 + beta) - (proton + pion).powi(2)
        })
    };
    let typical = 2.7 * KB * 2.7255 / EV;
    // Loss length (Mpc) of a proton: pion making above 50 EeV, pair making below.
    let length = |eev: f64| 1.0 / ((-250.0 / eev).exp() / 6.0 + 1.0 / 1500.0);
    let arrive = move |eev: f64, mpc: f64| {
        // In ln E: the energy falls towards 40 EeV whatever it was at the start.
        solve([eev.ln()], mpc / 400.0, 400, move |_, y| {
            [-1.0 / length(y[0].exp())]
        })[400]
            .1[0]
            .exp()
    };
    Ok(LabOutput {
        series: vec![
            curve(
                "energy_on_arrival",
                "log10 of the energy at the source (EeV)",
                "energy at the Earth (EeV)",
                (1.0, limit.log10(), 30),
                |e| arrive(10.0_f64.powf(e), distance),
            ),
            curve(
                "energy_on_the_way",
                "distance (Mpc)",
                "energy of a proton that starts with 1000 EeV (EeV)",
                (0.0, distance, 30),
                |d| arrive(1000.0, d),
            ),
        ],
        checks: vec![
            analytic(
                "energy to make a pion on a typical background photon (1e20 eV)",
                T,
                "m_pi (2 m_p + m_pi) / (4 e) (Greisen 1966; Zatsepin and Kuzmin 1966)",
                threshold(typical)? * 1e-20,
                pion * (2.0 * proton + pion) / (4.0 * typical) * 1e-20,
                1e-9,
            ),
            measured(
                "energy of the largest event (J)",
                T,
                "3.2e20 eV: about 50 J (Bird et al. 1995)",
                3.2e20 * EV,
                51.0,
                1.0,
            ),
            converged(
                "energy after 100 Mpc, from 1000 over from 3000 EeV (1)",
                T,
                "the start is forgotten: sources above the limit have to be near",
                arrive(1000.0, 100.0) / arrive(3000.0, 100.0),
                1.0,
                0.05,
            ),
        ],
        warnings: open("源の天体と加速の仕組み。損失の長さは文献のグラフを粗くなぞった式で未照合"),
        ..LabOutput::default()
    })
}

fn life(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-29-011"];
    let error = p.si_value("hypotheses.open_problems.copy_error")?;
    let first = p.si_value("hypotheses.open_problems.first_replicator")?;
    // Quasispecies (Eigen 1971): master copies 10 times faster than its mutants.
    let master = |length: f64, error: f64| {
        let good = (1.0 - error).powf(length);
        solve([0.5], 0.05, 40_000, move |_, y| {
            let mean = 10.0 * y[0] + (1.0 - y[0]);
            [y[0] * (10.0 * good - mean)]
        })[40_000]
            .1[0]
    };
    // Soup: food turns into replicators only if one is there already.
    let grow = move |first: f64| {
        solve([1.0 - first, first], 0.05, 800, |_, y| {
            let r = y[0] * y[1];
            [-r, r]
        })
    };
    let soup = grow(first);
    let test = grow(1e-4);
    Ok(LabOutput {
        series: vec![
            curve(
                "exact_copies",
                "length of the chain",
                "share of exact copies (1)",
                (5.0, 4.0 / error, 20),
                |l| {
                    let g = 10.0 * (1.0 - error).powf(l);
                    ((g - 1.0) / 9.0).max(0.0)
                },
            ),
            path_curve("replicators", "time (1)", "replicators (1)", &soup, 1),
        ],
        checks: vec![
            converged(
                "share of exact copies of a chain of 100 (1)",
                T,
                "(10 q - 1) / 9 with q = 0.99^100",
                master(100.0, 0.01),
                (10.0 * 0.99_f64.powi(100) - 1.0) / 9.0,
                1e-6,
            ),
            invariant(
                "share of exact copies beyond the error threshold (1)",
                T,
                "ln 10 / 0.01 = 230 letters: longer chains lose their message",
                master(300.0, 0.01),
                0.0,
                1e-6,
            ),
            analytic(
                "replicators after 10 time units from a trace of 1e-4 (1)",
                T,
                "logistic growth",
                test[200].1[1],
                1e-4 * 10.0_f64.exp() / (1.0 + 1e-4 * 10.0_f64.exp_m1()),
                1e-5,
            ),
            invariant(
                "replicators that appear in the soup without a first one (1)",
                T,
                "negative control: nothing comes from nothing in this model",
                grow(0.0)[800].1[1],
                0.0,
                0.0,
            ),
        ],
        warnings: open("最初の自己複製する分子がどう生まれたか。ここでは生まれ方を扱わない"),
        ..LabOutput::default()
    })
}

fn awareness(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-29-012"];
    let back = p.si_value("hypotheses.open_problems.broadcast")?;
    // Activity of a brain area driven by a stimulus, with input from areas that it drives itself.
    let settle = |stimulus: f64, back: f64, start: f64| {
        solve([start], 0.05, 4000, move |_, y| {
            let again = back * y[0] * y[0] / (0.09 + y[0] * y[0]);
            [stimulus + again - y[0]]
        })[4000]
            .1[0]
    };
    let rng = Rng::new(29_012, 0);
    // A detector with noise: hits and false alarms give the distance of the two distributions.
    let n = 200_000_u32;
    let rate = |mean: f64, j: u32| {
        (0..n).filter(|i| mean + normal(&rng, *i, j) > 0.5).count() as f64 / f64::from(n)
    };
    let quantile = |q: f64| {
        root(-5.0, 5.0, |z| {
            0.5 + integrate(0.0, z, 2000, |x| (-0.5 * x * x).exp()) / (2.0 * PI).sqrt() - q
        })
    };
    let apart = quantile(rate(1.5, 0))? - quantile(rate(0.0, 1))?;
    Ok(LabOutput {
        series: vec![curve(
            "response",
            "stimulus (1)",
            "lasting activity (1)",
            (0.0, 0.5, 50),
            |s| settle(s, back, 0.0),
        )],
        checks: vec![
            analytic(
                "response to twice the stimulus over the response to one (1)",
                T,
                "one-way processing is proportional",
                settle(0.4, 0.0, 0.0) / settle(0.2, 0.0, 0.0),
                2.0,
                1e-9,
            ),
            converged(
                "distance of signal and noise from hits and false alarms (1)",
                T,
                "signal detection theory: the reports give back the 1.5 put in",
                apart,
                1.5,
                0.02,
            ),
        ],
        warnings: open(
            "主観的な経験が生じる仕組み。このラボは神経の応答と報告だけを扱い、意識を再現しない。再入力の仮説が正しいとも主張しない",
        ),
        ..LabOutput::default()
    })
}

fn glass(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-29-013"];
    let ideal = p.si_value("hypotheses.open_problems.ideal_glass")?;
    let other = p.si_value("hypotheses.open_problems.no_transition")?;
    // Relaxation time of glycerol: 1e-14 s at high temperature, 100 s at 190 K.
    let ln10 = core::f64::consts::LN_10;
    let vogel = |t: f64, ideal: f64| {
        let d = 16.0 * ln10 * (190.0 - ideal);
        if t > ideal {
            -14.0 + d / (t - ideal) / ln10
        } else {
            f64::INFINITY
        }
    };
    // Parabolic law without a transition (Elmatad, Chandler and Garrahan 2009), same two points.
    let onset = 1.0 / 320.0;
    let parabola = |t: f64| {
        let x = (1.0 / t - onset).max(0.0) / (1.0 / 190.0 - onset);
        -10.5 + 12.5 * x * x
    };
    let slow = move |t: f64, ideal: f64, other: f64| {
        ((1.0 - other) * vogel(t, ideal).min(60.0) + other * parabola(t)).min(60.0)
    };
    // Structure that lags behind the temperature while cooling at `rate` (K/s).
    let frozen = |rate: f64| {
        let end = solve([230.0], 0.002 * 1.0 / rate, 40_000, move |t, y| {
            let now = 230.0 - rate * t;
            // Half of the slowness follows the frozen structure (Tool 1946, Narayanaswamy).
            let tau = 10.0_f64.powf(0.5 * (slow(now, 130.0, 0.0) + slow(y[0], 130.0, 0.0)));
            [((now - y[0]) / tau.max(0.01 / rate)).max(-10.0 * rate)]
        });
        end[40_000].1[0]
    };
    let (slowly, fast) = (frozen(1e-3), frozen(1.0));
    let steep = |f: &dyn Fn(f64) -> f64| (f(189.99) - f(190.01)) / (0.02 / 190.0);
    Ok(LabOutput {
        series: vec![curve(
            "relaxation_time",
            "temperature (K)",
            "log10 of the relaxation time (s)",
            (160.0, 300.0, 70),
            |t| slow(t, ideal, other),
        )],
        checks: vec![
            measured(
                "steepness at the glass transition of glycerol (1)",
                T,
                "fragility 53 (Boehmer et al. 1993)",
                steep(&|t| vogel(t, 130.0)),
                51.0,
                4.0,
            ),
            measured(
                "rise of the glass temperature per decade of the cooling rate (K)",
                T,
                "3-5 K for glass formers of this fragility (Moynihan et al. 1974)",
                (fast - slowly) / 3.0,
                4.0,
                1.2,
            ),
            invariant(
                "difference of the two laws at the glass transition (1)",
                T,
                "both are fitted there: measurements above it do not decide",
                vogel(190.0, 130.0) - parabola(190.0),
                0.0,
                1e-9,
            ),
        ],
        warnings: open(
            "ガラス転移が本当の相転移かどうか。平衡のまま T0 に近づくことはできず、測定では決まっていない",
        ),
        ..LabOutput::default()
    })
}

fn protein(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-29-014"];
    let funnel = p.si_value("hypotheses.open_problems.funnel")?;
    let second = p.si_value("hypotheses.open_problems.secondary_nucleation")?;
    // 100 bonds with 3 states each; a right bond is favoured by `u` kT. Tries at 1e9 per second.
    // Time to have all right for the first time (birth and death chain).
    let fold = |u: f64, n: u32| {
        let (right, wrong) = (1.0 / 3.0, 2.0 / 3.0 * (-u).exp());
        // Mean time to go from k wrong to k - 1 wrong bonds.
        let mut sum = 0.0;
        let mut down = 0.0;
        for k in (1..=n).rev() {
            let away = f64::from(n - k) * wrong;
            down = (1.0 + away * down) / (f64::from(k) * right);
            sum += down;
        }
        sum * 1e-9
    };
    let year = 3.155_76e7_f64;
    let blind = 100.0 * 3.0_f64.log10() - 13.0 - year.log10();
    // Clumping: slow birth of seeds, growth at their ends, breeding on their surface.
    let clump = move |second: f64| {
        solve([1.0, 0.0, 0.0], 0.05, 4000, move |_, y| {
            let born = 1e-4 * y[0] * y[0] + 0.1 * second * y[0] * y[0] * y[2];
            let grow = 2.0 * y[0] * y[1];
            [-grow, born, grow]
        })
    };
    let now = clump(second);
    let plain = clump(0.0);
    let rate = (2.0 * 1e-4_f64).sqrt();
    let found = plain
        .iter()
        .find(|s| s.1[2] >= 0.5)
        .map_or(f64::NAN, |s| s.0);
    // Oosawa: what is left alone falls as 1 / cosh for seeds of two.
    let expected = 2.0_f64.acosh() / rate;
    Ok(LabOutput {
        series: vec![
            curve(
                "folding_time",
                "gain of a right bond (kT)",
                "log10 of the folding time (s)",
                (0.0, 2.0 * funnel, 30),
                |u| fold(u, 100).log10(),
            ),
            path_curve("clumps", "time (1)", "protein in clumps (1)", &now, 2),
        ],
        checks: vec![
            measured(
                "log10 of the years to try every shape (1)",
                T,
                "3^100 shapes at 1e13 per second: 1e27 years (Levinthal 1969)",
                blind,
                27.2,
                0.1,
            ),
            analytic(
                "folding time of one bond (ns)",
                T,
                "three states tried at random: 3 tries",
                fold(0.0, 1) * 1e9,
                3.0,
                1e-12,
            ),
            measured(
                "log10 of the folding time with 2 kT per bond (s)",
                T,
                "microseconds to seconds (Zwanzig et al. 1992: a small bias is enough)",
                fold(2.0, 100).log10(),
                -1.0,
                3.0,
            ),
            invariant(
                "protein alone and in clumps (1)",
                T,
                "mass conservation",
                now[4000].1[0] + now[4000].1[2],
                1.0,
                1e-12,
            ),
            converged(
                "time until half is in clumps, over the closed form (1)",
                T,
                "Oosawa: M = 1 - 1 / cosh(sqrt(2 k+ kn) t) for seeds of two",
                found / expected,
                1.0,
                0.01,
            ),
        ],
        warnings: open(
            "折りたたみの経路の細部と、病気に関わる凝集の始まり。ここの速さは無次元の仮の値",
        ),
        ..LabOutput::default()
    })
}

macro_rules! lab {
    ($id:literal, $title:literal, $term:literal, [$($p:literal),*], $run:ident) => {
        Lab {
            id: concat!("hypotheses.", $id),
            title: $title,
            terms: &[concat!("PH-29-", $term)],
            params: &[$(concat!("hypotheses.open_problems.", $p)),*],
            run: $run,
        }
    };
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        lab!(
            "quantum_gravity",
            "量子重力",
            "001",
            ["quantum_correction", "fifth_force"],
            gravity
        ),
        lab!(
            "dark_matter",
            "暗黒物質の正体",
            "002",
            ["halo_share", "modified_gravity"],
            dark_matter
        ),
        lab!(
            "dark_energy",
            "暗黒エネルギーの正体",
            "003",
            ["w_now", "w_change"],
            dark_energy
        ),
        lab!(
            "asymmetry",
            "物質・反物質の非対称性",
            "004",
            ["initial_asymmetry", "cp_violation"],
            asymmetry
        ),
        lab!(
            "superconductor",
            "高温超伝導の機構",
            "005",
            ["gap_nodes", "glue_energy"],
            superconductor
        ),
        lab!(
            "turbulence",
            "乱流の統一的理解",
            "006",
            ["intermittency"],
            turbulence
        ),
        lab!(
            "ball_lightning",
            "球電",
            "007",
            ["ball_burning", "ball_plasma"],
            ball
        ),
        lab!(
            "mpemba",
            "ムペンバ効果",
            "008",
            ["hot_start", "evaporation", "cold_supercooling"],
            mpemba
        ),
        lab!(
            "earthquakes",
            "地震の予測可能性",
            "009",
            ["b_value", "precursor"],
            earthquakes
        ),
        lab!(
            "cosmic_rays",
            "最高エネルギー宇宙線の起源",
            "010",
            ["source_distance", "source_limit"],
            cosmic_rays
        ),
        lab!(
            "origin_of_life",
            "生命の起源",
            "011",
            ["copy_error", "first_replicator"],
            life
        ),
        lab!(
            "consciousness",
            "意識の神経基盤",
            "012",
            ["broadcast"],
            awareness
        ),
        lab!(
            "glass_transition",
            "ガラス転移の本質",
            "013",
            ["ideal_glass", "no_transition"],
            glass
        ),
        lab!(
            "protein",
            "タンパク質の折りたたみ経路と凝集",
            "014",
            ["funnel", "secondary_nucleation"],
            protein
        ),
    ]
}
