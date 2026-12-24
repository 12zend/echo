//! Labs of T-0381: glow and clocks, plant posture and water, seeds and autumn leaves, fungi,
//! hibernation, colour change, magnetic sense, symbiosis and parasites.

use core::f64::consts::PI;

use echo_core::rng::Rng;
use echo_lab::color::xyz_of;
use echo_lab::quick::{
    analytic, at_pixels, converged, curve, integrate, invariant, log_slope, luminance, measured,
    path_curve, solve, sunlit,
};
use echo_lab::{Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

const DAY: f64 = 86_400.0;

fn glow_and_clock(p: &ParamSet) -> Result<LabOutput, LabError> {
    const G: &[&str] = &["PH-14-037"];
    const C: &[&str] = &["PH-14-038"];
    let peak = p.si_value("bio.plants_animals.glow_wavelength")? * 1e9;
    let period = p.si_value("bio.plants_animals.clock_period")?;
    // Luciferin burns with first-order kinetics after a fast mixing: flash of light.
    let (rise, fade) = (20.0, 6.0); // 1/s, firefly flash (setting)
    let flash = solve([1.0, 0.0, 0.0], 1e-3, 2000, |_, y| {
        [-rise * y[0], rise * y[0] - fade * y[1], fade * y[1]]
    });
    let brightest = flash.iter().fold(
        (0.0, 0.0),
        |b, x| if x.1[1] > b.1 { (x.0, x.1[1]) } else { b },
    );
    let spectrum = |nm: f64| (-4.0 * 2.0_f64.ln() * ((nm - peak) / 70.0).powi(2)).exp();
    let colour = xyz_of(spectrum);
    let xyz = at_pixels(128, 128, |x, y| {
        // Lantern of 6 mm x 3 mm seen from 20 cm, blurred by scattering in its tissue.
        let (u, v) = ((x - 0.5) * 20.0, (y - 0.5) * 20.0);
        let edge = |d: f64| 1.0 / (1.0 + (d / 0.6).exp());
        colour.map(|c| c / colour[1] * edge(u.abs() - 3.0) * edge(v.abs() - 1.5))
    });
    let image = LabImage::from_xyz(
        "firefly_lantern",
        "ホタルの発光器（6 mm × 3 mm、発光の半値幅 70 nm、暗い背景、視野 20 mm）",
        128,
        128,
        &xyz,
        1.0,
    )?;
    let middle = image.pixels[64 * 128 + 64];
    // Clock as a phase oscillator pulled by the day: dphi/dt = w - w0 + K sin(-phi).
    let w0 = 2.0 * PI / DAY;
    let entrain = |t: f64, k: f64| {
        let w = 2.0 * PI / t;
        solve([1.0], 3600.0, 24 * 400, move |_, y| {
            [w - w0 - k * w0 * y[0].sin()]
        })
    };
    let locked = entrain(period, 0.05);
    let lag = locked[24 * 400].1[0];
    let free = entrain(period, 0.0);
    let drift = (free[24 * 100].1[0] - free[0].1[0]) / (2.0 * PI) * DAY / 100.0 / 60.0;
    let widest = {
        let (mut lo, mut hi) = (0.0, 0.3);
        for _ in 0..30 {
            let mid = 0.5 * (lo + hi);
            let y = entrain(DAY / (1.0 + mid), 0.05);
            if (y[9600].1[0] - y[9500].1[0]).abs() > 0.1 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        lo
    };
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            path_curve("flash", "time (s)", "light of the flash (1)", &flash, 1),
            path_curve(
                "clock_phase",
                "time (s)",
                "phase against the day (rad)",
                &locked,
                0,
            ),
        ],
        checks: vec![
            analytic(
                "time of the brightest light (s)",
                G,
                "ln(a / b) / (a - b) for rise a and fade b",
                brightest.0,
                (rise / fade).ln() / (rise - fade),
                0.01,
            ),
            invariant(
                "light emitted plus fuel left (1)",
                G,
                "every luciferin gives its photon once",
                flash[2000].1.iter().sum(),
                1.0,
                1e-9,
            ),
            converged(
                "red over green of the lantern read from the picture (1)",
                G,
                "colour of the emission band without the picture",
                f64::from(middle[0]) / f64::from(middle[1]),
                {
                    let c = echo_lab::color::xyz_to_linear_srgb(colour);
                    c[0] / c[1]
                },
                1e-3,
            ),
            analytic(
                "lag of the clock behind the day (rad)",
                C,
                "arcsin((w - w0) / K w0)",
                lag,
                ((DAY / period - 1.0) / 0.05).clamp(-1.0, 1.0).asin(),
                1e-6,
            ),
            analytic(
                "drift in constant darkness (min per day)",
                C,
                "period minus 24 h: -12 min for 24.2 h",
                drift,
                (DAY / period - 1.0) * 24.0 * 60.0,
                1e-6,
            ),
            converged(
                "largest detuning that the light can hold (1)",
                C,
                "saddle-node of the phase equation at the coupling 0.05",
                widest,
                0.05,
                1e-3,
            ),
        ],
        ..LabOutput::default()
    })
}

fn plant_body(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-14-059"];
    const E: &[&str] = &["PH-14-060"];
    const S: &[&str] = &["PH-14-061"];
    const X: &[&str] = &["PH-14-063"];
    let bend = p.si_value("bio.plants_animals.stem_sensitivity")?;
    let humidity = p.si_value("bio.plants_animals.humidity")?;
    let vessel = p.si_value("bio.plants_animals.vessel_radius")?;
    // Stem laid flat: curvature rate = -a sin(A) - c C along the length (Bastien 2013).
    let n = 200;
    let length = 8.0 * bend;
    let ds = length / n as f64;
    let c = 1.0;
    let a = c / bend; // so that the final decay length is `bend`
    let mut curvature = vec![0.0; n];
    let mut shapes = Vec::new();
    let mut angle = vec![0.5 * PI; n];
    for step in 0..=4000 {
        let mut now = 0.5 * PI; // angle from the vertical at the base
        for i in 0..n {
            now += curvature[i] * ds;
            angle[i] = now;
        }
        if step == 4000 {
            let (mut x, mut y) = (0.0, 0.0);
            for v in &angle {
                shapes.push((x, y));
                x += v.sin() * ds;
                y += v.cos() * ds;
            }
        }
        for i in 0..n {
            curvature[i] += 0.01 * (-a * angle[i].sin() - c * curvature[i]);
        }
    }
    // Steady state: dA/ds = -sin(A) / L, so tan(A/2) = exp(-s / L).
    let error = angle
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let s = (i + 1) as f64 * ds;
            (v - 2.0 * (-s / bend).exp().atan()).abs()
        })
        .fold(0.0, f64::max);
    // Pores of 10 um x 5 um, 200 per mm^2, 20 um deep; vapour diffuses through and spreads out.
    let diffusivity = 2.5e-5;
    let conductance = |open: f64| {
        let area = PI * 5e-6 * 2.5e-6 * open;
        let end = 0.5 * (PI * area).sqrt();
        2.0e8 * diffusivity * area / (2.0e-5 + end)
    };
    let saturation = |t: f64| 610.94 * (17.625 * (t - 273.15) / (t - 30.11)).exp();
    let vapour = |t: f64, rh: f64| rh * saturation(t) / (461.5 * t);
    let stomatal = |rh: f64| 0.15 + 0.85 * rh; // closes in dry air (setting)
    let water = |rh: f64| {
        let g = conductance(stomatal(rh));
        let boundary = 0.02;
        (vapour(298.15, 1.0) - vapour(298.15, rh)) / (1.0 / g + 1.0 / boundary)
    };
    // Vessels of one square metre of leaf: 3 mm^2 of sapwood lumen, 20 m tall.
    let speed = water(humidity) / 1000.0 / 3.0e-5;
    let gradient = |r: f64| 8.0 * 1.0e-3 * speed / (r * r) + 1000.0 * 9.81;
    let snap = 2.0 * 0.0728 / 1.0e-7; // air drawn through a 0.1 um pit
    Ok(LabOutput {
        series: vec![
            Series::new("stem_shape", "x (m)", "height (m)", shapes),
            curve(
                "transpiration",
                "relative humidity",
                "water lost (mmol/m^2/s)",
                (0.05, 0.98, 40),
                |h| water(h) / 0.018 * 1e3,
            ),
            curve(
                "sap_tension",
                "vessel radius (um)",
                "pressure drop per metre (kPa/m)",
                (0.4 * vessel * 1e6, 3.0 * vessel * 1e6, 40),
                |r| gradient(r * 1e-6) * 1e-3,
            ),
        ],
        checks: vec![
            converged(
                "largest deviation of the settled stem from the exact shape (rad)",
                T,
                "tan(A/2) = exp(-s / L) solves the balance of gravity sensing and straightening",
                error,
                0.0,
                0.03,
            ),
            measured(
                "water lost by a leaf in air of 50 % humidity at 25 C (mmol/m^2/s)",
                E,
                "2-6 mmol/m^2/s for well-watered leaves (gas exchange; unverified)",
                water(0.5) / 0.018 * 1e3,
                4.0,
                2.0,
            ),
            invariant(
                "water lost in saturated air (kg/m^2/s)",
                E,
                "no difference of vapour density, no flow",
                water(1.0),
                0.0,
                1e-15,
            ),
            measured(
                "conductance of a leaf with open pores (mm/s)",
                S,
                "5-10 mm/s for crops (textbook; unverified)",
                conductance(1.0) * 1e3,
                7.0,
                3.0,
            ),
            analytic(
                "pull needed against gravity in still sap (kPa/m)",
                X,
                "hydrostatic: 9.81 kPa per metre",
                (gradient(vessel) - 8.0e-3 * speed / (vessel * vessel)) * 1e-3,
                9.81,
                1e-9,
            ),
            measured(
                "tension at which air enters through the pits (MPa)",
                X,
                "stems lose half of their flow at 1-4 MPa (vulnerability curves; unverified)",
                snap * 1e-6,
                2.0,
                1.0,
            ),
            measured(
                "speed of the sap at noon (mm/s)",
                X,
                "0.1-1 mm/s in conifers, up to 6-10 mm/s in ring-porous oaks (heat pulses)",
                water(0.5) / 1000.0 / 3.0e-5 * 1e3,
                2.5,
                2.4,
            ),
        ],
        ..LabOutput::default()
    })
}

fn seasons(p: &ParamSet) -> Result<LabOutput, LabError> {
    const G: &[&str] = &["PH-14-064"];
    const A: &[&str] = &["PH-14-065"];
    const F: &[&str] = &["PH-14-066"];
    const H: &[&str] = &["PH-14-067"];
    let base = p.si_value("bio.plants_animals.base_temperature")?;
    let loss = p.si_value("bio.plants_animals.chlorophyll_loss")?;
    let branch = p.si_value("bio.plants_animals.branching_rate")?;
    let torpid = p.si_value("bio.plants_animals.hibernation_temperature")?;
    // Thermal time: a seed needs 60 degree-days above the base temperature.
    let days = |mean: f64| {
        let path = solve([0.0], 1.0 / 48.0, 48 * 80, move |t, _| {
            let t = mean + 5.0 * (2.0 * PI * t).sin();
            [(t - base).max(0.0)]
        });
        path.iter()
            .find(|x| x.1[0] >= 60.0)
            .map_or(f64::NAN, |x| x.0)
    };
    // Pigments of a maple leaf (g/m^2-like units): chlorophyll fades, carotenoids stay longer,
    // anthocyanin builds up from sugar. Absorption bands rounded from leaf optics.
    let pigments = |t: f64| {
        let k = loss * DAY;
        let green = (-k * t).exp();
        let yellow = 0.25 * (-0.25 * k * t).exp();
        let red = 0.8 * (1.0 - (-0.8 * k * (t - 8.0).max(0.0)).exp());
        [green, yellow, red]
    };
    let band = |nm: f64, c: f64, w: f64| (-((nm - c) / w).powi(2)).exp();
    let reflect = |[g, y, r]: [f64; 3], nm: f64| {
        let k = 0.02
            + g * (6.0 * band(nm, 435.0, 35.0)
                + 2.0 * band(nm, 620.0, 45.0)
                + 5.0 * band(nm, 675.0, 16.0)
                + 0.9)
            + y * 16.0 * band(nm, 455.0, 38.0)
            + r * 6.0 * band(nm, 535.0, 42.0);
        // Kubelka-Munk for a scattering of 1.2 in the same units, both faces of the leaf.
        let q = k / 1.2;
        (1.0 + q - (q * q + 2.0 * q).sqrt()) * 0.9
    };
    let image = sunlit(
        "autumn_leaves",
        "カエデの葉の色の移り変わり（左から右へ 0–30 日。葉緑素が減り、カロテノイドが見え、アントシアニンが増える）",
        (128, 96),
        128,
        |x, _| (x * 128.0) as usize,
        |m, nm| reflect(pigments(30.0 * m as f64 / 127.0), nm),
    )?;
    let hue = |c: usize| {
        let px = image.pixels[c];
        f64::from(px[0]) / f64::from(px[1]).max(1e-6)
    };
    let (summer, autumn) = (hue(0), hue(127));
    // Hyphae: tips extend by 40 um per hour on average and split at random.
    let speed = 1.2e-8;
    let rng = Rng::new(14_066, 0);
    let mut tips = 1_u32;
    let mut total = 0.0;
    let dt = 0.02 / branch;
    let mut count = Vec::new();
    for i in 0..500_u32 {
        count.push((f64::from(i) * dt, f64::from(tips)));
        total += f64::from(tips) * speed * dt;
        if tips < 50_000 {
            let mut new = 0;
            for t in 0..tips {
                new += u32::from(rng.uniform_f64(t, i, 0) < 0.02);
            }
            tips += new;
        } else {
            break;
        }
    }
    let growth = (count[count.len() - 1].1 / count[count.len() / 2].1).ln()
        / (count[count.len() - 1].0 - count[count.len() / 2].0);
    // Hibernation: metabolism falls with the body temperature, Q10 = 2.5; cooling is Newtonian.
    let burn = |t: f64| 2.5_f64.powf((t - 310.15) / 10.0);
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            curve(
                "germination",
                "mean soil temperature (C)",
                "days until germination",
                (base - 273.15 + 6.0, base - 273.15 + 25.0, 20),
                |t| days(t + 273.15),
            ),
            Series::new("hyphal_tips", "time (s)", "tips", count),
            curve(
                "hibernation",
                "body temperature (C)",
                "energy use over the active rate (1)",
                (torpid - 273.15, torpid - 273.15 + 30.0, 40),
                |t| burn(t + 273.15),
            ),
        ],
        checks: vec![
            analytic(
                "days until germination 12 degrees above the limit (d)",
                G,
                "60 degree-days / 12 degrees; the daily swing averages out",
                days(base + 12.0),
                5.0,
                0.03,
            ),
            measured(
                "red over green of a leaf in summer, from the picture (1)",
                A,
                "leaves reflect about half as much red as green light (550 and 650 nm)",
                summer,
                0.5,
                0.25,
            ),
            measured(
                "red over green of a maple leaf after a month, from the picture (1)",
                A,
                "red leaves reflect several times more red than green (spectra; unverified)",
                autumn,
                4.0,
                2.5,
            ),
            converged(
                "growth rate of the number of tips over the branching rate (1)",
                F,
                "random splitting: exponential growth at the rate of branching",
                growth / branch,
                1.0,
                0.04,
            ),
            measured(
                "length of hypha per tip in the steady colony (um)",
                F,
                "hyphal growth unit of 40-200 um for moulds (Trinci 1974; unverified)",
                total / f64::from(tips) * 1e6 * (branch / 1e-4),
                120.0,
                90.0,
            ),
            measured(
                "energy use of a ground squirrel at 5 C over the active rate (1)",
                H,
                "2-5 % in deep torpor (respirometry; unverified)",
                burn(278.15),
                0.04,
                0.02,
            ),
        ],
        ..LabOutput::default()
    })
}

fn animals(p: &ParamSet) -> Result<LabOutput, LabError> {
    const C: &[&str] = &["PH-14-068"];
    const M: &[&str] = &["PH-14-070"];
    const S: &[&str] = &["PH-14-071"];
    const Q: &[&str] = &["PH-14-072"];
    let stretch = p.si_value("bio.plants_animals.chromatophore_stretch")?;
    let moment = p.si_value("bio.plants_animals.compass_moment")?;
    let help = p.si_value("bio.plants_animals.mutualism")?;
    let clump = p.si_value("bio.plants_animals.parasitoid_clumping")?;
    // Pigment sacs of 0.05 mm radius on a jittered lattice of 0.6 mm, opened from left to right.
    let rng = Rng::new(14_068, 0);
    let field = 6.0; // mm
    let cells = 10_i32;
    let radius = |x: f64| 0.05 * (1.0 + (stretch - 1.0) * x);
    let spot = |i: i32, j: i32| {
        let id = ((i + 2) * 64 + j + 2) as u32;
        let u = |d| rng.uniform_f64(id, 0, d) - 0.5;
        (
            (f64::from(i) + 0.5 + 0.3 * u(0)) * 0.6,
            (f64::from(j) + 0.5 + 0.3 * u(1)) * 0.6,
            (rng.uniform_f64(id, 0, 2) * 3.0) as usize,
        )
    };
    let kind = |x: f64, y: f64| {
        let (px, py) = (x * field, y * field);
        let (ci, cj) = ((px / 0.6) as i32, (py / 0.6) as i32);
        for i in ci - 1..=ci + 1 {
            for j in cj - 1..=cj + 1 {
                let (sx, sy, k) = spot(i.min(cells), j.min(cells));
                if (px - sx).hypot(py - sy) < radius(sx / field) {
                    return 1 + k;
                }
            }
        }
        0
    };
    let image = sunlit(
        "squid_skin",
        "イカの皮膚の拡大（6 mm 四方）。左は色素胞が縮んだ状態、右は筋肉で引き広げた状態",
        (192, 192),
        4,
        kind,
        |m, nm| match m {
            0 => 0.55,
            // Yellow, red and brown ommochrome sacs: absorption edges move to the red.
            1 => 0.04 + 0.5 / (1.0 + (-(nm - 510.0) / 15.0).exp()),
            2 => 0.03 + 0.4 / (1.0 + (-(nm - 590.0) / 15.0).exp()),
            _ => 0.03 + 0.10 / (1.0 + (-(nm - 610.0) / 40.0).exp()),
        },
    )?;
    let pale = |lo: usize, hi: usize| {
        let mut n = 0;
        for r in 0..192 {
            for c in lo..hi {
                n += usize::from(luminance(image.pixels[r * 192 + c]) > 0.5);
            }
        }
        n as f64 / (192 * (hi - lo)) as f64
    };
    let shut = 1.0 - pale(0, 48);
    let expected = integrate(0.0, 0.25, 200, |x| PI * radius(x).powi(2) / 0.36) / 0.25;
    // Compass needle in 50 uT against thermal motion.
    let ratio = |m: f64| m * 5.0e-5 / (1.380_649e-23 * 310.0);
    let align = |x: f64| 1.0 / x.tanh() - 1.0 / x;
    let x = ratio(moment);
    let direct = integrate(0.0, PI, 4000, |a| {
        a.sin() * a.cos() * (x * (a.cos() - 1.0)).exp()
    }) / integrate(0.0, PI, 4000, |a| a.sin() * (x * (a.cos() - 1.0)).exp());
    // Two partners that raise each other's capacity.
    let pair = |b: f64| {
        solve([0.1, 0.1], 0.02, 20_000, move |_, y| {
            [
                y[0] * (1.0 - y[0] + b * y[1]),
                y[1] * (1.0 - y[1] + b * y[0]),
            ]
        })
    };
    let together = pair(0.5);
    let shown = pair(help);
    // Hosts and parasitoids, one generation per step; attacks clumped with exponent k.
    let run = |k: f64| {
        let (mut h, mut q) = (11.0, 11.0);
        let mut out = Vec::new();
        for i in 0..150 {
            out.push((f64::from(i), h));
            let safe = (1.0_f64 + 0.1 * q / k).powf(-k);
            (h, q) = (2.0 * h * safe, h * (1.0 - safe));
        }
        out
    };
    let spread = |v: &[(f64, f64)]| {
        let tail = &v[100..];
        tail.iter().map(|x| x.1).fold(0.0, f64::max)
            / tail
                .iter()
                .map(|x| x.1)
                .fold(f64::INFINITY, f64::min)
                .max(1e-300)
    };
    let steady = run(0.5)[149].1;
    let balance = {
        // 2 (1 + a P / k)^-k = 1 and P = H / 2 for k = 1/2.
        let q = 0.5 / 0.1 * (2.0_f64.powf(2.0) - 1.0);
        2.0 * q
    };
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            curve(
                "compass_alignment",
                "log10 of the magnetic moment (A m^2)",
                "mean alignment with the field of the Earth (1)",
                (moment.log10() - 1.5, moment.log10() + 1.5, 40),
                |m| align(ratio(10.0_f64.powf(m))),
            ),
            path_curve(
                "mutualists",
                "time",
                "numbers over the capacity alone (1)",
                &shown,
                0,
            ),
            Series::new("hosts", "generation", "hosts", run(clump)),
        ],
        checks: vec![
            converged(
                "skin covered by shut sacs, from the picture (1)",
                C,
                "area of the sacs over the lattice cell on the left quarter",
                shut,
                expected,
                0.03,
            ),
            analytic(
                "growth of a sac's area when it opens (1)",
                C,
                "square of the stretch",
                (radius(1.0) / radius(0.0)).powi(2),
                stretch * stretch,
                1e-12,
            ),
            converged(
                "alignment of the compass (1)",
                M,
                "Langevin function against the Boltzmann average over all directions",
                align(x),
                direct,
                1e-5,
            ),
            measured(
                "alignment of a magnetotactic bacterium in 50 uT (1)",
                M,
                "swimming along the field with about 0.8-0.95 of the speed (Frankel 1984; unverified)",
                align(ratio(1.0e-15)),
                0.9,
                0.07,
            ),
            analytic(
                "numbers of two partners, benefit 0.5 (1)",
                S,
                "1 / (1 - b)",
                together[20_000].1[0],
                2.0,
                1e-6,
            ),
            analytic(
                "hosts in balance with clumped parasitoids (1)",
                Q,
                "2 (1 + a P / k)^(-k) = 1 and H = 2 P (May 1978)",
                steady,
                balance,
                1e-3,
            ),
            invariant(
                "largest over smallest host number with spread-out attacks, at least (log10)",
                Q,
                "Nicholson-Bailey: random search is unstable, the oscillations grow",
                spread(&run(1e6)).log10().min(3.0),
                3.0,
                0.0,
            ),
            analytic(
                "field of the colour scale of the compass with the moment (1)",
                M,
                "weak alignment is linear in the moment",
                log_slope(&[(1.0, align(0.001)), (2.0, align(0.002))]),
                1.0,
                1e-3,
            ),
        ],
        warnings: vec!["鳥の磁気の感覚の仕組み（磁鉄鉱か、光で生じるラジカル対か）は未確定".into()],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "bio.glow_clock",
            title: "ホタルの光と体内時計",
            terms: &["PH-14-037", "PH-14-038"],
            params: &[
                "bio.plants_animals.glow_wavelength",
                "bio.plants_animals.clock_period",
            ],
            run: glow_and_clock,
        },
        Lab {
            id: "bio.plant_body",
            title: "植物の屈性、蒸散、気孔、道管",
            terms: &["PH-14-059", "PH-14-060", "PH-14-061", "PH-14-063"],
            params: &[
                "bio.plants_animals.stem_sensitivity",
                "bio.plants_animals.humidity",
                "bio.plants_animals.vessel_radius",
            ],
            run: plant_body,
        },
        Lab {
            id: "bio.seasons",
            title: "発芽、紅葉、菌糸、冬眠",
            terms: &["PH-14-064", "PH-14-065", "PH-14-066", "PH-14-067"],
            params: &[
                "bio.plants_animals.base_temperature",
                "bio.plants_animals.chlorophyll_loss",
                "bio.plants_animals.branching_rate",
                "bio.plants_animals.hibernation_temperature",
            ],
            run: seasons,
        },
        Lab {
            id: "bio.animal_senses_partners",
            title: "体色変化、磁気受容、共生、寄生",
            terms: &["PH-14-068", "PH-14-070", "PH-14-071", "PH-14-072"],
            params: &[
                "bio.plants_animals.chromatophore_stretch",
                "bio.plants_animals.compass_moment",
                "bio.plants_animals.mutualism",
                "bio.plants_animals.parasitoid_clumping",
            ],
            run: animals,
        },
    ]
}
