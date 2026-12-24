//! Labs of T-0411: curling paper, wet cloth, washing, stains, dust, mould and an iced glass.

use core::f64::consts::PI;

use echo_core::rng::Rng;
use echo_lab::color::{planck, xyz_of};
use echo_lab::quick::{
    analytic, at_pixels, converged, curve, integrate, invariant, luminance, measured, path_curve,
    root, solve, sunlit,
};
use echo_lab::{Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

const G: f64 = 9.806_65;

fn sunlight(nm: f64) -> f64 {
    planck(nm, 5772.0)
}

/// Curvature times the thickness of `n` bonded layers whose free strain is `free(z)`, z in 0..1,
/// from the balance of force and moment; and the largest leftover of the two balances.
fn bend(n: usize, free: impl Fn(f64) -> f64) -> (f64, f64) {
    let z = |i: usize| (i as f64 + 0.5) / n as f64;
    let mean = (0..n).map(|i| free(z(i))).sum::<f64>() / n as f64;
    let inertia = (0..n).map(|i| (z(i) - 0.5).powi(2)).sum::<f64>();
    let k = (0..n)
        .map(|i| (free(z(i)) - mean) * (z(i) - 0.5))
        .sum::<f64>()
        / inertia;
    let stress = |i: usize| mean + k * (z(i) - 0.5) - free(z(i));
    let force = (0..n).map(stress).sum::<f64>().abs();
    let moment = (0..n).map(|i| stress(i) * (z(i) - 0.5)).sum::<f64>().abs();
    (k, force.max(moment))
}

fn paper(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-27-013"];
    let step = p.si_value("everyday.household.humidity_step")?;
    // Office paper, 0.1 mm thick, grows across its fibres by about 0.8 % from dry to damp.
    let (thick, growth) = (1.0e-4, 0.008);
    let strain = growth * step;
    let half = |z: f64| if z > 0.5 { strain } else { 0.0 };
    let (k, left) = bend(2000, half);
    let curvature = k / thick;
    // Moisture that soaked in only partly: the curl passes through a maximum.
    let soaked = |d: f64| bend(400, |z| if z > 1.0 - d { strain } else { 0.0 }).0 / thick;
    // Side view of a 60 mm strip fixed in the middle.
    let w = 0.03_f64;
    let height = move |x: f64| {
        let r = 1.0 / curvature.max(1e-9);
        if x.abs() < r {
            r - (r * r - x * x).sqrt()
        } else {
            f64::INFINITY
        }
    };
    let end = {
        let a = (w * curvature).min(PI);
        a.sin() / curvature.max(1e-9)
    };
    Ok(LabOutput {
        images: vec![sunlit(
            "curled_strip",
            "片面が湿った紙（幅 6 cm）を真横から見た形。湿った面が外側になる。紙は見やすいように 10 倍の厚さ",
            (256, 128),
            2,
            |x, y| {
                let (u, v) = ((x - 0.5) * 0.08, 0.036 - y * 0.04);
                usize::from(u.abs() < end && (v + height(u) - 0.0305).abs() < 5e-4)
            },
            |m, _| if m == 1 { 0.85 } else { 0.18 },
        )?],
        series: vec![
            curve(
                "curl_over_depth",
                "damp share of the thickness (1)",
                "curvature (1/m)",
                (0.02, 0.98, 48),
                soaked,
            ),
            curve(
                "curl",
                "humidity step (1)",
                "curvature (1/m)",
                (0.0, 0.9, 20),
                |s| 1.5 * growth * s / thick,
            ),
        ],
        checks: vec![
            converged(
                "curvature times thickness over the strain (1)",
                T,
                "Timoshenko (1925) for two equal layers: 3/2",
                k / strain,
                1.5,
                1e-5,
            ),
            invariant(
                "leftover force and moment (relative)",
                T,
                "no load from outside",
                left / strain,
                0.0,
                1e-9,
            ),
            invariant(
                "curl of paper damp on both sides (1)",
                T,
                "even strain does not bend",
                bend(500, |_| strain).0,
                0.0,
                1e-12,
            ),
            converged(
                "damp share with the strongest curl (1)",
                T,
                "k h = 6 e d (1 - d): largest at 1/2",
                (1..100)
                    .map(|i| f64::from(i) * 0.01)
                    .fold(
                        (0.0, 0.0),
                        |b, d| if soaked(d) > b.1 { (d, soaked(d)) } else { b },
                    )
                    .0,
                0.5,
                0.011,
            ),
        ],
        ..LabOutput::default()
    })
}

fn cloth(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-27-014"];
    let time = p.si_value("everyday.household.wick_time")?;
    let r = p.si_value("everyday.household.pore_radius")?;
    let (gamma, eta, rho, cosine) = (0.072, 1.0e-3, 1000.0, 0.5);
    // Rise with inertia and weight in tubes of radius r.
    let rise = |r: f64, gravity: f64, t_end: f64| {
        let pull = 2.0 * gamma * cosine / r;
        // Logarithmic time: the start is much faster than the end.
        let t0 = 1e-9_f64;
        let l0 = (pull / rho).sqrt() * t0;
        let steps = 4000;
        solve(
            [l0],
            (t_end / t0).ln() / f64::from(steps),
            steps as usize,
            move |u, y| {
                let t = t0 * u.exp();
                // Speed from the balance of capillary pull, weight, drag and momentum inflow.
                let l = y[0].max(1e-15);
                let drag = 8.0 * eta * l / (r * r);
                let net = (pull - rho * gravity * l).max(0.0);
                let v = (-drag + (drag * drag + 4.0 * rho * net).sqrt()) / (2.0 * rho);
                [v * t]
            },
        )
        .into_iter()
        .map(|(u, y)| (t0 * u.exp(), y))
        .collect::<Vec<_>>()
    };
    let washburn = |r: f64, t: f64| (gamma * r * t * cosine / (2.0 * eta)).sqrt();
    let level = rise(5e-6, 0.0, 30.0);
    let up = rise(r, G, time);
    let front = up[up.len() - 1].1[0];
    // Wet cloth is darker: light turned back at the water surface meets the dye again
    // (Angstrom 1925): dry / (n^2 (1 - dry) + dry).
    let dye = |nm: f64| 0.08 + 0.5 * (-((nm - 460.0) / 45.0).powi(2)).exp();
    let wet = |a: f64| a / (1.77 * (1.0 - a) + a);
    let tall = 0.2;
    let picture = sunlit(
        "wicking_cloth",
        "下端を水につけた青い布（高さ 20 cm）。濡れたところは暗く見える",
        (128, 192),
        3,
        |x, y| {
            if !(0.1..0.9).contains(&x) {
                2
            } else {
                usize::from(y * tall < front)
            }
        },
        |m, nm| match m {
            0 => dye(nm),
            1 => wet(dye(nm)),
            _ => 0.8,
        },
    )?;
    let ratio = luminance(picture.pixels[191 * 128 + 64]) / luminance(picture.pixels[64]);
    // Drying: constant while the surface is wet, then falling.
    let dry = solve([0.3], 10.0, 1500, |_, y| [-4.0e-5 * (y[0] / 0.05).min(1.0)]);
    let shade = if front > 0.001 && front < 0.199 {
        let mean = |f: &dyn Fn(f64) -> f64| xyz_of(|nm| sunlight(nm) * f(nm))[1];
        mean(&|nm| wet(dye(nm))) / mean(&dye)
    } else {
        1.0
    };
    Ok(LabOutput {
        images: vec![picture],
        series: vec![
            path_curve("front", "time (s)", "height of the wet front (m)", &up, 0),
            path_curve("drying", "time (s)", "water (kg/m^2)", &dry, 0),
        ],
        checks: vec![
            converged(
                "length soaked after 30 s over the Washburn law (1)",
                T,
                "sqrt(gamma r t cos / (2 eta)) once the start is forgotten",
                level[level.len() - 1].1[0] / washburn(5e-6, 30.0),
                1.0,
                1e-3,
            ),
            converged(
                "final height in 0.2 mm tubes (m)",
                T,
                "Jurin: 2 gamma cos / (rho g r)",
                rise(2e-4, G, 1e3)[4000].1[0],
                2.0 * gamma * cosine / (rho * G * 2e-4),
                2e-4,
            ),
            invariant(
                "height gained by a liquid that does not wet (m)",
                T,
                "cos = 0: no pull",
                washburn(5e-6, 30.0) * (0.5 * PI).cos().sqrt(),
                0.0,
                1e-6,
            ),
            converged(
                "luminance of the wet over the dry cloth (1)",
                T,
                "read back from the picture against the formula",
                ratio,
                shade,
                0.01,
            ),
            invariant(
                "water lost in the first hour (kg/m^2)",
                T,
                "constant rate while the surface is wet",
                dry[0].1[0] - dry[360].1[0],
                0.144,
                1e-6,
            ),
        ],
        warnings: vec!["濡れ角 60°、乾く速さは未照合の仮の値".into()],
        ..LabOutput::default()
    })
}

fn washing(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-27-015"];
    let soap = p.si_value("everyday.household.detergent")?;
    // Surface tension of water and tension between water and oil, both lowered by the soap;
    // above 8 mol/m^3 extra soap goes into micelles.
    let lower = |c: f64| 2.0 * 8.314 * 313.15 * 3.2e-6 * (1.0 + c.min(8.0)).ln();
    let oil_water = |c: f64| (0.050 - lower(c)).max(1e-3);
    // Oil on polyester under water: tensions fibre-water 0.043 and fibre-oil 0.013 N/m.
    let angle = |c: f64| {
        let (water, oil) = (0.043 - lower(c), 0.013);
        ((water - oil) / oil_water(c)).clamp(-1.0, 1.0).acos()
    };
    let work = |c: f64| oil_water(c) * (1.0 + angle(c).cos());
    // Roll-up needs little work: removal rate falls with the work of adhesion.
    let rate = |c: f64| 3.0e-3 * (-work(c) / 0.012).exp();
    let bath = solve([1.0, 0.0], 2.0, 900, move |_, y| {
        let out = rate(soap) * y[0];
        [-out, out]
    });
    let last = bath[900].1;
    // Separate route to the work: tensions before and after pulling the oil off.
    let pulled = |c: f64| (0.043 - lower(c)) + oil_water(c) - 0.013;
    Ok(LabOutput {
        series: vec![
            path_curve("dirt_left", "time (s)", "dirt on the cloth (1)", &bath, 0),
            curve(
                "oil_angle",
                "detergent (mol/m^3)",
                "contact angle of the oil in the bath (rad)",
                (0.0, (2.0 * soap).max(1.0), 40),
                angle,
            ),
            curve(
                "work_of_adhesion",
                "detergent (mol/m^3)",
                "work to pull the oil off (J/m^2)",
                (0.0, (2.0 * soap).max(1.0), 40),
                work,
            ),
        ],
        checks: vec![
            analytic(
                "work of adhesion without detergent (J/m^2)",
                T,
                "Young-Dupre against the sum of the tensions",
                work(0.0),
                pulled(0.0),
                1e-9,
            ),
            invariant(
                "dirt on the cloth and in the bath (1)",
                T,
                "nothing disappears",
                last[0] + last[1],
                1.0,
                1e-12,
            ),
            analytic(
                "work of adhesion at 5 mol/m^3 (J/m^2)",
                T,
                "Young-Dupre against the sum of the tensions: the soap lowers both",
                work(5.0),
                pulled(5.0),
                1e-9,
            ),
            analytic(
                "dirt left after half an hour (1)",
                T,
                "first-order removal",
                last[0],
                (-rate(soap) * 1800.0).exp(),
                1e-8,
            ),
        ],
        warnings: vec!["繊維と油の張力、はがれる速さの式は未照合の仮の値".into()],
        ..LabOutput::default()
    })
}

fn stain(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-27-016"];
    let pinned = p.si_value("everyday.household.pinned_share")?;
    // Thin drop with a fixed edge: height (1 - r^2)(1 - t), loss (1 - r^2)^(-1/2) / 4 per area.
    // The flow that feeds the edge carries particles outwards.
    let speed = |r: f64, t: f64| {
        let s = 1.0 - r * r;
        (s.sqrt() - s * s) / (4.0 * r * s * (1.0 - t))
    };
    let count = 6000;
    let mut left = Vec::new();
    // Rings of equal solute: the share inside r0 is 1 - (1 - r0^2)^2.
    for i in 0..count {
        let share = (f64::from(i) + 0.5) / f64::from(count);
        let mut r = (1.0 - (1.0 - share).sqrt()).sqrt();
        // Even steps in ln(1 - t) and a cut just before the edge.
        let steps = 400;
        let h = -(1.0 - pinned).ln() / f64::from(steps);
        for k in 0..steps {
            let f = |r: f64, u: f64| speed(r.min(0.999_999), 1.0 - (-u).exp()) * (-u).exp();
            let u = h * f64::from(k);
            let a = f(r, u);
            r += h * f(r + 0.5 * h * a, u + 0.5 * h);
            if r >= 0.9999 {
                r = 1.0;
                break;
            }
        }
        left.push(r);
    }
    let ring = left.iter().filter(|r| **r >= 1.0).count() as f64 / f64::from(count);
    let theory = |t: f64| (1.0 - (1.0 - t).powf(0.75)).powf(4.0 / 3.0);
    // Deposit per area: ring blurred over 3 % of the radius, the rest where the flow left it.
    let width = 0.03;
    let mut bins = [0.0_f64; 60];
    for r in left.iter().filter(|r| **r < 1.0) {
        bins[((r * 60.0) as usize).min(59)] += 1.0 / f64::from(count);
    }
    let deposit = |r: f64| {
        let b = (r * 60.0) as usize;
        let inner = if b < 60 {
            bins[b] * 3600.0 / (PI * (2 * b + 1) as f64)
        } else {
            0.0
        };
        inner
            + ring / (2.0 * PI * width * (2.0 * PI).sqrt())
                * (-0.5 * ((r - 1.0) / width).powi(2)).exp()
    };
    // Coffee over white paper; light passes the layer twice.
    let coffee = |nm: f64| 0.45 * ((560.0 - nm) / 130.0).exp();
    let (size, scale) = (256, 1.3);
    let table: Vec<[f64; 3]> = (0..=300)
        .map(|i| {
            let d = deposit(f64::from(i) / 300.0 * 1.9);
            xyz_of(|nm| sunlight(nm) * 0.85 * (-2.0 * coffee(nm) * d).exp())
        })
        .collect();
    let xyz: Vec<[f64; 3]> = at_pixels(size, size, |x, y| {
        let r = f64::hypot(x - 0.5, y - 0.5) * 2.0 * scale;
        table[((r / 1.9 * 300.0) as usize).min(300)]
    });
    let image = LabImage::from_xyz_balanced(
        "coffee_ring",
        "白い紙の上で乾いたコーヒーの滴の跡",
        size,
        size,
        &xyz,
        xyz_of(sunlight),
    )?;
    let bare = luminance(image.pixels[2 * size + 2]);
    let total = integrate(0.0, 1.9, 20_000, |r| 2.0 * PI * r * deposit(r));
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            curve(
                "ring_growth",
                "share of the drying time (1)",
                "share of the coffee in the ring (1)",
                (0.0, pinned, 40),
                theory,
            ),
            curve(
                "deposit",
                "distance over the radius of the drop (1)",
                "coffee per area (1)",
                (0.0, 1.2, 120),
                deposit,
            ),
        ],
        checks: vec![
            converged(
                "share of the coffee in the ring (1)",
                T,
                "(1 - (1 - t)^(3/4))^(4/3) (Deegan et al. 1997)",
                ring,
                theory(pinned),
                0.01,
            ),
            analytic(
                "loss over the whole drop (1)",
                T,
                "integral of the edge-enhanced evaporation equals the volume lost, pi / 2",
                integrate(0.0, 0.5 * PI, 2000, |a| 2.0 * PI * a.sin() * 0.25),
                0.5 * PI,
                1e-6,
            ),
            invariant(
                "coffee on the paper (1)",
                T,
                "nothing disappears",
                total,
                1.0,
                0.03,
            ),
            converged(
                "luminance of the bare paper (1)",
                T,
                "read back from the picture",
                bare,
                0.85,
                0.01,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Slip correction of small particles in room air (Davies 1945) for the diameter `d` (m).
fn slip(d: f64) -> f64 {
    let kn = 2.0 * 6.6e-8 / d;
    1.0 + kn * (1.257 + 0.4 * (-1.1 / kn).exp())
}

/// Settling speed (m/s) of mineral dust, 2500 kg/m^3.
fn settle(d: f64) -> f64 {
    2500.0 * G * d * d * slip(d) / (18.0 * 1.81e-5)
}

fn dust(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-27-019"];
    let time = p.si_value("everyday.household.dust_time")?;
    // Dust in the air: 3 ug/m^3 of 10 um grains; bare share after a while by random landing.
    let d = 1.0e-5;
    let mass = 2500.0 * PI / 6.0 * d * d * d;
    let landing = 3.0e-9 / mass * settle(d);
    let covered = |t: f64| 1.0 - (-landing * t * 0.25 * PI * d * d * 4.0).exp();
    let fall = {
        let drag = 3.0 * PI * 1.81e-5 * d / slip(d);
        let end = solve([0.0], 1e-6, 20_000, move |_, y| [G - drag * y[0] / mass]);
        end[20_000].1[0]
    };
    // Still room of 2.4 m height without fresh dust.
    let room = solve([1.0, 0.0], 1.0, 3600, move |_, y| {
        let f = settle(d) / 2.4 * y[0];
        [-f, f]
    });
    // Black shelf; a vase stood on it all the time.
    let share = covered(time);
    let size = 256;
    let rng = Rng::new(27_019, 0);
    let sun = xyz_of(sunlight);
    let xyz: Vec<[f64; 3]> = at_pixels(size, size, |x, y| {
        let vase = f64::hypot(x - 0.6, (y - 0.5) * 1.4) < 0.18;
        let grain = rng.uniform_f64((x * 1e4) as u32, (y * 1e4) as u32, 0) - 0.5;
        let s = if vase {
            0.0
        } else {
            (share * (1.0 + 0.5 * grain)).clamp(0.0, 1.0)
        };
        sun.map(|c| c * (0.03 * (1.0 - s) + 0.45 * s))
    });
    let picture = LabImage::from_xyz_balanced(
        "dusty_shelf",
        "黒い棚。置いてあった花びんをどけた跡だけ埃がない",
        size,
        size,
        &xyz,
        sun,
    )?;
    let clean = luminance(picture.pixels[128 * size + 154]);
    Ok(LabOutput {
        images: vec![picture],
        series: vec![
            curve(
                "settling_speed",
                "log10 of the diameter (m)",
                "log10 of the speed (m/s)",
                (-7.0, -4.3, 40),
                |e| settle(10.0_f64.powf(e)).log10(),
            ),
            curve(
                "covered",
                "time (days)",
                "covered share of the shelf (1)",
                (0.0, time / 86_400.0, 40),
                |t| covered(t * 86_400.0),
            ),
        ],
        checks: vec![
            converged(
                "final speed of a falling grain over the Stokes law (1)",
                T,
                "integration of the motion with drag",
                fall / settle(d),
                1.0,
                1e-6,
            ),
            measured(
                "settling speed of 10 um dust (mm/s)",
                T,
                "7.6 mm/s for 2500 kg/m^3 (aerosol tables, e.g. Hinds; unverified)",
                1e3 * settle(d),
                7.6,
                0.2,
            ),
            invariant(
                "dust in the air and on the floor (1)",
                T,
                "mass conservation",
                room[3600].1[0] + room[3600].1[1],
                1.0,
                1e-12,
            ),
            converged(
                "luminance of the clean spot (1)",
                T,
                "read back from the picture",
                clean,
                0.03,
                1e-3,
            ),
        ],
        warnings: vec!["空気中の埃の量は仮の値。綿ぼこりの繊維は含まない".into()],
        ..LabOutput::default()
    })
}

/// Growth rate of a mould (1/s): Ratkowsky et al. (1982), limits 5 C and 37 C, best 25 C.
fn grow(t: f64) -> f64 {
    let (lo, hi) = (278.15, 310.15);
    if t <= lo || t >= hi {
        return 0.0;
    }
    let f = |t: f64| (t - lo) * (1.0 - (0.18 * (t - hi)).exp());
    3.0e-5 * (f(t) / f(301.0)).powi(2)
}

fn mould(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-27-020"];
    let time = p.si_value("everyday.household.mold_time")?;
    let temp = p.si_value("everyday.household.wall_temperature")?;
    // Hyphae spread: diffusion 1e-13 m^2/s; growth limited by the food.
    let spread = 1.0e-13;
    let pace = |t: f64| 2.0 * (spread * grow(t)).sqrt();
    // Front of the growth equation in scaled units: speed 2 minus the known slow approach.
    let front = |t_end: f64| {
        let (n, h) = (1200, 0.25);
        let dt = 0.2 * h * h;
        let mut u = vec![0.0; n];
        u[..8].fill(1.0);
        let steps = (t_end / dt) as usize;
        let mut half = Vec::new();
        for s in 1..=steps {
            let old = u.clone();
            for i in 1..n - 1 {
                let lap = (old[i - 1] - 2.0 * old[i] + old[i + 1]) / (h * h);
                u[i] += dt * (lap + old[i] * (1.0 - old[i]));
            }
            if s == steps / 2 || s == steps {
                let i = u.iter().position(|v| *v < 0.5).unwrap_or(0);
                half.push(h * (i as f64 - (0.5 - u[i]) / (u[i - 1] - u[i])));
            }
        }
        (half[1] - half[0]) / (0.5 * t_end)
    };
    let waves = front(100.0);
    // Spores on a damp wall of 10 cm: colonies as discs that spread at the front speed.
    let rng = Rng::new(27_020, 0);
    let spores: Vec<[f64; 3]> = (0..40)
        .map(|i| {
            [
                0.1 * rng.uniform_f64(i, 0, 0),
                0.1 * rng.uniform_f64(i, 0, 1),
                3.0e5 * rng.uniform_f64(i, 0, 2),
            ]
        })
        .collect();
    let reach = |s: &[f64; 3], t: f64| pace(temp) * (t - s[2]).max(0.0);
    let cover = |t: f64| {
        at_pixels(64, 64, |x, y| {
            spores
                .iter()
                .any(|s| f64::hypot(0.1 * x - s[0], 0.1 * y - s[1]) < reach(s, t))
        })
        .into_iter()
        .filter(|v| *v)
        .count() as f64
            / 4096.0
    };
    // Black melanin of the older inner part, pale young rim.
    let picture = sunlit(
        "mouldy_wall",
        "白い壁（10 cm 四方）に広がったカビ。縁は若くて薄く、内側ほど濃い",
        (256, 256),
        12,
        |x, y| {
            let age = spores
                .iter()
                .map(|s| reach(s, time) - f64::hypot(0.1 * x - s[0], 0.1 * y - s[1]))
                .fold(0.0, f64::max);
            ((age / 2.0e-4).ceil() as usize).min(11)
        },
        |m, nm| {
            let dark = (-(m as f64) * 0.35).exp();
            (0.8 * dark + 0.05 * (1.0 - dark)) * (1.0 - 0.1 * (1.0 - dark) * ((700.0 - nm) / 300.0))
        },
    )?;
    Ok(LabOutput {
        images: vec![picture],
        series: vec![
            curve(
                "growth_rate",
                "temperature (C)",
                "growth rate (1/s)",
                (0.0, 40.0, 60),
                |t| grow(t + 273.15),
            ),
            curve(
                "covered",
                "time (days)",
                "covered share of the wall (1)",
                (0.0, time / 86_400.0, 20),
                |d| cover(d * 86_400.0),
            ),
        ],
        checks: vec![
            converged(
                "speed of the growing edge (1)",
                T,
                "Fisher: 2 sqrt(D mu), less 3/(2 t) on the way (Bramson 1983)",
                waves,
                2.0 - 1.5 * 2.0_f64.ln() / 50.0,
                0.02,
            ),
            invariant(
                "growth outside the limits of temperature (1/s)",
                T,
                "zero at 5 C and at 37 C",
                grow(278.15) + grow(310.15) + grow(273.15),
                0.0,
                0.0,
            ),
            measured(
                "spread of a colony at 25 C (mm/day)",
                T,
                "a fraction of a millimetre to some millimetres a day (unverified)",
                pace(298.15) * 86_400.0 * 1e3,
                0.4,
                0.25,
            ),
        ],
        warnings: vec!["特定の種の値ではない。広がる速さと色は仮の値".into()],
        ..LabOutput::default()
    })
}

/// Vapour pressure over water (Pa), Magnus form with the WMO coefficients; `t` in C.
fn vapour(t: f64) -> f64 {
    611.2 * (17.62 * t / (243.12 + t)).exp()
}

fn glass(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-27-021"];
    let humidity = p.si_value("everyday.household.room_humidity")?;
    let room = 25.0;
    let dew = |rh: f64| root(-40.0, room + 1.0, |t| vapour(t) - rh * vapour(room));
    // Outside of the glass: heat from the room and from condensing water passes the 2 mm wall.
    let (wall, film, area) = (1.0 / 0.002, 10.0, 0.02);
    // Vapour transfer by the Lewis relation: h / (rho cp), density of vapour from pressure.
    let condense = |ts: f64, rh: f64| {
        let density = |e: f64| e * 0.018 / (8.314 * 298.15);
        (film / 1200.0 * (density(rh * vapour(room)) - density(vapour(ts)))).max(0.0)
    };
    let surface = |inside: f64, rh: f64| {
        root(inside, room, |ts| {
            wall * (ts - inside) - film * (room - ts) - 2.45e6 * condense(ts, rh)
        })
    };
    // 60 g of ice in 150 g of water at 0 C, then the drink warms. State: ice (kg), water
    // heat (J), dew (kg), heat taken from the room (J).
    let state = solve([0.06, 0.0, 0.0, 0.0], 5.0, 2880, move |_, y| {
        let mass = 0.15 + 0.06 - y[0];
        let inside = if y[0] > 0.0 {
            0.0
        } else {
            y[1] / (mass * 4186.0)
        };
        let ts = surface(inside, humidity).unwrap_or(inside);
        let m = condense(ts, humidity) * area;
        let q = film * area * (room - ts) + 2.45e6 * m;
        if y[0] > 0.0 {
            [-q / 3.337e5, 0.0, m, q]
        } else {
            [0.0, q, m, q]
        }
    });
    let last = state[2880].1;
    let melt = state
        .iter()
        .find(|s| s.1[0] <= 0.0)
        .map_or(f64::NAN, |s| s.0);
    let used = (0.06 - last[0]) * 3.337e5 + last[1];
    Ok(LabOutput {
        series: vec![
            path_curve("ice", "time (s)", "ice (kg)", &state, 0),
            path_curve(
                "dew_on_glass",
                "time (s)",
                "water on the outside (kg)",
                &state,
                2,
            ),
            curve(
                "dew_point",
                "relative humidity (1)",
                "dew point (C)",
                (0.1, 1.0, 30),
                |h| dew(h).unwrap_or(f64::NAN),
            ),
            Series::new(
                "outer_surface",
                "relative humidity (1)",
                "outside of the glass (C)",
                (1..=19)
                    .filter_map(|i| {
                        let h = 0.05 * f64::from(i);
                        surface(0.0, h).ok().map(|t| (h, t))
                    })
                    .collect(),
            ),
        ],
        checks: vec![
            measured(
                "dew point at 25 C and 50 % (C)",
                T,
                "13.9 C (psychrometric tables)",
                dew(0.5)?,
                13.9,
                0.1,
            ),
            invariant(
                "heat from the room minus heat taken by ice and water (J)",
                T,
                "energy balance",
                last[3] - used,
                0.0,
                25.0,
            ),
            invariant(
                "dew when the air is drier than the dew point of the glass (kg/m^2/s)",
                T,
                "no condensation",
                condense(surface(0.0, 0.1)?, 0.1),
                0.0,
                0.0,
            ),
            analytic(
                "heat to melt the ice (kJ)",
                T,
                "0.06 kg times 333.7 kJ/kg",
                state
                    .iter()
                    .find(|s| s.1[0] <= 0.0)
                    .map_or(f64::NAN, |s| s.1[3])
                    * 1e-3,
                20.02,
                5e-3,
            ),
            measured(
                "time until the ice is gone (h)",
                T,
                "an hour or two on the table (everyday experience)",
                melt / 3600.0,
                1.0,
                0.5,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "everyday.household.paper_curl",
            title: "紙のカール",
            terms: &["PH-27-013"],
            params: &["everyday.household.humidity_step"],
            run: paper,
        },
        Lab {
            id: "everyday.household.cloth",
            title: "布の濡れと乾き",
            terms: &["PH-27-014"],
            params: &[
                "everyday.household.wick_time",
                "everyday.household.pore_radius",
            ],
            run: cloth,
        },
        Lab {
            id: "everyday.household.washing",
            title: "洗浄",
            terms: &["PH-27-015"],
            params: &["everyday.household.detergent"],
            run: washing,
        },
        Lab {
            id: "everyday.household.stain",
            title: "染み広がり（コーヒーの輪）",
            terms: &["PH-27-016"],
            params: &["everyday.household.pinned_share"],
            run: stain,
        },
        Lab {
            id: "everyday.household.dust",
            title: "埃の堆積",
            terms: &["PH-27-019"],
            params: &["everyday.household.dust_time"],
            run: dust,
        },
        Lab {
            id: "everyday.household.mould",
            title: "カビの発生",
            terms: &["PH-27-020"],
            params: &[
                "everyday.household.mold_time",
                "everyday.household.wall_temperature",
            ],
            run: mould,
        },
        Lab {
            id: "everyday.household.iced_glass",
            title: "氷の融解とグラスの結露",
            terms: &["PH-27-021"],
            params: &["everyday.household.room_humidity"],
            run: glass,
        },
    ]
}
