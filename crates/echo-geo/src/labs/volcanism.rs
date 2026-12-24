//! Labs of T-0374: magma on its way up, eruptions, flows, geysers and what cooling leaves.

use core::f64::consts::PI;

use echo_core::rng::Rng;
use echo_lab::color::{planck, xyz_of};
use echo_lab::quick::{
    analytic, at_pixels, converged, curve, invariant, log_slope, luminance, map, measured,
    path_curve, root, solve, sunlit,
};
use echo_lab::{Lab, LabError, LabImage, LabOutput};
use echo_params::ParamSet;

const G: f64 = 9.806_65;

/// Random points in the unit square, spread evenly by `rounds` of moving to the cell centre.
fn sites(n: u32, rounds: usize, stream: u32) -> Vec<[f64; 2]> {
    let rng = Rng::new(13_030, stream);
    let mut s: Vec<[f64; 2]> = (0..n)
        .map(|i| [rng.uniform_f64(i, 0, 0), rng.uniform_f64(i, 0, 1)])
        .collect();
    let grid = 96;
    for _ in 0..rounds {
        let mut sum = vec![[0.0_f64; 3]; s.len()];
        for j in 0..grid {
            for i in 0..grid {
                let at = |k: usize| (k as f64 + 0.5) / grid as f64;
                let (x, y) = (at(i), at(j));
                let (k, _, _) = near(&s, x, y);
                let c = &mut sum[k];
                c[0] += wrap(x - s[k][0]);
                c[1] += wrap(y - s[k][1]);
                c[2] += 1.0;
            }
        }
        for (p, c) in s.iter_mut().zip(&sum) {
            if c[2] > 0.0 {
                p[0] = (p[0] + c[0] / c[2]).rem_euclid(1.0);
                p[1] = (p[1] + c[1] / c[2]).rem_euclid(1.0);
            }
        }
    }
    s
}

fn wrap(d: f64) -> f64 {
    d - d.round()
}

/// Nearest site and the distances to it and to the edge of its cell.
fn near(s: &[[f64; 2]], x: f64, y: f64) -> (usize, f64, f64) {
    let d2 = |p: &[f64; 2]| wrap(x - p[0]).powi(2) + wrap(y - p[1]).powi(2);
    let (mut k, mut best) = (0, f64::INFINITY);
    for (i, p) in s.iter().enumerate() {
        if d2(p) < best {
            (k, best) = (i, d2(p));
        }
    }
    let mut edge = f64::INFINITY;
    for (i, p) in s.iter().enumerate() {
        if i != k {
            let gap = f64::hypot(wrap(p[0] - s[k][0]), wrap(p[1] - s[k][1]));
            edge = edge.min((d2(p) - best) / (2.0 * gap));
        }
    }
    (k, best.sqrt(), edge)
}

/// Mean number of neighbours of the cells, from the points where three cells meet.
fn sides(s: &[[f64; 2]]) -> f64 {
    // Touching pairs seen on a fine grid.
    let n = 400;
    let owner: Vec<usize> = (0..n * n)
        .map(|k| {
            let at = |k: usize| (k as f64 + 0.5) / n as f64;
            near(s, at(k % n), at(k / n)).0
        })
        .collect();
    let mut pairs = std::collections::BTreeMap::new();
    for j in 0..n {
        for i in 0..n {
            let a = owner[j * n + i];
            for b in [owner[j * n + (i + 1) % n], owner[((j + 1) % n) * n + i]] {
                if a != b {
                    *pairs.entry((a.min(b), a.max(b))).or_insert(0_u32) += 1;
                }
            }
        }
    }
    2.0 * pairs.values().filter(|c| **c > 1).count() as f64 / s.len() as f64
}

/// Surface temperature (K) of lava `t` seconds after it was laid bare: the heat that arrives
/// from below through the cooling crust leaves as radiation and to the air.
fn crust(t: f64) -> f64 {
    // Conduction from a half-space: q = effusivity (T0 - Ts) / sqrt(pi t).
    let effusivity = (1.5_f64 * 2600.0 * 1100.0).sqrt();
    let hot = 1420.0;
    root(300.0, hot, |ts| {
        0.95 * 5.670_374e-8 * (ts.powi(4) - 300.0_f64.powi(4)) + 30.0 * (ts - 300.0)
            - effusivity * (hot - ts) / (PI * t.max(1e-3)).sqrt()
    })
    .unwrap_or(hot)
}

fn lava(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-13-007"];
    let age = p.si_value("geo.volcanism.lava_age")?;
    let plates = sites(60, 2, 1);
    // Plates of old crust with fresh lava welling up in the cracks between them.
    let (size, crack) = (256, 0.012);
    let table: Vec<[f64; 3]> = (0..=200)
        .map(|i| {
            let ts = 600.0 + 5.0 * f64::from(i);
            xyz_of(|nm| 0.95 * planck(nm, ts))
        })
        .collect();
    let white = xyz_of(|nm| 0.95 * planck(nm, 1250.0))[1];
    let xyz: Vec<[f64; 3]> = at_pixels(size, size, |x, y| {
        let (_, _, edge) = near(&plates, x, y);
        // The crust is older the further it has moved from the crack.
        let ts = crust(1.0 + age * (edge / crack).powi(2) / 25.0);
        table[(((ts - 600.0) / 5.0).max(0.0) as usize).min(200)]
    });
    let picture = LabImage::from_xyz(
        "lava_lake",
        "夜の溶岩湖。黒い殻の割れ目から新しい溶岩が光る。露光は 1250 K の面が白になる値",
        size,
        size,
        &xyz,
        white,
    )?;
    let hottest = picture
        .pixels
        .iter()
        .map(|c| luminance(*c))
        .fold(0.0, f64::max);
    // Cooling of a wall by layers against the formula used for the supply of heat.
    let flux = {
        let (n, h) = (300, 0.002_f64);
        let kappa: f64 = 1.5 / (2600.0 * 1100.0);
        let dt = 0.4 * h * h / kappa;
        let steps = (3600.0 / dt) as usize;
        let mut t = vec![1.0_f64; n];
        t[0] = 0.0;
        for _ in 0..steps {
            let old = t.clone();
            for i in 1..n - 1 {
                t[i] += 0.4 * (old[i - 1] - 2.0 * old[i] + old[i + 1]);
            }
        }
        (t[1] / h) * (PI * kappa * steps as f64 * dt).sqrt()
    };
    Ok(LabOutput {
        images: vec![picture],
        series: vec![curve(
            "crust_temperature",
            "log10 of the time (s)",
            "surface temperature (K)",
            (-1.0, (100.0 * age).log10(), 50),
            |t| crust(10.0_f64.powf(t)),
        )],
        checks: vec![
            converged(
                "heat from below over the half-space formula (1)",
                T,
                "conduction in 2 mm layers for an hour",
                flux,
                1.0,
                0.01,
            ),
            measured(
                "surface temperature after ten minutes (C)",
                T,
                "crust of basalt flows 400-600 C after minutes (Hon et al. 1994, unverified)",
                crust(600.0) - 273.15,
                480.0,
                90.0,
            ),
            converged(
                "luminance of the brightest crack over that of its temperature (1)",
                T,
                "read back from the picture",
                hottest,
                table[(((crust(1.0) - 600.0) / 5.0) as usize).min(200)][1] / white,
                0.15,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Plume in still air of stability `n2` (1/s^2) from the buoyancy flux `f` (m^4/s^3, over pi).
/// Returns height, radius and speed along the axis (m, m, m/s) until it stops.
fn plume(f: f64, n2: f64) -> Vec<(f64, f64, f64)> {
    let entrain = 0.09_f64;
    let scale = (f * f / n2.powf(1.5)).powf(0.125) / entrain.sqrt();
    let h = scale / 4000.0;
    // Volume, momentum squared (to stay regular), buoyancy.
    let mut y = [1e-9 * scale * scale, 1e-9, f];
    let mut out = Vec::new();
    let mut z = 0.0;
    let slope = |_: f64, y: &[f64; 3]| {
        let m = y[1].max(1e-300).sqrt();
        [2.0 * entrain * m.sqrt(), 4.0 * y[2] * y[0], -n2 * y[0]]
    };
    while y[1] > 0.0 && out.len() < 40_000 {
        let m = y[1].sqrt();
        out.push((z, y[0] / m.sqrt(), m / y[0]));
        y = echo_lab::quick::rk4(0.0, y, h, &slope);
        z += h;
    }
    out
}

fn eruption(p: &ParamSet) -> Result<LabOutput, LabError> {
    const M: &[&str] = &["PH-13-008"];
    const E: &[&str] = &["PH-13-009"];
    let water = p.si_value("geo.volcanism.water_content")?;
    let rate = p.si_value("geo.volcanism.eruption_rate")?;
    // Dissolved water follows the root of the pressure; the rest is steam at 1100 K.
    let bubble = move |pressure: f64, water: f64| {
        let free = (water - 4.11e-6 * pressure.sqrt()).max(0.0);
        let steam = free * 461.5 * 1100.0 / pressure;
        let melt = (1.0 - free) / 2400.0;
        steam / (steam + melt)
    };
    let burst = |water: f64| root(1e5, 3e8, |x| 0.75 - bubble(x, water));
    // Column of magma: pressure along the depth from its own weight.
    let column = solve([1e5, 0.0], 5.0, 2000, move |_, y| {
        [2400.0 * (1.0 - bubble(y[0], water)) * G, 0.0]
    });
    // Heat of the ash feeds the plume: 700 K above the air.
    let buoyancy = |rate: f64| rate * 1100.0 * 700.0 / (1.2 * 1005.0 * 290.0) * G / PI;
    let n2: f64 = 1.1e-4;
    let top = |rate: f64| {
        let s = plume(buoyancy(rate), n2);
        s[s.len() - 1].0
    };
    let shape = plume(buoyancy(rate), n2);
    let high = shape[shape.len() - 1].0;
    // Ash column before the sky: light that gets through, and grey ash lit by the sun.
    let view = high * 1.25;
    let at = |z: f64| shape[shape.partition_point(|s| s.0 < z).min(shape.len() - 1)].1;
    let ash = move |x: f64, y: f64| {
        let z = y * view;
        if z >= high {
            return 0;
        }
        let r = at(z);
        let off = (x - 0.5).abs() * view / r;
        if off < 1.0 {
            1 + (10.0 * (1.0 - off * off).sqrt()) as usize
        } else {
            0
        }
    };
    let picture = sunlit(
        "eruption_column",
        "噴煙の柱の形（縦は噴煙の高さの 1.25 倍）。太さは周りの空気の巻き込みから計算した値",
        (192, 192),
        12,
        ash,
        |m, nm| {
            if m == 0 {
                // Clear sky: fraction of sunlight scattered, bluer at short waves.
                0.35 * (500.0 / nm).powi(4).min(2.0)
            } else {
                0.12 + 0.02 * m as f64
            }
        },
    )?;
    Ok(LabOutput {
        images: vec![picture],
        series: vec![
            path_curve(
                "pressure",
                "depth (m)",
                "pressure in the magma (Pa)",
                &column,
                0,
            ),
            curve(
                "gas_share",
                "log10 of the pressure (Pa)",
                "volume share of steam (1)",
                (5.0, 8.5, 60),
                |x| bubble(10.0_f64.powf(x), water),
            ),
            curve(
                "plume_height",
                "log10 of the eruption rate (kg/s)",
                "height (m)",
                (rate.log10() - 2.0, rate.log10() + 0.5, 20),
                |r| top(10.0_f64.powf(r)),
            ),
        ],
        checks: vec![
            measured(
                "pressure at which magma with 4 % water bursts (MPa)",
                M,
                "about 10-20 MPa for a gas share of 0.75 (Sparks 1978, unverified)",
                burst(0.04)? * 1e-6,
                14.0,
                6.0,
            ),
            analytic(
                "gas share where all water is dissolved (1)",
                M,
                "Henry-like law: 4 % dissolve at 95 MPa",
                bubble((0.04_f64 / 4.11e-6).powi(2) * 1.0001, 0.04),
                0.0,
                1e-9,
            ),
            converged(
                "power of the eruption rate in the height of the plume (1)",
                E,
                "1/4 (Morton, Taylor and Turner 1956); 0.259 in the fit to eruptions",
                log_slope(&[(1e6, top(1e6)), (1e8, top(1e8))]),
                0.25,
                1e-3,
            ),
            measured(
                "height of a plume fed with 1e8 kg/s (km)",
                E,
                "about 25-30 km: 1.67 Q^0.259 with Q in m^3/s of rock (Sparks et al. 1997)",
                top(1e8) * 1e-3,
                1.67 * (1e8 / 2500.0_f64).powf(0.259),
                7.0,
            ),
        ],
        warnings: vec!["大気の成層を一様とした。成層圏に入る大きな噴火の高さは目安".into()],
        ..LabOutput::default()
    })
}

fn current(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-13-010"];
    let volume = p.si_value("geo.volcanism.flow_volume")?;
    // Box of gas and ash on flat ground: share of ash 0.5 %, settling at 0.3 m/s.
    let (share, settle, froude) = (0.005_f64, 0.3, 1.19);
    let reduced = 2400.0 / 0.6 * G;
    let run = move |volume: f64| {
        // Position and ash share; the start is 100 m long.
        solve([100.0, share], 0.25, 4000, move |_, y| {
            let h = volume / y[0];
            let u = froude * (reduced * y[1].max(0.0) * h).sqrt();
            [u, -settle * y[1].max(0.0) / h]
        })
    };
    let reach = move |volume: f64| {
        (5.0 * froude * (reduced * share).sqrt() * volume.powf(1.5) / settle).powf(0.4)
    };
    let path = run(volume);
    let end = run(1e5);
    let speed = |s: &(f64, [f64; 2])| froude * (reduced * s.1[1].max(0.0) * 1e5 / s.1[0]).sqrt();
    Ok(LabOutput {
        series: vec![
            path_curve("front", "time (s)", "distance (m)", &path[..1200], 0),
            path_curve(
                "ash_in_the_flow",
                "time (s)",
                "volume share of ash (1)",
                &path[..1200],
                1,
            ),
        ],
        checks: vec![
            converged(
                "distance reached (km)",
                T,
                "box model: (5 Fr sqrt(g' c) V^1.5 / v)^(2/5) (Dade and Huppert 1995)",
                end[4000].1[0] * 1e-3,
                (reach(1e5).powf(2.5) + 100.0_f64.powf(2.5)).powf(0.4) * 1e-3,
                0.15,
            ),
            measured(
                "speed two kilometres from the vent (m/s)",
                T,
                "tens to more than 100 m/s (e.g. Mount St. Helens 1980, unverified)",
                end.iter().find(|s| s.1[0] > 2000.0).map_or(f64::NAN, speed),
                90.0,
                50.0,
            ),
        ],
        warnings: vec!["災害の予測には使えない簡単な箱模型".into()],
        ..LabOutput::default()
    })
}

/// Boiling temperature of water (K) at the pressure `p` (Pa), Clausius-Clapeyron with a latent
/// heat that falls towards high temperature.
fn boil(p: f64) -> f64 {
    // Latent heat falls by about 52 J/mol per kelvin; saturated steam is denser than an ideal
    // gas by 1.5 % at 1 atm and 6 % at 10 atm (from steam tables, rounded).
    let y = solve([373.15], (p / 101_325.0).ln() / 200.0, 200, |u, y| {
        let l = 40_660.0 - 52.0 * (y[0] - 373.15);
        let gas = 1.0 - 0.015 * (0.62 * u).exp();
        [gas * 8.314 * y[0] * y[0] / l]
    });
    y[200].1[0]
}

/// Convection of water in a porous square heated from below (Darcy flow). Returns the
/// temperature on `n` x `n` nodes (from the bottom) and the heat flow over plain conduction.
fn porous(rayleigh: f64, n: usize, time: f64) -> (Vec<f64>, f64) {
    let h = 1.0 / (n - 1) as f64;
    let at = |i: usize, j: usize| j * n + i;
    let mut t: Vec<f64> = (0..n * n)
        .map(|k| {
            let (x, y) = ((k % n) as f64 * h, (k / n) as f64 * h);
            1.0 - y + 0.1 * (PI * x).cos() * (PI * y).sin()
        })
        .collect();
    let mut psi = vec![0.0; n * n];
    let dt = 0.2 * h * h;
    let relax = 2.0 / (1.0 + (PI * h).sin());
    let steps = (time / dt) as usize;
    for s in 0..steps {
        for _ in 0..if s == 0 { 200 } else { 6 } {
            for j in 1..n - 1 {
                for i in 1..n - 1 {
                    let push = rayleigh * 0.5 * h * (t[at(i + 1, j)] - t[at(i - 1, j)]);
                    let sum = psi[at(i + 1, j)]
                        + psi[at(i - 1, j)]
                        + psi[at(i, j + 1)]
                        + psi[at(i, j - 1)];
                    let k = at(i, j);
                    psi[k] += relax * (0.25 * (sum + push) - psi[k]);
                }
            }
        }
        let old = t.clone();
        for j in 1..n - 1 {
            for i in 0..n {
                // Insulated side walls: mirror nodes.
                let (l, r) = (
                    if i == 0 { 1 } else { i - 1 },
                    if i == n - 1 { n - 2 } else { i + 1 },
                );
                let lap = old[at(l, j)] + old[at(r, j)] + old[at(i, j + 1)] + old[at(i, j - 1)]
                    - 4.0 * old[at(i, j)];
                let u = (psi[at(i, j + 1)] - psi[at(i, j - 1)]) / (2.0 * h);
                let v = if i == 0 {
                    -psi[at(1, j)] / h
                } else if i == n - 1 {
                    psi[at(n - 2, j)] / h
                } else {
                    -(psi[at(i + 1, j)] - psi[at(i - 1, j)]) / (2.0 * h)
                };
                let flow = u * (old[at(r, j)] - old[at(l, j)]) / (2.0 * h)
                    + v * (old[at(i, j + 1)] - old[at(i, j - 1)]) / (2.0 * h);
                t[at(i, j)] += dt * (lap / (h * h) - flow);
            }
        }
    }
    let heat = (0..n)
        .map(|i| {
            let g = (3.0 * t[at(i, 0)] - 4.0 * t[at(i, 1)] + t[at(i, 2)]) / (2.0 * h);
            g * if i == 0 || i == n - 1 { 0.5 } else { 1.0 }
        })
        .sum::<f64>()
        * h;
    (t, heat)
}

fn hot_water(p: &ParamSet) -> Result<LabOutput, LabError> {
    const Y: &[&str] = &["PH-13-026"];
    const H: &[&str] = &["PH-13-027"];
    let depth = p.si_value("geo.volcanism.conduit_depth")?;
    let rayleigh = p.si_value("geo.volcanism.rayleigh")?;
    // Water at the bottom of the tube: heated until it boils under the load above, then the
    // tube empties down to the boiling point of the free air, and fills again.
    let load = |d: f64| 1.0e5 + 960.0 * G * d;
    let cycle = move |depth: f64| {
        let hot = boil(load(depth));
        // 4 MW into a tube of 1.5 m^2; the share of flash steam lifts the rest out.
        let mass = 960.0 * 1.5 * depth;
        let flash = 4200.0 * (hot - 373.15) / 2.2e6;
        (hot, mass * 4200.0 * (hot - 353.0) / 4.0e6, flash)
    };
    let n = 41;
    let (field, heat) = porous(rayleigh, n, 0.35);
    let (_, square) = porous(100.0, 41, 0.35);
    // Growth of the first roll out of rest near the onset.
    let growth = |r: f64| {
        let k = PI * PI;
        r * k / (2.0 * k) - 2.0 * k
    };
    let (_, calm) = porous(35.0, 21, 1.5);
    Ok(LabOutput {
        images: vec![map(
            "hydrothermal_cell",
            "下から温められた割れ目の多い岩の中の水の温度（0 が地表、1 が底）",
            (164, 164),
            (0.0, 1.0),
            |x, y| {
                let k = |v: f64| (v * (n - 1) as f64).round() as usize;
                field[k(y) * n + k(x)]
            },
        )?],
        series: vec![
            curve(
                "boiling_point",
                "depth (m)",
                "boiling temperature (C)",
                (0.0, depth, 30),
                |d| boil(load(d)) - 273.15,
            ),
            curve(
                "time_between_eruptions",
                "depth of the tube (m)",
                "time (min)",
                (0.3 * depth, depth, 20),
                |d| cycle(d).1 / 60.0,
            ),
            curve(
                "growth_of_convection",
                "Rayleigh number",
                "growth rate (1)",
                (0.0, rayleigh, 20),
                growth,
            ),
        ],
        checks: vec![
            measured(
                "boiling point under 2 bar (C)",
                Y,
                "120.2 C (steam tables)",
                boil(2.0e5) - 273.15,
                120.2,
                0.3,
            ),
            measured(
                "boiling point under 10 bar (C)",
                Y,
                "179.9 C (steam tables)",
                boil(1.0e6) - 273.15,
                179.9,
                1.0,
            ),
            measured(
                "share of water that flashes to steam from a 20 m tube (%)",
                Y,
                "about 6-9 % from a 137 C start at the vent (unverified)",
                cycle(20.0).2 * 100.0,
                6.5,
                2.5,
            ),
            converged(
                "heat carried in a square cell at Rayleigh number 100 (1)",
                H,
                "2.65 times conduction (Caltagirone 1975)",
                square,
                2.65,
                0.05,
            ),
            invariant(
                "heat carried below the onset 4 pi^2 = 39.5 (1)",
                H,
                "conduction only (Horton and Rogers 1945; Lapwood 1948)",
                calm,
                1.0,
                2e-3,
            ),
            invariant(
                "heat through this cell at least as large as by conduction (1)",
                H,
                "convection never carries less",
                (heat - 1.0).min(0.0),
                0.0,
                2e-3,
            ),
        ],
        ..LabOutput::default()
    })
}

fn columns(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-13-030"];
    let front = p.si_value("geo.volcanism.cooling_front")?;
    // Width of a column from the speed of the front: v L / kappa about 0.2.
    let width = |v: f64| 0.2 * 6.0e-7 / v;
    // Cracks that keep advancing even out the spacing: evenly spread sites.
    let start = sites(120, 0, 0);
    let even = sites(120, 12, 0);
    let spread = |s: &[[f64; 2]]| {
        let mut area = vec![0.0_f64; s.len()];
        for k in 0..200 * 200 {
            let at = |k: usize| (k as f64 + 0.5) / 200.0;
            area[near(s, at(k % 200), at(k / 200)).0] += 1.0;
        }
        let mean = 40_000.0 / s.len() as f64;
        (area.iter().map(|a| (a - mean).powi(2)).sum::<f64>() / s.len() as f64).sqrt() / mean
    };
    // Four metres of ground seen from above.
    let scale = 4.0 / width(front) / (120.0_f64).sqrt();
    // Cracks are 15 mm wide.
    let gap = 0.0075 * scale / 4.0;
    let picture = sunlit(
        "basalt_columns",
        "柱状節理を真上から見た面（4 m 四方）。冷える面が速く進むほど柱は細い",
        (256, 256),
        6,
        |x, y| {
            let (k, _, edge) = near(
                &even,
                (x * scale).rem_euclid(1.0),
                (y * scale).rem_euclid(1.0),
            );
            if edge < gap { 0 } else { 1 + k % 5 }
        },
        |m, nm| {
            if m == 0 {
                0.02
            } else {
                0.13 + 0.012 * m as f64 + 0.02 * (nm - 550.0) / 300.0
            }
        },
    )?;
    Ok(LabOutput {
        images: vec![picture],
        series: vec![curve(
            "column_width",
            "log10 of the speed of the cooling front (m/s)",
            "width (m)",
            (front.log10() - 0.5, front.log10() + 0.5, 20),
            |v| width(10.0_f64.powf(v)),
        )],
        checks: vec![
            invariant(
                "mean number of sides of the columns (1)",
                T,
                "Euler: three cracks at every corner give six sides on average",
                sides(&even),
                6.0,
                0.12,
            ),
            measured(
                "spread of the areas of the columns after evening out (1)",
                T,
                "0.2 or less at the Giant's Causeway, against 0.53 for random sites (Budkewitsch and Robin 1994, unverified)",
                spread(&even),
                0.12,
                0.08,
            ),
            converged(
                "spread of the areas of random sites (1)",
                T,
                "0.53 for a random (Poisson) mosaic",
                spread(&start),
                0.53,
                0.08,
            ),
            measured(
                "width of columns behind a front of 1e-7 m/s (m)",
                T,
                "0.2-2 m in basalt (Goehring et al. 2009, unverified)",
                width(1e-7),
                1.0,
                0.8,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "geo.lava",
            title: "火山活動（溶岩の表面の冷え方と光）",
            terms: &["PH-13-007"],
            params: &["geo.volcanism.lava_age"],
            run: lava,
        },
        Lab {
            id: "geo.eruption",
            title: "マグマ上昇と噴火",
            terms: &["PH-13-008", "PH-13-009"],
            params: &["geo.volcanism.water_content", "geo.volcanism.eruption_rate"],
            run: eruption,
        },
        Lab {
            id: "geo.pyroclastic_flow",
            title: "火砕流",
            terms: &["PH-13-010"],
            params: &["geo.volcanism.flow_volume"],
            run: current,
        },
        Lab {
            id: "geo.hot_water",
            title: "間欠泉と熱水循環",
            terms: &["PH-13-026", "PH-13-027"],
            params: &["geo.volcanism.conduit_depth", "geo.volcanism.rayleigh"],
            run: hot_water,
        },
        Lab {
            id: "geo.columns",
            title: "柱状節理",
            terms: &["PH-13-030"],
            params: &["geo.volcanism.cooling_front"],
            run: columns,
        },
    ]
}
