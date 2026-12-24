//! Labs of T-0372: what is seen of sudden burning. Dimensionless textbook models of heating,
//! fronts and waves only: no substances, amounts, mixtures, devices or damage.

use echo_lab::color::{planck, xyz_of};
use echo_lab::quick::{
    analytic, at_pixels, converged, curve, integrate, invariant, log_slope, luminance, map,
    measured, path_curve, solve,
};
use echo_lab::{Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

const LIMITS: &str = "見た目と観測のための無次元の模型。物質・量・配合・装置・被害の計算は扱わない";

/// Whether a slab that heats itself settles (Frank-Kamenetskii 1939): highest temperature rise in
/// units of R T^2 / E, or none when it runs away.
fn settles(delta: f64) -> Option<f64> {
    // Shoot from the middle: theta'' = -delta exp(theta), slope zero at 0, value zero at 1.
    let end = |top: f64| {
        solve([top, 0.0], 0.01, 100, move |_, y| {
            [y[1], -delta * y[0].exp()]
        })[100]
            .1[0]
    };
    let mut last = end(0.0);
    for i in 1..=60 {
        let top = 0.05 * f64::from(i);
        let now = end(top);
        if last < 0.0 && now >= 0.0 {
            return Some(top - 0.05 * now / (now - last));
        }
        last = now;
    }
    None
}

fn heating(p: &ParamSet) -> Result<LabOutput, LabError> {
    const S: &[&str] = &["PH-11-054"];
    const E: &[&str] = &["PH-11-024"];
    let size = p.si_value("chem.blast_visuals.pile_size")?;
    let heat = p.si_value("chem.blast_visuals.heat_of_reaction")?;
    // Hay stack: the parameter grows with the square of the size; 1 m half-thickness gives 0.4
    // at 40 C and it doubles with every 7 K.
    let delta = |size: f64, celsius: f64| 0.4 * size * size * 2.0_f64.powf((celsius - 40.0) / 7.0);
    let limit = {
        let (mut lo, mut hi) = (0.5, 1.5);
        for _ in 0..20 {
            let mid = 0.5 * (lo + hi);
            if settles(mid).is_some() {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    };
    let danger = |size: f64| 40.0 + 7.0 * (0.878 / (0.4 * size * size)).log2();
    // Reaction that heats itself without losses, with the fuel running out.
    let run = move |heat: f64| {
        solve([0.0, 1.0], 5e-4, 4000, move |_, y| {
            let r = y[1].max(0.0) * (y[0] / (1.0 + 0.05 * y[0])).exp();
            [r, -r / heat]
        })
    };
    let path = run(heat);
    let ideal = {
        // Without using up fuel: d theta / dt = exp(theta) reaches 10 almost at t = 1.
        integrate(0.0, 10.0, 20_000, |x| (-x).exp())
    };
    let end = run(heat)[4000].1;
    Ok(LabOutput {
        series: vec![
            curve(
                "temperature_at_which_a_pile_catches_fire",
                "half thickness (m)",
                "air temperature (C)",
                (0.2 * size, 1.5 * size, 30),
                danger,
            ),
            path_curve("runaway", "time (1)", "temperature rise (1)", &path, 0),
        ],
        checks: vec![
            converged(
                "largest heating parameter with a steady state (1)",
                S,
                "0.878 for a slab (Frank-Kamenetskii 1939)",
                limit,
                0.878,
                6e-3,
            ),
            converged(
                "highest rise just before the limit (1)",
                S,
                "1.19 at the limit",
                settles(0.8775).unwrap_or(f64::NAN),
                1.187,
                0.06,
            ),
            analytic(
                "heating parameter of twice the pile over one (1)",
                S,
                "grows with the square of the size: large piles are at risk",
                delta(2.0 * size, 30.0) / delta(size, 30.0),
                4.0,
                1e-12,
            ),
            converged(
                "time until the reaction runs away, no fuel used (1)",
                E,
                "one unit of the induction time (Semenov 1928)",
                ideal,
                1.0,
                1e-4,
            ),
            invariant(
                "temperature rise plus fuel left over the heat (1)",
                E,
                "energy conservation",
                end[0] + heat * end[1] - heat,
                0.0,
                1e-8,
            ),
        ],
        warnings: vec![
            LIMITS.into(),
            "干し草の値は未照合。実際の保管の安全の判断には使えない".into(),
        ],
        ..LabOutput::default()
    })
}

fn grains(p: &ParamSet) -> Result<LabOutput, LabError> {
    const D: &[&str] = &["PH-11-055"];
    let d = p.si_value("chem.blast_visuals.grain_size")?;
    // Burning grain in air: the square of the diameter falls evenly (Godsave, Spalding 1953).
    let rate = 1.0e-7;
    let burn = |d: f64| {
        let n = 2000;
        let time = d * d / rate;
        // Integrate up to 99 % of the life; the end is singular.
        let path = solve([d], 0.99 * time / f64::from(n), n as usize, move |_, y| {
            [-rate / (2.0 * y[0])]
        });
        (path[n as usize].0, path[n as usize].1[0])
    };
    let life = |d: f64| {
        let (t, left) = burn(d);
        t + left * left / rate
    };
    // Surface of one kilogram of matter in grains.
    let surface = |d: f64| 6.0 / (1500.0 * d);
    Ok(LabOutput {
        series: vec![
            curve(
                "burning_time",
                "diameter (mm)",
                "time to burn (s)",
                (0.1 * d * 1e3, 2.0 * d * 1e3, 40),
                |x| life(x * 1e-3),
            ),
            curve(
                "surface_per_kilogram",
                "log10 of the diameter (m)",
                "log10 of the surface (m^2/kg)",
                (-5.0, d.log10() + 1.0, 30),
                |e| surface(10.0_f64.powf(e)).log10(),
            ),
        ],
        checks: vec![
            converged(
                "power of the diameter in the burning time (1)",
                D,
                "2: fine dust burns in a flash, a lump glows for minutes",
                log_slope(&[(1e-4, life(1e-4)), (1e-2, life(1e-2))]),
                2.0,
                1e-6,
            ),
            invariant(
                "surface of dust over that of one ball of the same mass (1)",
                D,
                "falls as the inverse of the diameter",
                surface(1e-4) / surface(1e-2),
                100.0,
                1e-9,
            ),
        ],
        warnings: vec![
            LIMITS.into(),
            "粉塵のある場所では火気を避け、換気と清掃をすること。濃度や条件はここでは扱わない"
                .into(),
        ],
        ..LabOutput::default()
    })
}

/// Exact and computed states of a shock tube (Sod 1978). Returns the computed density profile.
fn tube(cells: usize, time: f64) -> Vec<[f64; 3]> {
    let g = 1.4;
    let h = 1.0 / cells as f64;
    let mut u: Vec<[f64; 3]> = (0..cells)
        .map(|i| {
            if (i as f64 + 0.5) * h < 0.5 {
                [1.0, 0.0, 1.0 / (g - 1.0)]
            } else {
                [0.125, 0.0, 0.1 / (g - 1.0)]
            }
        })
        .collect();
    let split = move |w: &[f64; 3]| {
        let v = w[1] / w[0];
        let p = (g - 1.0) * (w[2] - 0.5 * w[0] * v * v);
        (v, p, (g * p / w[0]).sqrt())
    };
    let mut t = 0.0;
    while t < time {
        let fast = u
            .iter()
            .map(|w| {
                let (v, _, c) = split(w);
                v.abs() + c
            })
            .fold(0.0, f64::max);
        let dt = (0.45 * h / fast).min(time - t);
        // Flux by the two outer waves (Harten, Lax and van Leer), limited slopes in space.
        let slope = |i: usize| -> [f64; 3] {
            if i == 0 || i == cells - 1 {
                return [0.0; 3];
            }
            core::array::from_fn(|k| {
                let (a, b) = (u[i][k] - u[i - 1][k], u[i + 1][k] - u[i][k]);
                if a * b > 0.0 {
                    2.0 * a * b / (a + b)
                } else {
                    0.0
                }
            })
        };
        let wave = |w: &[f64; 3]| {
            let (v, p, _) = split(w);
            [w[1], w[1] * v + p, (w[2] + p) * v]
        };
        // States at the faces, half a step ahead.
        let faces: Vec<([f64; 3], [f64; 3])> = (0..cells)
            .map(|i| {
                let s = slope(i);
                let l: [f64; 3] = core::array::from_fn(|k| u[i][k] - 0.5 * s[k]);
                let r: [f64; 3] = core::array::from_fn(|k| u[i][k] + 0.5 * s[k]);
                let (fl, fr) = (wave(&l), wave(&r));
                let half = |w: [f64; 3]| -> [f64; 3] {
                    core::array::from_fn(|k| w[k] + 0.5 * dt / h * (fl[k] - fr[k]))
                };
                (half(l), half(r))
            })
            .collect();
        let flux: Vec<[f64; 3]> = (0..cells - 1)
            .map(|i| {
                let (l, r) = (faces[i].1, faces[i + 1].0);
                let ((vl, _, cl), (vr, _, cr)) = (split(&l), split(&r));
                let (sl, sr) = ((vl - cl).min(vr - cr), (vl + cl).max(vr + cr));
                let (fl, fr) = (wave(&l), wave(&r));
                core::array::from_fn(|k| {
                    if sl >= 0.0 {
                        fl[k]
                    } else if sr <= 0.0 {
                        fr[k]
                    } else {
                        (sr * fl[k] - sl * fr[k] + sl * sr * (r[k] - l[k])) / (sr - sl)
                    }
                })
            })
            .collect();
        for i in 1..cells - 1 {
            for k in 0..3 {
                u[i][k] -= dt / h * (flux[i][k] - flux[i - 1][k]);
            }
        }
        t += dt;
    }
    u
}

fn waves(p: &ParamSet) -> Result<LabOutput, LabError> {
    const F: &[&str] = &["PH-12-013"];
    const N: &[&str] = &["PH-12-014"];
    const B: &[&str] = &["PH-12-032"];
    let mach = p.si_value("chem.blast_visuals.front_mach")?;
    let temp = p.si_value("chem.blast_visuals.fireball_temperature")?;
    // A front that runs along a line sends out a sound pulse at every point it passes. Slower
    // than sound the pulses spread ahead of it; faster than sound they pile up to a wedge.
    let field = |mach: f64, x: f64, y: f64| -> f64 {
        // The front is at x = 0 and came from the left; pulses are 0.12 wide.
        (1..=240)
            .map(|k| {
                let age = 0.0125 * f64::from(k);
                let r = f64::hypot(x + mach * age, y);
                (-((r - age) / 0.05).powi(2)).exp() / (age + 0.05).sqrt()
            })
            .sum::<f64>()
            * 0.02
    };
    let ridge = |mach: f64| {
        // Steepest place of the wedge on two lines above the track.
        let edge = |y: f64| {
            (0..4000)
                .map(|i| 0.5 - 0.001 * f64::from(i))
                .find(|x| field(mach, *x, y) > 0.05)
                .unwrap_or(f64::NAN)
        };
        (0.4 / (edge(0.4) - edge(0.8))).atan()
    };
    let sound = tube(400, 0.2);
    // Jump at the shock: density behind over ahead, and the place it has reached.
    let behind = sound[320][0];
    let place = sound
        .iter()
        .rposition(|w| w[0] > 0.5 * (0.125 + 0.26557))
        .unwrap_or(0) as f64
        / 400.0;
    let mass: f64 = sound.iter().map(|w| w[0]).sum::<f64>() / 400.0;
    // Similarity of a strong point blast: radius ~ t^(2/5) from energy ~ r^3 rho v^2.
    let blast = solve([0.1], 1e-3, 5000, |_, y| [0.4 * y[0].powf(-1.5)]);
    // Glowing ball of soot: brighter where the path through it is longer; cooler at the rim.
    let (w, h) = (192, 192);
    let table: Vec<[f64; 3]> = (0..=100)
        .map(|i| xyz_of(|nm| planck(nm, temp * (0.6 + 0.4 * f64::from(i) / 100.0))))
        .collect();
    let white = xyz_of(|nm| planck(nm, 1800.0))[1];
    let xyz: Vec<[f64; 3]> = at_pixels(w, h, |x, y| {
        let r = f64::hypot(x - 0.5, y - 0.5) / 0.38;
        if r >= 1.0 {
            return [0.0; 3];
        }
        let path = (1.0 - r * r).sqrt();
        let deep = 1.0 - (-3.0 * path).exp();
        table[(100.0 * path) as usize].map(|c| 0.8 * c * deep)
    });
    let ball = LabImage::from_xyz(
        "fireball",
        "煤で光る火の玉（暗い背景）。中心が熱く、縁は冷えて赤い。露光は 1800 K の面が白になる値",
        w,
        h,
        &xyz,
        white,
    )?;
    let middle = luminance(ball.pixels[96 * w + 96]);
    let expected = 0.8 * (1.0 - (-3.0_f64).exp()) * table[99][1] / white;
    let picture = map(
        "front_and_waves",
        "右へ進む燃える面が出す圧力の波（0–0.35、無次元）。音より遅いと前へ広がり、速いと三角の波面になる",
        (192, 192),
        (0.0, 0.35),
        |x, y| field(mach, 3.0 * x - 2.2, 3.0 * (y - 0.5)),
    )?;
    Ok(LabOutput {
        images: vec![picture, ball],
        series: vec![
            Series::new(
                "shock_tube",
                "position (1)",
                "density (1)",
                sound
                    .iter()
                    .enumerate()
                    .map(|(i, w)| ((i as f64 + 0.5) / 400.0, w[0]))
                    .collect(),
            ),
            path_curve("blast_radius", "time (1)", "radius (1)", &blast, 0),
        ],
        checks: vec![
            invariant(
                "pressure ahead of a slow front over that behind it (1)",
                F,
                "slower than sound: the wave runs ahead, the front follows",
                f64::from(u8::from(field(0.1, 0.5, 0.0) > 0.3 * field(0.1, -0.5, 0.0))),
                1.0,
                0.0,
            ),
            invariant(
                "pressure ahead of a front at three times the speed of sound (1)",
                N,
                "nothing can warn the gas ahead",
                field(3.0, 0.5, 0.0),
                0.0,
                1e-6,
            ),
            converged(
                "angle of the wedge at twice the speed of sound (rad)",
                N,
                "Mach: asin(1/2)",
                ridge(2.0),
                0.5_f64.asin(),
                0.03,
            ),
            converged(
                "density behind the shock in the tube (1)",
                B,
                "0.26557, the exact solution of Sod's problem",
                behind,
                0.265_57,
                2e-3,
            ),
            converged(
                "place of the shock at t = 0.2 (1)",
                B,
                "0.5 + 1.75216 t",
                place,
                0.850_4,
                5e-3,
            ),
            invariant(
                "mass in the tube (1)",
                B,
                "conservation",
                mass,
                0.5625,
                1e-12,
            ),
            measured(
                "power of the time in the radius of a strong blast (1)",
                B,
                "2/5 (Taylor 1950, from films; Sedov 1946)",
                log_slope(&[(1.0, blast[1000].1[0]), (5.0, blast[5000].1[0])]),
                0.4,
                0.01,
            ),
            converged(
                "luminance in the middle of the fireball (1)",
                B,
                "read back from the picture",
                middle,
                expected,
                0.02,
            ),
        ],
        warnings: vec![LIMITS.into()],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "chem.self_heating",
            title: "自然発火と、自分で熱くなる反応",
            terms: &["PH-11-054", "PH-11-024"],
            params: &[
                "chem.blast_visuals.pile_size",
                "chem.blast_visuals.heat_of_reaction",
            ],
            run: heating,
        },
        Lab {
            id: "chem.dust_burning",
            title: "細かい粉がすぐに燃える理由",
            terms: &["PH-11-055"],
            params: &["chem.blast_visuals.grain_size"],
            run: grains,
        },
        Lab {
            id: "chem.fronts_and_waves",
            title: "爆燃・爆轟・爆風の見え方",
            terms: &["PH-12-013", "PH-12-014", "PH-12-032"],
            params: &[
                "chem.blast_visuals.front_mach",
                "chem.blast_visuals.fireball_temperature",
            ],
            run: waves,
        },
    ]
}
