//! Black hole, rings, comet, craters and meteor.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::rng::Rng;
use echo_core::units::{Length, Mass};
use echo_cosmos::compact::{disk_orbital_beta, disk_temperature, isco_radius};
use echo_cosmos::solar_system::{
    AU_M, SIMPLE_CRATER_DEPTH_RATIO, SUN_GM, atmosphere_density, meteor_ablation_rate,
    meteor_deceleration, meteor_luminosity,
};
use echo_light::integrator::extended::{Bender, ScalarField, VolumeEmission};
use echo_light::volume::heterogeneous::Lattice;
use rayon::prelude::*;

use crate::fields::{cloud, tabulate};
use crate::gallery::{Light, View};
use crate::shapes::{Surf, noise, v};
use crate::surfaces::{self, Body, glow, matte};
use crate::{Cx, Group, Parts, Phenomenon, flat, input, phases, rgb};

fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

const SUN_MASS: f64 = 1.988_41e30;

fn black_hole(cx: &Cx) -> Result<Parts, String> {
    let (g, c) = (cx.si("const.G")?, cx.si("const.c")?);
    let sigma = cx.si("const.sigma_SB")?;
    let mass = Mass::new(cx.get("mass") * SUN_MASS);
    // Schwarzschild radius; the picture stands with the hole a few of them above the ground.
    let rs = 2.0 * g * mass.value() / (c * c);
    let y = 13.0 * rs;
    let inner = isco_radius(mass, g, c).map_err(text)?;
    let outer = cx.get("disk") * rs;
    // Share of the Eddington rate, `4 π G M m_p/(σ_T c)` with an efficiency of 0.1.
    let eddington = 4.0 * PI * g * mass.value() * 1.672_62e-27 / (6.652_46e-29 * c) / 0.1;
    let feed = cx.get("feed") * eddington;
    let tilt = cx.get("tilt").to_radians();
    let turn = cx.time;
    // Direction to the default camera, for the shift of the light of the moving gas.
    let to = v(0.0, tilt.sin(), tilt.cos());
    let kelvin = tabulate(
        v(-outer, -0.01 * outer, -outer),
        v(outer, 0.01 * outer, outer),
        513,
        |p| {
            let r = p.x.hypot(p.z).max(1.0001 * inner.value());
            let at = Length::new(r);
            let t = disk_temperature(at, inner, feed, mass, g, sigma).map_or(0.0, |t| t.value());
            let beta = disk_orbital_beta(at, mass, g, c).unwrap_or(0.0);
            let along = v(-p.z, 0.0, p.x) * (1.0 / r);
            // Gravity and the speed shift the light by `g`; a black body at T then looks like one at gT.
            let shift = (1.0 - 1.5 * rs / r).max(0.0).sqrt() / (1.0 - beta * along.dot(to));
            let clumps = 1.0
                + cx.get("clumps")
                    * noise(
                        3,
                        v(
                            r / rs * 1.5,
                            3.0 * (p.z.atan2(p.x) + turn).sin(),
                            3.0 * (p.z.atan2(p.x) + turn).cos(),
                        ),
                        4,
                    );
            t * shift * clumps.max(0.2) * cx.get("colour")
        },
    )?;
    let disc = Surf::grid(360, 60, true, |a, b| {
        let (s, co) = (2.0 * PI * a).sin_cos();
        let q = outer + (inner.value() - outer) * b;
        v(q * co, 0.0, -q * s)
    });
    let mut both = disc.clone();
    let mut under = disc;
    under.t.iter_mut().for_each(|t| t.swap(1, 2));
    under.map(|p| p - v(0.0, 1e-3 * rs, 0.0));
    both.add(under);
    let hot = matte([0.0; 3]).with_thermal(glow(cx, ScalarField::Grid(Arc::new(kelvin)))?);
    let parts = Parts {
        primitives: vec![both.with(hot)?],
        benders: vec![Bender::BlackHole {
            center: v(0.0, 0.0, 0.0),
            radius: rs,
            extent: 2.2 * outer,
        }],
        ..Parts::default()
    };
    parts.placed(&crate::Placement {
        position: v(0.0, y, 0.0),
        ..crate::Placement::default()
    })
}

fn ringed_planet(cx: &Cx) -> Result<Parts, String> {
    let r = cx.get("radius") * 1e6;
    let tilt = cx.get("tilt").to_radians();
    let amount = cx.get("rings");
    // Optical depth of the rings of Saturn against the distance in radii of the planet: C, B, the gap
    // of Cassini, A with the gap of Encke (round numbers from Voyager; unverified).
    let depth = |q: f64| -> f64 {
        let fine = 1.0 + 0.35 * noise(11, v(q * 90.0, 0.0, 0.0), 4);
        let base = match q {
            q if q < 1.239 => 0.0,
            q if q < 1.526 => 0.1,
            q if q < 1.95 => 1.6,
            q if q < 2.025 => 0.08,
            q if (2.212..2.218).contains(&q) => 0.0,
            q if q < 2.27 => 0.55,
            _ => 0.0,
        };
        base * fine
    };
    let far = 2.3 * r;
    let n = 700;
    let h = 2.0 * far / f64::from(n - 1);
    // The rings are some ten metres thick. Here they fill one cell with the same optical depth.
    let field = tabulate(v(-far, -h, -far), v(far, h, far), n as usize, |p| {
        if p.y.abs() < 0.5 * h {
            amount * depth(p.x.hypot(p.z) / r) / h
        } else {
            0.0
        }
    })?;
    // Lumps of ice throw light back to where it came from.
    let rings = cloud(
        field,
        flat(0.35),
        rgb::sampled(|l| 0.62 + 0.06 * ((l.value() * 1e9 - 500.0) / 150.0).clamp(-1.0, 1.0)),
        phases::hg(-0.3)?,
    )?;
    let flatness = 1.0 - 0.098;
    let ball = Surf::grid(256, 180, true, |a, b| {
        let (s, c) = (2.0 * PI * a).sin_cos();
        let (sb, cb) = (PI * (b - 0.5)).sin_cos();
        v(r * cb * c, flatness * r * sb, -r * cb * s)
    });
    // Belts of ammonia clouds along the circles of latitude.
    let tones = 7;
    let mut belts = vec![Vec::new(); tones];
    for t in &ball.t {
        let y = t.iter().map(|&i| ball.v[i as usize].y).sum::<f64>() / (3.0 * flatness * r);
        let k = 0.5 + 0.5 * noise(5, v(9.0 * y, 0.0, 0.0), 3);
        belts[((k * tones as f64) as usize).min(tones - 1)].push(*t);
    }
    let mut primitives = Vec::new();
    for (k, t) in belts.into_iter().enumerate() {
        if t.is_empty() {
            continue;
        }
        let x = k as f64 / (tones - 1) as f64;
        let s = Surf {
            v: ball.v.clone(),
            t,
        };
        primitives.push(s.with(matte([0.56 + 0.16 * x, 0.42 + 0.17 * x, 0.23 + 0.17 * x]))?);
    }
    let parts = Parts {
        primitives,
        volumes: vec![rings],
        ..Parts::default()
    };
    let (s, c) = tilt.sin_cos();
    parts.placed(&crate::Placement {
        rotation: echo_core::math::Mat3::from_rows([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]),
        ..crate::Placement::default()
    })
}

fn comet(cx: &Cx) -> Result<Parts, String> {
    let d = cx.get("distance") * AU_M;
    let pull = SUN_GM / (d * d);
    // Angular speed of a parabolic orbit at its perihelion, `√(2GM/d³)`.
    let swing = (2.0 * SUN_GM / d.powi(3)).sqrt();
    let days = cx.get("days") * 86_400.0;
    let rng = Rng::new(cx.count("seed") as u64, 0xC03E7);
    // Sunlight pushes a grain of the radius a (µm) with β = 0.57/(ρ a) of the pull of the Sun (Burns et
    // al. 1979). Seen from the nucleus it falls back by `β g t²/2` and lags by `Ω β g t³/3` (Finson &
    // Probstein 1968, for times short against the orbit). The Sun is on the side of −x.
    let count = 1_500_000u32;
    let length = 0.5 * pull * days * days;
    let (lo, hi) = (
        v(-0.12 * length, -0.75 * length, -0.12 * length),
        v(1.3 * length, 0.15 * length, 0.12 * length),
    );
    let h = 1.42 * length / 260.0;
    let dims = [hi.x - lo.x, hi.y - lo.y, hi.z - lo.z].map(|s| (s / h) as usize + 1);
    let slow = 400.0;
    let grains: Vec<usize> = (0..count)
        .into_par_iter()
        .filter_map(|i| {
            let u = |k| rng.uniform_f64(i, 0, k);
            let t = days * u(0);
            // Radii from 0.4 µm on, with as much area in each decade.
            let beta = 1.2 * 10f64.powf(-2.2 * u(1));
            let (y, a) = (2.0 * u(2) - 1.0, 2.0 * PI * u(3));
            let q = (1.0 - y * y).sqrt();
            let speed = slow * beta.sqrt() * t;
            let p = v(q * a.cos(), y, q * a.sin()) * speed
                + v(
                    0.5 * beta * pull * t * t,
                    -swing * beta * pull * t.powi(3) / 3.0,
                    0.0,
                );
            let k = [p.x - lo.x, p.y - lo.y, p.z - lo.z].map(|x| (x / h + 0.5).floor());
            (0..3)
                .all(|a| k[a] >= 0.0 && (k[a] as usize) < dims[a])
                .then(|| k[0] as usize + dims[0] * (k[1] as usize + dims[1] * k[2] as usize))
        })
        .collect();
    let mut dust = vec![0.0; dims.iter().product()];
    grains.iter().for_each(|&i| dust[i] += 1.0);
    // Optical depth of the dust in the middle of the tail about 1e-3 times the input.
    let most = 0.002 * f64::from(count);
    dust.iter_mut()
        .for_each(|x| *x *= cx.get("dust") * 1e-2 / h / most);
    let dust = Lattice::new(lo, Length::new(h), dims, dust).map_err(text)?;
    // Ions are torn away by the solar wind: straight away from the Sun, blue with the light of CO+.
    let rays =
        |x: f64, a: f64| 1.0 + 0.7 * noise(8, v(x / length * 1.5, 3.0 * a.cos(), 3.0 * a.sin()), 3);
    let ions = tabulate(
        v(-0.02 * length, -0.1 * length, -0.1 * length),
        v(1.25 * length, 0.1 * length, 0.1 * length),
        200,
        |p| {
            if p.x < 0.0 {
                return 0.0;
            }
            let w = 0.012 * length + 0.035 * p.x;
            let q = p.y.hypot(p.z);
            (-(q / w).powi(2)).exp()
                * (0.012 * length / w)
                * (-p.x / (0.8 * length)).exp()
                * rays(p.x, p.z.atan2(p.y)).max(0.0)
        },
    )?;
    // The gas around the head shines green (C2).
    let head = 0.035 * length;
    let gas = tabulate(v(-head, -head, -head), v(head, head, head), 81, |p| {
        let q = p.norm() / head;
        (1.0 - q).max(0.0) / (q * q + 0.002)
    })?;
    // Sunlight on a white surface at the comet sets the scale of both.
    let sun = 1361.0 / (cx.get("distance") * cx.get("distance")) / PI / 400e-9;
    let shine = |f: Lattice, share: f64, light: Box<dyn Fn(f64) -> f64>| {
        let field = Arc::new(f);
        Ok::<_, String>(
            cloud((*field).clone(), flat(0.0), flat(0.0), phases::hg(0.0)?)?.with_emission(
                VolumeEmission::Field(
                    field,
                    rgb::sampled(|l| sun * share * light(l.value() * 1e9)),
                ),
            ),
        )
    };
    let gauss = |nm: f64, c: f64, w: f64| (-0.5 * ((nm - c) / w).powi(2)).exp();
    let (blue, green) = (
        cx.get("ions") * 0.006 / (0.03 * length),
        cx.get("ions") * 2e-5 / head,
    );
    // The dust is so thin that the light meets it once. It is drawn as if it scattered evenly to all sides.
    let grey = 0.25;
    Ok(Parts {
        volumes: vec![
            shine(dust, grey, Box::new(|nm| 0.9 + 0.1 * (nm - 550.0) / 200.0))?,
            shine(
                ions,
                blue,
                Box::new(move |nm| {
                    gauss(nm, 427.0, 6.0)
                        + 0.8 * gauss(nm, 401.0, 6.0)
                        + 0.6 * gauss(nm, 455.0, 6.0)
                        + 0.5 * gauss(nm, 486.0, 6.0)
                        + 0.25 * gauss(nm, 505.0, 6.0)
                }),
            )?,
            shine(
                gas,
                green,
                Box::new(move |nm| {
                    gauss(nm, 513.0, 6.0)
                        + 0.5 * gauss(nm, 470.0, 6.0)
                        + 0.4 * gauss(nm, 560.0, 6.0)
                }),
            )?,
        ],
        ..Parts::default()
    })
}

fn craters(cx: &Cx) -> Result<Parts, String> {
    let half = 0.5e3 * cx.get("size");
    let rng = Rng::new(cx.count("seed") as u64, 0xC4A7);
    // The number of craters larger than D goes with D^-2: every size covers the same share of the ground.
    let (small, large) = (2.0 * half / 160.0, 2.0 * half * 0.45);
    let count = (cx.get("cover") * 1400.0) as u32;
    let mut pits: Vec<[f64; 4]> = (0..count)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, 0, k);
            let d = (small.powi(-2) + u(0) * (large.powi(-2) - small.powi(-2))).powf(-0.5);
            // Older craters are worn down by the later ones.
            [
                2.4 * half * (u(1) - 0.5),
                2.4 * half * (u(2) - 0.5),
                0.5 * d,
                0.25 + 0.75 * u(3),
            ]
        })
        .collect();
    pits.sort_by(|a, b| a[3].total_cmp(&b[3]));
    let n = 620;
    let rows: Vec<f64> = (0..(n + 1) * (n + 1))
        .into_par_iter()
        .map(|k| {
            let (i, j) = (k % (n + 1), k / (n + 1));
            let (x, z) = (
                half * (2.0 * i as f64 / n as f64 - 1.0),
                half * (1.0 - 2.0 * j as f64 / n as f64),
            );
            let mut y = 0.03 * half * noise(2, v(x, 0.0, z) * (2.0 / half), 6);
            for [a, b, r, fresh] in &pits {
                let q = (x - a).hypot(z - b) / r;
                if q < 3.0 {
                    // Bowl of a fifth of its width in depth, a rim of a twenty-fifth, and the blanket of
                    // rubble that thins out with the third power (McGetchin et al. 1973).
                    let deep = SIMPLE_CRATER_DEPTH_RATIO * 2.0 * r * fresh;
                    let rim = 0.2 * deep;
                    y += if q < 1.0 {
                        (deep) * (q * q - 1.0) + rim
                    } else {
                        rim * q.powi(-3) * (3.0 - q) / 2.0
                    };
                }
            }
            y
        })
        .collect();
    let low = rows.iter().copied().fold(f64::INFINITY, f64::min);
    let s = Surf::grid(n, n, false, |u, w| {
        let (i, j) = (
            (u * n as f64).round() as usize,
            (w * n as f64).round() as usize,
        );
        v(
            half * (2.0 * u - 1.0),
            rows[j * (n + 1) + i] - low,
            half * (1.0 - 2.0 * w),
        )
    });
    let body = Body {
        lo: v(-half, 0.0, -half),
        hi: v(half, 1.0, half),
    };
    let dust = surfaces::find("moon_dust")
        .ok_or("no dust")?
        .build(cx.params, &[], 0.0, &body)?;
    Ok(vec![s.with(dust)?].into())
}

fn meteor(cx: &Cx) -> Result<Parts, String> {
    let mut speed = cx.get("speed") * 1e3;
    let mut mass = cx.get("mass") * 1e-3;
    let density = 3000.0;
    let slope = cx.get("slope").to_radians();
    let (drag, melt, xi) = (1.0, 0.5, 6.0e6);
    let dt = 2e-3;
    let mut h = 130e3;
    let mut x = 0.0;
    // Places and light per metre of path.
    let mut path: Vec<(f64, f64, f64)> = Vec::new();
    while mass > 1e-9 && h > 20e3 && speed > 3e3 {
        let rho = atmosphere_density(1.225, h, 7.2e3).map_err(text)?;
        let area = 1.21 * (mass / density).powf(2.0 / 3.0);
        let slow = meteor_deceleration(mass, speed, rho, area, drag).map_err(text)?;
        let lost = meteor_ablation_rate(speed, rho, area, melt, xi).map_err(text)?;
        // A share of 0.7 % of the energy becomes light (unverified).
        let light =
            meteor_luminosity(mass, speed, rho, area, drag, melt, xi, 0.007).map_err(text)?;
        path.push((x, h, light.value() / speed));
        speed += slow * dt;
        mass += lost * dt;
        x += speed * dt * slope.cos();
        h -= speed * dt * slope.sin();
    }
    let most = path.iter().map(|p| p.2).fold(0.0, f64::max);
    if most <= 0.0 {
        return Err("燃える前に止まった".into());
    }
    let middle =
        path.iter().map(|p| p.0 * p.2).sum::<f64>() / path.iter().map(|p| p.2).sum::<f64>();
    // The streak as an exposure of a second sees it, drawn wider than the metre that glows; the light per
    // metre stays the same.
    let wide = cx.get("glow");
    let bands = 14;
    let mut parts: Vec<Surf> = vec![Surf::default(); bands];
    let every = (path.len() / 160).max(1);
    let points: Vec<_> = path.iter().step_by(every).collect();
    for w in points.windows(2) {
        let k = 0.5 * (w[0].2 + w[1].2) / most;
        // Bands of a factor of 1.6.
        let i = (-k.max(1e-9).ln() / 1.6f64.ln()) as usize;
        if i < bands {
            let p = |a: &(f64, f64, f64)| v(a.0 - middle, a.1, 0.0);
            parts[i].add(Surf::tube(&[p(w[0]), p(w[1])], 8, |_| 0.5 * wide));
        }
    }
    let lines = |nm: f64| {
        // Magnesium at 518 nm, sodium at 589 nm, iron over the blue and green.
        let g = |c: f64, w: f64| (-0.5 * ((nm - c) / w).powi(2)).exp();
        g(518.0, 3.0) + 0.8 * g(589.0, 2.5) + 0.35 * g(440.0, 30.0) + 0.3 * g(530.0, 40.0)
    };
    let total: f64 = (360..=830).map(|nm| lines(f64::from(nm))).sum::<f64>() * 1e-9;
    let mut out = Vec::new();
    for (i, s) in parts.into_iter().enumerate() {
        if s.t.is_empty() {
            continue;
        }
        let power = most * 1.6f64.powf(-(i as f64 + 0.5));
        // Radiance of a glowing cylinder: power per metre over π² times its width.
        let l = power / (PI * PI * wide) / total;
        out.push(s.with(
            matte([0.0; 3]).with_emission_spectrum(rgb::sampled(|w| l * lines(w.value() * 1e9))),
        )?);
    }
    Ok(out.into())
}

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

pub(crate) static ENTRIES: &[Phenomenon] = &[
    Phenomenon {
        id: "black_hole",
        label: "ブラックホールと降着円盤",
        group: Group::Space,
        terms: &["PH-18-021", "PH-18-022", "PH-18-006", "PH-18-010"],
        about: "重力で曲がる光の道を解く。円盤の裏側が上に持ち上がって見え、近づく側が明るい。回らない穴。光のずれは決まった向きから見た近似",
        inputs: &[
            input("mass", "質量（太陽の何倍）", "1", 1.0e8, 1.0, 1.0e10),
            input(
                "feed",
                "吸い込む速さ（エディントン比）",
                "1",
                0.01,
                1e-6,
                1.0,
            ),
            input("disk", "円盤の外側の半径（穴の何倍）", "1", 11.0, 4.0, 60.0),
            input(
                "tilt",
                "見る向き（円盤の面からの角度）",
                "°",
                8.0,
                0.0,
                90.0,
            ),
            input("clumps", "円盤のむら", "1", 0.35, 0.0, 1.0),
            input(
                "colour",
                "温度にかける倍率（1 が現実）",
                "1",
                1.0,
                0.01,
                10.0,
            ),
        ],
        duration: Some(6.0),
        view: View::new(
            [0.0, 5.6e12, 1.25e13],
            [0.0, 3.84e12, 0.0],
            36.0,
            Light::Void,
        ),
        build: black_hole,
    },
    Phenomenon {
        id: "ringed_planet",
        label: "環のある惑星",
        group: Group::Space,
        terms: &["PH-18-039", "PH-08-029"],
        about: "氷の粒でできた環が、粒の濃さに応じて光を通し、惑星に影を落とす。粒どうしの重力は扱わない",
        inputs: &[
            input("radius", "惑星の半径", "千 km", 60.27, 1.0, 200.0),
            input("rings", "環の濃さ", "1", 1.0, 0.0, 5.0),
            input("tilt", "環の傾き", "°", 0.0, -90.0, 90.0),
        ],
        duration: None,
        view: View::new(
            [-1.5e8, 1.5e8, 4.4e8],
            [0.0, 0.0, 0.0],
            34.0,
            Light::Space(18.0, 20.0),
        ),
        build: ringed_planet,
    },
    Phenomenon {
        id: "comet",
        label: "彗星",
        group: Group::Space,
        terms: &["PH-18-040", "PH-08-074"],
        about: "塵は太陽の光に押されて曲がった尾になり、イオンは太陽風に流されてまっすぐな青い尾になる。塵の光はどの向きにも同じ明るさとする",
        inputs: &[
            input("distance", "太陽からの距離", "au", 0.9, 0.1, 5.0),
            input("days", "塵を出し始めてからの日数", "日", 25.0, 1.0, 60.0),
            input("dust", "塵の量", "1", 1.0, 0.0, 20.0),
            input("ions", "ガスとイオンの量", "1", 1.0, 0.0, 20.0),
            SEED,
        ],
        duration: None,
        view: View::new(
            [1.0e10, 1.0e10, 3.4e10],
            [7.5e9, -3.0e9, 0.0],
            36.0,
            Light::Space(0.5, 180.0),
        ),
        build: comet,
    },
    Phenomenon {
        id: "craters",
        label: "月のクレーター",
        group: Group::Space,
        terms: &["PH-18-033", "PH-18-053"],
        about: "いろいろな大きさの衝突が重なった地面。小さいものほど多く、深さは直径の五分の一",
        inputs: &[
            input("size", "一辺", "km", 20.0, 0.1, 200.0),
            input("cover", "衝突の多さ", "1", 1.0, 0.01, 3.0),
            SEED,
        ],
        duration: None,
        view: View::new(
            [0.0, 7000.0, 14000.0],
            [0.0, 0.0, 1000.0],
            46.0,
            Light::Space(16.0, 200.0),
        ),
        build: craters,
    },
    Phenomenon {
        id: "meteor",
        label: "流れ星",
        group: Group::Space,
        terms: &["PH-18-031", "PH-18-032"],
        about: "大気に飛び込んだ粒が空気で削れて光る。高さごとの明るさを運動と蒸発の式から求める",
        inputs: &[
            input("mass", "粒の質量", "g", 5.0, 0.001, 10000.0),
            input("speed", "速さ", "km/s", 40.0, 11.0, 72.0),
            input("slope", "落ちる角度", "°", 40.0, 5.0, 85.0),
            input(
                "glow",
                "描く太さ（明るさの合計は変えない）",
                "m",
                250.0,
                1.0,
                2000.0,
            ),
        ],
        duration: None,
        view: View::new([0.0, 2.0, 110000.0], [0.0, 92000.0, 0.0], 34.0, Light::Dark),
        build: meteor,
    },
];
