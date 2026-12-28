//! High voltage: a car struck by lightning, a spark that swings, electrons pulled out of a point, a ball of light.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::rng::Rng;
use echo_core::units::{Energy, Frequency, Length, Quantity, Time};
use echo_em::circuits::rlc::{free_capacitor_voltage, natural_frequency, quality_factor};
use echo_em::discharges::emission::fowler_nordheim_current_density;
use echo_em::magnetic_media::em_waves::skin_depth;
use echo_light::integrator::Primitive;
use echo_light::integrator::extended::VolumeEmission;
use echo_micro::radiation::ELEMENTARY_CHARGE;
use echo_optmat::emission::planck::spectral_radiance;

use super::kit::{
    Ink, SEED, brass, cable, drum, laboratory, pictured, plastic, rod, scaled, sheet, text,
    thin_glass, turned, white,
};
use crate::fields::{cloud, tabulate};
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::{coat, matte, metal};
use crate::{Cx, Group, Parts, Phenomenon, flat, input, phases, rgb, stuff};

/// Path from `a` to `b` whose pieces turn by about 16° at every length (Hill 1968, *J. Geophys. Res.* 73, 1897;
/// unverified): the middle is moved aside again and again.
fn jagged(a: V, b: V, rng: &Rng, key: u32, depth: u32) -> Vec<V> {
    let mut path = vec![a, b];
    for level in 0..depth {
        let mut next = vec![path[0]];
        for (i, w) in path.windows(2).enumerate() {
            let d = w[1] - w[0];
            let u = |k| 2.0 * rng.uniform_f64(key, (level << 16) + i as u32, k) - 1.0;
            let side = v(u(0), u(1), u(2));
            let aside = side - d * (side.dot(d) / d.dot(d).max(1e-30));
            next.push((w[0] + w[1]) * 0.5 + aside * (0.13 * d.norm()));
            next.push(w[1]);
        }
        path = next;
    }
    path
}

/// Dome of night clouds of the mean luminance `nits`, 900 m away, with patches of noise.
fn night(nits: f64, seed: u64) -> Result<Primitive, String> {
    let dome = Surf::grid(96, 32, true, |u, w| {
        let (s, c) = (2.0 * PI * u).sin_cos();
        // Turned inwards.
        let (sh, ch) = (0.5 * PI * (1.02 * w - 0.02)).sin_cos();
        v(900.0 * ch * c, 900.0 * sh, 900.0 * ch * s)
    });
    let light = white(nits);
    pictured(
        dome,
        |i, _| [(i % 96) as f64 / 96.0, (i / 96) as f64 / 32.0],
        (1024, 512),
        Ink::Glow(Box::new([light, flat(0.0), flat(0.0)]), [0.0; 3]),
        |u, w| {
            // The seam lies where the noise repeats: on a circle.
            let (s, c) = (2.0 * PI * u).sin_cos();
            let q = v(3.0 * c, 9.0 * w, 3.0 * s);
            let bend = noise(seed + 1, q, 3);
            let n = noise(seed, q * 1.3 + v(0.8 * bend, 0.5 * bend, 0.0), 6);
            [(1.0 + 1.6 * n).max(0.1), 0.0, 0.0]
        },
    )
}

/// Wet road or yard: asphalt under a film of water that fills its hollows.
fn wet_ground(half: f64, seed: u64) -> Result<Vec<Primitive>, String> {
    let ground = Surf::heights((half, half), (2, 2), |_, _| 0.0);
    // Puddles lie a little above the stones where the ground is low.
    let water = Surf::heights((8.0, 8.0), (420, 420), |x, z| {
        0.006 * noise(seed, v(x * 0.45, 0.0, z * 0.45), 4) - 0.0006
    });
    Ok(vec![
        ground.with(stuff::asphalt(601)?)?,
        water.round(coat(flat(0.018), "water", Vec::new(), 0.02)?)?,
    ])
}

/// Body of a small car: 4.1 m long, 1.7 m wide, along `x` with the bonnet towards `+x`. Returns paint, glass, tyres,
/// rims and lamps, and the middles of the wheels.
struct Car {
    paint: Surf,
    glass: Surf,
    dark: Surf,
    tyres: Surf,
    rims: Surf,
    lamps: Surf,
    wheels: [V; 4],
}

/// Value of a smooth curve through the points `(x, y)`.
fn curve(points: &[(f64, f64)], x: f64) -> f64 {
    let n = points.len();
    if x <= points[0].0 {
        return points[0].1;
    }
    for i in 0..n - 1 {
        let ((x0, y0), (x1, y1)) = (points[i], points[i + 1]);
        if x <= x1 {
            let slope = |j: usize| {
                if j == 0 || j == n - 1 {
                    0.0
                } else {
                    (points[j + 1].1 - points[j - 1].1) / (points[j + 1].0 - points[j - 1].0)
                }
            };
            let (h, t) = (x1 - x0, (x - x0) / (x1 - x0));
            let (a, b) = (slope(i) * h, slope(i + 1) * h);
            let (t2, t3) = (t * t, t * t * t);
            return y0 * (2.0 * t3 - 3.0 * t2 + 1.0)
                + a * (t3 - 2.0 * t2 + t)
                + y1 * (3.0 * t2 - 2.0 * t3)
                + b * (t3 - t2);
        }
    }
    points[n - 1].1
}

fn car() -> Car {
    // Shell between a lower and an upper line, rounded in the cross-section (a superellipse).
    let shell = |x0: f64,
                 x1: f64,
                 low: &dyn Fn(f64) -> f64,
                 high: &dyn Fn(f64) -> f64,
                 wide: &dyn Fn(f64, f64) -> f64,
                 power: f64| {
        let mut s = Surf::grid(96, 160, true, |u, w| {
            let x = x0 + (x1 - x0) * w;
            let (sn, cs) = (2.0 * PI * u).sin_cos();
            let round = |c: f64| c.signum() * c.abs().powf(2.0 / power);
            let (a, b) = (low(x), high(x));
            let y = 0.5 * (a + b) + 0.5 * (b - a) * round(sn);
            v(x, y, wide(x, (y - a) / (b - a).max(1e-9)) * round(cs))
        });
        // The grid turns inwards or outwards with the sense of u: make it a body with a positive volume.
        for (w, flip) in [(0usize, false), (160, true)] {
            let n = s.v.len() as u32;
            let ring = (w * 96) as u32;
            let mean =
                (0..96).fold(v(0.0, 0.0, 0.0), |m, i| m + s.v[(ring + i) as usize]) * (1.0 / 96.0);
            s.v.push(mean);
            for i in 0..96u32 {
                let (a, b) = (ring + i, ring + (i + 1) % 96);
                if flip {
                    s.push(n, a, b);
                } else {
                    s.push(n, b, a);
                }
            }
        }
        let volume: f64 =
            s.t.iter()
                .map(|t| {
                    let [a, b, c] = t.map(|i| s.v[i as usize]);
                    a.dot(b.cross(c))
                })
                .sum();
        if volume < 0.0 {
            s.t.iter_mut().for_each(|t| t.swap(1, 2));
        }
        s
    };
    let top = [
        (-2.05, 0.62),
        (-1.98, 0.86),
        (-1.75, 0.95),
        (-0.9, 0.95),
        (0.75, 0.93),
        (1.5, 0.80),
        (1.92, 0.68),
        (2.05, 0.50),
    ];
    let foot = [(-2.05, 0.42), (-1.85, 0.24), (1.8, 0.20), (2.05, 0.34)];
    let plan = [
        (-2.05, 0.62),
        (-1.85, 0.78),
        (-1.0, 0.84),
        (1.0, 0.84),
        (1.75, 0.76),
        (2.05, 0.52),
    ];
    let mut paint = shell(
        -2.05,
        2.05,
        &|x| curve(&foot, x),
        &|x| curve(&top, x),
        &|x, h| curve(&plan, x) * (1.0 - 0.05 * h),
        5.0,
    );
    let roof = [
        (-1.78, 0.90),
        (-1.45, 1.22),
        (-1.0, 1.40),
        (-0.3, 1.45),
        (0.15, 1.40),
        (0.55, 1.18),
        (0.98, 0.88),
    ];
    let cabin = |grow: f64, from: f64| {
        shell(
            -1.78,
            0.98,
            &|_| from,
            &|x| (curve(&roof, x) + grow).max(from + 1e-3),
            &|x, h| {
                let taper = 1.0 - 0.22 * h.clamp(0.0, 1.0).powf(1.3);
                (0.76 + grow) * taper * (1.0 - 0.10 * ((x + 0.4) / 1.4).powi(4)).max(0.5)
            },
            7.0,
        )
    };
    let glass = cabin(0.0, 0.70);
    // Sheet metal over the glass: the roof and the posts. Parts of a slightly larger cabin.
    let mut frame = cabin(0.012, 0.70);
    let keep = |p: V| {
        let edge = curve(&roof, p.x);
        let roof_sheet = p.y > edge - 0.075 && (-1.12..0.22).contains(&p.x);
        // Posts: slanted at both ends, one upright in the middle.
        let slope = |x: f64| (p.x - x).abs() < 0.045;
        let front = slope(1.02 - (p.y - 0.88).max(0.0) * 1.50) && p.z.abs() > 0.48;
        let rear = slope(-1.72 + (p.y - 0.88).max(0.0) * 1.15) && p.z.abs() > 0.48;
        let middle = slope(-0.42) && p.z.abs() > 0.5;
        roof_sheet || front || rear || middle
    };
    let place = frame.v.clone();
    frame.t.retain(|t| {
        let m = t
            .iter()
            .fold(v(0.0, 0.0, 0.0), |m, &i| m + place[i as usize])
            * (1.0 / 3.0);
        keep(m)
    });
    paint.add(frame);
    let mut dark = Surf::default();
    let mut tyres = Surf::default();
    let mut rims = Surf::default();
    let across = v(0.0, 0.0, 1.0);
    let r = 0.30;
    let mut wheels = [v(0.0, 0.0, 0.0); 4];
    for (k, (x, s)) in [(1.28, 1.0), (-1.28, 1.0), (1.28, -1.0), (-1.28, -1.0)]
        .into_iter()
        .enumerate()
    {
        let middle = v(x, r, 0.745 * s);
        wheels[k] = middle;
        let out = across * s;
        // Dark arch behind the wheel, standing a little out of the paint.
        dark.add(turned(
            v(x, r + 0.03, 0.835 * s),
            out,
            &[(0.375, -0.10), (0.375, 0.006), (0.0, 0.006)],
            96,
        ));
        tyres.add(turned(
            middle,
            out,
            &[
                (0.19, -0.02),
                (0.19, 0.105),
                (0.235, 0.118),
                (0.275, 0.112),
                (0.297, 0.095),
                (r, 0.075),
                (r, -0.06),
                (0.29, -0.08),
            ],
            128,
        ));
        rims.add(turned(
            middle,
            out,
            &[
                (0.192, 0.0),
                (0.192, 0.108),
                (0.183, 0.110),
                (0.178, 0.09),
                (0.150, 0.082),
                (0.06, 0.096),
                (0.045, 0.110),
                (0.0, 0.112),
            ],
            96,
        ));
        for i in 0..10 {
            let (sn, cs) = (2.0 * PI * (f64::from(i) + 0.5) / 10.0).sin_cos();
            dark.add(turned(
                middle + v(0.135 * cs, 0.135 * sn, 0.0),
                out,
                &[(0.021, 0.07), (0.021, 0.0905), (0.0, 0.0905)],
                24,
            ));
        }
    }
    // Sills, bumpers and seams.
    for s in [-1.0, 1.0] {
        dark.add(Surf::block(
            v(-0.9, 0.18, 0.80 * s - 0.03),
            v(0.9, 0.27, 0.80 * s + 0.03),
            0.01,
        ));
    }
    let mut lamps = Surf::default();
    for s in [-1.0, 1.0] {
        let mut l = drum(
            v(1.88, 0.585, 0.52 * s),
            v(1.0, 0.12, 0.25 * s),
            0.085,
            0.05,
        );
        l.map(|p| v(p.x, 0.585 + 0.8 * (p.y - 0.585), p.z));
        lamps.add(l);
    }
    Car {
        paint,
        glass,
        dark,
        tyres,
        rims,
        lamps,
        wheels,
    }
}

/// Share of the field of a slow current pulse that reaches the inside of a sheet: `exp(−t/δ)`, with the depth `δ` that
/// the alternating current of the frequency `hertz` reaches in steel.
///
/// Terms: PH-07-027
fn inside_share(
    hertz: f64,
    thick: f64,
    conductivity: f64,
    permeability: f64,
) -> Result<f64, String> {
    let d = skin_depth(
        Frequency::new(hertz),
        Quantity::new(conductivity),
        permeability,
    )
    .map_err(text)?;
    Ok((-thick / d.value()).exp())
}

fn struck_car(cx: &Cx) -> Result<Parts, String> {
    let rng = Rng::new(cx.count("seed") as u64, 0x5CA6);
    let car = car();
    let wheels = car.wheels;
    let amps = 1e3 * cx.get("current");
    // Front of the return stroke: 1 to 10 µs, so 25 kHz and more. Sheet of 0.8 mm; steel 6e6 S/m, µ about 200
    // (unverified). The cabin gets about a six-thousandth: no spark is drawn inside.
    let within = inside_share(25e3, 0.8e-3, 6e6, 200.0)?;
    debug_assert!(within < 1e-3);
    // The channel comes down to the edge of the roof.
    let hit = v(-0.35, 1.462, 0.12);
    let mut channel = jagged(v(14.0, 120.0, -46.0), v(1.0, 9.0, -2.2), &rng, 1, 7);
    channel.extend(
        jagged(v(1.0, 9.0, -2.2), hit, &rng, 2, 7)
            .into_iter()
            .skip(1),
    );
    let wide = 0.02;
    let bolt = Surf::tube(&channel, 6, |_| wide);
    // The current leaves by the rims: the resistance of the wet ground under the car, about 10 Ω, lifts it to a
    // voltage that breaks down the way over the tyre, 0.12 m at 500 kV/m along a wet face (unverified).
    let volts = 10.0 * amps;
    let gap = wheels[0].y - 0.18;
    let mut arcs = Surf::default();
    let mut feet = 0;
    if volts > 5e5 * gap {
        for (k, w) in wheels.iter().enumerate() {
            let u = |j| rng.uniform_f64(50 + k as u32, 0, j);
            let out = w.z.signum();
            let a = 0.5 * (u(0) - 0.5);
            let from = *w + v(0.185 * a.sin(), -0.185 * a.cos(), 0.112 * out);
            let mid = v(from.x + 0.05 * (u(1) - 0.5), 0.05, w.z + 0.15 * out);
            let to = v(from.x + 0.12 * (u(2) - 0.5), 0.002, w.z + 0.17 * out);
            let mut path = jagged(from, mid, &rng, 60 + k as u32, 5);
            path.extend(jagged(mid, to, &rng, 70 + k as u32, 4).into_iter().skip(1));
            arcs.add(Surf::tube(&path, 6, |_| 0.004));
            // Roots that run over the wet ground.
            for j in 0..4u32 {
                let b = 2.0 * PI * rng.uniform_f64(80 + k as u32, j, 0);
                let l = 0.10 + 0.25 * rng.uniform_f64(80 + k as u32, j, 1);
                let end = to + v(l * b.cos(), 0.0, l * b.sin() * 0.6 + 0.1 * out);
                let mut run = jagged(to, end, &rng, 100 + 10 * k as u32 + j, 5);
                run.iter_mut().for_each(|p| p.y = 0.004);
                arcs.add(Surf::tube(&run, 5, |i| {
                    0.0022 * (1.0 - 0.7 * i as f64 / 33.0)
                }));
            }
            feet += 1;
        }
    }
    // Light of the channel: gas at 28 000 K in a channel of 2 cm, drawn wider with the same light per metre. The light
    // goes with the current; four feet share it.
    let planck = cx.planck()?;
    let hot = Quantity::new(28_000.0);
    let light = |real: f64, drawn: f64, share: f64| {
        let k = share * real / drawn * amps / 30e3;
        rgb::sampled(|l| k * spectral_radiance(&planck, l, hot).value())
    };
    let seed = cx.count("seed") as u64;
    let mut parts = wet_ground(700.0, seed + 40)?;
    parts.push(night(cx.get("sky"), seed + 50)?);
    parts.push(bolt.with(matte([0.0; 3]).with_emission_spectrum(light(0.02, 2.0 * wide, 1.0)))?);
    if feet > 0 {
        let share = 1.0 / f64::from(feet);
        parts.push(arcs.with(matte([0.0; 3]).with_emission_spectrum(light(0.01, 0.008, share)))?);
    }
    parts.push(
        car.paint
            .round(stuff::glaze([0.30, 0.02, 0.018], 0.05, 611)?)?,
    );
    parts.push(
        car.glass
            .round(coat(flat(0.012), "N-BK7", Vec::new(), 0.01)?)?,
    );
    parts.push(car.dark.with(matte([0.012; 3]))?);
    parts.push(car.tyres.round(matte([0.02; 3]))?);
    parts.push(car.rims.round(metal("Al", 0.25)?)?);
    parts.push(
        car.lamps
            .round(coat(flat(0.6), "N-BK7", Vec::new(), 0.02)?)?,
    );
    // Row of trees far behind: dark crowns.
    let mut trees = Surf::default();
    for i in 0..60u32 {
        let u = |j| rng.uniform_f64(400 + i, 1, j);
        let at = v(
            -90.0 + 3.0 * f64::from(i) + 2.0 * u(0),
            2.5 + 1.5 * u(1),
            -38.0 - 8.0 * u(2),
        );
        let size = 2.6 + 2.0 * u(3);
        let mut crown = Surf::grid(48, 28, true, |a, b| {
            let (s, c) = (2.0 * PI * a).sin_cos();
            let (sh, ch) = (PI * (b - 0.5)).sin_cos();
            v(ch * c, 1.25 * sh, -ch * s)
        });
        crown.map(|p| {
            let k = 1.0 + 0.45 * noise(700 + u64::from(i), p * 2.6, 5);
            at + p * (size * k)
        });
        trees.add(crown);
    }
    parts.push(trees.with(matte([0.03, 0.045, 0.02]))?);
    Ok(parts.into())
}

/// Inductance of an open coil of `turns` windings, radius `r` and length `long`, H (Wheeler 1928).
fn wheeler(turns: f64, r: f64, long: f64) -> f64 {
    4e-7 * PI * turns * turns * PI * r * r / (long + 0.9 * r)
}

/// Current of the swinging spark at `t`, relative to that without resistance: the slope of the voltage on the jars.
///
/// Terms: PH-07-066, PH-07-014
fn swing(r: f64, l: f64, c: f64, t: f64) -> Result<f64, String> {
    let (lq, cq) = (Quantity::new(l), Quantity::new(c));
    let w = natural_frequency(lq, cq).map_err(text)?.value();
    let d = 1e-3 / w;
    let u = |t: f64| {
        free_capacitor_voltage(Quantity::new(r), lq, cq, Quantity::new(1.0), Time::new(t))
            .map(|x| x.value())
            .map_err(text)
    };
    let t0 = (t - d).max(0.0);
    Ok(-(u(t + d)? - u(t0)?) / (t + d - t0) / w)
}

fn spark_streak(cx: &Cx) -> Result<Parts, String> {
    let (turns, cr, cl) = (cx.get("turns"), 0.055, 0.15);
    let l = wheeler(turns, cr, cl);
    let c = cx.get("jars") * 1e-9 * cx.count("count") as f64;
    let r = cx.get("resistance");
    let span = cx.get("span") * 1e-6;
    // The light of the spark follows the square of the current and lags behind it by the time the gas needs to cool
    // (0.4 µs, unverified).
    let n = 2400usize;
    let dt = span / n as f64;
    let mut glow = Vec::with_capacity(n);
    let (mut heat, lag) = (0.0, 0.4e-6);
    for i in 0..n {
        let t = i as f64 * dt - 0.03 * span;
        let now = if t > 0.0 { swing(r, l, c, t)? } else { 0.0 };
        heat += (now * now - heat) * (1.0 - (-dt / lag).exp());
        glow.push((heat, now));
    }
    let mut parts = laboratory(0.42, cx.get("room"))?;
    let shown = cx.get("exposure");
    // Print of the plate on a card that hangs on the wall: time runs to the right, the gap stands upright.
    let (w, h) = (0.30, 0.13);
    let lean = 0.03f64;
    let up = v(0.0, lean.cos(), -lean.sin());
    let corner = v(-0.12, 0.182, -0.405);
    let mount = |x0: f64, x1: f64, y0: f64, y1: f64, z: f64| {
        let out = v(0.0, lean.sin(), lean.cos());
        let o = v(-0.12, 0.17, -0.405) + v(x0, 0.0, 0.0) + up * y0 + out * z;
        Surf::grid(1, 1, false, |a, b| {
            o + v(x1 - x0, 0.0, 0.0) * a + up * ((y1 - y0) * b)
        })
    };
    parts.push(mount(-0.012, w + 0.012, 0.0, h + 0.024, -6e-4).with(matte([0.72, 0.70, 0.64]))?);
    parts.push(sheet(
        corner,
        (v(w, 0.0, 0.0), up * h),
        (n, 1000),
        Ink::Print,
        |a, b| {
            let i = ((a * n as f64) as usize).min(n - 1);
            let (heat, now) = glow[i];
            let y = (b - 0.5) / 0.30;
            // Channel between the balls; its ends glow with the metal that the electrons strike, on one side and then
            // on the other.
            let edge = 1.0 / (1.0 + ((y.abs() - 1.0) / 0.02).exp());
            let end = |s: f64| (-((y - 0.96 * s) / 0.10).powi(2)).exp();
            let hit = (now.max(0.0)).powi(2) * end(1.0) + (now.min(0.0)).powi(2) * end(-1.0);
            let x = (heat * (1.0 + 0.12 * noise(3, v(a * 260.0, b * 5.0, 0.0), 2)) + 0.9 * hit)
                * edge
                * shown;
            // Darkening of the plate, turned over on the print.
            let d = x / (1.0 + x);
            let grain = 0.03 * noise(4, v(a * 1100.0, b * 480.0, 0.0), 1);
            let t = (0.025 + 0.78 * d * (1.0 + grain) + 0.3 * grain * 0.03).clamp(0.0, 1.0);
            [t, 0.965 * t, 0.89 * t]
        },
    )?);
    // Leyden jars: glass, tinfoil outside up to two thirds, a brass rod with a ball.
    let mut glass = Surf::default();
    let mut foil = Surf::default();
    let mut rods = Surf::default();
    let mut lids = Surf::default();
    let count = cx.count("count").max(1);
    let (jr, jh) = (0.034, 0.15);
    let upright = v(0.0, 1.0, 0.0);
    let jar = |k: usize| v(-0.40 + 0.078 * k as f64, 0.0, -0.10 + 0.05 * (k % 2) as f64);
    for k in 0..count {
        let at = jar(k);
        glass.add(turned(
            at,
            upright,
            &[
                (0.0, 0.0),
                (jr - 0.003, 0.0),
                (jr, 0.003),
                (jr, jh - 0.02),
                (jr - 0.006, jh - 0.008),
                (jr - 0.007, jh),
            ],
            96,
        ));
        foil.add(turned(
            at,
            upright,
            &[
                (jr + 3e-4, 0.0005),
                (jr + 6e-4, 0.002),
                (jr + 6e-4, 0.095),
                (jr + 2e-4, 0.0955),
            ],
            96,
        ));
        lids.add(drum(
            at + v(0.0, jh - 0.006, 0.0),
            upright,
            jr - 0.008,
            0.014,
        ));
        rods.add(rod(at + v(0.0, 0.03, 0.0), at + v(0.0, 0.205, 0.0), 0.0025));
        rods.add(ball(at + v(0.0, 0.21, 0.0), 0.009));
        if k > 0 {
            rods.add(rod(
                jar(k - 1) + v(0.0, 0.21, 0.0),
                at + v(0.0, 0.21, 0.0),
                0.002,
            ));
        }
    }
    let last = jar(count - 1) + v(0.0, 0.21, 0.0);
    // Coil of thick copper wire on two wooden ends.
    let (cx0, cy, cz) = (0.0f64.max(last.x + 0.05), 0.095, 0.02);
    let steps = (turns * 48.0) as usize;
    let coil: Vec<V> = (0..=steps)
        .map(|i| {
            let t = i as f64 / steps as f64;
            let (s, c) = (2.0 * PI * turns * t).sin_cos();
            v(cx0 + cl * t, cy + cr * s, cz + cr * c)
        })
        .collect();
    let (first, end) = (coil[0], coil[steps]);
    let mut wood = Surf::default();
    for x in [cx0 - 0.014, cx0 + cl + 0.004] {
        wood.add(Surf::block(
            v(x, 0.0, cz - 0.07),
            v(x + 0.010, cy + cr + 0.012, cz + 0.07),
            0.002,
        ));
    }
    let mut copper = Surf::tube(&coil, 16, |_| 0.0022);
    copper.add(cable(
        &[
            last,
            last + v(0.02, 0.005, 0.03),
            first + v(-0.03, 0.03, 0.0),
            first,
        ],
        0.0018,
    ));
    // Gap between two brass balls on glass feet, drawn at the moment of the spark.
    let (gx, gy, gz) = (cx0 + cl + 0.14, 0.12, 0.05);
    let gap = 1e-3 * cx.get("gap");
    let br = 0.011;
    for s in [-1.0, 1.0] {
        let m = v(gx + s * (0.5 * gap + br), gy, gz);
        rods.add(ball(m, br));
        let tail = m + v(s * 0.055, 0.0, 0.0);
        rods.add(rod(m, tail, 0.003));
        rods.add(ball(tail, 0.006));
        let post = v(m.x + s * 0.030, 0.0, gz);
        rods.add(drum(post, upright, 0.018, 0.006));
        rods.add(rod(v(post.x, gy - 0.012, gz), v(post.x, gy, gz), 0.006));
        glass.add(rod(v(post.x, 0.006, gz), v(post.x, gy - 0.012, gz), 0.005));
    }
    copper.add(cable(
        &[
            end,
            end + v(0.02, 0.02, 0.02),
            v(gx - 0.09, gy + 0.01, gz),
            v(gx - 0.5 * gap - br - 0.055, gy, gz),
        ],
        0.0018,
    ));
    copper.add(cable(
        &[
            v(gx + 0.5 * gap + br + 0.055, gy, gz),
            v(gx + 0.12, 0.03, gz + 0.05),
            v(gx, 0.004, gz + 0.13),
            v(0.0, 0.004, 0.16),
            v(last.x, 0.004, 0.05),
            v(last.x, 0.004, last.z + jr),
        ],
        0.0018,
    ));
    let rng = Rng::new(cx.count("seed") as u64, 0x5EA5);
    let spark = jagged(
        v(gx - 0.5 * gap, gy, gz),
        v(gx + 0.5 * gap, gy, gz),
        &rng,
        3,
        5,
    );
    // Half of the energy of the jars, ½ C V², goes into the spark, and 1 % of that leaves as light (unverified).
    let volts = 3.0e6 * gap;
    let joules = 0.5 * c * volts * volts;
    let width = 6e-4;
    let skin = 2.0 * PI * width * gap;
    // The shutter is open for a tenth of a second while `rate` sparks a second jump.
    let mean = 0.005 * joules * cx.get("rate") / (skin * PI);
    let planck = cx.planck()?;
    let hot = Quantity::new(20_000.0);
    let light = scaled(mean, |nm| {
        spectral_radiance(&planck, Length::new(nm * 1e-9), hot).value()
    });
    parts.push(
        Surf::tube(&spark, 8, |_| width).with(matte([0.0; 3]).with_emission_spectrum(light))?,
    );
    parts.push(glass.round(thin_glass()?)?);
    parts.push(foil.round(metal("Al", 0.18)?)?);
    parts.push(rods.round(brass(0.1)?)?);
    parts.push(lids.with(stuff::walnut(0.3, 621)?)?);
    parts.push(wood.with(stuff::oak(0.6, 622)?)?);
    parts.push(copper.round(metal("Cu", 0.12)?)?);
    debug_assert!(quality_factor(Quantity::new(r), Quantity::new(l), Quantity::new(c)).is_ok());
    Ok(parts.into())
}

fn ball(at: V, r: f64) -> Surf {
    let mut s = Surf::lathe(
        &(0..=32)
            .map(|i| {
                let a = PI * (f64::from(i) / 32.0 - 0.5);
                ((r * a.cos()).max(0.0), r * a.sin())
            })
            .collect::<Vec<_>>(),
        56,
    );
    s.map(|p| p + at);
    s
}

/// Faces of a tungsten crystal: Miller indices, work function (eV; representative values, unverified) and half width of
/// the region that the flat face covers, degrees (depends on the heat treatment; representative).
const FACES: [([f64; 3], f64, f64); 5] = [
    ([1.0, 1.0, 0.0], 5.25, 13.0),
    ([2.0, 1.0, 1.0], 4.80, 9.0),
    ([1.0, 0.0, 0.0], 4.65, 8.0),
    ([1.0, 1.0, 1.0], 4.45, 6.0),
    ([3.0, 1.0, 0.0], 4.33, 7.0),
];

/// Work function (eV) of the tip where its surface looks along `n` (crystal axes): 4.40 eV of the rounded parts, drawn
/// towards that of the nearest flat faces.
fn work_function(n: V) -> f64 {
    let n = n.normalized();
    // Cubic crystal: signs and order of the parts do not matter.
    let mut a = [n.x.abs(), n.y.abs(), n.z.abs()];
    a.sort_by(|x, y| y.total_cmp(x));
    let mut out = 4.40;
    for (hkl, phi, wide) in FACES {
        let mut h = hkl;
        h.sort_by(|x, y| y.total_cmp(x));
        let long = (h[0] * h[0] + h[1] * h[1] + h[2] * h[2]).sqrt();
        let c = (a[0] * h[0] + a[1] * h[1] + a[2] * h[2]) / long;
        let angle = c.clamp(-1.0, 1.0).acos().to_degrees();
        out += (phi - 4.40) * (-(angle / wide).powi(4)).exp();
    }
    out
}

/// Current density (A/m²) that the field `volts` (V/m) draws out of the metal.
///
/// Terms: PH-07-054
fn drawn_out(volts: f64, phi: f64) -> Result<f64, String> {
    fowler_nordheim_current_density(Quantity::new(volts), Energy::new(phi * ELEMENTARY_CHARGE))
        .map(|j| j.value())
        .map_err(text)
}

fn field_emission(cx: &Cx) -> Result<Parts, String> {
    // The wire of drawn tungsten ends in a [110] direction; 2 × 2 symmetric picture around it.
    let axis = v(1.0, 1.0, 0.0).normalized();
    let ex = v(0.0, 0.0, 1.0);
    let ey = axis.cross(ex);
    let field = 1e9 * cx.get("field");
    let table: Vec<f64> = (0..=200)
        .map(|i| drawn_out(field, 4.2 + 1.2 * f64::from(i) / 200.0))
        .collect::<Result<_, _>>()?;
    let read = |phi: f64| {
        let x = ((phi - 4.2) / 1.2 * 200.0).clamp(0.0, 199.999);
        let i = x as usize;
        table[i] + (table[i + 1] - table[i]) * (x - i as f64)
    };
    // The shank bends the field lines together: a direction at 90° on the tip lands at 90 · β degrees.
    let squeeze = cx.get("squeeze");
    let (bulb, y) = (0.062f64, 0.125);
    let edge = 0.62 * PI * 0.5;
    let middle = v(0.0, y, 0.0);
    let to = v(0.10, 0.10, 1.0).normalized();
    let tip_radius = 1e-9 * cx.get("tip");
    let at = |a: f64, b: f64| {
        // Direction on the tip of the point of the screen at the angle `a` from the middle, turned by `b`.
        let a = a / squeeze;
        (axis * a.cos() + (ex * b.cos() + ey * b.sin()) * a.sin(), a)
    };
    let mean = |a: f64, b: f64| {
        let (n, t) = at(a, b);
        // The field falls off towards the shank (representative: 1 − 0.12 (θ/90°)²).
        let weaker = (1.0 - 0.12 * (t / (0.5 * PI)).powi(2)).max(0.5);
        let phi = work_function(n);
        // F enters as F/φ^1.5: a weaker field acts like a higher barrier.
        read(phi * weaker.powf(-1.0 / 1.5))
    };
    // Resolution of about 2.5 nm on the tip (sideways speed of the electrons): mean over neighbours.
    let smear = 2.5e-9 / tip_radius * squeeze;
    let n = 700usize;
    let picture: Vec<f64> = (0..n * n)
        .map(|i| {
            let (u, w) = (
                2.0 * ((i % n) as f64 + 0.5) / n as f64 - 1.0,
                2.0 * ((i / n) as f64 + 0.5) / n as f64 - 1.0,
            );
            let q = u.hypot(w);
            if q > 1.0 {
                return 0.0;
            }
            (0..8)
                .map(|k| {
                    let c = 2.0 * PI * (f64::from(k) + 0.5) / 8.0;
                    let (du, dw) = (smear / edge * c.cos(), smear / edge * c.sin());
                    let (u, w) = (u + du, w + dw);
                    mean(u.hypot(w) * edge, w.atan2(u))
                })
                .sum::<f64>()
                / 8.0
        })
        .collect();
    let all: f64 = picture.iter().sum::<f64>() / (0.25 * PI * (n * n) as f64);
    // Beam of `current` µA at `voltage` kV; willemite gives 6 % of the energy as green light (unverified), half inwards.
    let watts = cx.get("current") * 1e-6 * cx.get("voltage") * 1e3 * 0.06 * 0.5;
    let area = 2.0 * PI * bulb * bulb * (1.0 - edge.cos());
    let light = scaled(watts / area / PI, |nm| {
        (-0.5 * ((nm - 525.0) / 18.0).powi(2)).exp()
    });
    let (na, nb) = (160usize, 60usize);
    let screen = Surf::grid(na, nb, true, |u, w| {
        let (s, c) = (2.0 * PI * u).sin_cos();
        let a = edge * w;
        let r = bulb - 8e-4;
        v(r * a.sin() * c, r * a.sin() * s, r * a.cos())
    });
    // Basis with `to` as the axis.
    let side = v(0.0, 1.0, 0.0).cross(to).normalized();
    let up = to.cross(side);
    let mut screen = screen;
    let place = |p: V| middle + side * p.x + up * p.y + to * p.z;
    screen.map(place);
    let mut parts = laboratory(0.45, cx.get("room"))?;
    let turn = 0.4f64;
    parts.push(pictured(
        screen,
        |i, _| {
            let b = 2.0 * PI * (i % na) as f64 / na as f64 + turn;
            let q = 0.5 * (i / na) as f64 / nb as f64;
            [0.5 + q * b.cos(), 0.5 + q * b.sin()]
        },
        (n, n),
        Ink::Glow(Box::new([light, flat(0.0), flat(0.0)]), [0.42, 0.44, 0.38]),
        |u, w| {
            let i = ((u * n as f64) as usize).min(n - 1);
            let k = ((w * n as f64) as usize).min(n - 1);
            [picture[k * n + i] / all, 0.0, 0.0]
        },
    )?);
    // Bulb with a neck behind, cap, and side arm.
    let neck = 0.016;
    let low = -(neck / bulb).acos();
    let mut profile = vec![(0.0, -0.170), (neck, -0.170)];
    profile.extend((0..=72).map(|i| {
        let a = low + (0.5 * PI - low) * f64::from(i) / 72.0;
        ((bulb * a.cos()).max(0.0), bulb * a.sin())
    }));
    parts.push(turned(middle, to, &profile, 144).round(thin_glass()?)?);
    let mut wires = rod(middle - to * 0.168, middle - to * 0.045, 0.0012);
    for s in [-1.0, 1.0] {
        wires.add(rod(
            middle - to * 0.168 + side * (0.006 * s),
            middle - to * 0.030 + side * (0.006 * s),
            0.0008,
        ));
    }
    // Loop of tungsten with the point.
    wires.add(rod(
        middle - to * 0.030 - side * 0.006,
        middle - to * 0.030 + side * 0.006,
        2e-4,
    ));
    wires.add(rod(middle - to * 0.030, middle - to * 0.024, 1.5e-4));
    parts.push(wires.with(metal("Fe", 0.2)?)?);
    let mut stand = turned(
        middle - to * 0.195,
        to,
        &[(0.0, 0.0), (0.020, 0.0), (0.020, 0.045), (0.0, 0.045)],
        72,
    );
    let back = middle - to * 0.10;
    stand.add(Surf::block(
        v(back.x - 0.010, 0.012, back.z - 0.010),
        v(back.x + 0.010, back.y - 0.016, back.z + 0.010),
        0.002,
    ));
    stand.add(Surf::block(
        v(back.x - 0.055, 0.0, back.z - 0.075),
        v(back.x + 0.055, 0.014, back.z + 0.095),
        0.003,
    ));
    // Clamp around the neck.
    stand.add(turned(
        back - to * 0.008,
        to,
        &[
            (neck + 2e-4, 0.0),
            (neck + 0.004, 0.0),
            (neck + 0.004, 0.016),
            (neck + 2e-4, 0.016),
        ],
        72,
    ));
    parts.push(stand.with(plastic([0.035, 0.035, 0.038], 631)?)?);
    let tail = middle - to * 0.195;
    parts.push(
        cable(
            &[
                tail,
                tail - to * 0.04 - v(0.0, 0.03, 0.0),
                v(0.05, 0.005, -0.30),
                v(0.3, 0.005, -0.36),
            ],
            0.003,
        )
        .round(matte([0.02; 3]))?,
    );
    Ok(parts.into())
}

/// Radius-independent light (W) of the ball after `t` seconds: something in it burns away evenly from the surface of
/// its grains, so the power falls as `(1 − t/T)²`. A picture of the guess that burning dust feeds it.
///
/// Terms: PH-29-007
fn burning(first: f64, t: f64, life: f64) -> f64 {
    first * (1.0 - t / life).clamp(0.0, 1.0).powi(2)
}

fn ball_lightning(cx: &Cx) -> Result<Parts, String> {
    let r = 0.5e-2 * cx.get("size");
    let watts = burning(cx.get("power"), cx.time, cx.get("life"));
    let seed = cx.count("seed") as u64;
    // It drifts with the light wind, a little up and down.
    let x = -0.9 + 0.35 * cx.time;
    let at = v(
        x,
        1.05 + 0.10 * noise(seed, v(0.6 * cx.time, 0.0, 0.0), 2),
        -0.6 + 0.15 * noise(seed + 1, v(0.5 * cx.time, 3.0, 0.0), 2),
    );
    let field = tabulate(
        at - v(1.0, 1.0, 1.0) * (1.4 * r),
        at + v(1.0, 1.0, 1.0) * (1.4 * r),
        81,
        |p| {
            let q = (p - at) * (1.0 / r);
            // Swirls that rise: noise.
            let swirl = noise(seed + 2, q * 2.4 + v(0.0, -1.5 * cx.time, 0.0), 4);
            let d = q.norm() * (1.0 + 0.10 * swirl);
            let edge = 1.0 / (1.0 + ((d - 0.92) / 0.05).exp());
            edge * (0.55 + 0.75 * d * d) * (1.0 + 0.6 * swirl).max(0.1)
        },
    )?;
    let cell = (2.8 * r / 80.0).powi(3);
    let whole = field.nodes().map(|(_, k)| k).sum::<f64>() * cell;
    let planck = cx.planck()?;
    let hot = Quantity::new(cx.get("temperature"));
    let shape = |nm: f64| spectral_radiance(&planck, Length::new(nm * 1e-9), hot).value();
    let field = Arc::new(field);
    let glow = cloud((*field).clone(), flat(0.0), flat(0.0), phases::hg(0.0)?)?.with_emission(
        VolumeEmission::Field(field, scaled(watts / whole / (4.0 * PI), shape)),
    );
    Ok(Parts {
        primitives: vec![night(cx.get("sky"), seed + 9)?],
        volumes: vec![glow],
        ..Parts::default()
    })
}

pub(crate) const STRUCK_CAR: Phenomenon = Phenomenon {
    id: "struck_car",
    label: "雷の落ちた車",
    group: Group::Electric,
    terms: &["PH-07-027"],
    about: "車に落ちた雷。電流は金属の車体の外側だけを流れ、車輪の縁から、ぬれた地面へ火花になって飛び移る。速く変わる電流は鋼板に 0.1 mm ほどしか入れないので、0.8 mm の板の内側へは 1 万分の 2 ほどしか届かず、中の人は守られる（ガラスの内側に放電はない）。車輪の火花は、地面の抵抗（10 Ω とした）で車体の電圧がタイヤの表面の絶縁を破るときだけ出る。放電路は 28000 K の気体で、光の量を変えずに太く描く。道筋と地面をはう枝は乱数。車・木・水たまりは簡単な形",
    inputs: &[
        input("current", "雷の電流", "kA", 30.0, 1.0, 200.0),
        input("sky", "夜の雲の輝度", "cd/m²", 150.0, 0.0, 1.0e4),
        SEED,
    ],
    duration: None,
    view: View::new([4.6, 1.35, 5.4], [0.1, 1.15, 0.0], 40.0, Light::Void),
    build: struck_car,
};

pub(crate) const SPARK_STREAK: Phenomenon = Phenomenon {
    id: "swinging_spark",
    label: "行き来する火花とその写真",
    group: Group::Electric,
    terms: &["PH-07-066", "PH-07-014"],
    about: "ライデン瓶にためた電気が、銅線のコイルを通って球の間で火花になる。電流はコイルの自己誘導のためにすぐには止まらず、瓶を逆に充電してまた戻り、しだいに弱まりながら行き来する。壁の印画は、回る鏡で火花の像を横に流して写したもの（フェッダーセン、1859 年の方法）で、左から右へ時間が進み、明るい帯 1 本が半周期にあたる。端の明るい側は電流の向きとともに入れ替わる。周期と弱まり方はコイルの形・瓶の容量・抵抗から計算する。火花の光が電流に遅れる時間 0.4 µs と光になる割合、印画の濃さは決めた値（照合していない）。真鍮は金の色で代える",
    inputs: &[
        input("turns", "コイルの巻き数", "1", 14.0, 1.0, 60.0),
        input("jars", "瓶 1 個の容量", "nF", 2.0, 0.1, 20.0),
        input("count", "瓶の数", "1", 4.0, 1.0, 5.0),
        input("resistance", "回路の抵抗", "Ω", 3.0, 0.1, 500.0),
        input("gap", "球のすき間", "mm", 8.0, 1.0, 30.0),
        input("span", "印画の幅が表す時間", "µs", 10.0, 1.0, 500.0),
        input(
            "exposure",
            "印画の濃さ（焼き付けの加減）",
            "1",
            5.0,
            0.1,
            1000.0,
        ),
        input("rate", "毎秒の火花の数", "1/s", 20.0, 0.0, 200.0),
        input("room", "部屋の明るさ", "cd/m²", 40.0, 0.0, 500.0),
        SEED,
    ],
    duration: None,
    view: View::new([0.10, 0.29, 0.72], [0.02, 0.135, -0.05], 46.0, Light::Void),
    build: spark_streak,
};

pub(crate) const FIELD_EMISSION: Phenomenon = Phenomenon {
    id: "field_emission_tube",
    label: "針先から引き出された電子の像",
    group: Group::Electric,
    terms: &["PH-07-054", "PH-02-016"],
    about: "真空の球の中で、半径 0.1 µm ほどのタングステンの針先に強い電場をかけると、熱しなくても電子がトンネル効果で抜け出し、まっすぐ飛んで蛍光面に針先の 100 万倍ほどの像を作る。電子は、仕事関数の低い結晶面から多く出て、高い面（まん中と周りの (110)、その間の (211)）は暗く抜ける。明るさはファウラー・ノルドハイムの式から計算する。面ごとの仕事関数、平らな面の広がり、電場の弱まり方、像の縮み、蛍光の効率は代表値（照合していない）",
    inputs: &[
        input("field", "針先の電場", "V/nm", 4.0, 2.0, 8.0),
        input("tip", "針先の半径", "nm", 120.0, 20.0, 1000.0),
        input("current", "電流", "µA", 2.0, 0.0, 50.0),
        input("voltage", "電圧", "kV", 5.0, 1.0, 20.0),
        input("squeeze", "像の縮み", "1", 0.62, 0.4, 1.0),
        input("room", "部屋の明るさ", "cd/m²", 5.0, 0.0, 200.0),
    ],
    duration: None,
    view: View::new([0.045, 0.175, 0.38], [0.0, 0.110, 0.0], 30.0, Light::Void),
    build: field_emission,
};

pub(crate) const BALL_LIGHTNING: Phenomenon = Phenomenon {
    id: "ball_lightning",
    label: "球電（目撃談と仮説）",
    group: Group::Electric,
    terms: &["PH-29-007"],
    about: "仮説の現象。雷雨のときに光る球が数秒ただよったという目撃談は多いが、確かな観測が少なく、仕組みは分かっていない。ここでは目撃談の代表的な値（直径 20〜30 cm、100 W の電球ほどの明るさ、数秒、人の歩く速さ。どれも照合していない）をそのまま入力にし、落雷で飛んだ土の微粒子が燃えて光るという仮説の一つにならい、粒が燃え尽きるにつれて暗くなる熱放射として描く。飛び方と模様は乱数で、計算で導いたものではない",
    inputs: &[
        input("size", "直径", "cm", 25.0, 1.0, 100.0),
        input("power", "初めの光の量", "W", 5.0, 0.0, 1000.0),
        input("temperature", "光の色の温度", "K", 2300.0, 1200.0, 8000.0),
        input("life", "燃え尽きるまで", "s", 6.0, 0.5, 60.0),
        input("sky", "夜の雲の輝度", "cd/m²", 0.1, 0.0, 1.0e4),
        SEED,
    ],
    duration: Some(6.0),
    view: View::new([0.4, 1.25, 3.4], [0.05, 0.75, 0.0], 42.0, Light::Dark),
    build: ball_lightning,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Copper at 1 MHz has the depth 66 µm (textbooks): one sheet of that thickness lets e⁻¹ through.
    #[test]
    fn sheet_metal_keeps_the_current_out() {
        let e = inside_share(1e6, 66.1e-6, 5.8e7, 1.0).unwrap();
        assert!((e / (-1.0f64).exp() - 1.0).abs() < 0.01, "{e}");
        // By hand: δ = √(1/(π · 25 kHz · 200 µ₀ · 6e6)) = 91.9 µm, so exp(−8.71) = 1.65e-4.
        let steel = inside_share(25e3, 0.8e-3, 6e6, 200.0).unwrap();
        assert!((steel / 1.65e-4 - 1.0).abs() < 0.03, "{steel:e}");
    }

    /// The current passes zero every π√(LC) and falls as exp(−R t / 2 L); the energy that the resistance takes is that
    /// of the jars, `∫ R i² dt = C V²/2`.
    #[test]
    fn the_spark_swings() {
        let (r, l, c): (f64, f64, f64) = (3.0, 10e-6, 8e-9);
        let half = PI * (l * c).sqrt();
        let zero = (1..4000)
            .map(|i| half * 2e-3 * f64::from(i))
            .find(|&t| t > 0.1 * half && swing(r, l, c, t).unwrap() < 0.0)
            .unwrap();
        assert!((zero / half - 1.0).abs() < 0.01, "{}", zero / half);
        let dt = half / 200.0;
        // The unit of `swing` is V₀ √(C/L).
        let sum: f64 = (0..20_000)
            .map(|i| swing(r, l, c, (f64::from(i) + 0.5) * dt).unwrap().powi(2) * c / l * r * dt)
            .sum();
        assert!((sum / (0.5 * c) - 1.0).abs() < 0.01, "{}", sum / (0.5 * c));
        // A coil of 100 turns, 1 cm² and 10 cm has nearly µ0 N² A / l = 12.6 µH, less by the open ends.
        let coil = wheeler(100.0, 5.642e-3, 0.1);
        assert!((0.94..0.96).contains(&(coil / 12.566e-6)), "{coil:e}");
    }

    /// The picture of a cubic crystal around [110] looks the same after half a turn, and close-packed faces are dark by
    /// more than ten times at 4 V/nm.
    #[test]
    fn close_packed_faces_are_dark() {
        let dark = drawn_out(4e9, work_function(v(1.0, 1.0, 0.0))).unwrap();
        let bright = drawn_out(4e9, work_function(v(3.0, 1.0, 0.0))).unwrap();
        assert!(bright > 10.0 * dark, "{bright:e} {dark:e}");
        let (a, b) = (v(0.9, 0.3, 0.2), v(0.3, 0.9, -0.2));
        assert!((work_function(a) - work_function(b)).abs() < 1e-12);
        // Slope of ln(J/F²) over 1/F without the image force: −6.83e9 φ^1.5 (V/m); with it 0.93 to 1 of that.
        let y = |f: f64| (drawn_out(f, 4.5).unwrap() / (f * f)).ln();
        let slope = (y(4.2e9) - y(3.8e9)) / (1.0 / 4.2e9 - 1.0 / 3.8e9);
        let k = slope / (-6.83e9 * 4.5f64.powf(1.5));
        assert!((0.92..1.0).contains(&k), "{k}");
    }

    #[test]
    fn the_ball_burns_out() {
        assert_eq!(burning(5.0, 6.0, 6.0), 0.0);
        assert!((burning(8.0, 3.0, 6.0) - 2.0).abs() < 1e-12);
    }
}
