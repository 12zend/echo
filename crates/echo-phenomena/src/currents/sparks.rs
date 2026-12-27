//! Discharges in air: a Tesla coil, a spark between balls and the glow at the points of a mast.
//!
//! Terms: PH-07-005, PH-07-015, PH-07-049, PH-07-051

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::rng::Rng;
use echo_core::spectral::{Spectrum, cie1931_2deg};
use echo_core::units::{ElectricCurrent, Length, Pressure, Quantity, SpectralRadiance, Time};
use echo_em::circuits::network::{Circuit, Transient};
use echo_em::discharges::breakdown::{paschen_voltage, spark_rlc_discharge};
use echo_em::discharges::corona::peek_onset_field;
use echo_em::discharges::spectra::{AIR_SPARK, CORONA_AIR, Line, line_spectrum};
use echo_light::integrator::Primitive;
use echo_light::integrator::extended::VolumeEmission;
use echo_light::integrator::texture::{Image, Placement, SpectralMap, Wrap};
use echo_optmat::emission::planck::spectral_radiance;
use rayon::prelude::*;

use super::text;
use crate::fields::{cloud, tabulate};
use crate::shapes::{Surf, V, noise, perpendicular, v};
use crate::surfaces::{clear, matte, metal};
use crate::{Cx, Parts, flat, phases, rgb, stuff};

/// Path from `a` to `b` whose pieces turn by about 16° at every length, as sparks do (Hill 1968,
/// *J. Geophys. Res.* 73, 1897; unverified): the middle is moved aside again and again.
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

/// Light of a channel of the radius `wide` that gives `watts` of visible light per metre: the share
/// `lines` in the bands of `gas`, the rest as the even light of gas at `kelvin`.
fn shine(
    cx: &Cx,
    watts: f64,
    wide: f64,
    (gas, lines): (&[Line], f64),
    kelvin: f64,
) -> Result<Spectrum, String> {
    let planck = cx.planck()?;
    let hot = Quantity::new(kelvin);
    let bands = |nm: f64| line_spectrum(gas, 6.0, nm);
    let even = |nm: f64| spectral_radiance(&planck, Length::new(nm * 1e-9), hot).value();
    let sum = |f: &dyn Fn(f64) -> f64| (360..=830).map(|nm| f(f64::from(nm))).sum::<f64>() * 1e-9;
    let (a, b) = (lines / sum(&bands), (1.0 - lines) / sum(&even));
    // A tube that shines evenly gives π L from every piece of its skin.
    let power = watts / (2.0 * PI * wide * PI);
    Ok(rgb::sampled(|l| {
        let nm = l.value() * 1e9;
        power * (a * bands(nm) + b * even(nm))
    }))
}

/// Highest voltage of the top of a Tesla coil, V: a charged capacitor swings through the first coil,
/// and the field of that drives the second one.
fn top_voltage(charge: f64, c1: f64, l2: f64, c2: f64, coupling: f64) -> Result<f64, String> {
    // Both circuits are tuned to one frequency.
    let l1 = l2 * c2 / c1;
    let mut net = Circuit::new(4);
    net.add_capacitor(1, 0, Quantity::new(c1)).map_err(text)?;
    net.add_resistor(2, 0, Quantity::new(1.0)).map_err(text)?;
    let first = net.add_inductor(1, 2, Quantity::new(l1)).map_err(text)?;
    net.add_resistor(4, 0, Quantity::new(250.0)).map_err(text)?;
    let second = net.add_inductor(3, 4, Quantity::new(l2)).map_err(text)?;
    net.add_capacitor(3, 0, Quantity::new(c2)).map_err(text)?;
    net.couple(first, second, Quantity::new(coupling * (l1 * l2).sqrt()))
        .map_err(text)?;
    let period = 2.0 * PI * (l2 * c2).sqrt();
    let start = [charge, 0.0, 0.0, 0.0].map(Quantity::new);
    let still = [ElectricCurrent::new(0.0); 2];
    let mut run =
        Transient::new(&net, Time::new(period / 60.0), &start, &still, &still).map_err(text)?;
    // The energy has crossed over after 1/(2k) periods.
    let steps = (60.0 * (0.5 / coupling + 1.0)) as usize;
    let mut most = 0.0f64;
    for _ in 0..steps {
        run.step().map_err(text)?;
        most = most.max(run.node_voltage(3).value().abs());
    }
    Ok(most)
}

/// Ring of the metal on top of the coil.
struct Ring {
    height: f64,
    major: f64,
    minor: f64,
}

/// Channel that grows out of the ring until its tip is `reach` away. The next piece is added with a
/// probability that goes with a power of the electric potential (Niemeyer, Pietronero & Wiesmann
/// 1984) of the charges on the ring and on the tree (Kim et al. 2007). Returns the places and the
/// piece that each hangs on.
fn streamer(ring: &Ring, reach: f64, step: f64, rng: &Rng) -> (Vec<V>, Vec<usize>) {
    let charge = |a: V, b: V| 1.0 - 0.5 * step / (a - b).norm().max(0.5 * step);
    let around = |a: f64, b: f64| {
        let r = ring.major + ring.minor * b.cos();
        v(r * a.cos(), ring.height + ring.minor * b.sin(), r * a.sin())
    };
    let body: Vec<V> = (0..48 * 6)
        .map(|i| {
            around(
                2.0 * PI * f64::from(i % 48) / 48.0,
                2.0 * PI * f64::from(i / 48) / 6.0,
            )
        })
        .collect();
    // It starts at a rough spot of the outer rim: anywhere, by chance.
    let u = |k| rng.uniform_f64(0, 0, k);
    let (a, b) = (2.0 * PI * u(0), 1.5 * u(1) - 0.3);
    let start = around(a, b);
    let out = v(a.cos() * b.cos(), b.sin(), a.sin() * b.cos());
    let mut sites = vec![start, start + out * step];
    let mut parents = vec![0, 0];
    let mut open: Vec<(V, usize, f64)> = Vec::new();
    for n in 1..3000u32 {
        let last = sites.len() - 1;
        let tip = sites[last];
        if (tip - start).norm() > reach {
            break;
        }
        open.iter_mut().for_each(|c| c.2 += charge(c.0, tip));
        for k in 0..9 {
            let u = |j| rng.uniform_f64(n, k, j);
            let (y, a) = (2.0 * u(0) - 1.0, 2.0 * PI * u(1));
            let q = (1.0 - y * y).sqrt();
            let p = tip + v(q * a.cos(), y, q * a.sin()) * step;
            if p.y < 0.03 || sites[..last].iter().any(|s| (*s - p).norm() < 0.9 * step) {
                continue;
            }
            let sum = |list: &[V]| list.iter().map(|s| charge(p, *s)).sum::<f64>();
            open.push((p, last, 0.25 * sum(&body) + sum(&sites)));
        }
        let (lo, hi) = open
            .iter()
            .fold((f64::MAX, f64::MIN), |(a, b), c| (a.min(c.2), b.max(c.2)));
        let chance: Vec<f64> = open
            .iter()
            .map(|c| ((c.2 - lo) / (hi - lo).max(1e-12)).powi(6))
            .collect();
        let mut pick = rng.uniform_f64(n, 99, 0) * chance.iter().sum::<f64>();
        let k = chance
            .iter()
            .position(|c| {
                pick -= c;
                pick <= 0.0
            })
            .unwrap_or(open.len() - 1);
        let (p, from, _) = open.swap_remove(k);
        open.retain(|c| (c.0 - p).norm() > 0.6 * step);
        sites.push(p);
        parents.push(from);
    }
    (sites, parents)
}

pub(super) fn tesla_coil(cx: &Cx) -> Result<Parts, String> {
    // First capacitor 10 nF; second coil 20 mH with 15 pF of the ring and of its own.
    let c1 = 10e-9;
    let volts = top_voltage(1e3 * cx.get("voltage"), c1, 20e-3, 15e-12, 0.18)?;
    // A streamer goes on while the voltage gives it about 5 kV for every centimetre (unverified).
    let reach = volts / 5e5;
    let ring = Ring {
        height: 0.47,
        major: 0.078,
        minor: 0.026,
    };
    let rate = cx.get("rate");
    let shots = cx.count("shots").max(1) as i64;
    let now = (cx.time * rate) as i64;
    let mut bright = Surf::default();
    let mut dim = Surf::default();
    let (mut long, mut short) = (0.0, 0.0);
    let wide = 0.5e-3 * cx.get("glow");
    let step = 0.022;
    for shot in now..now + shots {
        let rng = Rng::new((cx.count("seed") as u64) << 32 | shot as u64, 0x7E51A);
        // Not every bang meets the best conditions.
        let share = 0.6 + 0.4 * rng.uniform_f64(0, 1, 0);
        let (sites, parents) = streamer(&ring, share * reach, step, &rng);
        let mut main = vec![false; sites.len()];
        let mut at = sites.len() - 1;
        while at != 0 {
            main[at] = true;
            at = parents[at];
        }
        let mut fed = vec![1usize; sites.len()];
        for k in (1..sites.len()).rev() {
            fed[parents[k]] += fed[k];
        }
        for k in 1..sites.len() {
            let (a, b) = (sites[parents[k]], sites[k]);
            let path = jagged(a, b, &rng, 1000 + k as u32, 3);
            let l = (b - a).norm();
            if main[k] {
                long += l;
                bright.add(Surf::tube(&path, 5, |_| wide));
            } else {
                short += l;
                dim.add(Surf::tube(&path, 4, |_| 0.6 * wide));
            }
        }
    }
    // Of the energy of the capacitor half a percent leaves as light (unverified), spread over the
    // shutter time that sees these bangs; a branch gives a sixth of the main channel per metre.
    let watts = 0.5 * c1 * (1e3 * cx.get("voltage")).powi(2) * rate * 0.005;
    let metre = watts / (long + short / 6.0).max(1e-3);
    let dark = matte([0.0; 3]);
    let mut primitives = vec![bright.with(dark.clone().with_emission_spectrum(shine(
        cx,
        metre,
        wide,
        (AIR_SPARK, 0.55),
        9000.0,
    )?))?];
    if !dim.t.is_empty() {
        primitives.push(dim.with(dark.with_emission_spectrum(shine(
            cx,
            metre / 6.0,
            0.6 * wide,
            (AIR_SPARK, 0.85),
            9000.0,
        )?))?);
    }
    let torus = Surf::grid(160, 48, true, |a, b| {
        let (s, c) = (2.0 * PI * a).sin_cos();
        let (t, d) = (2.0 * PI * b).sin_cos();
        let r = ring.major + ring.minor * d;
        v(r * c, ring.height + ring.minor * t, -r * s)
    });
    let disc = Surf::lathe(
        &[
            (0.0, ring.height - 0.0015),
            (ring.major, ring.height - 0.0015),
            (ring.major, ring.height + 0.0015),
            (0.0, ring.height + 0.0015),
        ],
        96,
    );
    // Second coil: 200 turns of enamelled wire side by side on a pipe.
    let (foot, turns, pitch, r) = (0.135, 200, 1.4e-3, 0.036);
    let mut skin = vec![(r - 0.001, foot)];
    for i in 0..turns {
        for j in 0..5 {
            let q = PI * (f64::from(j) + 0.5) / 5.0;
            skin.push((
                r + 0.5 * pitch * q.sin(),
                foot + pitch * (f64::from(i) + 0.5 - 0.5 * q.cos()),
            ));
        }
    }
    let high = foot + f64::from(turns) * pitch;
    skin.push((r - 0.001, high));
    let wire = Surf::lathe(&skin, 72);
    let pipe = Surf::lathe(
        &[
            (0.0, 0.09),
            (r - 5e-4, 0.09),
            (r - 5e-4, ring.height - 0.004),
            (0.0, ring.height - 0.004),
        ],
        72,
    );
    // First coil: a flat spiral of copper pipe on four ribs.
    let spiral: Vec<V> = (0..=9 * 64)
        .map(|i| {
            let a = 2.0 * PI * f64::from(i) / 64.0;
            let q = 0.062 + 0.0105 * a / (2.0 * PI);
            v(q * a.cos(), 0.122, q * a.sin())
        })
        .collect();
    let first = Surf::tube(&spiral, 14, |_| 0.0032);
    let mut ribs = Surf::default();
    for k in 0..4 {
        let (s, c) = (0.5 * PI * f64::from(k) + 0.25 * PI).sin_cos();
        let mut rib = Surf::block(v(0.045, 0.089, -0.006), v(0.165, 0.121, 0.006), 0.001);
        rib.map(|p| v(p.x * c - p.z * s, p.y, p.x * s + p.z * c));
        ribs.add(rib);
    }
    let mut wood = Surf::block(v(-0.17, 0.07, -0.17), v(0.17, 0.09, 0.17), 0.002);
    wood.add(Surf::block(
        v(-0.17, 0.0, -0.17),
        v(0.17, 0.016, 0.17),
        0.002,
    ));
    for (x, z) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
        let p = v(0.152 * x, 0.0, 0.152 * z);
        wood.add(Surf::block(
            p + v(-0.012, 0.0155, -0.012),
            p + v(0.012, 0.0705, 0.012),
            0.001,
        ));
    }
    // Capacitors between the boards.
    let mut cans = Surf::default();
    for i in 0..5 {
        let mut can = Surf::lathe(
            &[(0.0, 0.016), (0.018, 0.016), (0.018, 0.062), (0.0, 0.062)],
            48,
        );
        can.map(|p| p + v(0.052 * (f64::from(i) - 2.0), 0.0, 0.10));
        cans.add(can);
    }
    primitives.extend([
        torus.round(metal("Al", 0.16)?)?,
        disc.with(metal("Al", 0.25)?)?,
        wire.round(stuff::glaze([0.30, 0.07, 0.018], 0.12, 931)?)?,
        pipe.with(matte([0.7, 0.7, 0.68]))?,
        first.round(metal("Cu", 0.15)?)?,
        ribs.with(matte([0.65, 0.65, 0.62]))?,
        wood.with(stuff::oak(0.6, 932)?)?,
        cans.with(stuff::glaze([0.03, 0.05, 0.12], 0.3, 933)?)?,
    ]);
    Ok(primitives.into())
}

fn ball(r: f64) -> Surf {
    Surf::lathe(
        &(0..=48)
            .map(|i| {
                let (s, c) = (PI * (f64::from(i) / 48.0 - 0.5)).sin_cos();
                (if i % 48 == 0 { 0.0 } else { r * c }, r * s)
            })
            .collect::<Vec<_>>(),
        96,
    )
}

/// Voltage at which air of the scene breaks down over `gap` metres (Paschen), V.
fn breakdown(cx: &Cx, gap: f64) -> Result<f64, String> {
    let k = |id: &str| cx.si(&format!("em.discharges.{id}"));
    paschen_voltage(
        Pressure::new(k("air_pressure")?),
        Length::new(gap),
        k("air_a")?,
        k("air_b")?,
        k("secondary_coefficient")?,
    )
    .map(|v| v.value())
    .map_err(text)
}

pub(super) fn spark_gap(cx: &Cx) -> Result<Parts, String> {
    let gap = 1e-3 * cx.get("gap");
    let limit = 1e3 * cx.get("voltage");
    let needed = breakdown(cx, gap)?;
    let r = 0.014;
    let axis = 0.17;
    let mut primitives = Vec::new();
    if limit >= needed {
        // The jars empty themselves through the channel: about 4 Ω and 1 µH (unverified).
        let farad = 1e-12 * cx.get("capacitance");
        let trace = spark_rlc_discharge(
            Quantity::new(needed),
            Quantity::new(farad),
            Quantity::new(4.0),
            Quantity::new(1e-6),
            40,
            20,
        )
        .map_err(text)?;
        let rng = Rng::new(cx.count("seed") as u64, 0x5BA6);
        let shots = cx.count("shots").max(1) as u32;
        let wide = 0.35e-3;
        let mut light = Surf::default();
        let mut long = 0.0;
        for i in 0..shots {
            // Feet anywhere on the faces that look at each other.
            let foot = |k: u32| {
                let u = |j| rng.uniform_f64(i, 7, 2 * k + j);
                let (q, a) = (0.42 * r * u(0).sqrt(), 2.0 * PI * u(1));
                (q * a.cos(), q * a.sin())
            };
            let ((ya, za), (yb, zb)) = (foot(0), foot(1));
            let x = |y: f64, z: f64| 0.5 * gap + r - (r * r - y * y - z * z).sqrt();
            let path = jagged(
                v(-x(ya, za) - 1e-4, axis + ya, za),
                v(x(yb, zb) + 1e-4, axis + yb, zb),
                &rng,
                i,
                6,
            );
            long += path.windows(2).map(|w| (w[1] - w[0]).norm()).sum::<f64>();
            light.add(Surf::tube(&path, 8, |_| wide));
        }
        // Of the heat of the channel two percent is light (unverified), here seen for one second.
        let watts = 0.02 * trace.dissipated_energy.value() * f64::from(shots) / long;
        primitives.push(light.with(matte([0.0; 3]).with_emission_spectrum(shine(
            cx,
            watts,
            wide,
            (AIR_SPARK, 0.35),
            18_000.0,
        )?))?);
    }
    let mut brass = Surf::default();
    let mut glass = Surf::default();
    let mut foil = Surf::default();
    let mut lids = Surf::default();
    for s in [-1.0, 1.0] {
        let mut b = ball(r);
        b.map(|p| p + v(s * (0.5 * gap + r), axis, 0.0));
        brass.add(b);
        let x = 0.092;
        brass.add(Surf::tube(
            &[
                v(s * (0.5 * gap + 1.8 * r), axis, 0.0),
                v(s * (x + 0.03), axis, 0.0),
            ],
            24,
            |_| 0.003,
        ));
        let mut knob = ball(0.009);
        knob.map(|p| p + v(s * x, axis, 0.0));
        brass.add(knob);
        let mut end = ball(0.0055);
        end.map(|p| p + v(s * (x + 0.032), axis, 0.0));
        brass.add(end);
        // Leyden jar: foil outside and inside up to two thirds, a rod through the lid.
        brass.add(Surf::tube(
            &[v(s * x, 0.05, 0.0), v(s * x, axis, 0.0)],
            20,
            |_| 0.0025,
        ));
        let put = |profile: &[(f64, f64)]| {
            let mut p = Surf::lathe(profile, 96);
            p.map(|p| p + v(s * x, 0.0, 0.0));
            p
        };
        glass.add(put(&[
            (0.0, 0.021),
            (0.031, 0.021),
            (0.032, 0.022),
            (0.032, 0.118),
            (0.0296, 0.118),
            (0.0296, 0.0235),
            (0.0, 0.0235),
        ]));
        foil.add(put(&[(0.0323, 0.0211), (0.0323, 0.082)]));
        foil.add(put(&[(0.0, 0.0239), (0.0292, 0.0239), (0.0292, 0.082)]));
        lids.add(put(&[
            (0.0, 0.106),
            (0.0294, 0.106),
            (0.0294, 0.1181),
            (0.034, 0.1181),
            (0.034, 0.126),
            (0.0, 0.126),
        ]));
    }
    let base = Surf::block(v(-0.145, 0.0, -0.055), v(0.145, 0.021, 0.055), 0.0025);
    // Brass: between copper and zinc; the colour of gold is close (stand-in).
    primitives.extend([
        brass.round(metal("Au", 0.10)?)?,
        glass.with(clear("N-BK7")?)?,
        foil.with(metal("Al", 0.3)?)?,
        lids.with(stuff::walnut(0.7, 941)?)?,
        base.with(stuff::walnut(0.8, 942)?)?,
    ]);
    Ok(primitives.into())
}

/// Field at the tip of a slender conductor that stands on the ground, as a multiple of the field
/// around it: half of a long spheroid of the height `h` whose tip has the radius `r`.
fn crowding(h: f64, r: f64) -> f64 {
    let q = h / r;
    // Demagnetising factor of a long spheroid, `N = (1 − e²)/e² (atanh e / e − 1)`, with
    // `1 − e² = r/h`.
    let e2 = 1.0 - 1.0 / q;
    let e = e2.sqrt();
    e2 / (1.0 - e2) / (e.atanh() / e - 1.0)
}

/// Half of the angle that the wall of clouds covers, rad.
const TURN: f64 = 2.3;

/// Low clouds before the last light of the day: a far wall that shines by itself with the mean luminance
/// `level` (cd/m²) in patches made of noise.
fn dusk(level: f64, seed: u64) -> Result<Primitive, String> {
    let (w, h) = (512usize, 384usize);
    let texels = (0..w * h)
        .into_par_iter()
        .map(|i| {
            let x = 90.0 * TURN * (2.0 * (i % w) as f64 / w as f64 - 1.0);
            let y = 170.0 - 230.0 * (i / w) as f64 / h as f64;
            let q = v(x / 34.0, y / 13.0, 0.0);
            let bend = noise(seed + 1, q * 0.7, 3);
            let n = noise(seed, q + v(0.9 * bend, 0.6 * bend, 0.0), 6);
            // Lighter towards the horizon.
            let low = 1.0 + 0.7 * (-(y + 5.0) / 18.0).exp().min(1.5);
            let t = ((1.0 + 1.5 * n).max(0.12) * low * 0.2).min(1.0) as f32;
            [t, t, t, 1.0]
        })
        .collect();
    let wall = Surf::grid(64, 1, false, |u, t| {
        let (s, c) = (TURN * (2.0 * u - 1.0)).sin_cos();
        v(90.0 * s, 230.0 * t - 60.0, -90.0 * c)
    });
    let uvs = wall
        .t
        .iter()
        .map(|t| {
            t.map(|i| {
                let p = wall.v[i as usize];
                let u = 0.5 + 0.5 * p.x.atan2(-p.z) / TURN;
                [u as f32, ((170.0 - p.y) / 230.0) as f32]
            })
        })
        .collect();
    let colour = |l: Length| (0.55e-6 / l.value()).powi(2) * rgb::d65(l);
    let lumen: f64 = (360..=830)
        .map(|nm| {
            let l = Length::new(f64::from(nm) * 1e-9);
            683.0 * colour(l) * cie1931_2deg().eval(l)[1] * 1e-9
        })
        .sum();
    let third = rgb::sampled(|l| colour(l) / 3.0);
    let map = SpectralMap {
        placement: Placement {
            image: Arc::new(Image::new(w, h, texels).ok_or("size of the sky")?),
            uvs: Arc::new(uvs),
            transform: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            wrap: [Wrap::Clamp; 2],
        },
        basis: Arc::new([third.clone(), third.clone(), third]),
    };
    wall.with(
        matte([0.0; 3])
            .with_emission(SpectralRadiance::new(level / (0.2 * lumen)))
            .with_emission_map(map),
    )
}

pub(super) fn st_elmo(cx: &Cx) -> Result<Parts, String> {
    let around = 1e3 * cx.get("field");
    let rng = Rng::new(cx.count("seed") as u64, 0x57E1);
    let high = 17.0;
    let yard = 16.4;
    let half = 1.75;
    // Iron points: on the mast and at the ends of the yard, with the radius of the tip.
    let tips = [
        (v(0.0, high, 0.0), v(0.0, 1.0, 0.0), 0.004),
        (v(-half, yard, 0.0), v(-0.93, 0.36, 0.0), 0.010),
        (v(half, yard, 0.0), v(0.93, 0.36, 0.0), 0.010),
    ];
    let mut brush = Surf::default();
    let mut volumes = Vec::new();
    let wide = 6e-4;
    let mut long = 0.0;
    let mut watts = 0.0;
    let mut glows = Vec::new();
    for (t, &(at, way, r)) in tips.iter().enumerate() {
        let tip = around * crowding(at.y, r);
        let onset = peek_onset_field(Length::new(r), 1.0).map_err(text)?.value();
        if tip < onset {
            continue;
        }
        // Streamers run until the field has fallen to 5 kV/cm (unverified): near the tip of a slender
        // spheroid it falls as 1/(1 + 2x/r).
        let reach = 0.5 * r * (tip / 5e5 - 1.0);
        // Current of ions that drift away, `2π ε0 μ E V` with the voltage between the tip and the air
        // around it (Chapman; unverified), and the voltage along the streamers.
        let amps = 2.0 * PI * 8.854e-12 * 2e-4 * around * around * at.y;
        watts += amps * 5e5 * reach;
        glows.push((at, way, reach));
        let (a, b) = (perpendicular(way), way.cross(perpendicular(way)));
        for i in 0..48 {
            let u = |k| rng.uniform_f64(i, t as u32, k);
            // Within a cone of 50° about the axis, the middle ones longest.
            let (lean, turn) = (0.87 * u(0).sqrt(), 2.0 * PI * u(1));
            let d = way * lean.cos() + (a * turn.cos() + b * turn.sin()) * lean.sin();
            let l = reach * (0.45 + 0.55 * u(2)) * (0.4 + 0.6 * lean.cos().powi(2));
            // Field lines bend back to the axis.
            let end = at + d * l + way * (0.15 * l);
            let path = jagged(at + d * (0.6 * r), end, &rng, 100 * t as u32 + i, 4);
            long += l;
            let n = path.len() as f64;
            brush.add(Surf::tube(&path, 4, |i| wide * (1.0 - 0.75 * i as f64 / n)));
        }
    }
    let mut primitives = Vec::new();
    if long > 0.0 {
        // Light in the visible: 0.3 % of the power (unverified), most of it in the threads, a quarter in
        // the haze around them.
        let light = 0.003 * watts;
        primitives.push(brush.with(matte([0.0; 3]).with_emission_spectrum(shine(
            cx,
            0.75 * light / long,
            0.6 * wide,
            (CORONA_AIR, 0.94),
            7000.0,
        )?))?);
        let total: f64 = (360..=830)
            .map(|nm| line_spectrum(CORONA_AIR, 6.0, f64::from(nm)))
            .sum::<f64>()
            * 1e-9;
        for &(at, way, reach) in &glows {
            // Densest at the point, drawn out along the axis.
            let middle = at + way * (0.45 * reach);
            let q = v(1.0, 1.0, 1.0) * (0.8 * reach);
            let n = 49;
            let haze = tabulate(middle - q, middle + q, n, |p| {
                let d = p - at;
                let (far, along) = (d.norm() / reach, d.dot(way) / d.norm().max(1e-9));
                let cone = ((along - 0.35) / 0.65).clamp(0.0, 1.0);
                let edge = (1.0 - ((p - middle).norm() / (0.8 * reach)).powi(4)).max(0.0);
                (-far / 0.22).exp() * (0.015 + cone) * edge
            })?;
            let cell = (1.6 * reach / (n - 1) as f64).powi(3);
            let whole = haze.nodes().map(|(_, x)| x).sum::<f64>() * cell;
            let power = 0.25 * light / glows.len() as f64 / whole / (4.0 * PI);
            let field = Arc::new(haze);
            volumes.push(
                cloud((*field).clone(), flat(0.0), flat(0.0), phases::hg(0.0)?)?.with_emission(
                    VolumeEmission::Field(
                        field,
                        rgb::sampled(|l| {
                            power / total * line_spectrum(CORONA_AIR, 6.0, l.value() * 1e9)
                        }),
                    ),
                ),
            );
        }
    }
    // Mast, yard with a rolled-up sail, stays and shrouds.
    let mut wood = Surf::tube(
        &[
            v(0.0, 0.0, 0.0),
            v(0.0, 13.0, 0.0),
            v(0.0, high - 0.35, 0.0),
        ],
        40,
        |i| [0.2, 0.085, 0.045][i],
    );
    let spar: Vec<V> = (0..=20)
        .map(|i| v(half * (f64::from(i) / 10.0 - 1.0), yard, 0.09))
        .collect();
    wood.add(Surf::tube(&spar, 32, |i| {
        0.045 - 0.022 * (i as f64 / 10.0 - 1.0).powi(2)
    }));
    let mut iron = Surf::tube(
        &[
            v(0.0, high - 0.37, 0.0),
            v(0.0, high - 0.12, 0.0),
            v(0.0, high, 0.0),
        ],
        20,
        |i| [0.012, 0.010, 0.003][i],
    );
    let mut truck = Surf::lathe(
        &[
            (0.0, -0.03),
            (0.06, -0.025),
            (0.07, 0.0),
            (0.06, 0.025),
            (0.0, 0.03),
        ],
        48,
    );
    truck.map(|p| p + v(0.0, high - 0.36, 0.0));
    wood.add(truck);
    for s in [-1.0, 1.0] {
        iron.add(Surf::tube(
            &[
                v(s * (half - 0.06), yard, 0.09),
                v(s * (half - 0.02), yard, 0.03),
                v(s * half, yard, 0.0),
            ],
            16,
            |i| [0.026, 0.018, 0.009][i],
        ));
    }
    let sail = Surf::grid(64, 220, true, |u, w| {
        let x = (half - 0.22) * (2.0 * w - 1.0);
        let (s, c) = (2.0 * PI * u).sin_cos();
        // Tied up with a line every 32 cm: thin there, thick between.
        let tie = (PI * x / 0.32).cos().powi(2);
        let ends = (1.0 - (2.0 * w - 1.0).powi(8)).max(0.0).sqrt();
        let r = ends * (0.05 + 0.032 * (1.0 - tie.powi(12)));
        let fold = 1.0 + 0.16 * noise(5, v(3.0 * x, 2.2 * c, 2.2 * s), 4);
        v(x, yard + 0.075 + r * fold * s, 0.10 - r * fold * c)
    });
    let mut ropes = Surf::default();
    let mut rope = |a: V, b: V, r: f64, sag: f64| {
        let path: Vec<V> = (0..=24)
            .map(|i| {
                let q = f64::from(i) / 24.0;
                a + (b - a) * q - v(0.0, 4.0 * sag * q * (1.0 - q), 0.0)
            })
            .collect();
        ropes.add(Surf::tube(&path, 10, |_| r));
    };
    let head = v(0.0, high - 0.5, 0.0);
    rope(head, v(0.0, 9.0, 14.0), 0.011, 0.12);
    rope(head, v(0.4, 8.0, -14.0), 0.011, 0.12);
    for s in [-1.0, 1.0] {
        // Lifts that hold the yard, braces that turn it, shrouds with their steps.
        rope(head, v(s * (half - 0.1), yard + 0.03, 0.09), 0.007, 0.02);
        rope(
            v(s * (half - 0.08), yard, 0.09),
            v(s * 0.6, 9.5, -9.0),
            0.007,
            0.15,
        );
        let side = |q: f64, k: f64| {
            v(
                s * (0.05 + 1.5 * q),
                yard - 0.5 - 6.0 * q,
                -0.1 - 0.5 * q * k,
            )
        };
        for k in 0..3 {
            rope(side(0.0, f64::from(k)), side(1.0, f64::from(k)), 0.010, 0.0);
        }
        for i in 1..14 {
            let q = f64::from(i) / 15.0;
            rope(side(q, 0.0), side(q, 2.0), 0.005, 0.01);
        }
    }
    primitives.extend([
        wood.round(stuff::pine(0.4, 951)?)?,
        iron.round(metal("Fe", 0.3)?)?,
        sail.round(stuff::linen([0.62, 0.57, 0.47], 1e-3, 952)?)?,
        ropes.round(matte([0.16, 0.12, 0.075]))?,
    ]);
    primitives.push(dusk(cx.get("dusk"), cx.count("seed") as u64 + 40)?);
    Ok(Parts {
        primitives,
        volumes,
        ..Parts::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// All energy of the first capacitor in the second one would give `V √(C1/C2)`.
    #[test]
    fn coils_raise_the_voltage_almost_to_the_bound_of_energy() {
        let (v1, c1, c2): (f64, f64, f64) = (1e4, 10e-9, 15e-12);
        let bound = v1 * (c1 / c2).sqrt();
        let top = top_voltage(v1, c1, 20e-3, c2, 0.18).unwrap();
        assert!(top < bound && top > 0.8 * bound, "{top} {bound}");
    }

    #[test]
    fn air_breaks_down_near_thirty_kilovolts_per_centimetre() {
        let cx = Cx::new(crate::library::params(), &[], &[], 0.0).unwrap();
        // Tables for balls and plates: about 31 kV at 1 cm (within the fit constants).
        let one = breakdown(&cx, 0.01).unwrap();
        assert!((one / 31e3 - 1.0).abs() < 0.25, "{one}");
        assert!(breakdown(&cx, 0.02).unwrap() < 2.0 * one);
    }

    /// The sphere triples the field (a ball on the ground: a half ball as a boss); long needles follow
    /// `(h/r) / (ln(2√(h/r)) − 1)`.
    #[test]
    fn points_crowd_the_field() {
        assert!((crowding(1.0, 1.0 / 1.0001) - 3.0).abs() < 1e-3);
        let q: f64 = 4000.0;
        let slender = q / ((2.0 * q.sqrt()).ln() - 1.0);
        assert!((crowding(q, 1.0) / slender - 1.0).abs() < 2e-3);
    }

    #[test]
    fn streamers_reach_as_far_as_asked() {
        let ring = Ring {
            height: 0.47,
            major: 0.078,
            minor: 0.026,
        };
        let (sites, parents) = streamer(&ring, 0.3, 0.012, &Rng::new(1, 2));
        let far = (sites[sites.len() - 1] - sites[0]).norm();
        assert!((0.3..0.313).contains(&far), "{far}");
        assert!(parents.iter().enumerate().skip(1).all(|(i, &p)| p < i));
    }
}
