//! Line of fire in dry grass at the edge of a wood, and the parts that fires in the open share.
//!
//! Terms: PH-12-023

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::rng::Rng;
use echo_light::geometry::{HerdCopy, Mesh};
use echo_light::integrator::Primitive;

use rayon::prelude::*;

use super::churn::Churn;
use super::flame::{black, heat, show};
use crate::fields::stretched;
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::leaf;
use crate::surfaces::matte;
use crate::{Cx, Parts, flat, phases, rgb};

/// Mixture of the sheet for the gases of heated wood and grass, as in the campfire.
pub(super) const SHEET: f64 = 0.14;

/// Speed of the gas on the axis of a fire, m/s, at the height `y` within the flames: `6.8 √y`
/// (McCaffrey 1979, continuous flame; the same for all powers).
pub(super) fn updraught(y: f64) -> f64 {
    6.8 * y.max(0.0).sqrt()
}

/// Length of the flames of a line of fire of `i` kW/m, m: `0.0775 I^0.46` (Byram 1959).
pub(super) fn byram(i: f64) -> f64 {
    0.0775 * i.powf(0.46)
}

/// Ground of the entry `woods` with its first seed (the same formula), which carries the scene.
pub(super) fn lie(x: f64, z: f64) -> f64 {
    let (seed, bump, hill, level) = (1, 0.3, 50.0, 2.0);
    let r = x.hypot(z);
    let t = ((r - level) / (6.0 * level)).clamp(0.0, 1.0);
    let near = bump * noise(seed, v(x, 0.0, z) * 0.35, 4) * ((r - level) / level).clamp(0.0, 1.0);
    let t2 = ((r - 60.0) / 900.0).clamp(0.0, 1.0);
    near * t + hill * t2 * (0.35 + noise(seed + 1, v(x, 0.0, z) * (1.0 / 700.0), 4))
}

/// The ground and the trees of `woods` around a clearing.
pub(super) fn wood(cx: &Cx, clearing: f64, gap: f64) -> Result<Vec<Primitive>, String> {
    let given = [("clearing".to_string(), clearing), ("gap".to_string(), gap)];
    let all = crate::find("woods")
        .ok_or("no woods")?
        .build(cx.params, &given, 0.0)?;
    // Without the fallen leaves and the green grass of the shade.
    Ok(all.primitives.into_iter().take(3).collect())
}

/// Tufts of dry grass: thin blades that bend, and some stalks with a spike of seeds.
pub(super) fn straw(rng: &Rng, high: f64, stalks: u32) -> Result<Vec<Arc<Mesh>>, String> {
    (0..8u32)
        .map(|k| {
            let mut s = Surf::default();
            for i in 0..(26 + stalks) {
                let u = |q: u32| rng.uniform_f64(i, 40 + k, q);
                let stalk = i >= 26;
                let (r, a) = (0.06 * u(0).sqrt(), 2.0 * PI * u(1));
                let long = high
                    * if stalk {
                        1.0 + 0.5 * u(2)
                    } else {
                        0.4 + 0.6 * u(2)
                    };
                let bend = if stalk {
                    0.35 * u(3)
                } else {
                    0.3 + 1.5 * u(3) * u(3)
                };
                let to = a + 2.4 * (u(4) - 0.5);
                let wide = if stalk {
                    0.0011
                } else {
                    0.0012 + 0.0010 * u(5)
                };
                let mut p = v(r * a.cos(), -0.02, r * a.sin());
                let mut tilt = 0.15 * bend;
                let n = 6;
                let mut path = vec![p];
                for _ in 0..n {
                    p = p
                        + (v(to.cos(), 0.0, to.sin()) * tilt.sin() + v(0.0, tilt.cos(), 0.0))
                            * (long / f64::from(n));
                    tilt += 1.5 * bend / f64::from(n);
                    path.push(p);
                }
                s.add(Surf::tube(&path, 3, |j| wide * (1.0 - 0.12 * j as f64)));
                if stalk {
                    let (e, d) = (path[n as usize], path[n as usize] - path[n as usize - 1]);
                    let ear: Vec<V> = (0..=5)
                        .map(|j| e + d.normalized() * (0.018 * f64::from(j)))
                        .collect();
                    s.add(Surf::tube(&ear, 5, |j| {
                        0.0045 * (PI * (0.12 + 0.8 * j as f64 / 5.0)).sin()
                    }));
                }
            }
            shared(s, true)
        })
        .collect()
}

/// `count` copies at the places that `spot` chooses with four random numbers.
pub(super) fn sown(
    rng: &Rng,
    set: u32,
    (count, kinds): (u32, u32),
    spot: impl Fn([f64; 4]) -> Option<(f64, f64, f64)> + Sync,
) -> Vec<HerdCopy> {
    (0..count)
        .into_par_iter()
        .filter_map(|i| {
            let u = |k: u32| rng.uniform_f64(i, set, k);
            let (x, z, scale) = spot([u(0), u(1), u(2), u(3)])?;
            Some(HerdCopy {
                mesh: (u(4) * f64::from(kinds)) as u32,
                rotation: upright(
                    v(0.25 * (u(5) - 0.5), 1.0, 0.25 * (u(6) - 0.5)),
                    2.0 * PI * u(7),
                ),
                scale,
                position: v(x, lie(x, z), z),
            })
        })
        .collect()
}

/// Colours of dead grass.
pub(super) fn dry(seed: u32) -> Result<echo_light::integrator::Material, String> {
    leaf(
        &[[0.30, 0.21, 0.09], [0.46, 0.35, 0.17], [0.58, 0.47, 0.27]],
        seed,
    )
}

/// Bits of char that still glow on burnt ground. Each lies at a place and has a temperature, K.
pub(super) fn embers(cx: &Cx, rng: &Rng, places: &[(V, f64)]) -> Result<Vec<Primitive>, String> {
    let bins = [1000.0, 1100.0, 1200.0, 1300.0];
    let mut sets = vec![Surf::default(); bins.len()];
    for (i, &(p, kelvin)) in places.iter().enumerate() {
        let k = ((kelvin - 950.0) / 100.0).floor();
        if k < 0.0 {
            continue;
        }
        let u = |q: u32| rng.uniform_f64(i as u32, 77, q);
        let a = 2.0 * PI * u(0);
        let d = v(a.cos(), 0.5 * (u(1) - 0.3), a.sin()) * (0.008 + 0.045 * u(2) * u(2));
        sets[(k as usize).min(bins.len() - 1)].add(Surf::tube(&[p - d, p + d], 4, |_| {
            0.002 + 0.008 * u(3) * u(3)
        }));
    }
    let mut out = Vec::new();
    for (s, kelvin) in sets.into_iter().zip(bins) {
        if s.t.is_empty() {
            continue;
        }
        let light = black(cx, kelvin)?;
        let light = rgb::sampled(|l| 0.85 * light.eval(l));
        out.push(s.with(matte([0.03; 3]).with_emission_spectrum(light))?);
    }
    Ok(out)
}

/// Soot and heat where the mixture is `1 + x` times that of the sheet.
pub(super) fn burning(x: f64, soot: f64, peak: f64) -> [f64; 3] {
    let z = SHEET * (1.0 + x).max(0.0);
    let share = if x > -0.15 {
        // Soot lives a little beyond the sheet before the oxygen has eaten it.
        let q = (x + 0.15) / 1.35;
        soot * 4.0 * (q * (1.0 - q)).max(0.0)
    } else {
        0.0
    };
    [share, heat(z, SHEET, 700.0, peak), 0.0]
}

/// Place of the front along `x`, m: not straight, since the wind and the grass are uneven.
fn front(seed: u64, x: f64) -> f64 {
    1.5 * noise(seed + 3, v(x * 0.13, 0.0, 0.0), 3) - 0.004 * x * x
}

pub(super) fn build(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x91_23);
    let power = cx.get("intensity");
    let peak = cx.get("temperature");
    let wind = cx.get("wind");
    let long = byram(power);
    // Byram: I = H w R, with 18 MJ/kg and 0.4 kg/m² of dry grass.
    let speed = power * 1e3 / (18e6 * 0.4);
    // The grass at a place flames for about ten seconds (unverified).
    let deep = (10.0 * speed).clamp(0.4, 3.0);
    let churn = Churn::new(seed + 11);
    let soot = cx.get("soot") * 1e-6;
    let t = cx.time;
    // The tilt from upright: `tan = u/√(gL)`-like balance of wind and lift (Thomas; unverified).
    let lean = 0.6 * wind / (9.81 * long).sqrt();
    let gas = |p: V| {
        let y = p.y - lie(p.x, front(seed, p.x));
        if y < 0.0 {
            return super::flame::NOTHING;
        }
        // Eddies grow with the height and move with the gas.
        let climb = updraught(0.6 * long) * t;
        let size = 0.34 * long;
        let q = v(p.x / size, (p.y - climb) / (1.9 * size), p.z / size);
        let up = (y / long).min(2.0);
        let bend = churn.push(q * 0.8, 3) * (0.34 * long * up.sqrt() * up.min(1.0));
        let x = p.x + bend.x;
        let z = p.z + bend.z + lean * y;
        let behind = z - front(seed, x);
        // Some parts of the line flare up and others are low.
        let patch = churn.at(v(x / (1.1 * long), 0.35 * t, 4.0), 3);
        let here = long * (0.55 + 1.0 * patch).max(0.12);
        let side = if behind < 0.0 {
            behind / 0.25
        } else {
            behind / deep
        };
        let eddy = churn.at(v(q.x + 0.5 * bend.x, q.y, q.z) * 1.5, 5);
        let fall = y / here;
        let rich =
            1.25 * (1.0 - fall) - 0.9 * side * side + (0.5 + 0.9 * fall.min(1.2)) * eddy - 0.15;
        // Behind the front only small flames are left on thicker stalks.
        let rest = {
            let place = churn.at(v(p.x * 0.8, 2.0, p.z * 0.8), 2);
            let tall = 0.75 * (place - 0.42) * (1.0 - behind / 6.0).max(0.0) / 0.4;
            if behind > deep && tall > 0.05 {
                1.1 * (1.0 - y / tall) + 1.2 * churn.at(v(p.x, 0.5 * p.y - 1.5 * t, p.z) * 6.0, 3)
                    - 0.3
            } else {
                -1.0
            }
        };
        // The gas loses heat by its own light on the way up: some 200 K over the length of a flame
        // (unverified).
        burning((2.2 * rich).max(rest), soot, peak - 200.0 * up)
    };
    let volumes_box = (
        v(-11.5, -0.4, -2.6 - lean * long),
        v(11.5, 1.75 * long, 3.2),
    );
    let mut volumes = show(cx, volumes_box, 400, (0.0, 0.0), gas)?;
    // Smoke: a hundredth and a half of the burnt grass becomes smoke (unverified) that takes out
    // 4.4 m²/g. It rises with the plume of a line fire, `u = 2.0 (g Q/(ρ cp T))^(1/3)`-like and as fast at
    // every height, and widens by a quarter of its height.
    let draught = 2.0 * (9.81 * 0.7 * power * 1e3 / (1.2 * 1005.0 * 293.0)).cbrt();
    let shade = power / 18e3 * 0.015 * 1e3 * crate::air::PALE.0 / draught;
    let smoke = |p: V| {
        let y = p.y - 0.5 * long;
        if y < 0.0 {
            return 0.0;
        }
        let wide = 0.7 + 0.25 * y;
        let size = 1.0 + 0.35 * y;
        let q = v(p.x, 0.7 * (p.y - draught * t), p.z) * (1.0 / size.min(3.2));
        let d = (p.z + lean * 1.3 * y - front(seed, p.x) - 0.3
            + 0.9 * wide * churn.at(q * 0.6 + v(3.0, 1.0, 7.0), 3))
            / wide;
        let lump =
            (0.55 + 1.3 * churn.at(q, 6) + 0.5 * churn.at(v(p.x * 0.12, 0.1 * t, 9.0), 2)).max(0.0);
        shade / (wide * 2.5) * (-0.5 * d * d).exp() * lump * (y / 0.8).min(1.0)
    };
    volumes.push(stretched(
        (v(-14.0, 0.3, -18.0), v(14.0, 13.0, 4.0)),
        [130, 80, 100],
        smoke,
        flat(1.0 - crate::air::PALE.1),
        flat(crate::air::PALE.1),
        phases::hg(0.5)?,
    )?);
    let mut primitives = wood(cx, 17.0, 3.4)?;
    let high = 0.62;
    let tufts = straw(&rng, high, 5)?;
    // Dry grass ahead of the front, and a few clumps that the fire has gone around.
    let ahead = sown(&rng, 1, (45_000, 8), |u| {
        let (x, w) = (34.0 * (u[0] - 0.5), u[1].powf(1.5) * 17.0);
        Some((x, front(seed, x) + 0.25 - w, 0.8 + 0.5 * u[2]))
    });
    let left = sown(&rng, 2, (16_000, 8), |u| {
        let (x, z) = (20.0 * (u[0] - 0.5), 0.8 + 13.0 * u[1]);
        let clump = noise(seed + 21, v(x * 0.55, z * 0.55, 0.0), 3);
        (clump > 0.16 && z > front(seed, x) + deep).then_some((x, z, 0.6 + 0.8 * u[2]))
    });
    primitives.push(herd(tufts.clone(), ahead, dry(151)?));
    primitives.push(herd(
        tufts,
        left,
        leaf(
            &[[0.05, 0.035, 0.02], [0.22, 0.16, 0.08], [0.36, 0.27, 0.14]],
            152,
        )?,
    ));
    // Black stubble and ash.
    let stubble = sown(&rng, 3, (40_000, 8), |u| {
        let (x, w) = (17.0 * (u[0] - 0.5), 15.0 * u[1].powf(0.8));
        Some((x, front(seed, x) + 0.3 + w, 0.35 + 0.35 * u[2]))
    });
    primitives.push(herd(
        straw(&Rng::new(seed, 0x91_24), 0.16, 0)?,
        stubble,
        leaf(
            &[
                [0.012, 0.011, 0.010],
                [0.035, 0.032, 0.030],
                [0.16, 0.155, 0.15],
            ],
            153,
        )?,
    ));
    // What still glows cools with the time since the front went by: half of it is out after 20 s
    // (unverified).
    let coals: Vec<(V, f64)> = (0..26_000u32)
        .filter_map(|i| {
            let u = |k: u32| rng.uniform_f64(i, 5, k);
            let x = 14.0 * (u(0) - 0.5);
            let back = 11.0 * u(1);
            let age = back / speed;
            let place = noise(seed + 31, v(x * 0.9, back * 0.9, 0.0), 3);
            let keeps = 0.5f64.powf(age / 20.0) * (0.35 + 1.6 * place).max(0.0);
            let z = front(seed, x) + back;
            (u(2) < keeps).then(|| {
                (
                    v(x, lie(x, z) + 0.012, z),
                    960.0 + 380.0 * u(3) * u(4).sqrt(),
                )
            })
        })
        .collect();
    primitives.extend(embers(cx, &rng, &coals)?);
    Ok(Parts {
        primitives,
        volumes,
        ..Parts::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Byram's length against his other form: 1 MW/m gives flames of about 1.9 m, and the ground carries
    /// `I = H w R`. Andrews & Rothermel's table: 4 ft at 100 Btu/(ft s) = 346 kW/m, 8 ft at 500 (1730).
    #[test]
    fn flames_are_as_long_as_measured() {
        assert!(
            (byram(346.0) / 1.219 - 1.0).abs() < 0.08,
            "{}",
            byram(346.0)
        );
        assert!(
            (byram(1730.0) / 2.438 - 1.0).abs() < 0.08,
            "{}",
            byram(1730.0)
        );
    }

    /// Gas that starts from rest and is as light as gas of 1100 K would rise at `√(2 g y ΔT/T)`; the drag of
    /// the air that is drawn in leaves some of that speed.
    #[test]
    fn gas_rises_slower_than_without_drag() {
        for y in [0.2, 1.0, 3.0] {
            let free = (2.0f64 * 9.81 * y * (1100.0 - 293.0) / 293.0).sqrt();
            let share = updraught(y) / free;
            assert!((0.7..1.0).contains(&share), "{share}");
        }
    }

    /// The ground of the scene is the one that the entry `woods` builds.
    #[test]
    fn grass_stands_on_the_ground() {
        let cx = Cx::new(crate::library::params(), &[], &[], 0.0).expect("cx");
        let land = &wood(&cx, 17.0, 6.0).expect("woods")[0];
        for (x, z) in [(3.0, 5.0), (-7.0, 2.0), (9.0, -6.0)] {
            let ray = echo_light::geometry::Ray::new(v(x, 5.0, z), v(0.0, -1.0, 0.0));
            let hit = land.shape.intersect(&ray).expect("ground");
            assert!((5.0 - hit.t - lie(x, z)).abs() < 0.05, "{}", hit.t);
        }
    }
}
