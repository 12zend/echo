//! Falling rocks, volcanoes, geysers and ice.
//!
//! Terms: PH-17-002, PH-17-022, PH-17-041, PH-17-043

use std::f64::consts::PI;

use echo_core::rng::Rng;

use super::air::Jet;
use super::kit::{Swarm, Track, hump, jolt, mean_square};
use super::water::heard;
use super::{RATE, Voice};
use crate::Cx;
use crate::shapes::v;
use crate::terrain::{ice, slopes, volcano};

/// Density of rock, kg/m³, and the pressure at which it crushes, Pa (limestone; representative, unverified).
const ROCK: (f64, f64) = (2650.0, 1.0e8);

/// Track that begins up to `lead` seconds before the scene, but not before the entry: far away that sound arrives
/// now.
pub(super) fn early(cx: &Cx, seconds: f64, lead: f64) -> Track {
    let from = ((cx.time - lead).max(0.0).min(cx.time) * RATE).floor() / RATE;
    Track {
        from,
        p: vec![0.0; ((cx.time + seconds - from) * RATE).round().max(1.0) as usize],
    }
}

/// Voice of such a track; the path has times since the start of the entry.
pub(super) fn told(cx: &Cx, track: Track, path: Vec<(f64, crate::shapes::V)>) -> Voice {
    Voice {
        path: path.into_iter().map(|(t, p)| (t - cx.time, p)).collect(),
        start: track.from - cx.time,
        pressure: track.p.into_iter().map(|p| p as f32).collect(),
    }
}

/// How long a rock of the radius `r` is stopped by ground of broken rock. The corners crush at an even pressure, so
/// that the force grows with the dent like a spring `2π r' σ`; the corner has a third of the radius
/// (order of magnitude, unverified). Half a swing of that spring.
fn crushing(r: f64) -> f64 {
    let mass = ROCK.0 * 4.0 / 3.0 * PI * r.powi(3);
    PI * (mass / (2.0 * PI * r / 3.0 * ROCK.1)).sqrt()
}

/// Every bounce of every rock of the picture is a thud, and splinters clatter after it.
pub(super) fn rockfall(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let angle = cx.get("slope").to_radians();
    let end = slopes::FALLS / angle.sin();
    let mut voices = Vec::new();
    for i in 0..cx.count("count") as u32 {
        let mut track = early(cx, seconds, 2.0);
        let Some(rock) = slopes::loose(cx, i, track.until())? else {
            continue;
        };
        let begin = track.until() - rock.since;
        let rng = Rng::new(cx.count("seed") as u64, 0x20D0 + i);
        let mut path = Vec::new();
        for (n, ((t, way), blow)) in rock.path.hits.iter().zip(&rock.path.blows).enumerate() {
            let at = begin + t;
            let (s, c) = angle.sin_cos();
            let q = way.min(end);
            path.push((
                at,
                v(
                    (q - end) * c + (way - q),
                    slopes::FALLS - q * s + rock.r,
                    rock.z,
                ),
            ));
            if *blow <= 0.0 {
                continue;
            }
            jolt(&mut track, at, rock.r, *blow, crushing(rock.r));
            // Splinters as in the picture, 14 to a rock, 3 to 15 cm: each strikes the scree some times.
            for k in 0..14u32 {
                let u = |j| rng.uniform_f64(n as u32, k, j);
                let r = 0.5 * (0.03 + 0.12 * u(0) * u(0));
                let mut fast = blow * (0.2 + 0.6 * u(1));
                let mut at = at + 0.3 * u(2) * fast / g;
                for hop in 0..4 {
                    jolt(&mut track, at, r, fast, crushing(r));
                    fast *= 0.2 + 0.4 * u(3 + hop);
                    at += 2.0 * fast / g;
                }
            }
        }
        if path.is_empty() {
            continue;
        }
        voices.push(told(cx, track, path));
    }
    Ok(voices)
}

/// Gas and ash shoot out of the vent as a jet, faster than sound in air. The vent is so wide that most of the sound is too
/// low to hear; heard is the upper end.
pub(super) fn eruption(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let (jet, d) = plume(cx)?;
    let rng = Rng::new(cx.count("seed") as u64, 0xE4B7);
    // The mouth of the crater, 2300 m high less its bowl.
    let foot = 2000.0;
    Ok([(1.5, 0.25, 3.0), (6.0, 0.5, 1.0), (14.0, 0.25, 0.4)]
        .into_iter()
        .enumerate()
        .map(|(i, (x, share, high))| {
            // Sixty seconds are 20 km.
            let mut track = early(cx, seconds, 60.0);
            let part = hump(mean_square(share * jet.watts), high * jet.peak, 2.0, 1.8);
            let turn = 2.0 * PI * rng.uniform_f64(i as u32, 0, 0);
            // It comes in bursts; how strong they are is made up.
            track.rush(&rng.with_stream(0xE4C0 + i as u32), |t, f| {
                part(f)
                    * (t / 2.0).clamp(0.0, 1.0)
                    * (1.0 + 0.5 * (2.0 * PI * 0.23 * t + turn).sin())
            });
            told(cx, track, vec![(0.0, v(0.0, foot + x * d, 0.0))])
        })
        .collect())
}

/// Jet of the eruption, and its width (m).
fn plume(cx: &Cx) -> Result<(Jet, f64), String> {
    let (speed, _) =
        volcano::blast(0.01 * cx.get("water")).ok_or("水の少ないマグマは泡で砕けない")?;
    // As in the picture the mixture is as dense as air.
    let d = 2.0 * volcano::vent(1e6 * cx.get("rate"), 1.0, speed);
    Ok((Jet::new(speed, d, 1.0), d))
}

/// Steam and water roar out of the mouth, and the water falls back around it.
pub(super) fn geyser(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let mouth = cx.get("mouth");
    let mut roar = early(cx, seconds, 2.0);
    let (from, until) = (roar.from, roar.until());
    // The jet every tenth of a second, on the clock of the entry.
    let first = ((from - 8.0) * 10.0).floor() as i64;
    let last = (until * 10.0).ceil() as i64 + 1;
    let course = (first..=last)
        .map(|k| volcano::play(cx, (k as f64 / 10.0).max(0.0)))
        .collect::<Result<Vec<_>, _>>()?;
    let at = |t: f64| {
        let q = (t * 10.0 - first as f64).clamp(0.0, (course.len() - 1) as f64);
        &course[q as usize]
    };
    let rng = Rng::new(cx.count("seed") as u64, 0x6E20);
    let begun = |t: f64| (t / 2.5).clamp(0.0, 1.0);
    let jets: Vec<Jet> = course
        .iter()
        .map(|p| Jet::new(p.now.max(0.1), mouth, p.density))
        .collect();
    // One spectrum of the full jet; as it sinks its power goes as Lighthill's law has it.
    let full = Jet::new(course[0].speed, mouth, course[0].density);
    let hiss = hump(1.0, full.peak, 2.0, 1.8);
    roar.rush(&rng, |t, f| {
        let q = (t * 10.0 - first as f64).clamp(0.0, (jets.len() - 1) as f64) as usize;
        begun(t) * mean_square(jets[q].watts) * hiss(f)
    });
    let mut voices = vec![told(cx, roar, vec![(0.0, v(0.0, 1.5, 0.0))])];
    // Water that leaves with the steam: all but the tenth that boils, back after the flight up and down.
    let flow = |p: &volcano::Play| 0.9 * PI * 0.25 * mouth * mouth * p.now * p.density / 960.0;
    let most = flow(&course[0]).max(1e-9);
    let full = course.iter().fold(0.1f64, |a, p| a.max(p.high));
    // As for the fountain: air `0.1 √h` of the water in a layer of 5 cm (orders of magnitude, unverified).
    let air = 0.1 * full.sqrt() * most * heard(0.05);
    let n = 6u32;
    for k in 0..n {
        let mut track = early(cx, seconds, 2.0);
        Swarm::new((1.5e-4, 5e-3), air / f64::from(n), 1.0).add(
            &mut track,
            &rng.with_stream(0x6E21 + k),
            |t| {
                if t <= 0.0 {
                    return 0.0;
                }
                let away = 2.0 * (2.0 * at(t).high / g).sqrt();
                let p = at(t - away);
                if t < away || p.now <= 0.0 {
                    return 0.0;
                }
                begun(t - away) * (p.high / full).sqrt().min(1.0) * flow(p) / most
            },
        )?;
        let a = 2.0 * PI * f64::from(k) / f64::from(n);
        let r = 0.5 * mouth + 0.12 * full;
        voices.push(told(
            cx,
            track,
            vec![(0.0, v(r * a.cos(), 0.3, r * a.sin()))],
        ));
    }
    Ok(voices)
}

/// Air (m³/s) that a wave of the height `high` beats into the water on a metre of its crest, as far as it is heard:
/// the law of the breaking wave.
pub(super) fn beaten(high: f64, g: f64) -> f64 {
    if high <= 0.0 {
        return 0.0;
    }
    0.1 * high * high / (2.5 * (high / g).sqrt()) * heard(0.25 * high)
}

/// The block turns over and its sides beat the sea into foam.
pub(super) fn ice_calving(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let tall = cx.get("thick");
    let wide = cx.get("ratio") * tall;
    let step = 0.25;
    let (from, until) = {
        let t = early(cx, 0.0, 8.0);
        (t.from, cx.time + seconds)
    };
    let first = (from / step).floor() as i64;
    let last = (until / step).ceil() as i64 + 1;
    // Height of the wave at the sides: twice the 0.1 u²/g of the picture. The block starts to lean by 0.07.
    let course: Vec<f64> = (first..=last)
        .map(|k| {
            let now = ice::roll(wide, tall, 0.07, k as f64 * step, g);
            0.20 * ice::heaving(&now, tall).powi(2) / g
        })
        .collect();
    let height = |t: f64| {
        let q = (t / step - first as f64).clamp(0.0, (course.len() - 1) as f64 - 1e-9);
        let i = q as usize;
        course[i] + (course[(i + 1).min(course.len() - 1)] - course[i]) * q.fract()
    };
    let long = 1.15 * tall;
    // The highest wave that this block can make: its corners fall by no more than its height above water.
    let top = 0.20 * 20.0 * 20.0 / g;
    let n = 3u32;
    let rng = Rng::new(cx.count("seed") as u64, 0xCA20);
    let mut voices = Vec::new();
    for side in [0.0, 1.0] {
        for k in 0..n {
            let mut track = early(cx, seconds, 8.0);
            let key = rng.with_stream(0xCA21 + k + if side > 0.0 { n } else { 0 });
            let most = beaten(top, g) * long / f64::from(n);
            Swarm::new((1e-4, 0.06), most, 1.0)
                .singly(300.0)
                .add(&mut track, &key, |t| beaten(height(t), g) / beaten(top, g))?;
            let x = long * ((f64::from(k) + 0.5) / f64::from(n) - 0.5) - 0.05 * tall;
            voices.push(told(
                cx,
                track,
                vec![(0.0, v(x, 0.5, 3.0 + side * wide.max(tall)))],
            ));
        }
    }
    Ok(voices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sounds::check::*;

    fn cx_of(id: &str, given: &[(String, f64)], time: f64) -> Cx<'static> {
        let e = crate::find(id).unwrap();
        Cx::new(crate::library::params(), e.inputs, given, time).unwrap()
    }

    /// The first thud comes when a rock that is let go has fallen to the slope, `√(2h / g cos α)`; crushed rock
    /// stops a sphere within the time of a spring of the same stiffness.
    #[test]
    fn rocks_thud_where_they_land() {
        let cx = cx_of("rockfall", &[], 0.0);
        let mut first = f64::MAX;
        for i in 0..9 {
            let r = slopes::loose(&cx, i, 7.0).unwrap().unwrap();
            let u = Rng::new(1, 0x20CF).uniform_f64(i, 3, 3);
            let fall = (2.0 * (6.0 + 14.0 * u) / (9.80665 * 37f64.to_radians().cos())).sqrt();
            assert!((r.path.hits[0].0 - fall).abs() < 0.01, "{i}");
            // The blow: the speed of the fall and what is thrown back, within the unevenness of the face.
            let down = 9.80665 * 37f64.to_radians().cos() * fall;
            assert!(r.path.blows[0] > 1.0 * down * 0.8 && r.path.blows[0] < 1.8 * down);
            first = first.min(7.0 - r.since + fall);
        }
        let p = heard_from("rockfall", &[], 0.0, 4.0);
        let at = p.iter().position(|x| x.abs() > 1e-6).unwrap() as f64 / RATE;
        assert!((at - first).abs() < 2e-3, "{at} {first}");
        // Twice as large, twice as slow.
        assert!((crushing(1.0) / crushing(0.5) - 2.0).abs() < 1e-9);
    }

    /// Jets of volcanoes sound below 20 Hz for the most part (Matoza et al. 2009, *Geophys. Res. Lett.* 36), and
    /// four times the rate is twice the width and an octave lower.
    #[test]
    fn a_volcano_roars_too_low_to_hear() {
        let (jet, d) = plume(&cx_of("eruption", &[], 0.0)).unwrap();
        assert!((0.1..20.0).contains(&jet.peak), "{}", jet.peak);
        let (big, wide) = plume(&cx_of("eruption", &[("rate".into(), 4.0)], 0.0)).unwrap();
        assert!((wide / d - 2.0).abs() < 1e-9 && (jet.peak / big.peak - 2.0).abs() < 1e-9);
        let p = heard_from("eruption", &[], 60.0, 1.0);
        assert!(band(&p, 20.0, 60.0) > band(&p, 60.0, 180.0));
    }

    /// The store of hot water is used up after its mass over the flow; then it is still.
    #[test]
    fn the_geyser_ends_with_its_water() {
        let p = volcano::play(&cx_of("geyser", &[], 0.0), 0.0).unwrap();
        let last = 40e3 / (PI * 0.36 * p.speed * p.density);
        let l = |t: f64| {
            let e = crate::find("geyser").unwrap();
            let list = e.listen(crate::library::params(), &[], t, 1.0).unwrap();
            level(&carried(&list, v(60.0, 1.7, 0.0), 1.0)[(0.3 * RATE) as usize..])
        };
        assert!(l(8.0) > 60.0, "{}", l(8.0));
        assert!(l(last + 15.0) < l(8.0) - 60.0, "{last}");
    }

    /// Blocks wider than about 0.7 of their height float upright (Weeks & Mellor 1978 have such a limit; from the
    /// moment of the water line for these densities, `√(6 s (1−s))` with `s` the ratio of the densities): they
    /// make no foam. Narrow ones turn over and do.
    #[test]
    fn only_narrow_blocks_turn_over() {
        let s: f64 = 917.0 / 1025.0;
        let limit = (6.0 * s * (1.0 - s)).sqrt();
        let l = |ratio: f64| {
            let e = crate::find("ice_calving").unwrap();
            let given = [("ratio".to_string(), ratio)];
            (1..=8)
                .map(|k| {
                    let t = 10.0 * f64::from(k);
                    let list = e.listen(crate::library::params(), &given, t, 0.5).unwrap();
                    level(&carried(&list, v(0.0, 80.0, 1500.0), 0.5))
                })
                .fold(f64::MIN, f64::max)
        };
        let (wide, narrow) = (l(limit + 0.25), l(0.35));
        assert!(narrow > wide + 15.0, "{narrow} {wide}");
    }
}
