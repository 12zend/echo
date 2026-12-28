//! Steep fronts of water: a high wave at sea, a wave that comes ashore, water let go in a tank.
//!
//! Terms: PH-17-022

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::Time;
use echo_hydro::shallow_water::solver::ShallowWater2D;

use super::Voice;
use super::earth::{beaten, early, told};
use super::ground::swallowed;
use super::kit::{Swarm, Track, text};
use super::water::heard;
use crate::Cx;
use crate::shapes::{V, v};
use crate::terrain::coast;

/// Crests of the swell spill where they are steep enough, as in the picture; the highest one most of all.
pub(super) fn rogue_wave(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let seed = cx.count("seed") as u64;
    let omega = 2.0 * PI / cx.get("period");
    let k = omega * omega / g;
    let a = 0.5 * cx.get("swell");
    let rng = Rng::new(seed, 0x4060);
    let (n, long) = (10u32, 60.0);
    // Three times the swell is the most that the solution holds.
    let top = beaten(6.0 * a, g);
    let mut voices = Vec::new();
    for i in 0..n {
        let z = (f64::from(i) + 0.5 - 0.5 * f64::from(n)) * long;
        for crest in -3i32..=3 {
            let place = |t: f64| {
                (omega * (t - 12.0) + 2.0 * PI * f64::from(crest)) / k - coast::bend(seed, z)
            };
            let share = |t: f64| {
                let (up, _, size) = coast::swell(seed, (a, k, omega), t - 12.0, place(t), z);
                // Height from trough to crest.
                coast::spilling(k, up, size) * beaten(2.0 * size, g) / top
            };
            let mut track = early(cx, seconds, 6.0);
            let (from, until) = (track.from, track.until());
            let steps = ((until - from) * 10.0) as u32 + 1;
            if (0..=steps).all(|q| share(from + f64::from(q) / 10.0) <= 0.0) {
                continue;
            }
            Swarm::new((1e-4, 0.06), top * long, 1.0)
                .singly(300.0)
                .add(
                    &mut track,
                    &rng.with_stream(0x4061 + i * 7 + (crest + 3) as u32),
                    share,
                )?;
            let path = [from, until].map(|t| (t, v(place(t), 2.0 * a, z)));
            voices.push(told(cx, track, path.into()));
        }
    }
    if voices.is_empty() {
        // Nothing breaks: still.
        voices.push(Track::new(cx, seconds).voice(v(0.0, 0.0, 0.0)));
    }
    Ok(voices)
}

/// Front on one line of cells: how far along (cells), depth ahead and behind, m.
#[derive(Debug, Clone, Copy)]
struct Front {
    at: f64,
    ahead: f64,
    behind: f64,
}

impl Front {
    /// `Fr = √(y (y + 1) / 2)` with the ratio `y` of the depths (Bélanger).
    fn froude(&self) -> f64 {
        let y = self.behind / self.ahead;
        (0.5 * y * (y + 1.0)).sqrt()
    }

    /// Air that a metre of it swallows, m³/s. The law was measured for Froude numbers up to about 9.
    fn air(&self, g: f64) -> f64 {
        let fr = self.froude();
        swallowed(fr.min(9.0)) * fr * (g * self.ahead).sqrt() * self.ahead
    }

    /// The part of it that is heard; as for the bore the cloud is a quarter of the step deep.
    fn loud(&self, g: f64) -> f64 {
        self.air(g) * heard(0.25 * (self.behind - self.ahead))
    }
}

/// Front, if there is one, of each time on each line.
type Course = Vec<Vec<Option<Front>>>;

/// Steepest step down of the surface on a line of `n` cells `(depth, bed)`, over three cells. None where the water
/// ahead is not `least` deep, or the step less than a fifth of that depth.
fn front(n: usize, cell: impl Fn(usize) -> (f64, f64), least: f64) -> Option<Front> {
    let mut best: Option<(f64, Front)> = None;
    for k in 0..n.saturating_sub(3) {
        let ((d, b), (e, c)) = (cell(k), cell(k + 3));
        let drop = d + b - e - c;
        if e < least || d < least || drop < 0.2 * e || best.is_some_and(|x| x.0 >= drop) {
            continue;
        }
        let at = k as f64 + 2.0;
        best = Some((
            drop,
            Front {
                at,
                ahead: e,
                behind: e + drop,
            },
        ));
    }
    best.map(|x| x.1)
}

/// Fronts on `lines` lines at the times `0, every, …` until `until`; `line(flow, l, k)` is the cell `k` of a line.
fn course(
    flow: &mut ShallowWater2D,
    (every, until): (f64, f64),
    (lines, n): (usize, usize),
    least: f64,
    line: impl Fn(&ShallowWater2D, usize, usize) -> (f64, f64),
) -> Result<Course, String> {
    let mut out = vec![Vec::new(); lines];
    for i in 0..=(until / every).ceil() as usize {
        if i > 0 {
            flow.advance(Time::new(every)).map_err(text)?;
        }
        for (l, list) in out.iter_mut().enumerate() {
            list.push(front(n, |k| line(flow, l, k), least));
        }
    }
    Ok(out)
}

/// Voice of one front, `long` m wide. `most` and `high` are bounds of what it swallows and of its height; they must
/// not hang on how long one listens. After the end of the list the last value holds.
fn roller(
    cx: &Cx,
    mut track: Track,
    rng: &Rng,
    list: &[Option<Front>],
    (every, long, g): (f64, f64, f64),
    (most, high): (f64, f64),
    place: impl Fn(f64) -> V,
) -> Result<Option<Voice>, String> {
    let loud = |f: &Option<Front>| f.map_or(0.0, |f| f.loud(g));
    if most <= 0.0 || list.iter().all(|f| loud(f) <= 0.0) {
        return Ok(None);
    }
    Swarm::new((1e-4, (0.02 * high).clamp(2e-4, 0.06)), most * long, 1.0)
        .singly(300.0)
        .add(&mut track, rng, |t| {
            let q = (t / every).max(0.0);
            let i = (q as usize).min(list.len() - 1);
            let j = (i + 1).min(list.len() - 1);
            let now = loud(&list[i]) + (loud(&list[j]) - loud(&list[i])) * q.fract();
            (now / most).min(1.0)
        })?;
    // Mean places over ten steps, so that the cells do not show as jerks.
    let path: Vec<(f64, V)> = list
        .chunks(10)
        .enumerate()
        .filter_map(|(i, c)| {
            let (mut n, mut at, mut time) = (0.0, 0.0, 0.0);
            for (j, f) in c.iter().enumerate() {
                if let Some(f) = f {
                    n += 1.0;
                    at += f.at;
                    time += (i * 10 + j) as f64 * every;
                }
            }
            (n > 0.0).then(|| (time / n, place(at / n)))
        })
        .collect();
    Ok(Some(told(cx, track, path)))
}

/// Fronts of the wave in the bay, in 17 strips of 40 m, twice a second until `until`.
fn ashore(cx: &Cx, until: f64) -> Result<(coast::Bay, Course), String> {
    let mut bay = coast::bay(cx)?;
    let n = bay.flow.grid().ny();
    let list = course(&mut bay.flow, (0.5, until), (17, n), 0.3, |f, l, k| {
        let i = 10 * l + 5;
        (f.depth_at(i, k).value(), f.bed_at(i, k).value())
    })?;
    Ok((bay, list))
}

/// The front of the wave takes in air like a jump of the same strength, wherever the calculation of the picture
/// has it.
pub(super) fn tsunami(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let (bay, lines) = ashore(cx, cx.time + seconds + 0.5)?;
    // Bound: a wave half as high again as at the edge of the picture, over water of any depth of the bay.
    let high = 1.5 * bay.high;
    let most = (0..=40)
        .map(|i| {
            let ahead = 0.3 * (14.0f64 / 0.3).powf(f64::from(i) / 40.0);
            Front {
                at: 0.0,
                ahead,
                behind: ahead + high,
            }
            .loud(g)
        })
        .fold(0.0, f64::max);
    let rng = Rng::new(cx.count("seed") as u64, 0x7541);
    let mut voices = Vec::new();
    for (l, list) in lines.iter().enumerate() {
        let x = bay.x0 + (10.0 * l as f64 + 5.5) * bay.h;
        let key = rng.with_stream(0x7542 + l as u32);
        let place = |at: f64| v(x, 1.0, bay.z0 + (at + 0.5) * bay.h);
        let track = early(cx, seconds, 3.0);
        voices.extend(roller(
            cx,
            track,
            &key,
            list,
            (0.5, 40.0, g),
            (most, high),
            place,
        )?);
    }
    if voices.is_empty() {
        voices.push(Track::new(cx, seconds).voice(v(0.0, 0.0, 0.0)));
    }
    Ok(voices)
}

/// Fronts in the tank, in ten strips of 0.1 m, every hundredth of a second until the front has left it.
fn let_go(cx: &Cx) -> Result<Course, String> {
    let mut flow = crate::water::released(cx)?;
    let n = crate::water::TANK.0;
    // One second for 0.2 m of water; times go with the root of the depth.
    let until = (0.2 / cx.get("depth")).sqrt();
    let mut list = course(&mut flow, (0.01, until), (10, n), 5e-4, |f, l, k| {
        let j = 10 * l + 5;
        (f.depth_at(k, j).value(), f.bed_at(k, j).value())
    })?;
    // Then it is still.
    for line in &mut list {
        line.push(None);
    }
    Ok(list)
}

/// The front in the tank foams like a jump.
pub(super) fn dam_break(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let lines = let_go(cx)?;
    let h = crate::water::TANK.2;
    // The whole course is known, so the largest values are bounds.
    let all = || lines.iter().flatten().flatten();
    let most = all().map(|f| f.loud(g)).fold(0.0, f64::max);
    let high = all().map(|f| f.behind - f.ahead).fold(0.0, f64::max);
    let mut voices = Vec::new();
    for (l, list) in lines.iter().enumerate() {
        let z = 0.45 - 0.1 * l as f64;
        let track = Track::new(cx, seconds);
        let place = |at: f64| v((at + 0.5) * h - 1.0, 0.05, z);
        let key = Rng::new(0, 0xDA3B + l as u32);
        voices.extend(roller(
            cx,
            track,
            &key,
            list,
            (0.01, 0.1, g),
            (most, high),
            place,
        )?);
    }
    if voices.is_empty() {
        voices.push(Track::new(cx, seconds).voice(v(0.0, 0.0, 0.0)));
    }
    Ok(voices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sounds::RATE;
    use crate::sounds::check::*;

    fn cx_of(id: &str, given: &[(String, f64)]) -> Cx<'static> {
        let e = crate::find(id).unwrap();
        Cx::new(crate::library::params(), e.inputs, given, 0.0).unwrap()
    }

    /// Peregrine's solution is three times the swell, at the origin at 12 s; low swell does not break.
    #[test]
    fn the_highest_crest_breaks_loudest() {
        let g = 9.80665;
        let w = 2.0 * PI / 12.0;
        let (k, a) = (w * w / g, 3.5);
        let (up, _, size) = coast::swell(1, (a, k, w), 0.0, -coast::bend(1, 0.0), 0.0);
        assert!((up / a - 3.0).abs() < 1e-9 && (size / a - 3.0).abs() < 1e-9);
        let l = |t: f64, swell: f64| {
            let e = crate::find("rogue_wave").unwrap();
            let given = [("swell".to_string(), swell)];
            let list = e.listen(crate::library::params(), &given, t, 1.0).unwrap();
            let p = carried(&list, v(0.0, 10.0, 60.0), 1.0);
            level(&p[(0.3 * RATE) as usize..])
        };
        let peak = l(12.0, 7.0);
        assert!(peak > l(3.0, 7.0) + 6.0 && peak > l(21.0, 7.0) + 6.0);
        assert!(l(12.0, 1.0) < 0.0);
    }

    /// A front runs into still water of the depth `d` with `√(g h (h + d) / 2d)` (mass and momentum).
    fn speed(g: f64, f: &Front) -> f64 {
        f.froude() * (g * f.ahead).sqrt()
    }

    #[test]
    fn the_front_in_the_tank_runs_as_stoker_has_it() {
        let g = 9.80665;
        let list = &let_go(&cx_of("dam_break", &[])).unwrap()[0];
        // Stoker's bore for 0.2 m over 5 mm: solve for the depth behind the front.
        let (h0, d): (f64, f64) = (0.2, 0.005);
        let (mut lo, mut hi) = (d, h0);
        for _ in 0..60 {
            let h = 0.5 * (lo + hi);
            let s = (0.5 * g * h * (h + d) / d).sqrt();
            // Speed behind the front, from the front and from the wave that runs back.
            if s * (1.0 - d / h) < 2.0 * ((g * h0).sqrt() - (g * h).sqrt()) {
                lo = h;
            } else {
                hi = h;
            }
        }
        let s = (0.5 * g * lo * (lo + d) / d).sqrt();
        let (a, b) = (list[10].unwrap(), list[40].unwrap());
        let seen = (b.at - a.at) * 0.01 / 0.30;
        // The bed holds it back a little.
        assert!((0.75..1.05).contains(&(seen / s)), "{seen} {s}");
    }

    #[test]
    fn the_wave_comes_in_as_a_bore() {
        let g = 9.80665;
        let (bay, lines) = ashore(&cx_of("tsunami", &[]), 11.0).unwrap();
        let list = &lines[8];
        let (a, b) = (list[8].unwrap(), list[20].unwrap());
        let seen = (b.at - a.at) * bay.h / 6.0;
        let own = 0.5 * (speed(g, &a) + speed(g, &b));
        assert!((0.75..1.3).contains(&(seen / own)), "{seen} {own}");
        assert!(
            list.iter()
                .flatten()
                .all(|f| f.behind - f.ahead < 1.5 * bay.high)
        );
    }

    /// Mass and momentum of a jump: with these depths what flows in at `Fr` flows out with the same thrust.
    #[test]
    fn a_front_keeps_mass_and_momentum() {
        let g = 9.80665;
        let f = Front {
            at: 0.0,
            ahead: 0.5,
            behind: 1.7,
        };
        let q = f.froude() * (g * f.ahead).sqrt() * f.ahead;
        let thrust = |h: f64| q * q / h + 0.5 * g * h * h;
        assert!((thrust(0.5) / thrust(1.7) - 1.0).abs() < 1e-12);
    }
}
