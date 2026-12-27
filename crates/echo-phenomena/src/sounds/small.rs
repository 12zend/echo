//! Small things: a glass that cracks, beads in a hopper, a ball on a table, bubbles that burst.
//!
//! Terms: PH-17-002, PH-17-022, PH-17-023, PH-17-043

use std::f64::consts::PI;

use echo_core::rng::Rng;

use super::impacts::touch;
use super::kit::{Body, Track, jolt};
use super::{AIR, Voice};
use crate::Cx;
use crate::breakage::{glass, grains};
use crate::kitchen::mixing;
use crate::mechanics::flight;
use crate::shapes::v;

/// The bottom of the tumbler cracks when its stress beats its strength; the energy that is let go rings in it.
pub(super) fn thermal_shock(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let mut track = Track::new(cx, seconds);
    let shock = glass::shocked(cx)?;
    if let Some(when) = shock.when {
        let h = 1e-3 * cx.get("base");
        let rng = Rng::new(cx.count("seed") as u64, 0x7E50);
        let (e, nu, rho): (f64, f64, f64) = (70e9, 0.23, 2500.0);
        let (r, count) = (0.034, glass::cracks(shock.most, shock.limit));
        // Water inside and the wall round it hold it: 2 % per radian (order of magnitude, unverified).
        let off = std::array::from_fn(|k| rng.uniform_f64(0, 0, k as u32));
        let bottom = Body::shard(r * PI.sqrt(), h, rho, e, 0.02, off);
        // Stretched both ways: σ²(1−ν)/E, about a third of the thickness deep. 0.3 % of it rings, as for the
        // pane (orders of magnitude, unverified).
        let stored = shock.limit.powi(2) * (1.0 - nu) / e * PI * r * r * h / 3.0;
        for i in 0..count as u32 {
            // The picture has all the cracks at once; they run at about 1500 m/s, one after the other.
            let at = when + 1e-3 * f64::from(i.min(1)) * rng.uniform_f64(i, 1, 0);
            let push = (0.003 * stored * bottom.mass).sqrt();
            bottom.struck(&mut track, at, push, 2e-5);
        }
    }
    Ok(vec![track.voice(v(0.0, 0.004, 0.0))])
}

/// Blow of a bead of the hopper.
struct Blow {
    at: f64,
    bead: usize,
    /// Speed of the two towards each other, m/s.
    fast: f64,
    /// Against a wall, not another bead.
    wall: bool,
    place: [f64; 2],
}

/// New contacts in the calculation of the picture between two times, from 2 cm/s on.
fn blows(cx: &Cx, from: f64, until: f64) -> Result<(grains::Flat, Vec<Blow>), String> {
    let mut s = grains::running(cx, from)?;
    let first = (from / grains::Flat::DT).round();
    let mut out = Vec::new();
    let n = s.p.len();
    for k in 0..((until - from) / grains::Flat::DT).ceil() as usize {
        let old = s.slip.clone();
        let u = s.u.clone();
        s.step();
        for i in 0..n {
            for &(j, _) in &s.slip[i] {
                if old[i].iter().any(|q| q.0 == j) {
                    continue;
                }
                let j = j as usize;
                let fast = if j < n {
                    let d = [s.p[i][0] - s.p[j][0], s.p[i][1] - s.p[j][1]];
                    let l = d[0].hypot(d[1]).max(1e-12);
                    -((u[i][0] - u[j][0]) * d[0] + (u[i][1] - u[j][1]) * d[1]) / l
                } else {
                    // What the wall takes from it shows as the change of its speed towards the wall; the first
                    // step only has a part of it, so the whole speed is taken.
                    u[i][0].hypot(u[i][1])
                };
                if fast > 0.02 {
                    out.push(Blow {
                        at: (first + k as f64) * grains::Flat::DT,
                        bead: i,
                        fast,
                        wall: j >= n,
                        place: s.p[i],
                    });
                }
            }
        }
    }
    Ok((s, out))
}

/// Every new contact of the beads of the picture ticks.
pub(super) fn hopper_arch(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let mut high = Track::new(cx, seconds);
    let mut low = Track::new(cx, seconds);
    // A little earlier, for blows whose sound is not over.
    let from = (high.from - 2e-3).max(0.0);
    let (s, list) = blows(cx, from, high.until())?;
    // Share of the speed left by the spring and damping of the calculation; two like beads move with half the mass.
    let z = 0.5 * grains::Flat::DAMP;
    let back = (-PI * z / (1.0 - z * z).sqrt()).exp();
    // Glass on glass, moduli over 1 − ν².
    let glass = 73e9;
    for b in list {
        let (r, m) = (s.r[b.bead], s.m[b.bead]);
        let (other, round, share) = if b.wall {
            (1.0, r, 1.0)
        } else {
            (m, 0.5 * r, 0.5)
        };
        let last = touch(m, other, round, glass, glass, b.fast)?;
        let track = if b.place[1] > 0.10 {
            &mut high
        } else {
            &mut low
        };
        jolt(track, b.at, r, share * (1.0 + back) * b.fast, last);
    }
    Ok(vec![
        high.voice(v(0.0, grains::MOUTH + 0.03, 0.0)),
        low.voice(v(0.0, 0.03, 0.0)),
    ])
}

/// Where and when a ball of the picture comes down on the table: time, place, and speed down (m/s).
fn landing(cx: &Cx, spin: f64) -> Result<Option<(f64, f64, f64)>, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let (top, r, half) = (0.76, 0.02, 0.5 * 2.74);
    let every = 2.5e-3;
    let launch = (
        cx.get("speed"),
        cx.get("angle").to_radians(),
        2.0 * PI * spin,
    );
    let path = flight::spun_flight(g, launch, (-half - 0.25, top + 0.3), every, top + r);
    let [.., a, b] = path[..] else {
        return Ok(None);
    };
    let (dx, down) = ((b.0 - a.0) / every, (a.1 - b.1) / every);
    if down <= 0.0 {
        return Ok(None);
    }
    let rest = (b.1 - top - r) / down;
    // Still in the air when the calculation ends, or beside the table.
    let x = b.0 + dx * rest;
    if rest > 1.5 * every || x.abs() > half {
        return Ok(None);
    }
    Ok(Some((every * (path.len() - 1) as f64 + rest, x, down)))
}

/// Mass and radius of the ball (ITTF), and mass of a square metre of the board, 25 mm of wood (700 kg/m³,
/// representative).
const BALL: (f64, f64) = (2.7e-3, 0.02);
const BOARD: f64 = 0.025 * 700.0;

/// The ball that lands on the table ticks, and the board gives way under it. A force on a limp plate sounds like
/// `p = ρ F / (2π m″ r)` (field of a point force below the coincidence; Cremer & Heckl).
pub(super) fn curve_ball(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let (mass, r) = BALL;
    // Shell of 0.4 mm of plastic (2.2 GPa, ν 0.38): its spring is 4/√(3(1−ν²)) E h²/r (Reissner). The
    // values of the plastic are representative (unverified).
    let spring = 4.0 / (3.0f64 * (1.0 - 0.38 * 0.38)).sqrt() * 2.2e9 * 0.4e-3f64.powi(2) / r;
    let last = PI * (mass / spring).sqrt();
    let mut voices = Vec::new();
    for (spin, lane) in [(0.0, -0.25), (cx.get("spin"), 0.25)] {
        let mut track = Track::new(cx, seconds);
        let mut place = v(0.0, 0.76, lane);
        if let Some((at, x, down)) = landing(cx, spin)? {
            place.x = x;
            // It leaves with 0.9 of its speed (24 to 26 cm after a fall of 30.5 cm, ITTF).
            let change = 1.9 * down;
            jolt(&mut track, at, r, change, last);
            let force = PI * mass * change / (2.0 * last);
            let k = AIR.0 / (2.0 * PI * BOARD);
            track.add(at, at + last, |t| k * force * (PI * t / last).sin());
        }
        voices.push(track.voice(place));
    }
    Ok(voices)
}

/// Times between `from` and `until` at which the bubbles of the shell reach the top.
fn arrivals(cx: &Cx, from: f64, until: f64) -> Result<Vec<(f64, u32, u32)>, String> {
    let seed = cx.count("seed") as u64;
    let volume = 4.0 / 3.0 * PI * mixing::FULL.powi(3);
    let period = f64::from(mixing::SITES) * volume / mixing::given_off(cx)?.max(1e-15);
    let up = mixing::rising(mixing::FULL)?;
    let mut out = Vec::new();
    for i in 0..mixing::SITES {
        let way = mixing::LEVEL - 2.0 * mixing::FULL - mixing::foot(seed, i).y;
        let late = way.max(0.0) / up;
        let left = |t: f64| mixing::clock(seed, i, period, t).1;
        let (a, b) = ((from - late).max(0.0), (until - late).max(0.0));
        for n in left(a).floor() as u32 + 1..=left(b).floor() as u32 {
            // The clock only runs forward: halve the interval.
            let (mut lo, mut hi) = (a, b);
            while hi - lo > 1e-7 {
                let t = 0.5 * (lo + hi);
                if left(t) < f64::from(n) {
                    lo = t;
                } else {
                    hi = t;
                }
            }
            out.push((hi + late, i, n));
        }
    }
    Ok(out)
}

/// Bubbles last some seconds in the froth and burst one by one, like those of soda water.
pub(super) fn fizzing_acid(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    // Vinegar (about 4 % acid) has a little less tension than water, 0.06 N/m (representative, unverified).
    let tension = 0.06;
    let a = mixing::FULL;
    let mut track = Track::new(cx, seconds);
    let rng = Rng::new(cx.count("seed") as u64, 0xF123);
    // They last 6 s on the average, as in the picture, and at most 50 s.
    let until = track.until();
    let out = 4.0 / 3.0 * PI * a.powi(3) * (2.0 * tension / a) / (1.3 * 101_325.0);
    let last = (2.0 * a / 12.0).max(1e-5);
    for (at, i, n) in arrivals(cx, (track.from - 50.0).max(0.0), until)? {
        let held = (-6.0 * rng.uniform_f64(i, n, 0).max(1e-12).ln()).min(50.0);
        track.puff(at + held, 2.0 * out, last);
    }
    Ok(vec![track.voice(v(0.0, mixing::LEVEL, 0.0))])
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

    fn first(p: &[f64]) -> f64 {
        let top = p.iter().fold(0.0f64, |a, x| a.max(x.abs()));
        p.iter().position(|x| x.abs() > 1e-3 * top).unwrap() as f64 / RATE
    }

    /// The crack sounds when it shows in the picture. A glass cooled by less than `σ(1−ν)/Eα` (textbook limit for
    /// a sudden cold skin; α 9 × 10⁻⁶) cannot break and is still.
    #[test]
    fn the_glass_cracks_when_it_is_seen_to() {
        let cx = cx_of("thermal_shock", &[]);
        let s = glass::shocked(&cx).unwrap();
        let when = s.when.unwrap();
        let heard = first(&heard_from("thermal_shock", &[], 0.0, 3.0));
        assert!((heard - when).abs() < 1e-4, "{heard} {when}");
        let e = crate::find("thermal_shock").unwrap();
        let shapes = |t: f64| {
            e.build(crate::library::params(), &[], t)
                .unwrap()
                .primitives
                .len()
        };
        assert!(shapes(when + 1e-3) > shapes((when - 1e-3).max(0.0)));
        let safe = s.limit * 0.77 / (70e9 * 9e-6);
        assert!((10.0..200.0).contains(&safe), "{safe}");
        let hot = 5.0 + 0.9 * safe;
        let p = heard_from("thermal_shock", &[("hot", hot)], 0.0, 3.0);
        assert!(p.iter().all(|x| *x == 0.0));
    }

    /// No bead hits faster than it can fall from the top of the heap to the tray, and glass beads of 8 mm touch for
    /// some tens of microseconds (Hertz), so that they tick above 5 kHz.
    #[test]
    fn beads_tick_no_harder_than_they_fall() {
        let cx = cx_of("hopper_arch", &[]);
        let (s, list) = blows(&cx, 0.0, 0.8).unwrap();
        let tallest = grains::running(&cx, 0.0)
            .unwrap()
            .p
            .iter()
            .fold(0.0f64, |a, p| a.max(p[1]));
        let most = (2.0 * 9.80665 * tallest).sqrt();
        let fast = list.iter().fold(0.0f64, |a, b| a.max(b.fast));
        assert!(!list.is_empty() && fast < 1.05 * most, "{fast} {most}");
        let last = touch(s.m[0], s.m[0], 0.5 * s.r[0], 73e9, 73e9, 1.0).unwrap();
        assert!((1e-5..6e-5).contains(&last), "{last}");
        let p = heard_from("hopper_arch", &[], 0.0, 0.8);
        assert!(band(&p, 5e3, 2e4) > band(&p, 20.0, 5e3));
    }

    /// The spun ball lands on the table and the other flies past it, as the text of the entry has it. Seen against a
    /// fall in empty space the drag and the spin change the time; without both it is that of a throw. The push of
    /// the table on the ball is all in the sound: `∫p dt = ρ m Δu / 2π m″`.
    #[test]
    fn the_spun_ball_ticks_on_the_table() {
        let cx = cx_of("curve_ball", &[]);
        assert!(landing(&cx, 0.0).unwrap().is_none());
        let (at, x, down) = landing(&cx, 60.0).unwrap().unwrap();
        assert!(x.abs() < 1.37);
        // Slow and flat the air matters little: `√(2h/g)` for 0.28 m.
        let slow = [("speed".to_string(), 4.0), ("angle".to_string(), 0.0)];
        let t = landing(&cx_of("curve_ball", &slow), 0.0)
            .unwrap()
            .unwrap()
            .0;
        assert!((t / (0.56f64 / 9.80665).sqrt() - 1.0).abs() < 0.04, "{t}");
        let p = heard_from("curve_ball", &[], 0.0, 1.0);
        assert!((first(&p) - at).abs() < 1e-3);
        let sum = p.iter().sum::<f64>() / RATE;
        let known = 1.2 * 2.7e-3 * 1.9 * down / (2.0 * PI * 17.5);
        assert!((sum / known - 1.0).abs() < 0.03, "{sum} {known}");
    }

    /// As much gas arrives at the top as the shell gives off.
    #[test]
    fn all_the_gas_comes_up() {
        let cx = cx_of("fizzing_acid", &[]);
        let gas = mixing::given_off(&cx).unwrap();
        let n = arrivals(&cx, 60.0, 110.0).unwrap().len() as f64;
        let up = n / 50.0 * 4.0 / 3.0 * PI * mixing::FULL.powi(3);
        // The mean of 1/(0.5 + u) is ln 3.
        assert!((up / gas - 3f64.ln()).abs() < 0.06, "{}", up / gas);
        let l = |t| level(&heard_from("fizzing_acid", &[], t, 2.0));
        assert!(l(60.0) > l(0.0));
    }
}
