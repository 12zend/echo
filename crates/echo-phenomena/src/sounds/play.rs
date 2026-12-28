//! Pucks, rolling bodies and a jar of beans.
//!
//! Terms: PH-17-043, PH-17-023, PH-03-020

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::{Mass, Velocity};
use echo_mech::kinematics::impulse::collide_1d;

use super::Voice;
use super::impacts::touch;
use super::kit::{Body, Track, coincidence, jolt, text};
use crate::Cx;
use crate::shapes::v;

/// Time (s), changes of the speeds (m/s) and masses (kg) of two bodies that meet.
type Meeting = (f64, [f64; 2], [f64; 2]);

/// Meeting of the two pucks of the picture: when, the changes of their speeds along the line of their centres,
/// their masses. The place and the size are those of the picture.
fn meeting(cx: &Cx) -> Result<Option<Meeting>, String> {
    let r = 0.035;
    let (ma, mb) = (cx.get("ratio") * 0.06, 0.06);
    let speed = cx.get("speed");
    let off = 1e-3 * cx.get("offset");
    // They touch when the centres are 2 r apart, `off` of it across the way.
    let along = 4.0 * r * r - off * off;
    if along <= 0.0 {
        return Ok(None);
    }
    let t = (0.4 - along.sqrt()) / speed;
    let into = speed * along.sqrt() / (2.0 * r);
    let after = collide_1d(
        Mass::new(ma),
        Mass::new(mb),
        Velocity::new(into),
        Velocity::new(0.0),
        cx.get("restitution"),
    )
    .map_err(text)?;
    Ok(Some((
        t,
        [
            (after.velocity_a.value() - into).abs(),
            after.velocity_b.value(),
        ],
        [ma, mb],
    )))
}

/// One click: both pucks are jolted, in opposite ways.
pub(super) fn ballistic_trail(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let mut track = Track::new(cx, seconds);
    if let Some((t, change, mass)) = meeting(cx)? {
        let into = (change[0] + change[1]) / (1.0 + cx.get("restitution"));
        // Hard plastic, 3 GPa (representative, unverified).
        let last = touch(mass[0], mass[1], 0.0175, 3.4e9, 3.4e9, into)?;
        // Ball of the same room as a puck, 70 mm wide and 10 mm high.
        let ball = (0.75 * 0.035f64.powi(2) * 0.0098).cbrt();
        for u in change {
            jolt(&mut track, t, ball, u, last);
        }
    }
    Ok(vec![track.voice(v(-0.08, 0.006, 0.0))])
}

/// Tone of a ring of round wire of the radius `a` about a circle of the radius `r` that bends in its plane with
/// `n` waves: `ω² = E I n² (n²−1)² / (ρ A r⁴ (n²+1))` (Rayleigh).
///
/// Terms: PH-17-023
fn ring_tone(n: f64, r: f64, a: f64, rho: f64, e: f64) -> f64 {
    n * (n * n - 1.0) / (n * n + 1.0).sqrt() * (e / rho).sqrt() * 0.5 * a / (r * r) / (2.0 * PI)
}

/// Times at which the ball, the disc and the ring reach the stop, and their speeds there.
fn arrivals(cx: &Cx) -> Result<[(f64, f64); 3], String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let pull = g * cx.get("slope").to_radians().sin();
    // The way, the sizes and the shares `I/mr²` of the picture; a ring of wire rolls on its outer edge.
    let (big, wire): (f64, f64) = (0.035, 0.004);
    let ring = (big * big + 0.75 * wire * wire) / (big + wire).powi(2);
    Ok(
        [(0.02, 0.4), (0.04, 0.5), (big + wire, ring)].map(|(r, share)| {
            let (a, way) = (pull / (1.0 + share), 1.14 - r);
            ((2.0 * way / a).sqrt(), (2.0 * a * way).sqrt())
        }),
    )
}

/// Heights of the pushes on the stop over the middle of the plank, m: the radii and half of its thickness.
const LEVERS: [f64; 3] = [0.029, 0.049, 0.048];

/// The stop is pushed along the plank, not across it, and only the turning `J × high` bends the wood. A mode of the
/// wave number `k` takes it as a push of `J k high` across the plank; `k` is that of the lowest tone, `√13.5`
/// over the side of the plate.
fn lever(high: f64) -> f64 {
    high * 13.5f64.sqrt() / (1.2f64 * 0.34).sqrt()
}

/// Three knocks against the stop at the foot of the plank, each with the voice of the body and of the wood.
pub(super) fn race_down_ramp(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let slope = cx.get("slope").to_radians();
    // Pine, 500 kg/m³ and 10 GPa along the grain; as a plate it bends as one of 3 GPa (representative,
    // unverified). The plank is 1.20 × 0.34 m and 18 mm thick.
    let plank = Body::shard((1.2f64 * 0.34).sqrt(), 0.018, 500.0, 3e9, 0.03, [0.5; 5]);
    let (big, wire) = (0.035, 0.004);
    let copper = 8960.0;
    let ring_mass = 2.0 * PI * PI * big * wire * wire * copper;
    // Tones of the steel ball lie above hearing, and a push on the rim does not bend the disc; the ring sings.
    let bodies = [
        Body {
            mass: 7850.0 * 4.0 / 3.0 * PI * 0.02f64.powi(3),
            area: 4.0 * PI * 0.02 * 0.02,
            modes: Vec::new(),
            fast: 1.0,
        },
        Body {
            mass: 640.0 * PI * 0.04 * 0.04 * 0.012,
            area: 2.0 * PI * 0.04 * (0.04 + 0.012),
            modes: Vec::new(),
            fast: 1.0,
        },
        Body {
            mass: ring_mass,
            area: 4.0 * PI * PI * big * wire,
            modes: [2.0, 3.0]
                .map(|n| ring_tone(n, big, wire, copper, 120e9))
                .map(|f| (f, PI * f * 0.004))
                .into(),
            fast: coincidence(2.0 * wire, copper, 120e9),
        },
    ];
    let foot = v(-0.6 * slope.cos() + 1.2 * slope.cos(), 0.05, 0.0);
    arrivals(cx)?
        .into_iter()
        .zip(&bodies)
        .enumerate()
        .map(|(i, ((t, speed), body))| {
            let mut track = Track::new(cx, seconds);
            // They stay at the stop in the picture: what they bring is given off at once.
            let push = body.mass * speed;
            let last = touch(body.mass, plank.mass, 0.02, 1e11, 1e9, speed)?;
            body.struck(&mut track, t, push, last);
            plank.struck(&mut track, t, push * lever(LEVERS[i]), last);
            Ok(track.voice(foot + v(0.0, 0.0, 0.12 * (i as f64 - 1.0))))
        })
        .collect()
}

/// Every third of a second the jar throws its beans up and they fall back on each other, on the floor first and on
/// top last.
pub(super) fn brazil_nut(cx: &Cx, seconds: f64) -> Result<Vec<Voice>, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let rng = Rng::new(cx.count("seed") as u64, 0xB3A5);
    let mut track = Track::new(cx, seconds);
    let lift = 1e-3 * cx.get("lift");
    let fast = (2.0 * g * lift).sqrt();
    // Soy beans of 7 mm: 1200 kg/m³, 100 MPa (representative, unverified). Nuts are as heavy for their size.
    let (small, large) = (0.0036, 0.5e-3 * cx.get("large"));
    let weigh = |r: f64| 1200.0 * 4.0 / 3.0 * PI * r.powi(3);
    let beans = cx.count("beans") as u32;
    // The jar of the picture is shaken 90 times.
    let from = (3.0 * (track.from - 0.2)).floor().max(0.0) as u32 + 1;
    let until = (3.0 * track.until()).ceil().min(90.0) as u32;
    for n in from..=until {
        for i in 0..beans + 7 {
            let u = |k| rng.uniform_f64(i, n, k);
            let r = if i < 7 { large } else { small };
            // The picture shows them at rest again at the third of the second; the pile is thrown together
            // within the time that it takes to fall back.
            let mut at = f64::from(n) / 3.0 + fast / g * (u(0) - 0.5);
            let mut speed = fast * (0.3 + 0.7 * u(1));
            for hop in 0..3 {
                let last = touch(weigh(r), weigh(small), 0.5 * r.min(small), 1e8, 1e8, speed)?;
                let back = 0.3 + 0.3 * u(2 + hop);
                jolt(&mut track, at, r, speed * (1.0 + back), last);
                speed *= back;
                at += 2.0 * speed / g;
            }
        }
    }
    Ok(vec![track.voice(v(0.0, 0.04, 0.0))])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sounds::RATE;
    use crate::sounds::check::*;
    use echo_light::integrator::PrimitiveShape;

    fn cx_of(id: &str, given: &[(String, f64)], time: f64) -> Cx<'static> {
        let e = crate::find(id).unwrap();
        Cx::new(crate::library::params(), e.inputs, given, time).unwrap()
    }

    /// What every part of the picture fills at `time`: its box, or its ball.
    fn boxes(id: &str, given: &[(String, f64)], time: f64) -> Vec<String> {
        let e = crate::find(id).unwrap();
        let parts = e.build(crate::library::params(), given, time).unwrap();
        parts
            .primitives
            .iter()
            .map(|p| match &p.shape {
                PrimitiveShape::Mesh(m) => {
                    let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
                    for q in &m.mesh().vertices {
                        for (k, x) in [q.x, q.y, q.z].into_iter().enumerate() {
                            lo[k] = lo[k].min(x);
                            hi[k] = hi[k].max(x);
                        }
                    }
                    format!("{lo:.6?} {hi:.6?}")
                }
                PrimitiveShape::Analytic(s) => format!("{s:?}"),
                PrimitiveShape::Many(_) => String::new(),
            })
            .collect()
    }

    fn moved(a: &[String], b: &[String]) -> usize {
        a.iter().zip(b).filter(|(a, b)| a != b).count()
    }

    /// First sample that sounds, s.
    fn first(p: &[f64]) -> f64 {
        let top = p.iter().fold(0.0f64, |a, x| a.max(x.abs()));
        p.iter().position(|x| x.abs() > 1e-3 * top).unwrap() as f64 / RATE
    }

    /// The click comes when the second puck of the picture starts to move, and nothing of the momentum is lost.
    #[test]
    fn the_pucks_click_when_they_meet() {
        let given = [("flash".to_string(), 40.0)];
        let (t, change, mass) = meeting(&cx_of("ballistic_trail", &given, 0.0))
            .unwrap()
            .unwrap();
        assert!((mass[0] * change[0] - mass[1] * change[1]).abs() < 1e-12);
        let heard = first(&heard_from("ballistic_trail", &[], 0.0, 1.5));
        assert!((heard - t).abs() < 1e-3, "{heard} {t}");
        // Flashes every 40 ms: the last one before the meeting and the next two.
        let flash = |n: f64| boxes("ballistic_trail", &given, (0.04 * n + 1e-6).max(0.0));
        let n = (t / 0.04).floor();
        let start = flash(1.0);
        // Before it only the first puck; after it the second too, and the marks on both.
        assert_eq!(moved(&start, &flash(n)), 1);
        assert_eq!(moved(&start, &flash(n + 2.0)), 3);
    }

    /// The knocks come when the bodies of the picture stop.
    #[test]
    fn the_bodies_knock_when_they_arrive() {
        let list = arrivals(&cx_of("race_down_ramp", &[], 0.0)).unwrap();
        assert!(list[0].0 < list[1].0 && list[1].0 < list[2].0);
        let heard = first(&heard_from("race_down_ramp", &[], 0.0, 3.0));
        assert!((heard - list[0].0).abs() < 1e-3);
        let at = |t: f64| boxes("race_down_ramp", &[], t);
        let end = at(list[2].0 + 1.0);
        // How many of the three still move just before and just after each arrival.
        for (i, (t, _)) in list.iter().enumerate() {
            assert_eq!(moved(&at(t - 0.02), &end), 3 - i, "before {i}");
            assert_eq!(moved(&at(t + 0.002), &end), 2 - i, "after {i}");
        }
        // The five tones of the plank get far less than the ball of 263 g brings: `(J φ)² / 2M` each, φ² = 4.
        let push = 0.263 * list[0].1 * lever(LEVERS[0]);
        let given = 5.0 * 2.0 * push * push / (500.0 * 1.2 * 0.34 * 0.018);
        assert!(given < 0.2 * 0.5 * 0.263 * list[0].1.powi(2), "{given}");
        // Without rolling and friction they would come with √(2 g h); a ball keeps 5/7 of the energy.
        let h = (1.14 - 0.02) * 6f64.to_radians().sin();
        assert!((list[0].1.powi(2) / (2.0 * 9.80665 * h) - 5.0 / 7.0).abs() < 1e-3);
    }

    /// The jar rattles three times a second, and a higher throw is louder.
    #[test]
    fn the_jar_rattles_three_times_a_second() {
        let p = heard_from("brazil_nut", &[], 0.0, 2.2);
        let part = |t: f64| level(&p[((t - 0.04) * RATE) as usize..((t + 0.04) * RATE) as usize]);
        for n in 1..=6 {
            let t = f64::from(n) / 3.0;
            assert!(part(t) > part(t - 1.0 / 6.0) + 20.0, "{n}");
        }
        let l = |x: f64| level(&heard_from("brazil_nut", &[("lift", x)], 0.0, 1.0));
        assert!(l(10.0) > l(3.0) + 3.0);
    }
}
