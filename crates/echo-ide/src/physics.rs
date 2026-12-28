//! Rigid bodies of the stage. The equations of motion, the contacts and the friction are those of
//! [`echo_mech::rigid`]; this file adds forces, springs, ropes and the air, keeps bodies from sinking into
//! each other, and says what touches what.
//!
//! Bodies collide as balls or as boxes.
//!
//! Terms: PH-03-020, PH-03-021, PH-03-025, PH-03-026

use std::collections::BTreeSet;

use echo_core::formula::Formula;
use echo_core::units::{Acceleration, Length, Mass, Time, Velocity};
use echo_mech::rigid::AngularVelocity;
use echo_mech::rigid::body::{Material, RigidBody, Shape};
use echo_mech::rigid::quat::Quat;
use echo_mech::rigid::world::{Plane, World};
use glam::{DMat3, DQuat, DVec3};

/// Longest step, s.
const STEP: f64 = 1.0 / 480.0;
/// Distance at which two bodies count as touching, m.
const NEAR: f64 = 2e-3;
/// Depth that is left alone, m.
const SLOP: f64 = 2e-4;

/// Shape for collisions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Hull {
    /// Radius, m.
    Ball(f64),
    /// Half the edges, m.
    Box(DVec3),
}

/// Body.
#[derive(Debug, Clone, PartialEq)]
pub struct Body {
    /// Shape.
    pub hull: Hull,
    /// Centre, m.
    pub center: DVec3,
    /// Rotation.
    pub rotation: DQuat,
    /// Velocity, m/s.
    pub velocity: DVec3,
    /// Angular velocity about the axes of the world, rad/s.
    pub spin: DVec3,
    /// Mass, kg.
    pub mass: f64,
    /// Does not yield. It moves with its velocity.
    pub fixed: bool,
    /// Restitution, static and kinetic friction.
    pub surface: [f64; 3],
    /// Force that acts all the time, N.
    pub force: DVec3,
    /// Drag coefficient times the area of the shadow, m²: the air slows the body down.
    pub drag: f64,
}

/// Connection of two bodies, by index.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Tie {
    /// Stiffness N/m, damping N·s/m, rest length m.
    Spring([f64; 3]),
    /// Length, m.
    Rope(f64),
}

/// What surrounds the bodies.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Around<'a> {
    /// Downward acceleration, m/s².
    pub gravity: f64,
    /// Density of the air, kg/m³.
    pub air: f64,
    /// Ground at height 0.
    pub ground: bool,
    /// Further acceleration by place, m/s², along the three axes.
    pub pull: Option<[&'a Formula; 3]>,
}

/// Index of the ground in pairs of touching bodies.
pub const FLOOR: usize = usize::MAX;

fn axes(b: &Body) -> DMat3 {
    DMat3::from_quat(b.rotation)
}

/// Half the extent of a body along a direction.
fn reach(b: &Body, along: DVec3) -> f64 {
    match b.hull {
        Hull::Ball(r) => r,
        Hull::Box(h) => (axes(b).transpose() * along).abs().dot(h),
    }
}

/// Gap between two bodies (negative: depth) and the direction from the second to the first.
/// Source of the separating axis test: S. Gottschalk et al., "OBBTree", SIGGRAPH 1996.
pub fn gap(a: &Body, b: &Body) -> (f64, DVec3) {
    let d = a.center - b.center;
    let up = |v: DVec3| v.normalize_or(DVec3::Y);
    match (a.hull, b.hull) {
        (Hull::Ball(r), Hull::Ball(s)) => (d.length() - r - s, up(d)),
        (Hull::Ball(r), Hull::Box(h)) => {
            let m = axes(b);
            let p = m.transpose() * d;
            let q = p.clamp(-h, h);
            if p == q {
                // The centre is inside: out through the nearest face.
                let depth = h - p.abs();
                let i = (0..3)
                    .min_by(|&i, &k| depth[i].total_cmp(&depth[k]))
                    .unwrap_or(0);
                let mut n = DVec3::ZERO;
                n[i] = if p[i] < 0.0 { -1.0 } else { 1.0 };
                return (-depth[i] - r, m * n);
            }
            ((p - q).length() - r, m * up(p - q))
        }
        (Hull::Box(_), Hull::Ball(_)) => {
            let (g, n) = gap(b, a);
            (g, -n)
        }
        (Hull::Box(_), Hull::Box(_)) => {
            let (p, q) = (axes(a), axes(b));
            let faces = [p.x_axis, p.y_axis, p.z_axis, q.x_axis, q.y_axis, q.z_axis];
            let mut best = (f64::NEG_INFINITY, DVec3::Y);
            let mut test = |n: DVec3, bias: f64| {
                let s = d.dot(n);
                let g = s.abs() - reach(a, n) - reach(b, n);
                if g > best.0 + bias {
                    best = (g, if s < 0.0 { -n } else { n });
                }
            };
            faces.iter().for_each(|&n| test(n, 0.0));
            for i in 0..3 {
                for k in 3..6 {
                    // Edges only where they are clearly better than a face.
                    if let Some(n) = faces[i].cross(faces[k]).try_normalize() {
                        test(n, 1e-6);
                    }
                }
            }
            best
        }
    }
}

/// Gap between a body and the ground.
pub fn height(b: &Body) -> f64 {
    b.center.y - reach(b, DVec3::Y)
}

fn arr<Q>(v: DVec3, f: impl Fn(f64) -> Q) -> [Q; 3] {
    v.to_array().map(f)
}

fn state(w: &mut World, i: usize, b: &Body, velocity: DVec3) {
    let q = b.rotation;
    w.body_mut(i).set_state(
        arr(b.center, Length::new),
        arr(velocity, Velocity::new),
        Quat {
            w: q.w,
            x: q.x,
            y: q.y,
            z: q.z,
        },
        arr(b.spin, AngularVelocity::new),
    );
}

/// Moves the bodies on by `dt` seconds. Returns the pairs that touched on the way, the smaller index first;
/// [`FLOOR`] is the ground.
pub fn advance(
    bodies: &mut [Body],
    ties: &[(usize, usize, Tie)],
    around: &Around<'_>,
    dt: f64,
) -> BTreeSet<(usize, usize)> {
    let mut touching = BTreeSet::new();
    if bodies.is_empty() || dt <= 0.0 {
        return touching;
    }
    // Fast small things need shorter steps, or they pass through each other.
    let hurry = bodies
        .iter()
        .filter(|b| !b.fixed)
        .map(|b| {
            let size = match b.hull {
                Hull::Ball(r) => r,
                Hull::Box(h) => h.min_element(),
            };
            (b.velocity.length() + around.gravity.abs() * dt) * STEP / size
        })
        .fold(1.0, f64::max)
        .min(8.0);
    let steps = (dt / STEP * hurry - 1e-9).ceil().max(1.0);
    let h = dt / steps;
    let g = DVec3::new(0.0, -around.gravity, 0.0);
    let heavy = 1e6 * bodies.iter().map(|b| b.mass).fold(0.0, f64::max);

    let mut world = World::new(arr(g, Acceleration::new));
    for b in bodies.iter() {
        let shape = match b.hull {
            Hull::Ball(r) => Shape::Sphere {
                radius: Length::new(r),
            },
            Hull::Box(h) => Shape::Box {
                half_extents: arr(h, Length::new),
            },
        };
        let [restitution, mu_static, mu_kinetic] = b.surface;
        let material = Material {
            restitution,
            mu_static,
            mu_kinetic,
        };
        let mass = Mass::new(if b.fixed { heavy } else { b.mass });
        world.add_body(RigidBody::new(shape, mass, material));
    }
    if around.ground {
        // The ground bounces as well as the thing that falls on it, and rubs as much.
        let material = Material {
            restitution: 1.0,
            mu_static: 0.5,
            mu_kinetic: 0.4,
        };
        let zero = [Length::new(0.0); 3];
        world.add_plane(Plane::new(zero, [0.0, 1.0, 0.0], material));
    }

    for _ in 0..steps as usize {
        for b in bodies.iter_mut().filter(|b| !b.fixed) {
            b.velocity += b.force / b.mass * h;
            if let Some(pull) = around.pull {
                let p = b.center.to_array();
                b.velocity += DVec3::from_array(pull.map(|f| f.at(&p))) * h;
            }
            if b.drag > 0.0 {
                // Exact for a body that only the air slows down.
                let speed = b.velocity.length();
                b.velocity /= 1.0 + 0.5 * around.air * b.drag * speed / b.mass * h;
            }
        }
        for &(i, k, tie) in ties {
            pull(bodies, (i, k), tie, g, h);
        }
        let before: Vec<(DVec3, DQuat)> = bodies.iter().map(|b| (b.center, b.rotation)).collect();
        for (i, b) in bodies.iter().enumerate() {
            // The solver lets gravity act on all bodies: a fixed one starts with the opposite.
            state(
                &mut world,
                i,
                b,
                if b.fixed {
                    b.velocity - g * h
                } else {
                    b.velocity
                },
            );
        }
        world.step(Time::new(h));
        for (i, b) in bodies.iter_mut().enumerate() {
            if b.fixed {
                b.center = before[i].0 + b.velocity * h;
                b.rotation = before[i].1;
                continue;
            }
            let r = world.body(i);
            b.center = DVec3::from_array(r.center().map(|x| x.value()));
            b.velocity = DVec3::from_array(r.velocity().map(|x| x.value()));
            b.spin = DVec3::from_array(r.angular_velocity().map(|x| x.value()));
            let q = r.orientation();
            b.rotation = DQuat::from_xyzw(q.x, q.y, q.z, q.w);
        }
        part(bodies, around.ground, &mut touching);
    }
    touching
}

/// Spring or rope between two bodies for one step.
fn pull(bodies: &mut [Body], (i, k): (usize, usize), tie: Tie, g: DVec3, h: f64) {
    let inverse = |b: &Body| if b.fixed { 0.0 } else { 1.0 / b.mass };
    let ease = |b: &Body| if b.fixed { DVec3::ZERO } else { g * h };
    let (a, b) = (&bodies[i], &bodies[k]);
    let (wa, wb) = (inverse(a), inverse(b));
    let d = a.center - b.center;
    let Some(n) = d.try_normalize().filter(|_| wa + wb > 0.0) else {
        return;
    };
    let apart = (a.velocity + ease(a) - b.velocity - ease(b)).dot(n);
    let impulse = match tie {
        Tie::Spring([stiff, damp, rest]) => {
            // Implicit along the spring: stays calm for any stiffness.
            let soft = (damp + h * stiff) * h;
            -(stiff * (d.length() - rest) * h + soft * apart) / (1.0 + soft * (wa + wb))
        }
        Tie::Rope(length) => {
            // The end of the next step must not lie beyond the length. A swing moves the end outwards by the
            // square of the sideways speed; that belongs to the way.
            let side = (a.velocity + ease(a) - b.velocity - ease(b)) - n * apart;
            let next = d.length() + apart * h + 0.5 * side.length_squared() * h * h / d.length();
            if next <= length {
                return;
            }
            // A slack rope that tightens takes the speed within the step; what is too long comes back slowly.
            let bend = 0.5 * side.length_squared() * h / d.length();
            let want = ((length - d.length()) / h - bend).max(-1.0).min(apart);
            (want - apart) / (wa + wb)
        }
    };
    bodies[i].velocity += n * impulse * wa;
    bodies[k].velocity -= n * impulse * wb;
}

/// Pushes bodies out of each other and notes who touches whom.
fn part(bodies: &mut [Body], ground: bool, touching: &mut BTreeSet<(usize, usize)>) {
    let round = |b: &Body| match b.hull {
        Hull::Ball(r) => r,
        Hull::Box(h) => h.length(),
    };
    for i in 0..bodies.len() {
        for k in i + 1..bodies.len() {
            let (a, b) = (&bodies[i], &bodies[k]);
            if a.fixed && b.fixed {
                continue;
            }
            let far = round(a) + round(b) + NEAR;
            if a.center.distance_squared(b.center) > far * far {
                continue;
            }
            let (g, n) = gap(a, b);
            if g < NEAR {
                touching.insert((i, k));
            }
            if g < -SLOP {
                let (wa, wb) = (
                    f64::from(u8::from(!a.fixed)) / a.mass,
                    f64::from(u8::from(!b.fixed)) / b.mass,
                );
                let push = n * (0.2 * (-g - SLOP) / (wa + wb));
                bodies[i].center += push * wa;
                bodies[k].center -= push * wb;
            }
        }
        if ground {
            let g = height(&bodies[i]);
            if g < NEAR {
                touching.insert((i, FLOOR));
            }
            if g < -SLOP && !bodies[i].fixed {
                bodies[i].center.y += 0.2 * (-g - SLOP);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EARTH: Around<'static> = Around {
        gravity: 9.8,
        air: 1.2,
        ground: true,
        pull: None,
    };

    fn body(hull: Hull, at: [f64; 3]) -> Body {
        Body {
            hull,
            center: DVec3::from_array(at),
            rotation: DQuat::IDENTITY,
            velocity: DVec3::ZERO,
            spin: DVec3::ZERO,
            mass: 1.0,
            fixed: false,
            surface: [0.0, 0.5, 0.4],
            force: DVec3::ZERO,
            drag: 0.0,
        }
    }

    fn play(bodies: &mut [Body], ties: &[(usize, usize, Tie)], around: &Around<'_>, seconds: f64) {
        for _ in 0..(seconds * 30.0).round() as usize {
            advance(bodies, ties, around, 1.0 / 30.0);
        }
    }

    #[test]
    fn a_ball_falls_bounces_and_rests() {
        // From 2 m under the lowest point the ball needs sqrt(2 h / g).
        let mut b = [body(Hull::Ball(0.1), [0.0, 2.1, 0.0])];
        b[0].surface[0] = 0.8;
        let mut top: f64 = 0.0;
        let mut hit = None;
        for f in 0..40 {
            if advance(&mut b, &[], &EARTH, 1.0 / 30.0).contains(&(0, FLOOR)) {
                hit.get_or_insert(f);
            }
            if hit.is_some() {
                top = top.max(height(&b[0]));
            }
        }
        // 0.639 s is within the 20th frame.
        assert_eq!(hit, Some(19));
        assert!((top / (2.0 * 0.64) - 1.0).abs() < 0.03, "{top}");
        play(&mut b, &[], &EARTH, 20.0);
        assert!(height(&b[0]).abs() < 1e-3 && b[0].velocity.length() < 1e-2);
    }

    #[test]
    fn blocks_stay_on_top_of_each_other() {
        let half = Hull::Box(DVec3::splat(0.25));
        let mut b: Vec<Body> = (0..5)
            .map(|i| {
                body(
                    half,
                    [0.01 * f64::from(i % 2), 0.25 + 0.5 * f64::from(i), 0.0],
                )
            })
            .collect();
        play(&mut b, &[], &EARTH, 5.0);
        for (i, b) in b.iter().enumerate() {
            let want = 0.25 + 0.5 * i as f64;
            assert!((b.center.y - want).abs() < 5e-3, "{i}: {}", b.center);
            assert!(b.center.x.abs() < 0.05, "{i}: {}", b.center);
        }
    }

    #[test]
    fn a_fixed_shelf_carries_and_a_moving_one_takes_along() {
        let mut shelf = body(Hull::Box(DVec3::new(1.0, 0.05, 1.0)), [0.0, 1.0, 0.0]);
        shelf.fixed = true;
        let mut b = [shelf, body(Hull::Box(DVec3::splat(0.1)), [0.0, 1.3, 0.0])];
        play(&mut b, &[], &EARTH, 1.0);
        assert!((b[1].center.y - 1.15).abs() < 2e-3, "{}", b[1].center);
        assert_eq!(b[0].center.y, 1.0);
        b[0].velocity.x = 0.3;
        play(&mut b, &[], &EARTH, 2.0);
        assert!((b[0].center.x - 0.6).abs() < 1e-9);
        assert!((b[1].center.x - 0.6).abs() < 0.02, "{}", b[1].center);
    }

    #[test]
    fn friction_holds_below_its_angle_only() {
        for (angle, slides) in [(20.0_f64, false), (35.0, true)] {
            let q = DQuat::from_rotation_z(angle.to_radians());
            let mut slope = body(Hull::Box(DVec3::new(5.0, 0.1, 1.0)), [0.0, 5.0, 0.0]);
            slope.rotation = q;
            slope.fixed = true;
            let mut b = [slope, body(Hull::Box(DVec3::splat(0.1)), [0.0; 3])];
            b[1].center = b[0].center + q * DVec3::new(0.0, 0.2001, 0.0);
            b[1].rotation = q;
            let start = b[1].center;
            play(&mut b, &[], &EARTH, 1.0);
            let way = b[1].center.distance(start);
            if slides {
                // g (sin − μ cos) t² / 2
                let a = angle.to_radians();
                let want = 0.5 * 9.8 * (a.sin() - 0.4 * a.cos());
                assert!((way / want - 1.0).abs() < 0.05, "{way} {want}");
            } else {
                assert!(way < 0.01, "{way}");
            }
        }
    }

    #[test]
    fn a_pendulum_keeps_its_time_and_height() {
        let mut nail = body(Hull::Ball(0.01), [0.0, 5.0, 0.0]);
        nail.fixed = true;
        let start = 0.2_f64;
        let mut b = [
            nail,
            body(
                Hull::Ball(0.05),
                [2.0 * start.sin(), 5.0 - 2.0 * start.cos(), 0.0],
            ),
        ];
        let ties = [(1, 0, Tie::Rope(2.0))];
        let (mut crossings, mut t, mut far) = (Vec::new(), 0.0, 0.0_f64);
        while t < 15.0 {
            let x = b[1].center.x;
            advance(&mut b, &ties, &EARTH, 1.0 / 120.0);
            t += 1.0 / 120.0;
            if x * b[1].center.x < 0.0 {
                crossings.push(t - b[1].center.x / (b[1].center.x - x) / 120.0);
            }
            assert!((b[1].center.distance(b[0].center) - 2.0).abs() < 0.01);
            if t > 12.0 {
                far = far.max(b[1].center.x.abs());
            }
        }
        let n = crossings.len() - 1;
        let period = 2.0 * (crossings[n] - crossings[0]) / n as f64;
        // Small swings with the first correction for the angle.
        let want = std::f64::consts::TAU * (2.0_f64 / 9.8).sqrt() * (1.0 + start * start / 16.0);
        assert!((period / want - 1.0).abs() < 0.01, "{period} {want}");
        assert!((far / (2.0 * start.sin()) - 1.0).abs() < 0.1, "{far}");
    }

    #[test]
    fn a_spring_swings_with_its_frequency_and_stays_calm() {
        let free = Around {
            gravity: 0.0,
            ground: false,
            ..EARTH
        };
        let mut b = [
            body(Hull::Ball(0.1), [0.0; 3]),
            body(Hull::Ball(0.1), [1.2, 0.0, 0.0]),
        ];
        b[0].fixed = true;
        let tie = |k: f64, c: f64| [(0, 1, Tie::Spring([k, c, 1.0]))];
        let quarter = 0.25 * std::f64::consts::TAU / 20.0_f64.sqrt();
        advance(&mut b, &tie(20.0, 0.0), &free, quarter);
        assert!((b[1].center.x - 1.0).abs() < 4e-3, "{}", b[1].center);
        assert!((b[1].velocity.x + 0.2 * 20.0_f64.sqrt()).abs() < 0.01);
        play(&mut b, &tie(1e9, 0.0), &free, 1.0);
        assert!((b[1].center.x - 1.0).abs() < 1e-2);
    }

    #[test]
    fn the_air_limits_the_speed() {
        let sky = Around {
            ground: false,
            ..EARTH
        };
        let mut b = [body(Hull::Ball(0.1), [0.0; 3])];
        let area = std::f64::consts::PI * 0.01;
        // Ball. Source: S. F. Hoerner, "Fluid-Dynamic Drag" (1965), chapter III.
        (b[0].mass, b[0].drag) = (0.05, 0.47 * area);
        play(&mut b, &[], &sky, 10.0);
        let want = (2.0 * 0.05 * 9.8 / (1.2 * 0.47 * area)).sqrt();
        assert!((-b[0].velocity.y / want - 1.0).abs() < 0.01);
    }

    /// Around a centre of attraction a body comes back after the time that Kepler says.
    #[test]
    fn a_pull_by_place_makes_an_orbit() {
        use echo_core::formula::{Builder, Op, Two};
        // −x / (x² + z²)^(3/2) and the same for z.
        let pull = |i: u8| {
            let mut b = Builder::new();
            let two = |f| Op::Two(f);
            for op in [
                Op::Const(0.0),
                Op::Input(i),
                two(Two::Sub),
                Op::Input(0),
                Op::Const(2.0),
                two(Two::Pow),
                Op::Input(2),
                Op::Const(2.0),
                two(Two::Pow),
                two(Two::Add),
                Op::Const(1.5),
                two(Two::Pow),
                two(Two::Div),
            ] {
                b.push(op);
            }
            b.done().unwrap()
        };
        let (x, y, z) = (pull(0), Formula::from(0.0), pull(2));
        let space = Around {
            gravity: 0.0,
            ground: false,
            pull: Some([&x, &y, &z]),
            ..EARTH
        };
        let mut b = [body(Hull::Ball(0.1), [1.0, 0.0, 0.0])];
        b[0].velocity = DVec3::Z;
        play(&mut b, &[], &space, std::f64::consts::PI);
        assert!(b[0].center.distance(DVec3::NEG_X) < 0.03, "{}", b[0].center);
    }

    #[test]
    fn gaps_are_right() {
        let cube = |x: f64| body(Hull::Box(DVec3::splat(0.5)), [x, 0.0, 0.0]);
        let (g, n) = gap(&cube(1.3), &cube(0.0));
        assert!((g - 0.3).abs() < 1e-12 && n.distance(DVec3::X) < 1e-12);
        let mut turned = cube(1.3);
        turned.rotation = DQuat::from_rotation_y(45_f64.to_radians());
        let (g, _) = gap(&turned, &cube(0.0));
        assert!((g - (0.8 - 0.5_f64.sqrt())).abs() < 1e-9);
        let ball = body(Hull::Ball(0.2), [0.0, 0.8, 0.0]);
        let (g, n) = gap(&cube(0.0), &ball);
        assert!((g - 0.1).abs() < 1e-12 && n.distance(DVec3::NEG_Y) < 1e-12);
    }
}
