//! Cloth, blocks, grains, pendulums, chains and cracks.

use std::f64::consts::PI;

use echo_continuum::cloth::{
    ClothSystem, ContactSurface, ImplicitOptions, Integrator, SheetMaterial, TriangularMesh,
};
use echo_continuum::elastic::elastica::{elastica_shape, pinned_elastica_from_shortening};
use echo_continuum::granular;
use echo_core::rng::Rng;
use echo_core::units::{
    Acceleration, Dimensionless, Energy, Frequency, InverseLength, Length, Mass, Pressure,
    Quantity, Time, Velocity,
};
use echo_light::geometry::{Shape, Sphere};
use echo_light::integrator::{Material, Primitive};
use echo_mech::contact_motion::bounce::{ImpactBody, ImpactState, simulate_bounce_sequence};
use echo_mech::contact_motion::whip::{WhipConfig, simulate_whip};
use echo_mech::kinematics::catenary::CatenaryCurve;
use echo_mech::oscillation::Pendulum;
use echo_mech::rigid::{
    body::{Material as Contact, RigidBody, Shape as Solid},
    quat::Quat,
    world::{Plane, World},
};
use rayon::prelude::*;

use echo_core::math::Mat3;
use echo_light::geometry::HerdCopy;

use crate::gallery::{Light, View};
use crate::places::{herd, shared};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::{coat, matte, metal};
use crate::{Cx, Group, Parts, Phenomenon, input, rgb, stuff};

fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

fn gravity(cx: &Cx) -> Result<f64, String> {
    cx.si("env.planet.surface_gravity")
}

fn m(x: f64) -> Length {
    Length::new(x)
}

fn ball(c: V, r: f64, material: &Material) -> Primitive {
    Primitive::new(Shape::Sphere(Sphere::new(c, r)), material.clone())
}

fn paint(c: [f64; 3]) -> Result<Material, String> {
    coat(rgb::reflectance(c), "N-BK7", Vec::new(), 0.05)
}

fn tablecloth(cx: &Cx) -> Result<Parts, String> {
    let (side, r, high) = (cx.get("side"), 0.3, 0.45);
    let n = 28;
    let weight = cx.get("weight") * 1e-3;
    // Cotton with a thickness of 0.4 mm. The stretching stiffness is lowered to 100 kPa: the cloth
    // bends long before it stretches, and a stiff one needs far shorter steps.
    let sheet = SheetMaterial::isotropic(
        Pressure::new(1.0e5),
        Dimensionless::new(0.3),
        m(1.0e-3),
        Quantity::new(weight),
        Energy::new(cx.get("stiffness") * 1e-6),
    )
    .map_err(text)?;
    let mesh = TriangularMesh::rectangular_grid(m(side), m(side), n, n).map_err(text)?;
    let mut cloth = ClothSystem::new(mesh.clone(), sheet).map_err(text)?;
    let rng = Rng::new(cx.count("seed") as u64, 0xC107);
    let start: Vec<V> = mesh
        .rest_positions()
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let shake = 2e-3 * (rng.uniform_f64(i as u32, 0, 0) - 0.5);
            v(p[0] - 0.5 * side, p[1] - 0.5 * side, high + 0.006 + shake)
        })
        .collect();
    cloth.set_positions(&start).map_err(text)?;
    cloth.set_gravity(Acceleration::new(gravity(cx)?));
    cloth.set_drag(Frequency::new(2.0), InverseLength::new(0.2));
    let table = ContactSurface::cylinder(v(0.0, 0.0, 0.0), m(r), m(high)).map_err(text)?;
    let floor = ContactSurface::plane(v(0.0, 0.0, 0.0), v(0.0, 0.0, 1.0)).map_err(text)?;
    cloth.set_contacts(vec![table, floor], Dimensionless::new(0.5));
    let options = ImplicitOptions {
        max_newton: 20,
        max_cg_iterations: 300,
        cg_relative_tolerance: 1e-3,
        // A third of the weight of a point of the mesh.
        force_tolerance: 0.3 * weight * side * side * gravity(cx)? / mesh.vertex_count() as f64,
        regularization: 1e-8,
    };
    let (mut now, mut dt) = (0.0_f64, 0.02_f64);
    while now < cx.time - 1e-9 {
        let before = (cloth.positions(), cloth.velocities());
        let step = dt.min(cx.time - now);
        match cloth.step(Time::new(step), Integrator::BackwardEuler, &options) {
            Ok(_) => {
                now += step;
                dt = (1.5 * dt).min(0.02);
            }
            // A fold that turns over needs shorter steps.
            Err(_) if dt > 1e-4 => {
                cloth.set_positions(&before.0).map_err(text)?;
                cloth.set_velocities(&before.1).map_err(text)?;
                dt *= 0.4;
            }
            Err(e) => return Err(text(e)),
        }
    }
    let p = cloth.positions();
    let tri = mesh.triangles();
    let mut normal = vec![v(0.0, 0.0, 0.0); p.len()];
    for t in tri {
        let k = (p[t[1]] - p[t[0]]).cross(p[t[2]] - p[t[0]]);
        t.iter().for_each(|&i| normal[i] = normal[i] + k);
    }
    // The vertical of the solver is z. Both sides of the cloth are drawn, 1 mm apart.
    let up = |q: V| v(q.x, q.z, -q.y);
    let shift = |d: f64| -> Vec<V> {
        p.iter()
            .zip(&normal)
            .map(|(q, k)| up(*q + k.normalized() * d))
            .collect()
    };
    let count = p.len() as u32;
    let mut s = Surf {
        v: shift(0.0016),
        t: tri.iter().map(|t| t.map(|i| i as u32)).collect(),
    };
    s.v.extend(shift(0.0006));
    s.t.extend(
        tri.iter()
            .map(|t| [t[0], t[2], t[1]].map(|i| i as u32 + count)),
    );
    let wood = stuff::walnut(0.7, 31)?;
    // The cloth lies on the edge only at the points of its mesh; the drawn table is a little smaller so
    // that it does not show between them.
    let (edge, top) = (r - 0.03, high - 0.01);
    let stand = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.15, 0.0),
            (0.15, 0.02),
            (0.03, 0.03),
            (0.03, high - 0.03),
            (edge, high - 0.03),
            (edge, top - 0.012),
            (edge - 0.012, top),
            (0.0, top),
        ],
        96,
    );
    Ok(vec![
        s.round(stuff::linen([0.74, 0.71, 0.64], 0.0012, 32)?)?,
        stand.with(wood)?,
    ]
    .into())
}

/// Bodies, their half sizes (a ball has one) and the paint of each.
struct Yard {
    world: World,
    things: Vec<(usize, usize)>,
}

const BOUNCY: Contact = Contact {
    restitution: 0.2,
    mu_static: 0.5,
    mu_kinetic: 0.4,
};

impl Yard {
    fn new(g: f64) -> Self {
        let a = Acceleration::new;
        let mut world = World::new([a(0.0), a(-g), a(0.0)]);
        world.add_plane(Plane::new([m(0.0); 3], [0.0, 1.0, 0.0], BOUNCY));
        world.iterations = 30;
        Self {
            world,
            things: Vec::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn put(
        &mut self,
        solid: Solid,
        density: f64,
        at: V,
        turn: Quat,
        speed: V,
        spin: [f64; 3],
        colour: usize,
    ) {
        let volume = match solid {
            Solid::Sphere { radius } => 4.0 / 3.0 * PI * radius.value().powi(3),
            Solid::Box { half_extents } => {
                8.0 * half_extents.iter().map(|h| h.value()).product::<f64>()
            }
            Solid::Cylinder {
                radius,
                half_height,
            } => 2.0 * PI * radius.value().powi(2) * half_height.value(),
        };
        let i = self
            .world
            .add_body(RigidBody::new(solid, Mass::new(density * volume), BOUNCY));
        self.world.body_mut(i).set_state(
            [m(at.x), m(at.y), m(at.z)],
            [speed.x, speed.y, speed.z].map(Velocity::new),
            turn,
            spin.map(Quantity::new),
        );
        self.things.push((i, colour));
    }

    fn run(&mut self, time: f64, dt: f64) {
        for _ in 0..(time / dt).round() as usize {
            self.world.step(Time::new(dt));
        }
    }

    fn show(&self, paints: &[Material]) -> Result<Vec<Primitive>, String> {
        let mut parts = Vec::new();
        let mut boxes = vec![(Vec::new(), Vec::new()); paints.len()];
        for &(i, colour) in &self.things {
            let b = self.world.body(i);
            let c = b.center().map(|x| x.value());
            let c = v(c[0], c[1], c[2]);
            match b.shape() {
                Solid::Sphere { radius } => parts.push(ball(c, radius.value(), &paints[colour])),
                Solid::Box { half_extents: h } => {
                    let h = v(h[0].value(), h[1].value(), h[2].value());
                    // The grain runs along the longest side, which is `x` in the frame of the copy.
                    let long = [h.y, h.z]
                        .iter()
                        .enumerate()
                        .fold((0, h.x), |m, (k, &l)| if l > m.1 { (k + 1, l) } else { m })
                        .0;
                    let axis = |k: usize| {
                        let e = [v(1.0, 0.0, 0.0), v(0.0, 1.0, 0.0), v(0.0, 0.0, 1.0)];
                        turned(b.orientation(), e[(k + long) % 3])
                    };
                    let size = [h.x, h.y, h.z];
                    let own = v(size[long], size[(long + 1) % 3], size[(long + 2) % 3]);
                    let (x, y, z) = (axis(0), axis(1), axis(2));
                    let (meshes, copies): &mut (Vec<_>, Vec<_>) = &mut boxes[colour];
                    let cut = 0.03 * size.iter().copied().fold(f64::INFINITY, f64::min);
                    copies.push(HerdCopy {
                        mesh: meshes.len() as u32,
                        rotation: Mat3::from_rows([
                            [x.x, y.x, z.x],
                            [x.y, y.y, z.y],
                            [x.z, y.z, z.z],
                        ]),
                        scale: 1.0,
                        position: c,
                    });
                    meshes.push(shared(Surf::block(own * -1.0, own, cut), false)?);
                }
                Solid::Cylinder { .. } => {}
            }
        }
        for ((meshes, copies), paint) in boxes.into_iter().zip(paints) {
            if !copies.is_empty() {
                parts.push(herd(meshes, copies, paint.clone()));
            }
        }
        Ok(parts)
    }
}

fn turned(q: Quat, p: V) -> V {
    let u = v(q.x, q.y, q.z);
    let t = u.cross(p) * 2.0;
    p + t * q.w + u.cross(t)
}

fn half(x: f64, y: f64, z: f64) -> Solid {
    Solid::Box {
        half_extents: [m(0.5 * x), m(0.5 * y), m(0.5 * z)],
    }
}

fn wall_hit(cx: &Cx) -> Result<Parts, String> {
    let mut yard = Yard::new(gravity(cx)?);
    let (w, h, d) = (0.1, 0.05, 0.05);
    let (rows, cols) = (cx.count("rows"), 8);
    for j in 0..rows {
        for i in 0..cols {
            let z =
                (i as f64 - 0.5 * cols as f64 + if j % 2 == 0 { 0.25 } else { 0.75 }) * (w + 1e-4);
            let at = v(0.0, (j as f64 + 0.5) * h, z);
            yard.put(
                half(d, h, w),
                700.0,
                at,
                Quat::IDENTITY,
                v(0.0, 0.0, 0.0),
                [0.0; 3],
                (i + j) % 2,
            );
        }
    }
    let r = 0.5 * cx.get("ball");
    let solid = Solid::Sphere { radius: m(r) };
    let speed = cx.get("speed");
    let start = v(-0.45, 0.45 * rows as f64 * h, 0.03);
    yard.put(
        solid,
        cx.get("density"),
        start,
        Quat::IDENTITY,
        v(speed, 1.0, 0.0),
        [0.0; 3],
        2,
    );
    yard.run(cx.time, 1.0 / 600.0);
    let paints = [
        stuff::pine(0.35, 33)?,
        stuff::oak(0.35, 34)?,
        metal("Fe", 0.25)?,
    ];
    Ok(yard.show(&paints)?.into())
}

fn dominoes(cx: &Cx) -> Result<Parts, String> {
    let mut yard = Yard::new(gravity(cx)?);
    let (h, w, d) = (0.048, 0.024, 0.0075);
    let n = cx.count("count");
    let gap = cx.get("gap") * 1e-3;
    // Along an S of two arcs.
    let radius = 0.5 * n as f64 * gap / 2.6;
    for i in 0..n {
        let s = (i as f64 - 0.5 * (n as f64 - 1.0)) * gap;
        let a = s.abs() / radius;
        let sign = s.signum();
        let at = v(
            sign * radius * a.sin(),
            0.5 * h,
            sign * radius * (1.0 - a.cos()),
        );
        let turn = Quat::from_axis_angle([0.0, 1.0, 0.0], -a);
        // The first one gets a push at its top.
        let (speed, spin) = if i == 0 {
            let forward = v(a.cos(), 0.0, a.sin());
            let w = 6.0;
            (forward * (0.5 * h * w), [a.sin() * w, 0.0, -a.cos() * w])
        } else {
            (v(0.0, 0.0, 0.0), [0.0; 3])
        };
        yard.put(half(d, h, w), 1100.0, at, turn, speed, spin, i % 3);
    }
    yard.run(cx.time, 1.0 / 800.0);
    let paints = [
        paint([0.6, 0.04, 0.03])?,
        paint([0.75, 0.72, 0.65])?,
        paint([0.03, 0.1, 0.4])?,
    ];
    Ok(yard.show(&paints)?.into())
}

/// Rigid bodies in free fall, seen at even times: the turn about the middle axis tips over.
fn flipping_card(cx: &Cx) -> Result<Parts, String> {
    let g = gravity(cx)?;
    let size = v(0.075, 0.15, 0.008);
    let shots = cx.count("shots").max(1);
    let flight = cx.get("flight");
    let spin = cx.get("spin") * 2.0 * PI;
    let mut parts = Vec::new();
    let paints = [paint([0.02, 0.02, 0.025])?, paint([0.05, 0.25, 0.6])?];
    let mut body = RigidBody::new(half(size.x, size.y, size.z), Mass::new(0.17), BOUNCY);
    // Middle axis: x, with a tilt of a degree, which no throw avoids.
    let tilt = 0.02;
    body.set_state(
        [m(0.0); 3],
        [Velocity::new(0.0); 3],
        Quat::IDENTITY,
        [spin, spin * tilt, spin * tilt].map(Quantity::new),
    );
    let mut now = 0.0;
    for i in 0..shots {
        let t = flight * (i as f64 + 0.5) / shots as f64;
        while now < t {
            let dt = 1e-3_f64.min(t - now).max(1e-9);
            body.advance_rotation(dt);
            now += dt;
        }
        let rise = 0.5 * g * flight;
        let c = v(
            1.1 * (t / flight - 0.5),
            0.15 + rise * t - 0.5 * g * t * t,
            0.0,
        );
        let q = body.orientation();
        for (k, (lo, hi)) in [(-0.5, 0.0), (0.0, 0.5)].into_iter().enumerate() {
            let mut s = Surf::cuboid(
                v(-0.5 * size.x, -0.5 * size.y, lo * size.z),
                v(0.5 * size.x, 0.5 * size.y, hi * size.z),
            );
            s.map(|p| c + turned(q, p));
            parts.push(s.with(paints[k].clone())?);
        }
    }
    Ok(parts.into())
}

fn grain_pile(cx: &Cx) -> Result<Parts, String> {
    let g = gravity(cx)?;
    let r = 0.5e-3 * cx.get("grain");
    let friction = cx.get("friction");
    let one = Dimensionless::new;
    // Softer than glass (2 MPa) so that the steps can be longer; the pile does not notice as long as the
    // dents stay far below the size of a grain.
    let stuff = granular::Material::new(
        Pressure::new(2.0e6),
        one(0.25),
        one(0.3),
        one(friction),
        one(cx.get("rolling")),
    );
    let a = Acceleration::new;
    let mut world = granular::World::new(stuff, [a(0.0), a(-g), a(0.0)]);
    world.add_wall(granular::Wall::plane([m(0.0); 3], [0.0, 1.0, 0.0], stuff));
    let mass = 2500.0 * 4.0 / 3.0 * PI * r.powi(3);
    let rng = Rng::new(cx.count("seed") as u64, 0x5A4D);
    // The time of contact is some hundred microseconds; twenty steps in it.
    let wave = (2.0e6 / 2500.0_f64).sqrt();
    let dt = 0.25 * r / wave;
    let count = cx.count("count");
    // Grains fall from a spout, layer after layer.
    let layer = 7;
    let every = 2.3 * r / 0.5;
    let mut next = 0;
    let mut t = 0.0;
    let end = cx.time;
    let mut tint = Vec::new();
    while t < end {
        while next < count && (next / layer) as f64 * every <= t {
            let k = next % layer;
            let u = |c| rng.uniform_f64(next as u32, 0, c) - 0.5;
            let q = if k == 0 { 0.0 } else { 2.15 * r };
            let angle = PI / 3.0 * k as f64 + (next / layer) as f64;
            let at = [
                m(q * angle.cos() + 0.1 * r * u(0)),
                m(cx.get("fall") * 1e-3),
                m(q * angle.sin() + 0.1 * r * u(1)),
            ];
            let size = r * (1.0 + 0.2 * u(2));
            let still = Velocity::new(0.0);
            world.add_particle(granular::Particle::new(
                m(size),
                Mass::new(mass * (size / r).powi(3)),
                at,
                [still, Velocity::new(-0.5), still],
            ));
            tint.push(next % 4);
            next += 1;
        }
        world.step(Time::new(dt));
        t += dt;
    }
    let paints = [
        coat(rgb::reflectance([0.6, 0.42, 0.2]), "N-BK7", Vec::new(), 0.3)?,
        coat(
            rgb::reflectance([0.7, 0.55, 0.32]),
            "N-BK7",
            Vec::new(),
            0.3,
        )?,
        coat(
            rgb::reflectance([0.45, 0.28, 0.13]),
            "N-BK7",
            Vec::new(),
            0.3,
        )?,
        coat(
            rgb::reflectance([0.75, 0.68, 0.55]),
            "N-BK7",
            Vec::new(),
            0.3,
        )?,
    ];
    let parts: Vec<Primitive> = world
        .particles()
        .iter()
        .zip(&tint)
        .map(|(p, k)| {
            let c = p.position().map(|x| x.value());
            ball(v(c[0], c[1], c[2]), p.radius().value(), &paints[*k])
        })
        .collect();
    Ok(parts.into())
}

/// Bar on two posts.
fn frame(wide: f64, high: f64, deep: f64) -> Surf {
    let t = 0.012;
    let mut s = Surf::cuboid(v(-0.5 * wide, high, -t), v(0.5 * wide, high + 2.0 * t, t));
    for x in [-0.5 * wide - 2.0 * t, 0.5 * wide] {
        s.add(Surf::cuboid(
            v(x, 0.0, -t),
            v(x + 2.0 * t, high + 2.0 * t, t),
        ));
        s.add(Surf::cuboid(v(x, 0.0, -deep), v(x + 2.0 * t, 2.0 * t, -t)));
        s.add(Surf::cuboid(v(x, 0.0, t), v(x + 2.0 * t, 2.0 * t, deep)));
    }
    s
}

fn pendulum_wave(cx: &Cx) -> Result<Parts, String> {
    let g = gravity(cx)?;
    let n = cx.count("count").max(2);
    let swing = cx.get("swing").to_radians();
    // The longest swings `least` times in a minute, each next one once more: after a minute all are
    // together again.
    let least = cx.get("least");
    let high = 0.75;
    let mut parts = vec![frame(0.05 * (n as f64 + 1.0), high, 0.2).with(stuff::walnut(0.6, 35)?)?];
    let steel = metal("Cr", 0.08)?;
    let mut strings = Surf::default();
    for i in 0..n {
        let period = 60.0 / (least + i as f64);
        // Length for the earth: other gravity makes the wave run at another speed.
        let long = 9.806_65 * (period / (2.0 * PI)).powi(2);
        let p = Pendulum::new(m(long), Acceleration::new(g)).map_err(text)?;
        let (mut a, mut w) = (Dimensionless::new(swing), Quantity::new(0.0));
        let steps = (cx.time / 1e-3).round() as usize;
        for _ in 0..steps {
            (a, w) = p.verlet_step(a, w, Time::new(1e-3));
        }
        let (s, c) = a.value().sin_cos();
        let top = v(0.05 * (i as f64 - 0.5 * (n as f64 - 1.0)), high, 0.0);
        let end = top + v(0.0, -long * c, long * s);
        strings.add(Surf::tube(&[top, end], 6, |_| 4e-4));
        parts.push(ball(end, 0.018, &steel));
    }
    parts.push(strings.with(matte([0.6; 3]))?);
    Ok(parts.into())
}

fn hanging_chain(cx: &Cx) -> Result<Parts, String> {
    let (wide, high) = (0.9, 0.7);
    let sag = cx.get("sag");
    // Parameter of the chain from its sag: `s = a (cosh(w/2a) − 1)`.
    let (mut lo, mut hi) = (0.02, 1e3);
    for _ in 0..200 {
        let a = f64::sqrt(lo * hi);
        if a * ((0.5 * wide / a).cosh() - 1.0) > sag {
            lo = a
        } else {
            hi = a
        }
    }
    let a = lo;
    let curve =
        CatenaryCurve::through_supports(m(a), [m(-0.5 * wide), m(high)], [m(0.5 * wide), m(high)])
            .map_err(text)?;
    let link = 0.024;
    let (r, wire) = (0.0085, 0.0021);
    let pitch = link - 2.0 * wire;
    let long = curve.arc_length(m(-0.5 * wide), m(0.5 * wide)).value();
    let count = (long / pitch) as usize;
    let mut s = Surf::default();
    let x_at = |arc: f64| a * ((arc - 0.5 * long) / a).asinh();
    for i in 0..count {
        let arc = (i as f64 + 0.5) * long / count as f64;
        let x = x_at(arc);
        let slope = (x / a).sinh();
        let along = v(1.0, slope, 0.0).normalized();
        let flat = if i % 2 == 0 {
            v(0.0, 0.0, 1.0)
        } else {
            v(0.0, 0.0, 1.0).cross(along)
        };
        let c = v(x, curve.height(m(x)).value(), 0.0);
        // Oval of two half circles and straight sides.
        let straight = 0.5 * link - r;
        s.add(Surf::grid(40, 10, true, |u, w| {
            let (sin, cos) = (2.0 * PI * u).sin_cos();
            let mid =
                along * ((r - wire) * cos + straight * cos.signum()) + flat * ((r - wire) * sin);
            let out = along * cos + flat * sin;
            let (sb, cb) = (-2.0 * PI * w).sin_cos();
            c + mid + out * (wire * cb) + along.cross(flat) * (wire * sb)
        }));
    }
    let posts = frame(wide, high, 0.15);
    Ok(vec![
        s.with(metal("Fe", 0.15)?)?,
        posts.with(matte([0.3, 0.3, 0.32]))?,
    ]
    .into())
}

fn bouncing_ball(cx: &Cx) -> Result<Parts, String> {
    let r = 0.5e-3 * cx.get("ball");
    let body = ImpactBody {
        mass: Mass::new(0.058),
        radius: m(r),
        inertia_factor: 0.55,
        restitution: cx.get("restitution"),
        friction: cx.get("friction"),
    };
    let g = gravity(cx)?;
    let drop = (2.0 * g * cx.get("height")).sqrt();
    let start = ImpactState {
        tangential_velocity: Velocity::new(cx.get("speed")),
        normal_velocity: Velocity::new(-drop),
        angular_velocity: Quantity::new(cx.get("spin") * 2.0 * PI),
    };
    let run = simulate_bounce_sequence(start, &body, Acceleration::new(g), 6).map_err(text)?;
    let felt = stuff::linen([0.55, 0.65, 0.08], 0.0016, 36)?;
    let every = cx.get("flash") * 1e-3;
    let mut parts = Vec::new();
    let x0 = -0.9;
    // The fall before the first bounce.
    let fall = drop / g;
    let mut t = 0.0;
    while t < fall {
        let y = cx.get("height") - 0.5 * g * t * t;
        parts.push(ball(
            v(x0 - cx.get("speed") * (fall - t), y + r, 0.0),
            r,
            &felt,
        ));
        t += every;
    }
    let mut next = t - fall;
    for p in run.points.windows(2) {
        let (a, b) = (p[0].time.value(), p[1].time.value());
        next = next.max(a);
        while next >= a && next < b {
            let k = (next - a) / (b - a);
            let mix = |a: f64, b: f64| a + (b - a) * k;
            let c = v(
                x0 + mix(p[0].x.value(), p[1].x.value()),
                mix(p[0].z.value(), p[1].z.value()) + r,
                0.0,
            );
            parts.push(ball(c, r, &felt));
            next += every;
        }
    }
    Ok(parts.into())
}

fn bent_ruler(cx: &Cx) -> Result<Parts, String> {
    let (long, w, thick) = (0.3, 0.028, 0.001);
    let squeeze = cx.get("squeeze") * 1e-2;
    // Spring steel.
    let stiff = 200e9 * w * thick * thick * thick / 12.0;
    let state =
        pinned_elastica_from_shortening(m(squeeze), Quantity::new(stiff), m(long)).map_err(text)?;
    let shape = elastica_shape(&state, 160).map_err(text)?;
    let end = shape.last().map_or(long, |p| p.0.value());
    let y0 = 0.03;
    let points: Vec<V> = shape
        .iter()
        .map(|(x, y)| v(x.value() - 0.5 * end, y.value().abs() + y0, 0.0))
        .collect();
    let n = points.len();
    // Strip along the curve: a box section carried from point to point.
    let mut s = Surf::grid(4, n - 1, true, |u, b| {
        let i = (b * (n - 1) as f64).round() as usize;
        let t = (points[(i + 1).min(n - 1)] - points[i.saturating_sub(1)]).normalized();
        let up = v(-t.y, t.x, 0.0);
        let k = (u * 4.0).round() as usize;
        let (a, z) = [(1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), (-1.0, 1.0)][k];
        points[i] + up * (0.5 * a * thick) + v(0.0, 0.0, 0.5 * z * w)
    });
    s.t.iter_mut().for_each(|t| t.swap(1, 2));
    let mut jaws = Surf::default();
    for side in [-1.0, 1.0] {
        let x = side * (0.5 * end + 0.012);
        jaws.add(Surf::cuboid(
            v(x - 0.012, 0.0, -0.03),
            v(x + 0.012, 0.055, 0.03),
        ));
    }
    Ok(vec![
        s.with(metal("Fe", 0.12)?)?,
        jaws.with(matte([0.1, 0.16, 0.3]))?,
    ]
    .into())
}

fn whip(cx: &Cx) -> Result<Parts, String> {
    let long = cx.get("length");
    let drive = 0.25;
    let run = simulate_whip(
        &WhipConfig {
            length: m(long),
            root_radius: m(0.012),
            taper_fraction: Dimensionless::new(cx.get("taper")),
            density: Quantity::new(1200.0),
            youngs_modulus: Pressure::new(1.0e7),
            beads: 28,
            drive_amplitude: Dimensionless::new(1.6),
            drive_frequency: Quantity::new(2.0 * PI / drive),
            drive_time: Time::new(drive),
            free_time: Time::new(0.25),
        },
        1,
    )
    .map_err(text)?;
    let snap = run
        .snapshots
        .iter()
        .min_by(|a, b| {
            (a.time.value() - cx.time)
                .abs()
                .total_cmp(&(b.time.value() - cx.time).abs())
        })
        .ok_or("no shape")?;
    let path: Vec<V> = snap
        .nodes
        .iter()
        .map(|(x, z)| v(x.value() - 0.3 * long, z.value() + 1.1 * long, 0.0))
        .collect();
    let (n, taper) = (path.len() as f64, cx.get("taper"));
    let cord = Surf::tube(&path, 12, |j| 0.012 * (1.0 - taper * j as f64 / n));
    Ok(vec![cord.with(matte([0.25, 0.1, 0.04]))?].into())
}

/// Cracks of a layer that shrinks as it dries on a ground that holds it. Points of mud are tied to their
/// neighbours by springs that shrink, and to the ground by weaker ones; the most stretched tie breaks first.
/// Returns the points, their shifts, and the broken ties.
type Mud = (Vec<[f64; 2]>, Vec<[f64; 2]>, Vec<(usize, usize)>);
fn dry(half: f64, step: f64, hold: f64, shrink: f64, strength: f64, seed: u64) -> Mud {
    let n = (2.0 * half / step) as usize;
    let rng = Rng::new(seed, 0x3D0D);
    // One point in each cell of a grid, anywhere in it: no direction is preferred.
    let points: Vec<[f64; 2]> = (0..n * n)
        .map(|i| {
            let u = |k| 0.15 + 0.7 * rng.uniform_f64(i as u32, 0, k);
            [
                ((i % n) as f64 + u(0)) * step - half,
                ((i / n) as f64 + u(1)) * step - half,
            ]
        })
        .collect();
    let far = 1.65 * step;
    let mut ties: Vec<(usize, usize, f64, f64)> = Vec::new();
    for i in 0..n * n {
        for dj in 0..=2usize {
            for di in -2i64..=2 {
                if dj == 0 && di <= 0 {
                    continue;
                }
                let (a, b) = ((i % n) as i64 + di, i / n + dj);
                if !(0..n as i64).contains(&a) || b >= n {
                    continue;
                }
                let j = a as usize + n * b;
                let d = (points[i][0] - points[j][0]).hypot(points[i][1] - points[j][1]);
                if d < far {
                    // Flaws make some ties weaker (spread 15 %).
                    let u = rng.uniform_f64(i as u32, j as u32, 7) - 0.5;
                    ties.push((i, j, d, strength * (1.0 + 0.3 * u)));
                }
            }
        }
    }
    let mut near: Vec<Vec<usize>> = vec![Vec::new(); n * n];
    for (k, t) in ties.iter().enumerate() {
        near[t.0].push(k);
        near[t.1].push(k);
    }
    let mut whole = vec![true; ties.len()];
    let mut shift = vec![[0.0; 2]; n * n];
    let stretch = |k: usize, shift: &[[f64; 2]], dry: f64| {
        let (i, j, d, _) = ties[k];
        let x: [f64; 2] =
            std::array::from_fn(|c| points[j][c] + shift[j][c] - points[i][c] - shift[i][c]);
        let l = x[0].hypot(x[1]);
        (l / d - (1.0 - dry), [x[0] / l, x[1] / l])
    };
    let stages = 30;
    for stage in 1..=stages {
        let dry = shrink * f64::from(stage) / f64::from(stages);
        loop {
            for _ in 0..24 {
                // Over-relaxed sweeps over the balance of each point.
                for i in 0..n * n {
                    let (mut f, mut stiff) = ([-hold * shift[i][0], -hold * shift[i][1]], hold);
                    for &k in &near[i] {
                        if whole[k] {
                            let (e, u) = stretch(k, &shift, dry);
                            let sign = if ties[k].0 == i { 1.0 } else { -1.0 };
                            // Springs with unit stiffness times the mean spacing.
                            (0..2).for_each(|c| f[c] += sign * e * step * u[c]);
                            stiff += 0.6;
                        }
                    }
                    (0..2).for_each(|c| shift[i][c] += 1.3 * f[c] / stiff);
                }
            }
            // The worst few per cent of the overloaded ties break, then the rest finds a new balance.
            let mut over: Vec<(f64, usize)> = (0..ties.len())
                .into_par_iter()
                .filter(|&k| whole[k])
                .map(|k| (stretch(k, &shift, dry).0 / ties[k].3, k))
                .filter(|x| x.0 > 1.0)
                .collect();
            if over.is_empty() {
                break;
            }
            over.sort_by(|a, b| b.0.total_cmp(&a.0));
            let few = (over.len() / 12).max(1);
            over[..few].iter().for_each(|x| whole[x.1] = false);
        }
    }
    let broken = (0..ties.len())
        .filter(|&k| !whole[k])
        .map(|k| (ties[k].0, ties[k].1))
        .collect();
    (points, shift, broken)
}

fn mud_cracks(cx: &Cx) -> Result<Parts, String> {
    let half = 0.5 * cx.get("size");
    let deep = cx.get("thickness") * 1e-2;
    let step = half / 32.0;
    // A layer is held by the ground over a length of a few times its thickness: `k_ground/k_tie = (step/h)²`.
    let hold = (step / (3.0 * deep)).powi(2);
    let seed = cx.count("seed") as u64;
    let (points, shift, broken) = dry(
        half,
        step,
        hold,
        cx.get("shrink") * 1e-2,
        cx.get("strength") * 1e-2,
        seed,
    );
    let n = (2.0 * half / step) as usize;
    let mut cut: std::collections::HashMap<usize, Vec<usize>> = std::collections::HashMap::new();
    for (i, j) in broken {
        cut.entry(i).or_default().push(j);
        cut.entry(j).or_default().push(i);
    }
    let cells = 700;
    let height = |x: f64, z: f64| {
        // Nearest points: the piece of mud that the place belongs to.
        let (a, b) = (((x + half) / step) as i64, ((z + half) / step) as i64);
        let mut list: Vec<(f64, usize)> = Vec::with_capacity(25);
        for j in b - 2..=b + 2 {
            for i in a - 2..=a + 2 {
                if (0..n as i64).contains(&i) && (0..n as i64).contains(&j) {
                    let k = i as usize + n * j as usize;
                    list.push(((points[k][0] - x).hypot(points[k][1] - z), k));
                }
            }
        }
        list.sort_by(|a, b| a.0.total_cmp(&b.0));
        let Some(&(_, own)) = list.first() else {
            return deep;
        };
        // Distance to the walls towards neighbours that broke away, less half the gap.
        let mut wall = f64::INFINITY;
        if let Some(gone) = cut.get(&own) {
            for &j in gone {
                let d = [points[j][0] - points[own][0], points[j][1] - points[own][1]];
                let l = d[0].hypot(d[1]);
                let mid = [
                    0.5 * (points[j][0] + points[own][0]),
                    0.5 * (points[j][1] + points[own][1]),
                ];
                let to_wall = ((mid[0] - x) * d[0] + (mid[1] - z) * d[1]) / l;
                let open = ((shift[j][0] - shift[own][0]) * d[0]
                    + (shift[j][1] - shift[own][1]) * d[1])
                    / l;
                wall = wall.min(to_wall - 0.5 * open.max(0.0));
            }
        }
        let grain = 0.012 * deep * noise(seed, v(x, 0.0, z) * (30.0 / deep / 10.0), 4);
        if wall <= 0.0 {
            0.05 * deep
        } else {
            // Edges dry first and are rounded.
            deep * (1.0 - 0.15 * (-wall / (0.06 * deep)).exp()) + grain
        }
    };
    let rows: Vec<Vec<f64>> = (0..=cells)
        .into_par_iter()
        .map(|j| {
            let z = half * (1.0 - 2.0 * j as f64 / cells as f64);
            (0..=cells)
                .map(|i| height(half * (2.0 * i as f64 / cells as f64 - 1.0), z))
                .collect()
        })
        .collect();
    let at = |t: f64| ((t / half + 1.0) * 0.5 * cells as f64).round() as usize;
    let s = Surf::heights((half, half), (cells, cells), |x, z| {
        rows[cells - at(z)][at(x)]
    });
    Ok(vec![s.with(stuff::mud("soil_playa_mud_2001", 37)?)?].into())
}

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

pub(crate) static ENTRIES: &[Phenomenon] = &[
    Phenomenon {
        id: "tablecloth",
        label: "丸い台に掛けた布",
        group: Group::Matter,
        terms: &["PH-04-063", "PH-04-062"],
        about: "布の曲げと重さの釣り合いでひだができる。布どうしの接触は扱わない",
        inputs: &[
            input("side", "布の一辺", "m", 1.0, 0.5, 1.4),
            input("weight", "布の重さ", "g/m²", 180.0, 40.0, 800.0),
            input("stiffness", "曲げにくさ", "µN·m", 60.0, 5.0, 2000.0),
            SEED,
        ],
        duration: Some(1.6),
        view: View::new([0.9, 0.85, 1.4], [0.0, 0.28, 0.0], 32.0, Light::Overcast),
        build: tablecloth,
    },
    Phenomenon {
        id: "wall_hit",
        label: "ボールで崩れる積み木の壁",
        group: Group::Matter,
        terms: &["PH-03-055", "PH-03-020", "PH-03-024"],
        about: "剛体の衝突と摩擦を解く。木片は割れない",
        inputs: &[
            input("rows", "段の数", "1", 8.0, 1.0, 14.0),
            input("ball", "ボールの直径", "m", 0.1, 0.03, 0.2),
            input("density", "ボールの密度", "kg/m³", 7800.0, 100.0, 11000.0),
            input("speed", "ボールの速さ", "m/s", 6.0, 0.5, 20.0),
        ],
        duration: Some(0.6),
        view: View::new(
            [-0.75, 0.55, 1.15],
            [0.12, 0.17, 0.0],
            38.0,
            Light::Day(50.0, 130.0),
        ),
        build: wall_hit,
    },
    Phenomenon {
        id: "dominoes",
        label: "ドミノ倒し",
        group: Group::Matter,
        terms: &["PH-03-053", "PH-03-055"],
        about: "倒れた一枚が次を押す。間隔で伝わる速さが変わる",
        inputs: &[
            input("count", "枚数", "1", 40.0, 2.0, 80.0),
            input("gap", "間隔", "mm", 24.0, 12.0, 45.0),
        ],
        duration: Some(1.2),
        view: View::new([-0.2, 0.42, 0.75], [0.0, 0.01, 0.0], 40.0, Light::Studio),
        build: dominoes,
    },
    Phenomenon {
        id: "flipping_card",
        label: "投げると裏返る板（中間軸の定理）",
        group: Group::Matter,
        terms: &["PH-03-049", "PH-03-006"],
        about: "中くらいの長さの軸で回すと、ひとりでにひっくり返る。飛ぶ間を等しい時間ごとに写す",
        inputs: &[
            input("spin", "回る速さ", "回/s", 3.0, 0.2, 10.0),
            input("flight", "飛ぶ時間", "s", 0.7, 0.2, 1.5),
            input("shots", "写す回数", "1", 11.0, 1.0, 30.0),
        ],
        duration: None,
        view: View::new([0.0, 0.5, 2.0], [0.0, 0.42, 0.0], 38.0, Light::Overcast),
        build: flipping_card,
    },
    Phenomenon {
        id: "grain_pile",
        label: "積もる粒の山",
        group: Group::Matter,
        terms: &["PH-04-060", "PH-04-023", "PH-04-058"],
        about: "粒を一つずつ落とし、接触の力と摩擦を解く。摩擦が山の傾きを決める",
        inputs: &[
            input("count", "粒の数", "1", 500.0, 10.0, 2500.0),
            input("grain", "粒の直径", "mm", 5.0, 1.0, 10.0),
            input("friction", "摩擦係数", "1", 0.5, 0.0, 1.2),
            input("rolling", "転がりにくさ", "1", 0.2, 0.0, 0.5),
            input("fall", "落とす高さ", "mm", 50.0, 20.0, 200.0),
            SEED,
        ],
        duration: Some(2.4),
        view: View::new([0.0, 0.07, 0.2], [0.0, 0.018, 0.0], 30.0, Light::Studio),
        build: grain_pile,
    },
    Phenomenon {
        id: "pendulum_wave",
        label: "振り子の波",
        group: Group::Matter,
        terms: &["PH-03-015", "PH-03-016"],
        about: "長さの違う振り子がずれていき、波の形が現れては消える。一分で元にそろう",
        inputs: &[
            input("count", "振り子の数", "1", 15.0, 2.0, 24.0),
            input("least", "一番長い振り子の一分の回数", "1", 40.0, 36.0, 60.0),
            input("swing", "はじめの角度", "°", 20.0, 1.0, 60.0),
        ],
        duration: Some(60.0),
        view: View::new([0.9, 0.95, 1.2], [0.0, 0.33, 0.0], 36.0, Light::Studio),
        build: pendulum_wave,
    },
    Phenomenon {
        id: "hanging_chain",
        label: "たるんだ鎖",
        group: Group::Matter,
        terms: &["PH-03-043", "PH-03-042"],
        about: "自分の重さで垂れる鎖は懸垂線になる",
        inputs: &[input("sag", "たるみ", "m", 0.35, 0.02, 0.6)],
        duration: None,
        view: View::new([0.0, 0.5, 1.7], [0.0, 0.42, 0.0], 36.0, Light::Studio),
        build: hanging_chain,
    },
    Phenomenon {
        id: "bouncing_ball",
        label: "はずむボールの連続写真",
        group: Group::Matter,
        terms: &["PH-03-021", "PH-03-058", "PH-03-005"],
        about: "跳ね返り係数で高さが減り、床の摩擦で回転がつく",
        inputs: &[
            input("height", "落とす高さ", "m", 0.9, 0.1, 2.0),
            input("speed", "横の速さ", "m/s", 0.7, 0.0, 3.0),
            input("spin", "はじめの回転", "回/s", 0.0, -20.0, 20.0),
            input("restitution", "跳ね返り係数", "1", 0.75, 0.0, 1.0),
            input("friction", "床の摩擦", "1", 0.5, 0.0, 1.0),
            input("ball", "直径", "mm", 67.0, 10.0, 300.0),
            input("flash", "写す間隔", "ms", 40.0, 5.0, 200.0),
        ],
        duration: None,
        view: View::new([0.0, 0.6, 3.0], [0.0, 0.47, 0.0], 32.0, Light::Studio),
        build: bouncing_ball,
    },
    Phenomenon {
        id: "bent_ruler",
        label: "押されて曲がった鋼の定規",
        group: Group::Matter,
        terms: &["PH-04-012", "PH-04-013", "PH-04-001"],
        about: "両端を押すと、ある力で急に横へ曲がる。曲がった後の形はエラスティカの厳密解",
        inputs: &[input("squeeze", "縮めた長さ", "cm", 5.0, 0.05, 20.0)],
        duration: None,
        view: View::new([0.1, 0.17, 0.5], [0.0, 0.065, 0.0], 32.0, Light::Studio),
        build: bent_ruler,
    },
    Phenomenon {
        id: "whip",
        label: "振ったむち",
        group: Group::Matter,
        terms: &["PH-03-059"],
        about: "根元の動きが細い先へ伝わって速くなる",
        inputs: &[
            input("length", "長さ", "m", 1.0, 0.5, 2.0),
            input("taper", "先の細さ", "1", 0.85, 0.0, 0.95),
        ],
        duration: Some(0.5),
        view: View::new([0.3, 1.1, 2.6], [0.05, 1.0, 0.0], 40.0, Light::Overcast),
        build: whip,
    },
    Phenomenon {
        id: "mud_cracks",
        label: "ひび割れた泥",
        group: Group::Matter,
        terms: &["PH-04-065", "PH-04-011"],
        about: "乾いて縮む泥が地面に引き止められて割れる。厚い泥ほど大きな板になる。反り返りは扱わない",
        inputs: &[
            input("thickness", "泥の厚さ", "cm", 3.0, 0.5, 10.0),
            input("size", "一辺", "m", 1.0, 0.2, 4.0),
            input("shrink", "乾いて縮む割合", "%", 6.0, 0.0, 20.0),
            input("strength", "割れるまでの伸び", "%", 2.0, 0.5, 10.0),
            SEED,
        ],
        duration: None,
        view: View::new(
            [0.0, 0.55, 0.75],
            [0.0, 0.0, 0.05],
            42.0,
            Light::Day(35.0, 210.0),
        ),
        build: mud_cracks,
    },
];
