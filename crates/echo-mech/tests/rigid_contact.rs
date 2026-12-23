//! Tests for contacts and impulses (`echo_mech::rigid::{collision, world}`): first contact time,
//! rolling and sliding on an incline, the static-friction boundary, a stack at rest, momentum
//! and angular-momentum conservation in a collision, and restitution.
//!
//! Analytic references:
//! - solid sphere rolling down an incline of angle θ: `a = (5/7) g sin θ`; it rolls without
//!   slipping iff `tan θ ≤ (7/2) μ_s` (friction `(2/7) m g sin θ ≤ μ_s m g cos θ`);
//! - box sliding on an incline: `a = g (sin θ − μ_k cos θ)`; it sticks iff `tan θ ≤ μ_s`;
//! - a sphere falling from height `h` with restitution `e`: the post-impact normal speed is
//!   `e` times the pre-impact one (Newton's law of restitution);
//! - first contact of a body moving at constant velocity with a plane: `t = gap / (−n·v)`
//!   for a point (sphere: the centre's distance minus the radius; box: the lowest corner).
//!
//! Gravity uses standard gravity `g₀ = 9.80665 m s⁻²` (exact by definition, CGPM 1901).
//!
//! Terms: PH-03-020, PH-03-021, PH-03-022, PH-03-025, PH-03-026, PH-03-037, PH-03-055

use echo_core::units::{Acceleration, Length, Mass, Time, Velocity};
use echo_mech::rigid::AngularVelocity;
use echo_mech::rigid::body::{Material, RigidBody, Shape};
use echo_mech::rigid::collision::first_contact_time;
use echo_mech::rigid::quat::Quat;
use echo_mech::rigid::world::{Plane, World};

const G0: f64 = 9.806_65;

fn l(x: f64) -> Length {
    Length::new(x)
}

fn mat(e: f64, mu_s: f64, mu_k: f64) -> Material {
    Material {
        restitution: e,
        mu_static: mu_s,
        mu_kinetic: mu_k,
    }
}

fn gravity() -> [Acceleration; 3] {
    [
        Acceleration::new(0.0),
        Acceleration::new(0.0),
        Acceleration::new(-G0),
    ]
}

/// Incline through the origin with the surface normal `(sin θ, 0, cos θ)`. Downhill is `+x`
/// and downward: `d = (cos θ, 0, −sin θ)`.
fn incline(theta: f64, material: Material) -> (Plane, [f64; 3], [f64; 3]) {
    let n = [theta.sin(), 0.0, theta.cos()];
    let d = [theta.cos(), 0.0, -theta.sin()];
    (Plane::new([l(0.0); 3], n, material), n, d)
}

fn sphere_on_incline(theta: f64, r: f64, mu: Material) -> (World, usize, [f64; 3]) {
    let (plane, n, d) = incline(theta, mu);
    let mut world = World::new(gravity());
    world.add_plane(plane);
    let body = RigidBody::new(Shape::Sphere { radius: l(r) }, Mass::new(1.0), mu);
    let i = world.add_body(body);
    let c = n.map(|x| x * r);
    world.body_mut(i).set_state(
        c.map(l),
        [Velocity::new(0.0); 3],
        Quat::IDENTITY,
        [AngularVelocity::new(0.0); 3],
    );
    (world, i, d)
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn vals(v: [echo_core::units::Velocity; 3]) -> [f64; 3] {
    v.map(|x| x.value())
}

/// Slip speed at the contact point of a sphere of radius `r` resting on a plane with normal `n`.
fn sphere_slip(world: &World, i: usize, n: [f64; 3], r: f64) -> f64 {
    let b = world.body(i);
    let v = vals(b.velocity());
    let w = b.angular_velocity().map(|x| x.value());
    // Contact point offset from the centre: −r n.
    let rc = [-r * n[0], -r * n[1], -r * n[2]];
    let vc = [
        v[0] + w[1] * rc[2] - w[2] * rc[1],
        v[1] + w[2] * rc[0] - w[0] * rc[2],
        v[2] + w[0] * rc[1] - w[1] * rc[0],
    ];
    let vn = dot(vc, n);
    let tang = [vc[0] - vn * n[0], vc[1] - vn * n[1], vc[2] - vn * n[2]];
    dot(tang, tang).sqrt()
}

#[test]
fn first_contact_time_of_a_sphere_and_a_tilted_box_match_analytic() {
    // Sphere, radius 0.5, centre at height 3, falling at 2 m/s: t = (3 − 0.5)/2.
    let plane = Plane::new([l(0.0); 3], [0.0, 0.0, 1.0], mat(0.0, 0.0, 0.0));
    let mut sphere = RigidBody::new(
        Shape::Sphere { radius: l(0.5) },
        Mass::new(1.0),
        mat(0.0, 0.0, 0.0),
    );
    sphere.set_state(
        [l(0.0), l(0.0), l(3.0)],
        [Velocity::new(0.0), Velocity::new(0.0), Velocity::new(-2.0)],
        Quat::IDENTITY,
        [AngularVelocity::new(0.0); 3],
    );
    let t = first_contact_time(&sphere, &plane, 10.0, 1e-12).expect("contact");
    assert!((t - 1.25).abs() < 1e-9, "sphere contact time {t}");

    // Box half-extents (1, 1, 0.5), rotated by 30° about x, centre at height 3, falling at 2 m/s.
    // The lowest corner is at z = 3 − (1·sin 30° + 0.5·cos 30°).
    let phi = std::f64::consts::FRAC_PI_6;
    let axis = [1.0, 0.0, 0.0];
    let mut boxed = RigidBody::new(
        Shape::Box {
            half_extents: [l(1.0), l(1.0), l(0.5)],
        },
        Mass::new(1.0),
        mat(0.0, 0.0, 0.0),
    );
    boxed.set_state(
        [l(0.0), l(0.0), l(3.0)],
        [Velocity::new(0.0), Velocity::new(0.0), Velocity::new(-2.0)],
        Quat::from_axis_angle(axis, phi),
        [AngularVelocity::new(0.0); 3],
    );
    let lowest = 1.0 * phi.sin() + 0.5 * phi.cos();
    let expected = (3.0 - lowest) / 2.0;
    let tb = first_contact_time(&boxed, &plane, 10.0, 1e-12).expect("contact");
    assert!(
        (tb - expected).abs() < 1e-9,
        "box contact time {tb}, expected {expected}"
    );

    // No contact within a short window.
    assert!(first_contact_time(&sphere, &plane, 1.0, 1e-12).is_none());
}

#[test]
fn rolling_sphere_has_the_analytic_acceleration() {
    // tan 20° = 0.364 < (7/2)·0.2 = 0.7, so the sphere rolls without slipping.
    let theta = 20.0_f64.to_radians();
    let r = 0.5;
    let (mut world, i, d) = sphere_on_incline(theta, r, mat(0.0, 0.2, 0.2));
    let dt = Time::new(1e-3);
    let steps = 1000;
    for _ in 0..steps {
        world.step(dt);
    }
    let v = vals(world.body(i).velocity());
    let speed_down = dot(v, d);
    let a = 5.0 / 7.0 * G0 * theta.sin();
    let expected = a * 1.0;
    assert!(
        (speed_down - expected).abs() < 1e-6 * expected,
        "downhill speed {speed_down}, expected {expected}"
    );
    assert!(sphere_slip(&world, i, [theta.sin(), 0.0, theta.cos()], r) < 1e-8);
}

#[test]
fn sliding_box_has_the_analytic_kinetic_friction_acceleration() {
    // Box on a 30° incline, μ_s = μ_k = 0.1 (tan 30° > 0.1, so it slides).
    let theta = 30.0_f64.to_radians();
    let mu = 0.1;
    let (plane, _n, d) = incline(theta, mat(0.0, mu, mu));
    let mut world = World::new(gravity());
    world.add_plane(plane);
    let half = [l(0.5), l(0.5), l(0.1)];
    let body = RigidBody::new(
        Shape::Box { half_extents: half },
        Mass::new(1.0),
        mat(0.0, mu, mu),
    );
    let i = world.add_body(body);
    // Centre at height 0.1 along the normal (the box rests on the incline).
    let n = [theta.sin(), 0.0, theta.cos()];
    world.body_mut(i).set_state(
        n.map(|x| l(0.1 * x)),
        [Velocity::new(0.0); 3],
        Quat::from_axis_angle([0.0, 1.0, 0.0], theta),
        [AngularVelocity::new(0.0); 3],
    );
    world.iterations = 200;
    let dt = Time::new(1e-3);
    for _ in 0..500 {
        world.step(dt);
    }
    let v = vals(world.body(i).velocity());
    let along = dot(v, d);
    let a = G0 * (theta.sin() - mu * theta.cos());
    let expected = a * 0.5;
    assert!(
        (along - expected).abs() < 1e-3 * expected,
        "box downhill speed {along}, expected {expected}"
    );
}

/// Whether a sphere at rest on the incline sticks after one step: the friction needed to
/// stop the contact slip is within the Coulomb cone.
fn sphere_sticks_one_step(theta: f64, mu: f64) -> bool {
    let r = 0.5;
    let (mut world, i, _d) = sphere_on_incline(theta, r, mat(0.0, mu, mu));
    world.step(Time::new(1e-4));
    sphere_slip(&world, i, [theta.sin(), 0.0, theta.cos()], r) < 1e-12
}

#[test]
fn rolling_boundary_is_tan_theta_equal_to_three_and_a_half_mu() {
    for mu in [0.1_f64, 0.3] {
        // Bisection on the sharp one-step criterion.
        let (mut lo, mut hi) = (0.01_f64, 1.4_f64);
        assert!(sphere_sticks_one_step(lo, mu));
        assert!(!sphere_sticks_one_step(hi, mu));
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if sphere_sticks_one_step(mid, mu) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let expected = (3.5 * mu).atan();
        assert!(
            (lo - expected).abs() < 1e-6,
            "μ = {mu}: boundary {lo} rad, expected atan(3.5 μ) = {expected} rad"
        );
    }
}

/// Whether a box at rest on the incline (rotated flat onto it) sticks after one step.
fn box_sticks_one_step(theta: f64, mu: f64, passes: usize) -> bool {
    let (plane, n, _d) = incline(theta, mat(0.0, mu, mu));
    let mut world = World::new(gravity());
    world.add_plane(plane);
    let body = RigidBody::new(
        Shape::Box {
            half_extents: [l(0.5), l(0.5), l(0.1)],
        },
        Mass::new(1.0),
        mat(0.0, mu, mu),
    );
    let i = world.add_body(body);
    world.body_mut(i).set_state(
        n.map(|x| l(0.1 * x)),
        [Velocity::new(0.0); 3],
        Quat::from_axis_angle([0.0, 1.0, 0.0], theta),
        [AngularVelocity::new(0.0); 3],
    );
    world.iterations = passes;
    world.step(Time::new(1e-4));
    let v = vals(world.body(i).velocity());
    let vt = [
        v[0] - dot(v, n) * n[0],
        v[1] - dot(v, n) * n[1],
        v[2] - dot(v, n) * n[2],
    ];
    dot(vt, vt).sqrt() < 1e-10
}

#[test]
fn box_sticks_below_and_slides_above_the_friction_angle() {
    // Away from the boundary (see the ignored test below): tan θ = 0.19 sticks, tan θ = 0.41 slides.
    let mu: f64 = 0.3;
    let base = mu.atan();
    assert!(
        box_sticks_one_step(base - 0.1, mu, 200),
        "should stick well below tan θ = μ"
    );
    assert!(
        !box_sticks_one_step(base + 0.1, mu, 200),
        "should slide well above tan θ = μ"
    );
}

/// Four corner contacts share the load unevenly on a slope, but the box as a whole must slip at
/// the analytic angle atan(μ).
#[test]
fn box_friction_boundary_is_atan_mu() {
    let mu: f64 = 0.3;
    let expected = mu.atan();
    // At the boundary itself every corner is at its limit, so the passes converge slowly there.
    // The boundary must approach the analytic value as the passes increase.
    let mut errors = Vec::new();
    for passes in [1000, 4000] {
        let (mut lo, mut hi) = (0.01_f64, 1.2_f64);
        assert!(box_sticks_one_step(lo, mu, passes) && !box_sticks_one_step(hi, mu, passes));
        for _ in 0..40 {
            let mid = 0.5 * (lo + hi);
            if box_sticks_one_step(mid, mu, passes) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        errors.push((lo - expected).abs());
    }
    assert!(errors[0] < 6e-4 && errors[1] < 1.5e-4, "{errors:?}");
}

/// Different static and kinetic coefficients: between the two friction angles a box at rest
/// stays at rest; above the static angle it slides with a = g (sin θ − μ_k cos θ).
#[test]
fn box_uses_static_friction_at_rest_and_kinetic_friction_when_sliding() {
    let (mu_s, mu_k) = (0.5_f64, 0.2_f64);
    for (theta, slides) in [(0.4_f64, false), (0.55, true)] {
        let material = mat(0.0, mu_s, mu_k);
        let (plane, n, _) = incline(theta, material);
        let mut world = World::new(gravity());
        world.add_plane(plane);
        let i = world.add_body(RigidBody::new(
            Shape::Box {
                half_extents: [l(0.5), l(0.3), l(0.1)],
            },
            Mass::new(1.7),
            material,
        ));
        world.body_mut(i).set_state(
            n.map(|x| l(0.1 * x)),
            [Velocity::new(0.0); 3],
            Quat::from_axis_angle([0.0, 1.0, 0.0], theta),
            [AngularVelocity::new(0.0); 3],
        );
        world.iterations = 1000;
        let (dt, steps) = (1e-4, 200);
        for _ in 0..steps {
            world.step(Time::new(dt));
        }
        let v = vals(world.body(i).velocity());
        let expected = if slides {
            9.80665 * (theta.sin() - mu_k * theta.cos()) * dt * f64::from(steps)
        } else {
            0.0
        };
        let speed = dot(v, v).sqrt();
        assert!(
            (speed - expected).abs() < 1e-8,
            "θ = {theta}: speed {speed}, expected {expected}"
        );
    }
}

#[test]
fn stack_of_three_boxes_stays_at_rest() {
    let mu = 0.5;
    let mut world = World::new(gravity());
    world.add_plane(Plane::new([l(0.0); 3], [0.0, 0.0, 1.0], mat(0.0, mu, mu)));
    let half = [l(0.5), l(0.5), l(0.1)];
    let mut ids = Vec::new();
    for k in 0..3 {
        let body = RigidBody::new(
            Shape::Box { half_extents: half },
            Mass::new(2.0),
            mat(0.0, mu, mu),
        );
        let i = world.add_body(body);
        let z = 0.1 + 0.2 * k as f64;
        world.body_mut(i).set_state(
            [l(0.0), l(0.0), l(z)],
            [Velocity::new(0.0); 3],
            Quat::IDENTITY,
            [AngularVelocity::new(0.0); 3],
        );
        ids.push((i, z));
    }
    world.iterations = 100;
    let dt = Time::new(1e-3);
    let mut max_disp = 0.0_f64;
    let mut max_speed = 0.0_f64;
    for _ in 0..2000 {
        world.step(dt);
        for &(i, z) in &ids {
            let c = world.body(i).center();
            max_disp = max_disp
                .max((c[2].value() - z).abs())
                .max(c[0].value().abs());
            let v = vals(world.body(i).velocity());
            max_speed = max_speed.max(dot(v, v).sqrt());
        }
    }
    assert!(max_disp < 1e-6, "max displacement {max_disp} m");
    assert!(max_speed < 1e-6, "max speed {max_speed} m/s");
}

#[test]
fn collision_conserves_momentum_and_angular_momentum() {
    // Two boxes with spin and offset overlap, friction and restitution on, no gravity.
    let mut world = World::new([
        Acceleration::new(0.0),
        Acceleration::new(0.0),
        Acceleration::new(0.0),
    ]);
    world.iterations = 60;
    let m_a = 2.0;
    let m_b = 1.0;
    let mut a = RigidBody::new(
        Shape::Box {
            half_extents: [l(0.5), l(0.5), l(0.5)],
        },
        Mass::new(m_a),
        mat(0.5, 0.3, 0.3),
    );
    a.set_state(
        [l(-0.45), l(0.0), l(0.0)],
        [Velocity::new(1.0), Velocity::new(0.2), Velocity::new(0.0)],
        Quat::IDENTITY,
        [
            AngularVelocity::new(0.0),
            AngularVelocity::new(0.0),
            AngularVelocity::new(0.5),
        ],
    );
    let mut b = RigidBody::new(
        Shape::Box {
            half_extents: [l(0.5), l(0.5), l(0.5)],
        },
        Mass::new(m_b),
        mat(0.5, 0.3, 0.3),
    );
    b.set_state(
        [l(0.45), l(0.2), l(0.1)],
        [Velocity::new(-1.0), Velocity::new(-0.1), Velocity::new(0.0)],
        Quat::IDENTITY,
        [
            AngularVelocity::new(0.3),
            AngularVelocity::new(0.0),
            AngularVelocity::new(0.0),
        ],
    );
    let ia = world.add_body(a);
    let ib = world.add_body(b);

    let total = |w: &World| -> ([f64; 3], [f64; 3]) {
        let mut p = [0.0; 3];
        let mut lt = [0.0; 3];
        for i in [ia, ib] {
            let body = w.body(i);
            let m = body.mass().value();
            let v = vals(body.velocity());
            let c = body.center().map(|x| x.value());
            let spin = body.angular_momentum().map(|x| x.value());
            for k in 0..3 {
                p[k] += m * v[k];
            }
            // x × (m v) + spin
            lt[0] += c[1] * m * v[2] - c[2] * m * v[1] + spin[0];
            lt[1] += c[2] * m * v[0] - c[0] * m * v[2] + spin[1];
            lt[2] += c[0] * m * v[1] - c[1] * m * v[0] + spin[2];
        }
        (p, lt)
    };
    let (p0, l0) = total(&world);
    world.step(Time::new(1e-4));
    let (p1, l1) = total(&world);
    // The contact must have acted (otherwise the test is vacuous).
    let va = vals(world.body(ia).velocity());
    assert!((va[0] - 1.0).abs() > 1e-3, "the boxes did not collide");
    for k in 0..3 {
        assert!(
            (p1[k] - p0[k]).abs() < 1e-10,
            "momentum[{k}] changed by {}",
            p1[k] - p0[k]
        );
        assert!(
            (l1[k] - l0[k]).abs() < 1e-7,
            "angular momentum[{k}] changed by {}",
            l1[k] - l0[k]
        );
    }
}

#[test]
fn restitution_sets_the_post_impact_speed() {
    // Sphere dropped on a horizontal plane with e = 0.5, no friction.
    let e = 0.5;
    let plane = Plane::new([l(0.0); 3], [0.0, 0.0, 1.0], mat(e, 0.0, 0.0));
    let mut world = World::new(gravity());
    world.add_plane(plane);
    let body = RigidBody::new(
        Shape::Sphere { radius: l(0.05) },
        Mass::new(1.0),
        mat(e, 0.0, 0.0),
    );
    let i = world.add_body(body);
    world.body_mut(i).set_state(
        [l(0.0), l(0.0), l(1.0)],
        [Velocity::new(0.0); 3],
        Quat::IDENTITY,
        [AngularVelocity::new(0.0); 3],
    );
    let dt = 1e-4;
    let mut vz = Vec::new();
    for _ in 0..30_000 {
        world.step(Time::new(dt));
        vz.push(vals(world.body(i).velocity())[2]);
    }
    // First step where the vertical velocity turns from downward to upward.
    let n = (1..vz.len())
        .find(|&k| vz[k - 1] < 0.0 && vz[k] > 0.0)
        .expect("a bounce");
    // Pre-impact normal speed in the solver: the previous velocity plus gravity over the step.
    let pre = vz[n - 1] - G0 * dt;
    let post = vz[n];
    assert!(
        (post + e * pre).abs() < 1e-9 * pre.abs().max(1.0),
        "post-impact {post}, expected {} (e = {e})",
        -e * pre
    );
}

#[test]
fn elastic_drop_returns_to_the_initial_height() {
    // e = 1: the centre returns to its starting height (energy conserved), up to the step error.
    let plane = Plane::new([l(0.0); 3], [0.0, 0.0, 1.0], mat(1.0, 0.0, 0.0));
    let mut world = World::new(gravity());
    world.add_plane(plane);
    let r = 0.05;
    let body = RigidBody::new(
        Shape::Sphere { radius: l(r) },
        Mass::new(1.0),
        mat(1.0, 0.0, 0.0),
    );
    let i = world.add_body(body);
    let h0 = 1.0;
    world.body_mut(i).set_state(
        [l(0.0), l(0.0), l(h0 + r)],
        [Velocity::new(0.0); 3],
        Quat::IDENTITY,
        [AngularVelocity::new(0.0); 3],
    );
    let dt = Time::new(1e-5);
    let mut peak_after_bounce = f64::NEG_INFINITY;
    let mut bounced = false;
    let mut last_z = f64::INFINITY;
    for _ in 0..200_000 {
        world.step(dt);
        let z = world.body(i).center()[2].value();
        let vz = vals(world.body(i).velocity())[2];
        if !bounced && vz > 0.0 {
            bounced = true;
        }
        if bounced {
            peak_after_bounce = peak_after_bounce.max(z);
            if z < last_z && vz < 0.0 && z < peak_after_bounce - 0.5 {
                break;
            }
        }
        last_z = z;
    }
    assert!(bounced, "the sphere must bounce");
    assert!(
        (peak_after_bounce - (h0 + r)).abs() < 2e-3,
        "peak {peak_after_bounce} vs starting centre height {}",
        h0 + r
    );
}

#[test]
fn separating_body_has_no_contact_time() {
    let plane = Plane::new([l(0.0); 3], [0.0, 0.0, 1.0], mat(0.0, 0.0, 0.0));
    let mut sphere = RigidBody::new(
        Shape::Sphere { radius: l(0.5) },
        Mass::new(1.0),
        mat(0.0, 0.0, 0.0),
    );
    sphere.set_state(
        [l(0.0), l(0.0), l(3.0)],
        [Velocity::new(0.0), Velocity::new(0.0), Velocity::new(2.0)],
        Quat::IDENTITY,
        [AngularVelocity::new(0.0); 3],
    );
    assert!(first_contact_time(&sphere, &plane, 100.0, 1e-12).is_none());
}
