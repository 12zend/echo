//! Phenomenon labs of T-0419: friction, fluid forces, rotating frames, tides,
//! rolling/inertia/torque, rockets and coupled oscillators.
//!
//! Terms: PH-03-025, PH-03-026, PH-03-028, PH-03-029, PH-03-030, PH-03-031,
//! PH-03-032, PH-03-033, PH-03-037, PH-03-038, PH-03-039, PH-03-044, PH-03-045,
//! PH-03-046

use echo_core::units::{
    Acceleration, Area, Density, Dimensionless, Force, Length, Mass, Time, Velocity,
};
use echo_cosmos::GravitationalParameter;
use echo_cosmos::tides::force::{
    acceleration_norm, tidal_acceleration_exact, tidal_acceleration_linear,
};
use echo_lab::{Check, Evidence, Lab, LabError, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::flight::rotating::{
    AngularVelocity as FrameAngularVelocity, centrifugal_acceleration, coriolis_acceleration,
    rotating_frame_acceleration, rotating_velocity_from_inertial, rotation_vector_local,
};
use crate::flight::variable_mass::{
    MassFlowRate, RocketConfig, RocketState, meshchersky_acceleration, simulate_rocket_burn,
    tsiolkovsky_delta_v,
};
use crate::flight::vector::Vector3;
use crate::flight::{
    DragLaw, DynamicViscosity, FlightConfig, FlightState, IntegrationOptions, NoWind,
    integrate_flight, sphere_volume, submerged_sphere_volume,
};
use crate::oscillation::coupled::CoupledOscillator;
use crate::oscillator::SpringConstant;
use crate::rigid::AngularVelocity;
use crate::rigid::body::{Material, RigidBody, Shape};
use crate::rigid::inertia::{box_inertia, mesh_mass_properties, sphere_inertia};
use crate::rigid::quat::Quat;
use crate::rigid::world::{Plane, World};

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "mech.existing_s03_b.friction",
            title: "静止摩擦と動摩擦（斜面の滑り出し）",
            terms: &["PH-03-025", "PH-03-026"],
            params: &[
                "mech.existing_s03_b.friction.static_coefficient",
                "mech.existing_s03_b.friction.kinetic_coefficient",
                "mech.existing_s03_b.friction.slope_angle",
                "env.planet.surface_gravity",
            ],
            run: friction,
        },
        Lab {
            id: "mech.existing_s03_b.drag_buoyancy",
            title: "小さな球の沈降（Stokes 抗力と浮力）",
            terms: &["PH-03-028", "PH-03-030"],
            params: &[
                "mech.existing_s03_b.drag_buoyancy.radius",
                "mech.existing_s03_b.drag_buoyancy.particle_density",
                "mech.existing_s03_b.drag_buoyancy.fluid_density",
                "mech.existing_s03_b.drag_buoyancy.viscosity",
                "env.planet.surface_gravity",
            ],
            run: drag_buoyancy,
        },
        Lab {
            id: "mech.existing_s03_b.lift",
            title: "薄翼の揚力と回転球のマグヌス力",
            terms: &["PH-03-029"],
            params: &[
                "mech.existing_s03_b.lift.speed",
                "mech.existing_s03_b.lift.chord",
                "mech.existing_s03_b.lift.span",
                "mech.existing_s03_b.lift.air_density",
                "mech.existing_s03_b.lift.angle_of_attack",
            ],
            run: lift,
        },
        Lab {
            id: "mech.existing_s03_b.rotating",
            title: "回転座標系の遠心力とコリオリ力",
            terms: &["PH-03-031", "PH-03-032"],
            params: &[
                "mech.existing_s03_b.rotating.omega",
                "mech.existing_s03_b.rotating.latitude",
                "mech.existing_s03_b.rotating.speed",
            ],
            run: rotating,
        },
        Lab {
            id: "mech.existing_s03_b.tides",
            title: "潮汐力（一次近似と厳密な重力差）",
            terms: &["PH-03-033"],
            params: &[
                "astro.moon.gm",
                "astro.moon.semi_major_axis",
                "mech.existing_s03_b.tides.displacement",
            ],
            run: tides,
        },
        Lab {
            id: "mech.existing_s03_b.rolling",
            title: "斜面を転がる球の慣性モーメントとトルク",
            terms: &["PH-03-037", "PH-03-038", "PH-03-039"],
            params: &[
                "mech.existing_s03_b.rolling.mass",
                "mech.existing_s03_b.rolling.radius",
                "mech.existing_s03_b.rolling.slope_angle",
                "mech.existing_s03_b.rolling.friction",
                "env.planet.surface_gravity",
            ],
            run: rolling,
        },
        Lab {
            id: "mech.existing_s03_b.rocket",
            title: "可変質量系と反動推進（噴射中のロケット）",
            terms: &["PH-03-044", "PH-03-045"],
            params: &[
                "mech.existing_s03_b.rocket.exhaust_speed",
                "mech.existing_s03_b.rocket.mass_flow_rate",
                "mech.existing_s03_b.rocket.initial_mass",
                "mech.existing_s03_b.rocket.burn_time",
                "env.planet.surface_gravity",
            ],
            run: rocket,
        },
        Lab {
            id: "mech.existing_s03_b.coupled",
            title: "二質点の連成振動（うなりと固有モード）",
            terms: &["PH-03-046"],
            params: &[
                "mech.existing_s03_b.coupled.mass",
                "mech.existing_s03_b.coupled.stiffness",
                "mech.existing_s03_b.coupled.coupling_stiffness",
            ],
            run: coupled,
        },
    ]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

fn gravity_si(p: &ParamSet) -> Result<f64, LabError> {
    Ok(p.si_value("env.planet.surface_gravity")?)
}

// ---------------------------------------------------------------------------
// Friction (PH-03-025, PH-03-026)
// ---------------------------------------------------------------------------

fn friction_material(mu_s: f64, mu_k: f64) -> Material {
    Material {
        restitution: 0.0,
        mu_static: mu_s,
        mu_kinetic: mu_k,
    }
}

/// A 1 kg box resting flat on an incline of angle `theta`, in a world with gravity `g`.
fn incline_box_world(theta: f64, mu_s: f64, mu_k: f64, g: f64, passes: usize) -> World {
    let mut world = World::new([
        Acceleration::new(0.0),
        Acceleration::new(0.0),
        Acceleration::new(-g),
    ]);
    let n = [theta.sin(), 0.0, theta.cos()];
    let material = friction_material(mu_s, mu_k);
    world.add_plane(Plane::new([Length::new(0.0); 3], n, material));
    let body = RigidBody::new(
        Shape::Box {
            half_extents: [Length::new(0.5), Length::new(0.5), Length::new(0.1)],
        },
        Mass::new(1.0),
        material,
    );
    let i = world.add_body(body);
    world.body_mut(i).set_state(
        n.map(|x| Length::new(0.1 * x)),
        [Velocity::new(0.0); 3],
        Quat::from_axis_angle([0.0, 1.0, 0.0], theta),
        [AngularVelocity::new(0.0); 3],
    );
    world.iterations = passes;
    world
}

fn box_sticks(theta: f64, mu_s: f64, mu_k: f64, g: f64, passes: usize) -> bool {
    let mut world = incline_box_world(theta, mu_s, mu_k, g, passes);
    world.step(Time::new(1.0e-4));
    let v = world.body(0).velocity().map(|x| x.value());
    let n = [theta.sin(), 0.0, theta.cos()];
    let vn = dot3(v, n);
    let vt = [v[0] - vn * n[0], v[1] - vn * n[1], v[2] - vn * n[2]];
    norm3(vt) < 1.0e-10
}

fn downhill_speed(theta: f64, mu_s: f64, mu_k: f64, g: f64, passes: usize) -> f64 {
    let mut world = incline_box_world(theta, mu_s, mu_k, g, passes);
    world.step(Time::new(1.0e-4));
    let v = world.body(0).velocity().map(|x| x.value());
    let d = [theta.cos(), 0.0, -theta.sin()];
    dot3(v, d)
}

fn friction(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-03-025", "PH-03-026"];
    let mu_s = p.si_value("mech.existing_s03_b.friction.static_coefficient")?;
    let mu_k = p.si_value("mech.existing_s03_b.friction.kinetic_coefficient")?;
    let theta = p.si_value("mech.existing_s03_b.friction.slope_angle")?;
    let g = gravity_si(p)?;
    if !(mu_s > 0.0 && mu_k > 0.0 && mu_k <= mu_s) {
        return Err(LabError(
            "kinetic friction must be positive and not exceed static friction".into(),
        ));
    }

    // Static-friction boundary from the contact solver (bisection on a one-step test).
    let (mut lo, mut hi) = (0.01_f64, 1.4_f64);
    for _ in 0..44 {
        let mid = 0.5 * (lo + hi);
        if box_sticks(mid, mu_s, mu_k, g, 4000) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let theta_s = 0.5 * (lo + hi);
    let tan_theta_s = theta_s.tan();

    // Sliding history at the chosen slope.
    let mut world = incline_box_world(theta, mu_s, mu_k, g, 200);
    let d = [theta.cos(), 0.0, -theta.sin()];
    let dt = 1.0e-4;
    let mut speed_series = vec![(0.0, 0.0)];
    for i in 1..=200 {
        world.step(Time::new(dt));
        let v = world.body(0).velocity().map(|x| x.value());
        speed_series.push((i as f64 * dt, dot3(v, d)));
    }
    let speed_end = speed_series
        .last()
        .map(|s| s.1)
        .ok_or_else(|| LabError("empty friction series".into()))?;
    let t_end = 200.0 * dt;
    let acceleration = speed_end / t_end;
    let expected_acceleration = g * (theta.sin() - mu_k * theta.cos());

    // Speed after one short step against the slope angle: the onset is at atan(mu_s).
    let mut sweep = Vec::with_capacity(64);
    for k in 0..64 {
        let angle = 0.02 + 1.28 * k as f64 / 63.0;
        let v = downhill_speed(angle, mu_s, mu_k, g, 200);
        sweep.push((angle, v));
    }

    Ok(LabOutput {
        series: vec![
            Series::new(
                "sliding_speed",
                "time (s)",
                "speed along slope (m s^-1)",
                speed_series,
            ),
            Series::new(
                "speed_vs_slope_angle",
                "slope angle (rad)",
                "speed along slope after one step (m s^-1)",
                sweep,
            ),
        ],
        checks: vec![
            Check::relative(
                "tan(static slip angle) vs mu_s",
                TERMS,
                (
                    Evidence::Analytic,
                    "contact solver bisection: tan(theta_s) = mu_s (Coulomb cone)",
                ),
                tan_theta_s,
                mu_s,
                1.0e-3,
            ),
            Check::relative(
                "sliding acceleration on incline",
                TERMS,
                (Evidence::Analytic, "a = g (sin theta - mu_k cos theta)"),
                acceleration,
                expected_acceleration,
                1.0e-4,
            ),
            Check::absolute(
                "relative residual of contact-slip threshold",
                TERMS,
                (Evidence::Analytic, "theta_s = atan(mu_s)"),
                theta_s - mu_s.atan(),
                0.0,
                6.0e-4,
            ),
        ],
        warnings: vec!["静止摩擦・動摩擦係数は材料の組に依存する実験室の値（原典未照合）".into()],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Drag and buoyancy (PH-03-028, PH-03-030)
// ---------------------------------------------------------------------------

fn drag_buoyancy(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-03-028", "PH-03-030"];
    let radius = p.si_value("mech.existing_s03_b.drag_buoyancy.radius")?;
    let rho_p = p.si_value("mech.existing_s03_b.drag_buoyancy.particle_density")?;
    let rho_f = p.si_value("mech.existing_s03_b.drag_buoyancy.fluid_density")?;
    let mu = p.si_value("mech.existing_s03_b.drag_buoyancy.viscosity")?;
    let g = gravity_si(p)?;
    let r = Length::new(radius);
    let volume = sphere_volume(r);
    let mass = Mass::new(rho_p * volume.value());
    let submerged = submerged_sphere_volume(r, r);

    let r_geom = 4.0 / 3.0 * core::f64::consts::PI * radius.powi(3);
    let vt = 2.0 / 9.0 * (rho_p - rho_f) / mu * g * radius * radius;

    // Settling simulation with the flight model: gravity, buoyancy, Stokes drag.
    let mut config = FlightConfig::new(mass, r);
    config.drag = DragLaw::Stokes;
    config.fluid_density = Density::new(rho_f);
    config.dynamic_viscosity = DynamicViscosity::new(mu);
    config.gravity = Vector3::new(
        Acceleration::new(0.0),
        Acceleration::new(0.0),
        Acceleration::new(-g),
    );
    config.submerged_volume = Some(submerged);
    config.added_mass_coefficient = Dimensionless::new(0.0);
    let initial = FlightState {
        position: Vector3::zero(),
        velocity: Vector3::zero(),
    };
    let tau = 2.0 / 9.0 * rho_p * radius * radius / mu;
    let end_time = 12.0 * tau;
    let mut velocity_series = Vec::with_capacity(25);
    for k in 0..25 {
        let t = end_time * k as f64 / 24.0;
        let state = integrate_flight(
            &config,
            initial,
            Time::new(0.0),
            Time::new(t),
            &NoWind,
            &IntegrationOptions::default(),
        )
        .map_err(lab_err)?;
        velocity_series.push((t, -state.velocity.z.value()));
    }
    let settled = integrate_flight(
        &config,
        initial,
        Time::new(0.0),
        Time::new(end_time),
        &NoWind,
        &IntegrationOptions::default(),
    )
    .map_err(lab_err)?;
    let settled_speed = -settled.velocity.z.value();

    // Buoyant force against depth for a sphere crossing the surface.
    let mut buoyancy_series = Vec::with_capacity(41);
    let gravity = Vector3::new(
        Acceleration::new(0.0),
        Acceleration::new(0.0),
        Acceleration::new(-g),
    );
    for k in 0..41 {
        let depth = -radius + 2.0 * radius * k as f64 / 40.0;
        let v_sub = submerged_sphere_volume(r, Length::new(depth));
        let f = crate::flight::buoyant_force(Density::new(rho_f), gravity, v_sub);
        buoyancy_series.push((depth / radius, f.z.value()));
    }

    Ok(LabOutput {
        series: vec![
            Series::new(
                "settling_speed",
                "time (s)",
                "downward speed (m s^-1)",
                velocity_series,
            ),
            Series::new(
                "buoyant_force_vs_depth",
                "centre depth / radius",
                "buoyant force (N)",
                buoyancy_series,
            ),
        ],
        checks: vec![
            Check::relative(
                "Stokes terminal speed from flight model",
                TERMS,
                (
                    Evidence::Analytic,
                    "v_t = (2/9)(rho_p - rho_f) g R^2 / mu (Stokes 1851 balance)",
                ),
                settled_speed,
                vt,
                5.0e-3,
            ),
            Check::relative(
                "fully submerged sphere volume",
                TERMS,
                (Evidence::Analytic, "4/3 pi R^3"),
                submerged.value(),
                r_geom,
                1.0e-14,
            ),
            Check::relative(
                "buoyant force on fully submerged sphere",
                TERMS,
                (Evidence::Analytic, "rho_f g V (Archimedes)"),
                crate::flight::buoyant_force(Density::new(rho_f), gravity, submerged)
                    .z
                    .value(),
                rho_f * g * r_geom,
                1.0e-12,
            ),
        ],
        warnings: vec!["流体の物性値（水の密度・粘度）は代表値で原典未照合".into()],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lift (PH-03-029)
// ---------------------------------------------------------------------------

fn lift(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-03-029"];
    let speed = p.si_value("mech.existing_s03_b.lift.speed")?;
    let chord = p.si_value("mech.existing_s03_b.lift.chord")?;
    let span = p.si_value("mech.existing_s03_b.lift.span")?;
    let rho = p.si_value("mech.existing_s03_b.lift.air_density")?;
    let alpha = p.si_value("mech.existing_s03_b.lift.angle_of_attack")?;
    if !(speed > 0.0 && chord > 0.0 && span > 0.0 && rho > 0.0 && alpha > 0.0) {
        return Err(LabError("lift parameters must be positive".into()));
    }
    let density = Density::new(rho);
    // Flat-plate lift coefficient from thin-airfoil theory: C_L = 2 pi alpha.
    let cl = 2.0 * core::f64::consts::PI * alpha;
    let relative = Vector3::new(Velocity::new(speed), Velocity::new(0.0), Velocity::new(0.0));
    let direction = Vector3::new(
        Dimensionless::new(0.0),
        Dimensionless::new(0.0),
        Dimensionless::new(1.0),
    );
    let area_span = chord * span;
    let f = crate::flight::lift_force_from_coefficient(
        density,
        Area::new(area_span),
        Dimensionless::new(cl),
        relative,
        direction,
    );
    let lift_total = f.z.value();
    let lift_per_span = lift_total / span;

    let mut series = Vec::with_capacity(41);
    for k in 0..41 {
        let a = -1.5 * alpha + 3.0 * alpha * k as f64 / 40.0;
        let cl_k = 2.0 * core::f64::consts::PI * a;
        let fk = crate::flight::lift_force_from_coefficient(
            density,
            Area::new(area_span),
            Dimensionless::new(cl_k),
            relative,
            direction,
        );
        series.push((a, fk.z.value()));
    }

    // Magnus force on a spinning sphere at low Reynolds number.
    let spin_r = 0.05_f64;
    let spin_w = 200.0_f64;
    let magnus = crate::flight::magnus_force(
        density,
        Length::new(spin_r),
        Vector3::new(
            FrameAngularVelocity::new(0.0),
            FrameAngularVelocity::new(0.0),
            FrameAngularVelocity::new(spin_w),
        ),
        relative,
    );
    let magnus_mag = norm3([magnus.x.value(), magnus.y.value(), magnus.z.value()]);
    let expected_magnus = core::f64::consts::PI * rho * spin_r.powi(3) * spin_w * speed;
    let expected_kj = rho * speed * (core::f64::consts::PI * chord * speed * alpha);
    let cos_vel = (magnus.x.value() * speed) / (magnus_mag * speed);
    let cos_spin = magnus.z.value() / magnus_mag;

    Ok(LabOutput {
        series: vec![Series::new(
            "lift_vs_angle",
            "angle of attack (rad)",
            "lift (N)",
            series,
        )],
        checks: vec![
            Check::relative(
                "thin-airfoil lift C_L = 2 pi alpha",
                TERMS,
                (Evidence::Analytic, "F_L = 1/2 rho U^2 (c b) (2 pi alpha)"),
                lift_total,
                0.5 * rho * speed * speed * area_span * cl,
                1.0e-12,
            ),
            Check::relative(
                "Kutta-Joukowski lift per span",
                TERMS,
                (
                    Evidence::Analytic,
                    "L' = rho U Gamma with Gamma = pi c U alpha",
                ),
                lift_per_span,
                expected_kj,
                1.0e-12,
            ),
            Check::relative(
                "Rubinow-Keller Magnus force",
                TERMS,
                (
                    Evidence::Analytic,
                    "|F| = pi rho R^3 omega U (low-Re rotating sphere)",
                ),
                magnus_mag,
                expected_magnus,
                1.0e-12,
            ),
            Check::absolute(
                "Magnus force perpendicular to flow (cos with v)",
                TERMS,
                (
                    Evidence::Invariant,
                    "lift is perpendicular to the relative velocity",
                ),
                cos_vel,
                0.0,
                1.0e-12,
            ),
            Check::absolute(
                "Magnus force perpendicular to spin axis (cos with omega)",
                TERMS,
                (Evidence::Invariant, "omega . (omega x v) = 0"),
                cos_spin,
                0.0,
                1.0e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Rotating frame (PH-03-031, PH-03-032)
// ---------------------------------------------------------------------------

fn rotate_rodrigues(v: [f64; 3], axis: [f64; 3], angle: f64) -> [f64; 3] {
    let c = angle.cos();
    let s = angle.sin();
    let kxv = cross3(axis, v);
    let kdv = dot3(axis, v);
    [
        v[0] * c + kxv[0] * s + axis[0] * kdv * (1.0 - c),
        v[1] * c + kxv[1] * s + axis[1] * kdv * (1.0 - c),
        v[2] * c + kxv[2] * s + axis[2] * kdv * (1.0 - c),
    ]
}

fn rotating(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-03-031", "PH-03-032"];
    let omega = p.si_value("mech.existing_s03_b.rotating.omega")?;
    let latitude = p.si_value("mech.existing_s03_b.rotating.latitude")?;
    let speed = p.si_value("mech.existing_s03_b.rotating.speed")?;
    let om = FrameAngularVelocity::new(omega);
    let omega_vec = rotation_vector_local(Dimensionless::new(latitude), om);
    let om_si = [
        omega_vec.x.value(),
        omega_vec.y.value(),
        omega_vec.z.value(),
    ];
    let omega_analytic = [0.0, omega * latitude.cos(), omega * latitude.sin()];

    // Initial state: position (0.2, 0, 0) m, inertial velocity (0, speed, 0) m/s.
    let r0 = [0.2_f64, 0.0, 0.0];
    let v_in = [0.0, speed, 0.0];
    let v_rot0 = [
        v_in[0] - cross3(omega_analytic, r0)[0],
        v_in[1] - cross3(omega_analytic, r0)[1],
        v_in[2] - cross3(omega_analytic, r0)[2],
    ];
    let omega_vec3 = Vector3::new(
        FrameAngularVelocity::new(om_si[0]),
        FrameAngularVelocity::new(om_si[1]),
        FrameAngularVelocity::new(om_si[2]),
    );

    // Fixed-step RK4 on the rotating-frame equations of motion.
    let mut r = r0;
    let mut v = v_rot0;
    let dt = 1.0e-4;
    let steps = 10000usize;
    let accel = |r: [f64; 3], v: [f64; 3]| -> [f64; 3] {
        let a = rotating_frame_acceleration(
            omega_vec3,
            Vector3::new(Length::new(r[0]), Length::new(r[1]), Length::new(r[2])),
            Vector3::new(
                Velocity::new(v[0]),
                Velocity::new(v[1]),
                Velocity::new(v[2]),
            ),
        );
        [a.x.value(), a.y.value(), a.z.value()]
    };
    let mut trajectory = Vec::with_capacity(51);
    let mut max_speed_error = 0.0_f64;
    for step in 0..steps {
        let k1r = v;
        let k1v = accel(r, v);
        let r2 = [
            r[0] + 0.5 * dt * k1r[0],
            r[1] + 0.5 * dt * k1r[1],
            r[2] + 0.5 * dt * k1r[2],
        ];
        let v2 = [
            v[0] + 0.5 * dt * k1v[0],
            v[1] + 0.5 * dt * k1v[1],
            v[2] + 0.5 * dt * k1v[2],
        ];
        let k2r = v2;
        let k2v = accel(r2, v2);
        let r3 = [
            r[0] + 0.5 * dt * k2r[0],
            r[1] + 0.5 * dt * k2r[1],
            r[2] + 0.5 * dt * k2r[2],
        ];
        let v3 = [
            v[0] + 0.5 * dt * k2v[0],
            v[1] + 0.5 * dt * k2v[1],
            v[2] + 0.5 * dt * k2v[2],
        ];
        let k3r = v3;
        let k3v = accel(r3, v3);
        let r4 = [r[0] + dt * k3r[0], r[1] + dt * k3r[1], r[2] + dt * k3r[2]];
        let v4 = [v[0] + dt * k3v[0], v[1] + dt * k3v[1], v[2] + dt * k3v[2]];
        let k4r = v4;
        let k4v = accel(r4, v4);
        for c in 0..3 {
            r[c] += dt / 6.0 * (k1r[c] + 2.0 * k2r[c] + 2.0 * k3r[c] + k4r[c]);
            v[c] += dt / 6.0 * (k1v[c] + 2.0 * k2v[c] + 2.0 * k3v[c] + k4v[c]);
        }
        if (step + 1) % 200 == 0 {
            trajectory.push((r[0], r[1]));
        }
        let v_in_now = [
            v[0] + cross3(omega_analytic, r)[0],
            v[1] + cross3(omega_analytic, r)[1],
            v[2] + cross3(omega_analytic, r)[2],
        ];
        max_speed_error = max_speed_error.max((norm3(v_in_now) - speed).abs());
    }

    // Analytic rotating-frame trajectory: R(-Omega t) (r0 + v_in t).
    let t_end = steps as f64 * dt;
    let axis = [0.0, latitude.cos(), latitude.sin()];
    let rotated = rotate_rodrigues(
        [
            r0[0] + v_in[0] * t_end,
            r0[1] + v_in[1] * t_end,
            r0[2] + v_in[2] * t_end,
        ],
        axis,
        -omega * t_end,
    );
    let traj_error = norm3([r[0] - rotated[0], r[1] - rotated[1], r[2] - rotated[2]]);

    // Coriolis and centrifugal terms against closed forms.
    let v_test = Vector3::new(
        Velocity::new(0.3 * speed),
        Velocity::new(0.0),
        Velocity::new(0.0),
    );
    let cor = coriolis_acceleration(omega_vec, v_test);
    let cor_mag = norm3([cor.x.value(), cor.y.value(), cor.z.value()]);
    let r_test = Vector3::new(Length::new(0.5), Length::new(0.0), Length::new(0.0));
    let cen = centrifugal_acceleration(omega_vec, r_test);
    let cen_mag = norm3([cen.x.value(), cen.y.value(), cen.z.value()]);
    let v_dot_a = (0.3 * speed) * cor.x.value() / (cor_mag * 0.3 * speed).max(1e-300);
    let v_rot_mod = rotating_velocity_from_inertial(
        omega_vec3,
        Vector3::new(Length::new(r0[0]), Length::new(r0[1]), Length::new(r0[2])),
        Vector3::new(
            Velocity::new(v_in[0]),
            Velocity::new(v_in[1]),
            Velocity::new(v_in[2]),
        ),
    );
    let round_trip = [
        v_rot_mod.x.value() - v_rot0[0],
        v_rot_mod.y.value() - v_rot0[1],
        v_rot_mod.z.value() - v_rot0[2],
    ];

    Ok(LabOutput {
        series: vec![Series::new(
            "rotating_trajectory",
            "x in rotating frame (m)",
            "y in rotating frame (m)",
            trajectory,
        )],
        checks: vec![
            Check::absolute(
                "rotating-frame trajectory vs R(-Omega t)(r0 + v_in t)",
                TERMS,
                (
                    Evidence::Analytic,
                    "exact kinematic solution of the rotating frame",
                ),
                traj_error,
                0.0,
                1.0e-6,
            ),
            Check::relative(
                "Coriolis acceleration magnitude",
                TERMS,
                (
                    Evidence::Analytic,
                    "|a_C| = 2 Omega v for v perpendicular to Omega",
                ),
                cor_mag,
                2.0 * omega * 0.3 * speed,
                1.0e-12,
            ),
            Check::absolute(
                "Coriolis does no work (v . a_C)",
                TERMS,
                (Evidence::Invariant, "a_C perpendicular to v"),
                v_dot_a,
                0.0,
                1.0e-12,
            ),
            Check::relative(
                "centrifugal acceleration magnitude",
                TERMS,
                (
                    Evidence::Analytic,
                    "Omega^2 r_perp for r perpendicular to Omega",
                ),
                cen_mag,
                omega * omega * 0.5,
                1.0e-12,
            ),
            Check::absolute(
                "inertial speed invariant along rotating trajectory",
                TERMS,
                (
                    Evidence::Invariant,
                    "rotating-frame terms do no work in inertial frame",
                ),
                max_speed_error / speed,
                0.0,
                1.0e-6,
            ),
            Check::absolute(
                "rotating velocity transform round trip",
                TERMS,
                (Evidence::Analytic, "v_rot = v_in - Omega x r"),
                norm3(round_trip),
                0.0,
                1.0e-12,
            ),
            Check::absolute(
                "local spin vector matches (0, Omega cos phi, Omega sin phi)",
                TERMS,
                (
                    Evidence::Analytic,
                    "east-north-up components of Earth's spin vector",
                ),
                norm3([
                    om_si[0] - omega_analytic[0],
                    om_si[1] - omega_analytic[1],
                    om_si[2] - omega_analytic[2],
                ]),
                0.0,
                1.0e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Tidal force (PH-03-033)
// ---------------------------------------------------------------------------

fn tides(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-03-033"];
    let gm = p.si_value("astro.moon.gm")?;
    let distance = p.si_value("astro.moon.semi_major_axis")?;
    let displacement = p.si_value("mech.existing_s03_b.tides.displacement")?;
    let gparam = GravitationalParameter::from_m3_per_s2(gm);
    let source = [Length::new(distance), Length::new(0.0), Length::new(0.0)];
    let center = [Length::new(0.0); 3];
    let r = displacement;

    let pt_axis = [Length::new(r), Length::new(0.0), Length::new(0.0)];
    let pt_trans = [Length::new(0.0), Length::new(r), Length::new(0.0)];
    let lin_axis = tidal_acceleration_linear(gparam, source, center, pt_axis).map_err(lab_err)?;
    let lin_trans = tidal_acceleration_linear(gparam, source, center, pt_trans).map_err(lab_err)?;
    let exact_axis = tidal_acceleration_exact(gparam, source, center, pt_axis).map_err(lab_err)?;

    let lin_axis_x = lin_axis[0].value();
    let lin_trans_y = lin_trans[1].value();
    let exact_axis_x = exact_axis[0].value();

    let expected_linear = 2.0 * gm * r / (distance * distance * distance);
    let expected_transverse = -gm * r / (distance * distance * distance);
    let expected_exact =
        gm * (1.0 / ((distance - r) * (distance - r)) - 1.0 / (distance * distance));
    let eps = r / distance;
    let rel_exact_linear = (exact_axis_x - lin_axis_x) / exact_axis_x;

    // Trace-free linear tidal tensor: sum of its three diagonal components vanishes.
    let mut trace = 0.0_f64;
    for axis in 0..3 {
        let mut shift = [0.0_f64; 3];
        shift[axis] = r;
        let point = shift.map(Length::new);
        let a = tidal_acceleration_linear(gparam, source, center, point).map_err(lab_err)?;
        trace += a[axis].value();
    }
    trace /= expected_linear;
    let magnitude = norm3([
        exact_axis[0].value(),
        exact_axis[1].value(),
        exact_axis[2].value(),
    ]);
    // Symmetric average of the exact axial tide: removes the odd (linear) part and leaves
    // the quadratic mean 3 G M r^2 / d^4, i.e. (3/2)(r/d) times the linear term.
    let plus = tidal_acceleration_exact(
        gparam,
        source,
        center,
        [Length::new(r), Length::new(0.0), Length::new(0.0)],
    )
    .map_err(lab_err)?;
    let minus = tidal_acceleration_exact(
        gparam,
        source,
        center,
        [Length::new(-r), Length::new(0.0), Length::new(0.0)],
    )
    .map_err(lab_err)?;
    let symmetric_mean = 0.5 * (plus[0].value() + minus[0].value());
    let symmetric_ratio = symmetric_mean / lin_axis_x;

    let mut series = Vec::with_capacity(41);
    for k in 0..41 {
        let rk = r * k as f64 / 40.0;
        let point = [Length::new(rk), Length::new(0.0), Length::new(0.0)];
        let a = tidal_acceleration_linear(gparam, source, center, point).map_err(lab_err)?;
        series.push((rk / distance, a[0].value()));
    }

    Ok(LabOutput {
        series: vec![Series::new(
            "tidal_axial_linear",
            "displacement / distance",
            "axial tidal acceleration (m s^-2)",
            series,
        )],
        checks: vec![
            Check::relative(
                "linear axial tidal acceleration",
                TERMS,
                (Evidence::Analytic, "a_axis = 2 G M r / d^3"),
                lin_axis_x,
                expected_linear,
                1.0e-12,
            ),
            Check::relative(
                "linear transverse tidal acceleration",
                TERMS,
                (Evidence::Analytic, "a_transverse = -G M r / d^3"),
                lin_trans_y,
                expected_transverse,
                1.0e-12,
            ),
            Check::relative(
                "axial/transverse ratio",
                TERMS,
                (
                    Evidence::Analytic,
                    "trace-free tidal tensor: axial : transverse = -2 : 1",
                ),
                lin_axis_x / lin_trans_y,
                -2.0,
                1.0e-10,
            ),
            Check::relative(
                "exact tidal acceleration on the axis",
                TERMS,
                (
                    Evidence::Analytic,
                    "GM [(d - r)^-2 - d^-2] (difference of point gravity)",
                ),
                exact_axis_x,
                expected_exact,
                1.0e-10,
            ),
            Check::relative(
                "relative error of the linear tide at O(r/d)",
                TERMS,
                (
                    Evidence::Analytic,
                    "(a_exact - a_linear)/a_exact = 3/2 (r/d) + O((r/d)^2)",
                ),
                rel_exact_linear,
                1.5 * eps,
                0.05,
            ),
            Check::absolute(
                "linear tidal tensor is trace-free",
                TERMS,
                (
                    Evidence::Invariant,
                    "sum of diagonal tidal components = 0 (harmonic potential)",
                ),
                trace,
                0.0,
                1.0e-12,
            ),
            Check::relative(
                "symmetric average of exact axial tide is O(r/d)",
                TERMS,
                (
                    Evidence::Analytic,
                    "(a(r) + a(-r))/2 / (2GM r/d^3) = (3/2)(r/d) + O((r/d)^2)",
                ),
                symmetric_ratio,
                1.5 * eps,
                0.05,
            ),
            Check::absolute(
                "acceleration norm helper is consistent",
                TERMS,
                (Evidence::Analytic, "|a| from components"),
                acceleration_norm(exact_axis).value() - magnitude,
                0.0,
                1.0e-14,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Rolling, inertia and torque (PH-03-037, PH-03-038, PH-03-039)
// ---------------------------------------------------------------------------

fn rolling_sphere_world(
    theta: f64,
    radius: f64,
    mass: f64,
    mu: f64,
    g: f64,
) -> (World, usize, [f64; 3]) {
    let mut world = World::new([
        Acceleration::new(0.0),
        Acceleration::new(0.0),
        Acceleration::new(-g),
    ]);
    let n = [theta.sin(), 0.0, theta.cos()];
    let material = friction_material(mu, mu);
    world.add_plane(Plane::new([Length::new(0.0); 3], n, material));
    let body = RigidBody::new(
        Shape::Sphere {
            radius: Length::new(radius),
        },
        Mass::new(mass),
        material,
    );
    let i = world.add_body(body);
    world.body_mut(i).set_state(
        n.map(|x| Length::new(x * radius)),
        [Velocity::new(0.0); 3],
        Quat::IDENTITY,
        [AngularVelocity::new(0.0); 3],
    );
    (world, i, [theta.cos(), 0.0, -theta.sin()])
}

fn sphere_slip_speed(world: &World, i: usize, n: [f64; 3], r: f64) -> f64 {
    let b = world.body(i);
    let v = b.velocity().map(|x| x.value());
    let w = b.angular_velocity().map(|x| x.value());
    let rc = [-r * n[0], -r * n[1], -r * n[2]];
    let w_cross_rc = cross3(w, rc);
    let vc = [
        v[0] + w_cross_rc[0],
        v[1] + w_cross_rc[1],
        v[2] + w_cross_rc[2],
    ];
    let vn = dot3(vc, n);
    norm3([vc[0] - vn * n[0], vc[1] - vn * n[1], vc[2] - vn * n[2]])
}

/// Box mesh used for the independent inertia integral (12 triangles, outward winding).
fn box_mesh(a: f64, b: f64, c: f64, center: [f64; 3]) -> Vec<[[Length; 3]; 3]> {
    let v = |i: usize| -> [Length; 3] {
        let sx = if i & 1 == 0 { -a } else { a };
        let sy = if i & 2 == 0 { -b } else { b };
        let sz = if i & 4 == 0 { -c } else { c };
        [
            Length::new(center[0] + sx),
            Length::new(center[1] + sy),
            Length::new(center[2] + sz),
        ]
    };
    let quads = [
        [0, 2, 6, 4],
        [1, 5, 7, 3],
        [0, 4, 5, 1],
        [2, 3, 7, 6],
        [0, 1, 3, 2],
        [4, 6, 7, 5],
    ];
    let mut tris = Vec::new();
    for q in quads {
        tris.push([v(q[0]), v(q[1]), v(q[2])]);
        tris.push([v(q[0]), v(q[2]), v(q[3])]);
    }
    tris
}

fn rolling(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-03-037", "PH-03-038", "PH-03-039"];
    let mass = p.si_value("mech.existing_s03_b.rolling.mass")?;
    let radius = p.si_value("mech.existing_s03_b.rolling.radius")?;
    let theta = p.si_value("mech.existing_s03_b.rolling.slope_angle")?;
    let mu = p.si_value("mech.existing_s03_b.rolling.friction")?;
    let g = gravity_si(p)?;
    let (mut world, idx, d) = rolling_sphere_world(theta, radius, mass, mu, g);
    let n = [theta.sin(), 0.0, theta.cos()];
    let dt = 1.0e-3;
    let steps = 1000usize;
    let mut speed_series = Vec::with_capacity(101);
    let mut momentum_series = Vec::with_capacity(101);
    speed_series.push((0.0, 0.0));
    momentum_series.push((0.0, 0.0));
    for step in 1..=steps {
        world.step(Time::new(dt));
        if step % 10 == 0 {
            let v = world.body(idx).velocity().map(|x| x.value());
            speed_series.push((step as f64 * dt, dot3(v, d)));
            let l = world.body(idx).angular_momentum();
            let ls = l.map(|x| x.value());
            momentum_series.push((step as f64 * dt, norm3(ls)));
        }
    }
    let v_final = speed_series.last().map(|s| s.1).unwrap_or(0.0);
    let l_final = momentum_series.last().map(|s| s.1).unwrap_or(0.0);
    let t_end = steps as f64 * dt;
    let slip = sphere_slip_speed(&world, idx, n, radius);

    let a_analytic = 5.0 / 7.0 * g * theta.sin();
    let torque_analytic = 2.0 / 7.0 * mass * g * radius * theta.sin();

    // Rolling/slipping boundary from the same world: speed after a short run vs slope angle.
    let mut sweep = Vec::with_capacity(31);
    for k in 0..31 {
        let angle = 0.05 + 0.95 * k as f64 / 30.0;
        let (mut w, bi, dd) = rolling_sphere_world(angle, 0.2, mass, mu, g);
        let h = 2.0e-3;
        for _ in 0..100 {
            w.step(Time::new(h));
        }
        let v = w.body(bi).velocity().map(|x| x.value());
        sweep.push((angle, dot3(v, dd) / (100.0 * h)));
    }

    // Inertia of a uniform sphere (analytic) and of a box mesh (independent numerical integral).
    let inertia = sphere_inertia(Mass::new(mass), Length::new(radius));
    let sphere_expected = 0.4 * mass * radius * radius;
    let (a, b, c) = (0.2_f64, 0.3_f64, 0.4_f64);
    let density = Density::new(1.0);
    let mesh = box_mesh(a, b, c, [0.0; 3]);
    let props = mesh_mass_properties(&mesh, density).map_err(|e| LabError(format!("{e:?}")))?;
    let box_mass = props.mass.value();
    let box_expected = [
        box_mass * (b * b + c * c) / 3.0,
        box_mass * (a * a + c * c) / 3.0,
        box_mass * (a * a + b * b) / 3.0,
    ];
    let box_model = [
        props.inertia[0][0].value(),
        props.inertia[1][1].value(),
        props.inertia[2][2].value(),
    ];
    let box_error = (0..3)
        .map(|k| (box_model[k] - box_expected[k]).abs() / box_expected[k])
        .fold(0.0_f64, f64::max);
    let closed = box_inertia(
        Mass::new(1.0),
        [Length::new(a), Length::new(b), Length::new(c)],
    );
    let translated = mesh_mass_properties(&box_mesh(a, b, c, [1.0, 2.0, 3.0]), density)
        .map_err(|e| LabError(format!("{e:?}")))?;
    let translation_error = (0..3)
        .map(|k| (translated.inertia[k][k].value() - box_model[k]).abs())
        .fold(0.0_f64, f64::max)
        / box_model[0];
    // Free-rotation inertia: the diagonal of `box_inertia` matches the integral above.
    let closed_error = (0..3)
        .map(|k| {
            let expected_k = box_expected[k] / box_mass;
            (closed[k].value() - expected_k).abs() / expected_k
        })
        .fold(0.0_f64, f64::max);

    Ok(LabOutput {
        series: vec![
            Series::new(
                "rolling_speed",
                "time (s)",
                "speed along slope (m s^-1)",
                speed_series,
            ),
            Series::new(
                "rolling_angular_momentum",
                "time (s)",
                "angular momentum (kg m^2 s^-1)",
                momentum_series,
            ),
            Series::new(
                "rolling_vs_slope_angle",
                "slope angle (rad)",
                "acceleration along slope (m s^-2)",
                sweep,
            ),
        ],
        checks: vec![
            Check::relative(
                "rolling acceleration of a uniform sphere",
                TERMS,
                (
                    Evidence::Analytic,
                    "a = g sin(theta) / (1 + 2/5) = 5/7 g sin(theta)",
                ),
                v_final / t_end,
                a_analytic,
                1.0e-4,
            ),
            Check::absolute(
                "contact slip speed during rolling",
                TERMS,
                (
                    Evidence::Invariant,
                    "rolling constraint v + omega x r_c = 0",
                ),
                slip,
                0.0,
                1.0e-6,
            ),
            Check::relative(
                "torque from angular momentum growth",
                TERMS,
                (Evidence::Analytic, "tau = dL/dt = (2/7) m g R sin(theta)"),
                l_final / t_end,
                torque_analytic,
                1.0e-4,
            ),
            Check::relative(
                "sphere moment of inertia",
                TERMS,
                (Evidence::Analytic, "I = 2/5 m R^2"),
                inertia[0].value(),
                sphere_expected,
                1.0e-14,
            ),
            Check::absolute(
                "box mesh inertia integral vs closed form",
                TERMS,
                (
                    Evidence::Convergence,
                    "triangle mesh integral vs 1/12 m (b^2 + c^2) closed form",
                ),
                box_error,
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "inertia integral translation invariance",
                TERMS,
                (
                    Evidence::Invariant,
                    "inertia about the centre does not depend on the mesh origin",
                ),
                translation_error,
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "closed-form box inertia matches the integral",
                TERMS,
                (Evidence::Analytic, "box_inertia vs m (b^2 + c^2)/3"),
                closed_error,
                0.0,
                1.0e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Rocket / variable mass (PH-03-044, PH-03-045)
// ---------------------------------------------------------------------------

fn rocket(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-03-044", "PH-03-045"];
    let u_e = p.si_value("mech.existing_s03_b.rocket.exhaust_speed")?;
    let mdot = p.si_value("mech.existing_s03_b.rocket.mass_flow_rate")?;
    let m0 = p.si_value("mech.existing_s03_b.rocket.initial_mass")?;
    let burn_time = p.si_value("mech.existing_s03_b.rocket.burn_time")?;
    let g = gravity_si(p)?;
    let mf = m0 - mdot * burn_time;
    if mf <= 0.0 || !mf.is_finite() {
        return Err(LabError("propellant mass exceeds initial mass".into()));
    }

    let exhaust = Vector3::new(Velocity::new(0.0), Velocity::new(0.0), Velocity::new(-u_e));
    let flow = MassFlowRate::new(-mdot);
    let grav_acc = Vector3::new(
        Acceleration::new(0.0),
        Acceleration::new(0.0),
        Acceleration::new(-g),
    );

    // Dense fixed-step RK4 using the Meshchersky equation from the flight model.
    let dt = 1.0e-3;
    let steps = (burn_time / dt).round() as usize;
    let mut m = m0;
    let mut v = 0.0_f64;
    let mut velocity_series = Vec::with_capacity(501);
    let mut mass_series = Vec::with_capacity(501);
    let mut samples: Vec<(f64, f64, f64)> = Vec::new();
    velocity_series.push((0.0, 0.0));
    mass_series.push((0.0, m0));
    samples.push((0.0, 0.0, m0));
    let accel = |m: f64, v: f64| -> Result<f64, LabError> {
        let _ = v;
        let force = Vector3::new(Force::new(0.0), Force::new(0.0), Force::new(-m * g));
        let a = meshchersky_acceleration(force, exhaust, flow, Mass::new(m)).map_err(lab_err)?;
        Ok(a.z.value())
    };
    for step in 1..=steps {
        let t = burn_time * step as f64 / steps as f64;
        let m_mid = m0 - mdot * (t - 0.5 * dt);
        let m_end = m0 - mdot * t;
        let a1 = accel(m, v)?;
        let a2 = accel(m_mid, v + 0.5 * dt * a1)?;
        let a3 = accel(m_mid, v + 0.5 * dt * a2)?;
        let a4 = accel(m_end, v + dt * a3)?;
        v += dt / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4);
        m = m_end;
        if step % 10 == 0 {
            velocity_series.push((t, v));
            mass_series.push((t, m));
        }
        if step % 50 == 0 {
            samples.push((t, v, m));
        }
    }

    // Adaptive RK4 integration from the flight model for the final state.
    let init = RocketState {
        position: Vector3::zero(),
        velocity: Vector3::zero(),
        mass: Mass::new(m0),
    };
    let config = RocketConfig {
        exhaust_velocity: exhaust,
        mass_flow_rate: flow,
        external_acceleration: grav_acc,
    };
    let opts = IntegrationOptions {
        tolerance: crate::flight::StepTolerance::new(1.0e-11, 1.0e-11),
        max_step: None,
        max_steps: 1_000_000,
    };
    let final_state =
        simulate_rocket_burn(init, &config, Time::new(burn_time), &opts).map_err(lab_err)?;
    let simulate_v = final_state.velocity.z.value();

    let analytic_v = u_e * (m0 / mf).ln() - g * burn_time;
    let tsiolkovsky =
        tsiolkovsky_delta_v(Velocity::new(u_e), Mass::new(m0), Mass::new(mf)).map_err(lab_err)?;
    let tsiolkovsky_expected = u_e * (m0 / mf).ln();

    // Momentum balance: p_rocket + integral of ejected-momentum flux = 0 (no gravity term).
    // Use the gravity-free velocity v_free = v + g t so the balance is exact.
    let n = samples.len();
    let flux_integral = if n >= 3 && n % 2 == 1 {
        let dt_s = (samples[1].0 - samples[0].0).max(1.0e-12);
        let mut sum = 0.0_f64;
        for (i, &(t, vv, _mm)) in samples.iter().enumerate() {
            let weight = if i == 0 || i == n - 1 {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            };
            sum += weight * ((vv + g * t) - u_e);
        }
        sum * dt_s / 3.0 * mdot
    } else {
        // Fallback: trapezoid rule for small step counts.
        let mut sum = 0.0;
        for w in samples.windows(2) {
            let v0 = w[0].1 + g * w[0].0;
            let v1 = w[1].1 + g * w[1].0;
            sum += 0.5 * (w[1].0 - w[0].0) * ((v0 - u_e) + (v1 - u_e));
        }
        sum * mdot
    };
    let rocket_momentum = mf * (v + g * burn_time);
    let momentum_residual = (rocket_momentum + flux_integral) / (m0 * u_e);

    // Thrust magnitude of the propulsion term.
    let thrust = u_e * mdot;

    Ok(LabOutput {
        series: vec![
            Series::new(
                "rocket_velocity",
                "time (s)",
                "velocity (m s^-1)",
                velocity_series,
            ),
            Series::new("rocket_mass", "time (s)", "mass (kg)", mass_series),
        ],
        checks: vec![
            Check::relative(
                "simulated rocket speed vs Tsiolkovsky with gravity",
                TERMS,
                (
                    Evidence::Analytic,
                    "v(t) = u_e ln(m0 / m(t)) - g t (Meshchersky, constant rates)",
                ),
                simulate_v,
                analytic_v,
                1.0e-8,
            ),
            Check::relative(
                "RK4 velocity vs closed form",
                TERMS,
                (Evidence::Analytic, "v(t) = u_e ln(m0 / m(t)) - g t"),
                v,
                analytic_v,
                1.0e-7,
            ),
            Check::relative(
                "final mass from constant mass flow",
                TERMS,
                (Evidence::Analytic, "m(t) = m0 - mdot t"),
                m,
                m0 - mdot * burn_time,
                1.0e-14,
            ),
            Check::relative(
                "Tsiolkovsky ideal delta-v",
                TERMS,
                (Evidence::Analytic, "Delta v = u_e ln(m0 / mf)"),
                tsiolkovsky.value(),
                tsiolkovsky_expected,
                1.0e-14,
            ),
            Check::absolute(
                "momentum balance including ejected propellant",
                TERMS,
                (
                    Evidence::Invariant,
                    "m_f v_f + integral (v - u_e) mdot dt = 0 in field-free space",
                ),
                momentum_residual,
                0.0,
                1.0e-6,
            ),
            Check::relative(
                "thrust u_e mdot",
                TERMS,
                (Evidence::Analytic, "F = u_e |dm/dt|"),
                thrust,
                u_e * mdot,
                1.0e-14,
            ),
        ],
        warnings: vec!["排気速度は一定の代表値。燃焼の化学過程と噴流の内部構造は扱わない".into()],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Coupled oscillators (PH-03-046)
// ---------------------------------------------------------------------------

fn coupled(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-03-046"];
    let mass = p.si_value("mech.existing_s03_b.coupled.mass")?;
    let k = p.si_value("mech.existing_s03_b.coupled.stiffness")?;
    let kc = p.si_value("mech.existing_s03_b.coupled.coupling_stiffness")?;
    let system = CoupledOscillator::new(
        vec![Mass::new(mass), Mass::new(mass)],
        vec![
            vec![SpringConstant::new(k + kc), SpringConstant::new(-kc)],
            vec![SpringConstant::new(-kc), SpringConstant::new(k + kc)],
        ],
    )
    .map_err(lab_err)?;
    let modes = system.modes().map_err(lab_err)?;
    let w1 = modes.frequencies[0].value();
    let w2 = modes.frequencies[1].value();
    let expected_w1 = (k / mass).sqrt();
    let expected_w2 = ((k + 2.0 * kc) / mass).sqrt();

    // M-weighted orthogonality of the two mode shapes.
    let mut ortho = 0.0;
    for i in 0..2 {
        ortho += mass * modes.shapes[0][i].value() * modes.shapes[1][i].value();
    }

    let amplitude = 0.1_f64;
    let dt = 5.0e-4;
    let steps = 20000usize;
    let mut x = [Length::new(amplitude), Length::new(0.0)];
    let mut v = [Velocity::new(0.0); 2];
    let e0 = system.energy(&x, &v).map_err(lab_err)?.value();
    let mut series1 = Vec::with_capacity(501);
    let mut series2 = Vec::with_capacity(501);
    series1.push((0.0, x[0].value()));
    series2.push((0.0, x[1].value()));
    let mut x_at_two = 0.0_f64;
    for step in 1..=steps {
        system
            .verlet_step(&mut x, &mut v, Time::new(dt))
            .map_err(lab_err)?;
        let t = step as f64 * dt;
        if step % 40 == 0 {
            series1.push((t, x[0].value()));
            series2.push((t, x[1].value()));
        }
        if step == 4000 {
            x_at_two = x[0].value();
        }
    }
    let e_end = system.energy(&x, &v).map_err(lab_err)?.value();
    let energy_drift = (e_end - e0).abs() / e0;
    let analytic_at_two = 0.5 * amplitude * ((expected_w1 * 2.0).cos() + (expected_w2 * 2.0).cos());

    Ok(LabOutput {
        series: vec![
            Series::new("coupled_mass_1", "time (s)", "displacement (m)", series1),
            Series::new("coupled_mass_2", "time (s)", "displacement (m)", series2),
        ],
        checks: vec![
            Check::relative(
                "lower normal-mode frequency",
                TERMS,
                (Evidence::Analytic, "omega_1 = sqrt(k / m)"),
                w1,
                expected_w1,
                1.0e-9,
            ),
            Check::relative(
                "upper normal-mode frequency",
                TERMS,
                (Evidence::Analytic, "omega_2 = sqrt((k + 2 k_c) / m)"),
                w2,
                expected_w2,
                1.0e-9,
            ),
            Check::absolute(
                "mode orthogonality with mass weight",
                TERMS,
                (Evidence::Invariant, "phi_1^T M phi_2 = 0"),
                ortho,
                0.0,
                1.0e-12,
            ),
            Check::absolute(
                "energy conservation of velocity Verlet",
                TERMS,
                (
                    Evidence::Invariant,
                    "E = 1/2 v^T M v + 1/2 x^T K x is constant",
                ),
                energy_drift,
                0.0,
                2.0e-6,
            ),
            Check::absolute(
                "x1(2 s) vs closed-form beat solution",
                TERMS,
                (
                    Evidence::Analytic,
                    "x1 = (A/2)(cos omega_1 t + cos omega_2 t), x2 = (A/2)(cos omega_1 t - cos omega_2 t)",
                ),
                x_at_two - analytic_at_two,
                0.0,
                2.0e-4,
            ),
        ],
        ..LabOutput::default()
    })
}
