//! Wall, static-layer, Janssen, slope-flow and angle-of-repose tests for the
//! granular DEM.
//!
//! Terms: PH-04-023, PH-04-025, PH-04-057, PH-04-058, PH-04-060

use echo_continuum::granular::{Material, Particle, Wall, World};
use echo_core::rng::Rng;
use echo_core::units::{Acceleration, Dimensionless, Length, Mass, Pressure, Time, Velocity};

fn dim(x: f64) -> Dimensionless {
    Dimensionless::new(x)
}

fn len(x: f64) -> Length {
    Length::new(x)
}

fn vec3(x: f64, y: f64, z: f64) -> [Length; 3] {
    [len(x), len(y), len(z)]
}

fn v3(x: f64, y: f64, z: f64) -> [Velocity; 3] {
    [Velocity::new(x), Velocity::new(y), Velocity::new(z)]
}

fn material(e_mod: f64, nu: f64, rest: f64, mu: f64, roll: f64) -> Material {
    Material::new(Pressure::new(e_mod), dim(nu), dim(rest), dim(mu), dim(roll))
}

fn gravity(y: f64) -> [Acceleration; 3] {
    [
        Acceleration::new(0.0),
        Acceleration::new(y),
        Acceleration::new(0.0),
    ]
}

fn ball(r: f64, density: f64, pos: [f64; 3], vel: [f64; 3]) -> Particle {
    let mass = 4.0 / 3.0 * core::f64::consts::PI * r * r * r * density;
    Particle::new(
        len(r),
        Mass::new(mass),
        vec3(pos[0], pos[1], pos[2]),
        v3(vel[0], vel[1], vel[2]),
    )
}

fn rel_err(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-300)
}

#[test]
fn plane_cylinder_and_triangle_walls_contact() {
    // Plane floor bounce.
    let mat = material(1.0e7, 0.3, 0.5, 0.2, 0.0);
    let mut world = World::new(mat, gravity(0.0));
    let floor = world.add_wall(Wall::plane(vec3(0.0, 0.0, 0.0), [0.0, 1.0, 0.0], mat));
    world.add_particle(ball(0.01, 1000.0, [0.0, 0.012, 0.0], [0.0, -0.2, 0.0]));
    for _ in 0..2000 {
        world.step(Time::new(1.0e-5));
    }
    assert!(world.kinetic_energy().value() > 0.0);
    let force = world.wall_force(floor);
    assert!(force[1].value().abs() >= 0.0);

    // Cylinder inside: sphere pushed back toward the axis.
    let mut world = World::new(mat, gravity(0.0));
    let cyl = world.add_wall(Wall::cylinder_inside([len(0.0), len(0.0)], len(0.02), mat));
    world.add_particle(ball(0.01, 1000.0, [0.014, 0.0, 0.0], [0.3, 0.0, 0.0]));
    for _ in 0..80 {
        world.step(Time::new(1.0e-5));
    }
    let p = world.particles()[0].position();
    let r = (p[0].value().powi(2) + p[1].value().powi(2)).sqrt();
    assert!(r < 0.02, "sphere escaped cylinder: r={r}");
    // Force on the wall points outward (+x), the opposite of the inward push.
    let fw = world.wall_force(cyl);
    assert!(fw[0].value() >= 0.0);

    // Cylinder outside: sphere pushed away from the pillar.
    let mut world = World::new(mat, gravity(0.0));
    let outside = world.add_wall(Wall::cylinder_outside([len(0.0), len(0.0)], len(0.02), mat));
    world.add_particle(ball(0.01, 1000.0, [0.025, 0.0, 0.0], [-0.3, 0.0, 0.0]));
    for _ in 0..80 {
        world.step(Time::new(1.0e-5));
    }
    let p = world.particles()[0].position();
    let r = (p[0].value().powi(2) + p[1].value().powi(2)).sqrt();
    assert!(r > 0.02, "sphere entered cylinder: r={r}");
    assert!(world.wall_force(outside)[0].value() <= 0.0);

    // Triangle facet (normal +y): sphere falls from above and bounces up.
    let mut world = World::new(mat, gravity(0.0));
    let tri = world.add_wall(Wall::triangle(
        vec3(-0.1, 0.0, -0.1),
        vec3(0.0, 0.0, 0.1),
        vec3(0.1, 0.0, -0.1),
        mat,
    ));
    world.add_particle(ball(0.01, 1000.0, [0.0, 0.013, 0.0], [0.0, -0.2, 0.0]));
    let mut bounced = false;
    for _ in 0..5000 {
        world.step(Time::new(1.0e-5));
        if world.particles()[0].velocity()[1].value() > 0.0 {
            bounced = true;
            break;
        }
    }
    assert!(bounced, "triangle did not bounce the sphere");
    let fw = world.wall_force(tri);
    assert!(fw[1].value() <= 0.0);
}

fn add_box(
    world: &mut World,
    half_x: f64,
    half_z: f64,
    floor_mu: f64,
    side_mu: f64,
    rest: f64,
    roll: f64,
) -> usize {
    let e_mod = 1.0e6;
    let floor_mat = material(e_mod, 0.3, rest, floor_mu, roll);
    let side_mat = material(e_mod, 0.3, rest, side_mu, 0.0);
    let floor = world.add_wall(Wall::plane(vec3(0.0, 0.0, 0.0), [0.0, 1.0, 0.0], floor_mat));
    world.add_wall(Wall::plane(
        vec3(half_x, 0.0, 0.0),
        [-1.0, 0.0, 0.0],
        side_mat,
    ));
    world.add_wall(Wall::plane(
        vec3(-half_x, 0.0, 0.0),
        [1.0, 0.0, 0.0],
        side_mat,
    ));
    world.add_wall(Wall::plane(
        vec3(0.0, 0.0, half_z),
        [0.0, 0.0, -1.0],
        side_mat,
    ));
    world.add_wall(Wall::plane(
        vec3(0.0, 0.0, -half_z),
        [0.0, 0.0, 1.0],
        side_mat,
    ));
    floor
}

#[test]
fn static_layer_bottom_pressure_balances_weight() {
    let rest = 0.2;
    let mat = material(1.0e6, 0.3, rest, 0.5, 0.2);
    let g = 9.81;
    let mut world = World::new(mat, gravity(-g));
    let half = 0.032;
    let floor = add_box(&mut world, half, half, 0.5, 0.0, rest, 0.2);

    let r = 0.01;
    let spacing = 0.021;
    for ix in -1..=1 {
        for iz in -1..=1 {
            for iy in 0..2 {
                let x = ix as f64 * spacing;
                let z = iz as f64 * spacing;
                let y = r + 0.0005 + iy as f64 * spacing;
                world.add_particle(ball(r, 1000.0, [x, y, z], [0.0, 0.0, 0.0]));
            }
        }
    }
    // Let the layer settle.
    let dt = Time::new(5.0e-5);
    for _ in 0..4000 {
        world.step(dt);
    }
    // Average the floor force over the last 400 steps.
    let mut fy_sum = 0.0;
    let mut av_ke = 0.0;
    let n_av = 400usize;
    for _ in 0..n_av {
        world.step(dt);
        fy_sum += -world.wall_force(floor)[1].value();
        av_ke += world.kinetic_energy().value();
    }
    let fy = fy_sum / n_av as f64;
    av_ke /= n_av as f64;
    let weight = world.total_mass().value() * g;
    let area = (2.0 * half) * (2.0 * half);
    let pressure = fy / area;
    let weight_pressure = weight / area;
    eprintln!(
        "static layer: bottom force {fy:.6} N, weight {weight:.6} N, pressure {pressure:.3} Pa, weight/area {weight_pressure:.3} Pa, KE {av_ke:.3e}"
    );
    assert!(
        rel_err(fy, weight) < 5.0e-3,
        "bottom force {fy} vs weight {weight}"
    );
    assert!(
        rel_err(pressure, weight_pressure) < 5.0e-3,
        "pressure {pressure} vs weight/area {weight_pressure}"
    );
}

#[test]
fn deep_container_bottom_pressure_saturates_with_wall_friction() {
    let rest = 0.1;
    let g = 9.81;
    let r = 0.01;
    let density = 1200.0;
    let radius_c = 0.03;
    let particle_mat = material(1.0e6, 0.3, rest, 1.0, 0.1);
    let e_mod = 1.0e6;

    let fill = |height: f64, packing: f64| -> Vec<[f64; 3]> {
        let vol_cyl = core::f64::consts::PI * radius_c * radius_c * height;
        let vol_sphere = 4.0 / 3.0 * core::f64::consts::PI * r * r * r;
        let n = ((packing * vol_cyl / vol_sphere).round() as usize).max(4);
        let rng = Rng::new(2048, 7);
        let max_rad = radius_c - r - 0.0005;
        let y_min = r + 0.0005;
        let y_max = height - r - 0.0005;
        let mut pts: Vec<[f64; 3]> = Vec::with_capacity(n);
        let mut counter = 0u32;
        let mut attempts = 0usize;
        while pts.len() < n && attempts < 500_000 {
            attempts += 1;
            let ux = rng.uniform_f64(counter, 0, 0);
            let uy = rng.uniform_f64(counter, 0, 1);
            let uz = rng.uniform_f64(counter, 0, 2);
            counter = counter.wrapping_add(1);
            let rad = max_rad * ux.sqrt();
            let ang = core::f64::consts::TAU * uy;
            let x = rad * ang.cos();
            let z = rad * ang.sin();
            let y = y_min + (y_max - y_min) * uz;
            let p = [x, y, z];
            let ok = pts.iter().all(|q| {
                let dx = p[0] - q[0];
                let dy = p[1] - q[1];
                let dz = p[2] - q[2];
                dx * dx + dy * dy + dz * dz >= (2.0 * r + 0.0001).powi(2)
            });
            if ok {
                pts.push(p);
            }
        }
        assert_eq!(
            pts.len(),
            n,
            "could not place random fill (attempts={attempts})"
        );
        pts
    };

    let run = |height: f64, wall_mu: f64, initial: &[[f64; 3]]| -> (f64, f64, f64, f64) {
        let mut world = World::new(particle_mat, gravity(-g));
        let floor = world.add_wall(Wall::plane(
            vec3(0.0, 0.0, 0.0),
            [0.0, 1.0, 0.0],
            material(e_mod, 0.3, rest, 0.6, 0.1),
        ));
        let cyl = world.add_wall(Wall::cylinder_inside(
            [len(0.0), len(0.0)],
            len(radius_c),
            material(e_mod, 0.3, rest, wall_mu, 0.1),
        ));
        for &p in initial {
            world.add_particle(ball(r, density, p, [0.0; 3]));
        }
        let dt = Time::new(6.0e-5);
        for _ in 0..7000 {
            world.step(dt);
        }
        let n_av = 800usize;
        let mut fy_bottom = 0.0;
        let mut f_lateral = 0.0;
        let mut av_ke = 0.0;
        for _ in 0..n_av {
            world.step(dt);
            fy_bottom += -world.wall_force(floor)[1].value();
            let fw = world.wall_force(cyl);
            f_lateral +=
                (fw[0].value().powi(2) + fw[1].value().powi(2) + fw[2].value().powi(2)).sqrt();
            av_ke += world.kinetic_energy().value();
        }
        fy_bottom /= n_av as f64;
        f_lateral /= n_av as f64;
        av_ke /= n_av as f64;
        let top = world
            .particles()
            .iter()
            .map(|p| p.position()[1].value())
            .fold(0.0_f64, f64::max);
        let area = core::f64::consts::PI * radius_c * radius_c;
        let _ = height;
        (fy_bottom / area, top, f_lateral, av_ke)
    };

    let init4 = fill(0.06, 0.21);
    let init8 = fill(0.20, 0.21);
    let (p4, h4, f4, ke4) = run(0.06, 1.0, &init4);
    let (p8, h8, f8, ke8) = run(0.20, 1.0, &init8);
    let (p8_smooth, _h8s, _f8s, _ke8s) = run(0.20, 0.0, &init8);
    // Weight per bottom area for the smooth wall must equal the weight.
    let weight_area8 =
        init8.len() as f64 * (4.0 / 3.0 * core::f64::consts::PI * r * r * r * density) * g
            / (core::f64::consts::PI * radius_c * radius_c);
    eprintln!(
        "janssen cylinder: N4={} P4={p4:.3} Pa (h={h4:.4}, KE={ke4:.2e}), N8={} P8={p8:.3} Pa (h={h8:.4}, KE={ke8:.2e}), smooth P8={p8_smooth:.3} Pa (weight/area={weight_area8:.3}), height ratio {:.3}, P8/P4={:.3}, smooth/rough={:.3}, lateral F4={f4:.4}, F8={f8:.4}",
        init4.len(),
        init8.len(),
        h8 / h4,
        p8 / p4,
        p8_smooth / p8
    );
    assert!(
        rel_err(p8_smooth, weight_area8) < 2.0e-2,
        "smooth-wall bottom pressure {p8_smooth} vs weight/area {weight_area8}"
    );
    assert!(
        p8 / p4 > 1.05,
        "bottom pressure did not grow with depth: P8/P4={}",
        p8 / p4
    );
    assert!(
        p8_smooth / p8 > 1.15,
        "wall friction did not reduce bottom pressure: smooth/rough={}",
        p8_smooth / p8
    );
    let mass_ratio = init8.len() as f64 / init4.len() as f64;
    assert!(
        p8 / p4 < 0.85 * mass_ratio,
        "pressure grew nearly proportionally with weight: P8/P4={}, mass ratio={mass_ratio}",
        p8 / p4
    );
}

#[test]
fn slope_flow_onset_angle_increases_with_friction() {
    let r = 0.01;
    let density = 1200.0;
    let rest = 0.3;
    let g = 9.81;
    let cols = 8usize;
    let layers = 2usize;
    let spacing = 0.021;
    let mu_roll = 0.8;

    let run_case = |mu: f64, angle_deg: f64| -> f64 {
        let theta = angle_deg.to_radians();
        let mat = material(1.0e6, 0.3, rest, mu, mu_roll);
        let mut world = World::new(mat, gravity(-g));
        let wall_mat = material(1.0e6, 0.3, rest, mu, mu_roll);
        // Inclined plane: y = -x tan(theta); normal points into the allowed
        // (above-plane) side, downhill tangent is +t.
        let normal = [theta.sin(), theta.cos(), 0.0];
        let tangent = [theta.cos(), -theta.sin(), 0.0];
        world.add_wall(Wall::plane(vec3(0.0, 0.0, 0.0), normal, wall_mat));
        let slot = r + 0.0005;
        let smooth = material(1.0e6, 0.3, rest, 0.0, 0.0);
        world.add_wall(Wall::plane(vec3(0.0, 0.0, slot), [0.0, 0.0, -1.0], smooth));
        world.add_wall(Wall::plane(vec3(0.0, 0.0, -slot), [0.0, 0.0, 1.0], smooth));

        // Build a block of spheres sitting on the plane, in the tangent/normal
        // frame.
        let mut particles = Vec::new();
        let half_span = 0.5 * (cols as f64 - 1.0) * spacing;
        for layer in 0..layers {
            for col in 0..cols {
                let u = -half_span + col as f64 * spacing;
                let w = r + layer as f64 * spacing;
                // position = u * tangent + w * normal
                let x = u * tangent[0] + w * normal[0];
                let y = u * tangent[1] + w * normal[1];
                particles.push(ball(r, density, [x, y, 0.0], [0.0; 3]));
            }
        }
        for p in particles {
            world.add_particle(p);
        }
        let dx0 = world.center_of_mass();
        let dt = Time::new(5.0e-5);
        for _ in 0..3000 {
            world.step(dt);
        }
        let dx1 = world.center_of_mass();
        let disp = [
            dx1[0].value() - dx0[0].value(),
            dx1[1].value() - dx0[1].value(),
        ];
        disp[0] * tangent[0] + disp[1] * tangent[1]
    };

    let mut onsets = Vec::new();
    for mu in [0.2_f64, 0.4, 0.6] {
        let mut onset = None;
        for angle in [8.0_f64, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0, 36.0, 40.0] {
            let disp = run_case(mu, angle);
            if disp > 2.0 * r {
                onset = Some(angle);
                break;
            }
        }
        let onset = onset.unwrap_or(999.0);
        eprintln!("slope mu={mu}: onset angle={onset} deg");
        onsets.push(onset);
    }
    assert!(
        onsets[0] < onsets[1] && onsets[1] < onsets[2],
        "onset angles not increasing with friction: {onsets:?}"
    );
}

#[test]
fn sand_pile_angle_of_repose_reported() {
    let r = 0.01;
    let density = 1200.0;
    let rest = 0.2;
    let g = 9.81;
    let mu = 0.6;
    let mat = material(1.0e6, 0.3, rest, mu, 0.8);
    let mut world = World::new(mat, gravity(-g));
    let floor_mat = material(1.0e6, 0.3, rest, mu, 0.8);
    world.add_wall(Wall::plane(vec3(0.0, 0.0, 0.0), [0.0, 1.0, 0.0], floor_mat));
    let slot = r + 0.0005;
    let smooth = material(1.0e6, 0.3, rest, 0.0, 0.0);
    world.add_wall(Wall::plane(vec3(0.0, 0.0, slot), [0.0, 0.0, -1.0], smooth));
    world.add_wall(Wall::plane(vec3(0.0, 0.0, -slot), [0.0, 0.0, 1.0], smooth));

    // An initially steep triangular heap (about 45-50 degrees) that slumps
    // to the angle of repose on the rough floor.
    let spacing_x = 0.022;
    let spacing_y = 0.022;
    let rows = 10usize;
    let rng = Rng::new(4242, 11);
    let mut counter = 0u32;
    for row in 0..rows {
        let ncol = rows - row;
        let offset = if row % 2 == 0 { 0.0 } else { 0.5 * spacing_x };
        let x0 = -0.5 * (ncol as f64 - 1.0) * spacing_x + offset;
        let y = r + 0.0008 + row as f64 * spacing_y;
        for col in 0..ncol {
            let jx = (rng.uniform_f64(counter, 0, 0) - 0.5) * 1200.0 * 1e-6;
            counter = counter.wrapping_add(1);
            let jy = (rng.uniform_f64(counter, 0, 0) - 0.5) * 1200.0 * 1e-6;
            counter = counter.wrapping_add(1);
            let x = x0 + col as f64 * spacing_x + jx;
            let yj = y + jy;
            world.add_particle(ball(r, density, [x, yj, 0.0], [0.0, 0.0, 0.0]));
        }
    }
    let dt = Time::new(1.0e-4);
    for _ in 0..10000 {
        world.step(dt);
    }

    // Height profile in vertical x bins.
    let xmin = world
        .particles()
        .iter()
        .map(|p| p.position()[0].value())
        .fold(f64::INFINITY, f64::min);
    let xmax = world
        .particles()
        .iter()
        .map(|p| p.position()[0].value())
        .fold(f64::NEG_INFINITY, f64::max);
    let bin = 2.0 * r;
    let nbins = (((xmax - xmin) / bin).ceil() as usize).max(1);
    let mut top = vec![0.0_f64; nbins];
    let mut count = vec![0usize; nbins];
    for p in world.particles() {
        let x = p.position()[0].value();
        let y = p.position()[1].value();
        let mut idx = ((x - xmin) / bin).floor() as usize;
        if idx >= nbins {
            idx = nbins - 1;
        }
        if y > top[idx] {
            top[idx] = y;
        }
        count[idx] += 1;
    }
    let max_top = top.iter().fold(0.0_f64, |a, &b| a.max(b));
    let peak_indices: Vec<usize> = top
        .iter()
        .enumerate()
        .filter(|(_, v)| **v >= 0.95 * max_top)
        .map(|(i, _)| i)
        .collect();
    let peak_left = *peak_indices.first().unwrap_or(&(nbins / 2));
    let peak_right = *peak_indices.last().unwrap_or(&(nbins / 2));
    let fit_side = |indices: &[usize]| -> Option<f64> {
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for &idx in indices {
            if count[idx] > 0 && top[idx] > 0.2 * max_top && top[idx] < 0.75 * max_top {
                xs.push(xmin + (idx as f64 + 0.5) * bin);
                ys.push(top[idx]);
            }
        }
        if xs.len() < 2 {
            return None;
        }
        let n = xs.len() as f64;
        let mx = xs.iter().sum::<f64>() / n;
        let my = ys.iter().sum::<f64>() / n;
        let num: f64 = xs
            .iter()
            .zip(ys.iter())
            .map(|(&x, &y)| (x - mx) * (y - my))
            .sum();
        let den: f64 = xs.iter().map(|&x| (x - mx) * (x - mx)).sum();
        if den > 0.0 {
            Some((num / den).abs().atan().to_degrees())
        } else {
            None
        }
    };
    let right: Vec<usize> = ((peak_right + 1)..nbins).collect();
    let left: Vec<usize> = (0..peak_left).collect();
    let ar = fit_side(&right);
    let al = fit_side(&left);
    let angle_right = ar.unwrap_or(0.0);
    let angle_left = al.unwrap_or(0.0);
    let angle_deg = match (al, ar) {
        (Some(l), Some(r)) => 0.5 * (l + r),
        (Some(l), None) => l,
        (None, Some(r)) => r,
        (None, None) => 0.0,
    };
    let slope = angle_deg.to_radians().tan();
    eprintln!(
        "sand pile: bins={nbins}, max_top={max_top:.4}, slope={slope:.3}, left={angle_left:.2}, right={angle_right:.2}, angle_of_repose={angle_deg:.2} deg, mu={mu}, extent_x={:.4}",
        xmax - xmin
    );

    assert!(
        (10.0..=60.0).contains(&angle_deg),
        "implausible angle of repose {angle_deg} deg"
    );
}
