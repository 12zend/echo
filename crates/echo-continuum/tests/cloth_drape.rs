//! Drape, pleat count and tablecloth OBJ image.
//!
//! Terms: PH-04-063

use std::path::PathBuf;

use echo_continuum::cloth::{
    ArealDensity, ClothSystem, ContactSurface, ImplicitOptions, Integrator, SheetMaterial,
    TriangularMesh,
};
use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::units::{
    Acceleration, Dimensionless, Energy, Frequency, InverseLength, Length, Pressure, Time,
};

fn drape_material() -> SheetMaterial {
    SheetMaterial::isotropic(
        Pressure::new(1.0e5),
        Dimensionless::new(0.3),
        Length::new(1.0e-3),
        ArealDensity::new(0.2),
        Energy::new(3.0e-4),
    )
    .expect("material")
}

fn step_opts() -> ImplicitOptions {
    ImplicitOptions {
        max_newton: 25,
        max_cg_iterations: 2000,
        cg_relative_tolerance: 1.0e-7,
        force_tolerance: 1.0e-3,
        regularization: 1.0e-8,
    }
}

fn obj_path(name: &str) -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.pop();
    p.pop();
    p.push("target");
    p.push("cloth");
    std::fs::create_dir_all(&p).expect("mkdir target/cloth");
    p.push(name);
    p
}

#[test]
#[ignore]
fn square_tablecloth_drape_writes_obj() {
    let side = 0.8_f64;
    let nx = 10usize;
    let ny = 10usize;
    let radius = 0.25_f64;
    let height = 0.35_f64;
    let mesh = TriangularMesh::rectangular_grid(Length::new(side), Length::new(side), nx, ny)
        .expect("mesh");
    let mut sys = ClothSystem::new(mesh.clone(), drape_material()).expect("system");
    let rng = Rng::new(42, 3);
    let start_z = height + 0.03;
    let positions: Vec<Vec3<f64>> = mesh
        .rest_positions()
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let noise = 1.0e-3 * (rng.uniform_f64(i as u32, 0, 0) - 0.5);
            Vec3::new(p[0] - 0.5 * side, p[1] - 0.5 * side, start_z + noise)
        })
        .collect();
    sys.set_positions(&positions).expect("positions");
    sys.set_gravity(Acceleration::new(9.81));
    sys.set_drag(Frequency::new(3.0), InverseLength::new(0.2));
    let cylinder = ContactSurface::cylinder(
        Vec3::new(0.0, 0.0, 0.0),
        Length::new(radius),
        Length::new(height),
    )
    .expect("cylinder");
    let floor =
        ContactSurface::plane(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0)).expect("plane");
    sys.set_contacts(vec![cylinder, floor], Dimensionless::new(0.5));
    let opts = step_opts();
    let dt = 0.02;
    let steps = 80usize;
    let t0 = std::time::Instant::now();
    let mut total_iters = 0usize;
    for step in 0..steps {
        let stats = sys
            .step(Time::new(dt), Integrator::BackwardEuler, &opts)
            .unwrap_or_else(|e| panic!("step {step} failed: {e}"));
        assert!(stats.converged);
        total_iters += stats.iterations;
    }
    let elapsed = t0.elapsed();
    let out = obj_path("tablecloth.obj");
    sys.write_obj(&out).expect("write obj");
    let pos = sys.positions();
    let min_z = pos.iter().map(|p| p.z).fold(f64::MAX, f64::min);
    let max_z = pos.iter().map(|p| p.z).fold(f64::MIN, f64::max);
    let mut max_pen = 0.0_f64;
    for p in &pos {
        max_pen = max_pen.max(cylinder.penetration(*p).value());
        max_pen = max_pen.max(floor.penetration(*p).value());
    }
    let vel = sys.velocities();
    let max_v = vel.iter().map(|v| v.norm()).fold(0.0_f64, f64::max);
    println!(
        "drape time={elapsed:?} total_newton={total_iters} min_z={min_z:.4} max_z={max_z:.4} max_v={max_v:.4} max_pen={max_pen:e}"
    );
    assert!(
        std::fs::metadata(&out).is_ok(),
        "OBJ was not written: {}",
        out.display()
    );
    assert_eq!(max_pen, 0.0, "cloth penetrated contact");
    println!("OBJ: {}", out.display());
}

#[test]
#[ignore]
fn disk_cloth_pleat_count_depends_on_initial_perturbation() {
    let radius = 0.12_f64;
    let rings = 4usize;
    let sectors = 20usize;
    let table_radius = 0.05_f64;
    let table_height = 0.10_f64;
    let run = |seed: u64, symmetric_mode: Option<f64>| -> (usize, f64) {
        let mesh = TriangularMesh::disk(Length::new(radius), rings, sectors).expect("disk");
        let mut sys = ClothSystem::new(mesh.clone(), drape_material()).expect("system");
        let start_z = table_height + 0.01;
        let rng = Rng::new(seed, 9);
        let positions: Vec<Vec3<f64>> = mesh
            .rest_positions()
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
                let theta = p[1].atan2(p[0]);
                let noise = if let Some(m) = symmetric_mode {
                    2.0e-3 * (m * theta).sin() * (r / radius)
                } else {
                    1.0e-3 * (rng.uniform_f64(i as u32, 0, 0) - 0.5)
                };
                Vec3::new(p[0], p[1], start_z + noise)
            })
            .collect();
        sys.set_positions(&positions).expect("positions");
        sys.set_gravity(Acceleration::new(9.81));
        sys.set_drag(Frequency::new(4.0), InverseLength::new(0.3));
        let table = ContactSurface::cylinder(
            Vec3::new(0.0, 0.0, 0.0),
            Length::new(table_radius),
            Length::new(table_height),
        )
        .expect("table");
        sys.set_contacts(vec![table], Dimensionless::new(0.4));
        let opts = step_opts();
        let dt = 0.01;
        let steps = 80;
        for _ in 0..steps {
            let stats = sys
                .step(Time::new(dt), Integrator::BackwardEuler, &opts)
                .expect("step");
            assert!(stats.converged);
        }
        // Outer rim heights (last ring indices 1 + (rings-1)*sectors..).
        let pos = sys.positions();
        let rim_start = 1 + (rings - 1) * sectors;
        let z_rim: Vec<f64> = (0..sectors).map(|s| pos[rim_start + s].z).collect();
        let mean = z_rim.iter().sum::<f64>() / sectors as f64;
        let amp = z_rim.iter().map(|z| (z - mean).abs()).fold(0.0, f64::max);
        // Count local maxima above the mean around the rim.
        let mut peaks = 0usize;
        for s in 0..sectors {
            let z = z_rim[s];
            let prev = z_rim[(s + sectors - 1) % sectors];
            let next = z_rim[(s + 1) % sectors];
            if z > mean && z >= prev && z > next {
                peaks += 1;
            }
        }
        (peaks, amp)
    };
    let t0 = std::time::Instant::now();
    let random = run(7, None);
    let sym4 = run(7, Some(4.0));
    let sym5 = run(7, Some(5.0));
    assert!(
        random.0 >= 2,
        "expected folds in the random disk drape, got {random:?}"
    );
    assert!(
        sym4.0 >= 3,
        "expected folds for the 4-fold symmetric seed, got {sym4:?}"
    );
    assert!(
        sym5.0 >= 2,
        "expected folds for the 5-fold symmetric seed, got {sym5:?}"
    );
    println!(
        "pleats random={random:?} sym4={sym4:?} sym5={sym5:?} time={:?}",
        t0.elapsed()
    );
}
