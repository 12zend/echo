//! Tests for the charged particle motion (PH-21-005, PH-21-006).
//!
//! Expected values are analytic (gyration circle, drift formulas, adiabatic
//! invariant) and independent of the integrator. Electrons and protons are
//! both tested, and velocities are oblique where it matters.

use echo_core::units::{Length, Time, Velocity};
use echo_em::plasma::constants::{ELECTRON_MASS, ELEMENTARY_CHARGE, PROTON_MASS, SPEED_OF_LIGHT};
use echo_em::plasma::particle::{
    FieldModel, GradientField, MirrorField, ParticleState, Species, UniformField, boris_push,
    lorentz_factor,
};
use echo_em::plasma::{ElectricField, MagneticFluxDensity};

/// Integrates a particle for `steps` steps and returns the trajectory samples.
fn trajectory(
    species: &Species,
    start: ParticleState,
    field: &dyn FieldModel,
    dt: f64,
    steps: usize,
) -> Vec<ParticleState> {
    let mut out = Vec::with_capacity(steps + 1);
    let mut s = start;
    out.push(s);
    for _ in 0..steps {
        s = boris_push(species, s, field, Time::new(dt));
        out.push(s);
    }
    out
}

fn vec_len(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

fn xyz(p: [Length; 3]) -> [f64; 3] {
    p.map(|c| c.value())
}

fn uvw(v: [Velocity; 3]) -> [f64; 3] {
    v.map(|c| c.value())
}

fn state(pos: [f64; 3], vel: [f64; 3]) -> ParticleState {
    ParticleState {
        position: pos.map(Length::new),
        velocity: vel.map(Velocity::new),
    }
}

fn uniform_b(bz: f64) -> UniformField {
    UniformField {
        e: [ElectricField::new(0.0); 3],
        b: [
            MagneticFluxDensity::new(0.0),
            MagneticFluxDensity::new(0.0),
            MagneticFluxDensity::new(bz),
        ],
    }
}

/// Relativistic gyration in a uniform B. Analytic: radius r = gamma m v / (|q| B),
/// angular frequency w = |q| B / (gamma m), circle centred at (0, -sign(q) r).
///
/// Terms: PH-21-005
#[test]
fn relativistic_gyration_follows_the_analytic_circle_for_both_charges() {
    let b0 = 1.0;
    // 1 MeV kinetic energy; gamma from the definition KE = (gamma - 1) m c^2.
    let ke_j = 1.0e6 * ELEMENTARY_CHARGE;
    for species in [Species::electron(), Species::proton()] {
        let m = species.mass().value();
        let q = species.charge().value();
        let gamma = 1.0 + ke_j / (m * SPEED_OF_LIGHT * SPEED_OF_LIGHT);
        let p = (gamma * gamma - 1.0).sqrt() * m * SPEED_OF_LIGHT;
        let v = p / (gamma * m);
        let radius = p / (q.abs() * b0);
        let omega = q.abs() * b0 / (gamma * m);
        let period = 2.0 * std::f64::consts::PI / omega;
        let steps = 4000;
        let dt = period / steps as f64;
        // Velocity along +x at the origin; the centre sits at (0, -sign(q) r).
        let sign = -q.signum();
        let start = state([0.0; 3], [v, 0.0, 0.0]);
        let field = uniform_b(b0);
        let traj = trajectory(&species, start, &field, dt, steps);
        let mut max_err: f64 = 0.0;
        for (i, s) in traj.iter().enumerate() {
            let t = i as f64 * dt;
            let exact = [
                radius * (omega * t).sin(),
                sign * radius * (1.0 - (omega * t).cos()),
            ];
            let x = xyz(s.position);
            let err = ((x[0] - exact[0]).powi(2) + (x[1] - exact[1]).powi(2)).sqrt();
            max_err = max_err.max(err / radius);
        }
        assert!(max_err < 1e-4, "gyration error {max_err} for q={q}");
        // Half a period later the chord is the diameter 2 r on the side set by the charge sign.
        let half = traj[steps / 2];
        assert!(
            (xyz(half.position)[1] - sign * 2.0 * radius).abs() / radius < 1e-4,
            "chord mismatch"
        );
    }
}

/// Boris is second order: the error over one gyration period drops by about 4 when dt is halved.
/// The analytic circle is relativistic (gamma from the kinetic energy), so the
/// reference frequency matches the integrator's `w = |q| B / (gamma m)`.
///
/// Terms: PH-21-005
#[test]
fn boris_gyration_is_second_order() {
    let species = Species::electron();
    let b0 = 1.0;
    let ke_j = 10.0 * ELEMENTARY_CHARGE;
    let m = ELECTRON_MASS;
    let gamma = 1.0 + ke_j / (m * SPEED_OF_LIGHT * SPEED_OF_LIGHT);
    let p = (gamma * gamma - 1.0).sqrt() * m * SPEED_OF_LIGHT;
    let v = p / (gamma * m);
    let omega = ELEMENTARY_CHARGE * b0 / (gamma * m);
    let radius = p / (ELEMENTARY_CHARGE * b0);
    let period = 2.0 * std::f64::consts::PI / omega;
    let field = uniform_b(b0);
    let mut errs = Vec::new();
    for steps in [100usize, 200, 400] {
        let dt = period / steps as f64;
        let traj = trajectory(&species, state([0.0; 3], [v, 0.0, 0.0]), &field, dt, steps);
        let mut e: f64 = 0.0;
        for (i, s) in traj.iter().enumerate() {
            let t = i as f64 * dt;
            let x = xyz(s.position);
            let ex = radius * (omega * t).sin();
            let ey = radius * (1.0 - (omega * t).cos());
            e = e.max(((x[0] - ex).powi(2) + (x[1] - ey).powi(2)).sqrt() / radius);
        }
        errs.push(e);
    }
    let r1 = errs[0] / errs[1];
    let r2 = errs[1] / errs[2];
    assert!((3.7..4.3).contains(&r1), "ratio {r1}, errors {errs:?}");
    assert!((3.7..4.3).contains(&r2), "ratio {r2}, errors {errs:?}");
}

/// A pure magnetic field does no work: |v| is unchanged, including for an oblique velocity.
///
/// Terms: PH-21-005
#[test]
fn magnetic_field_keeps_speed_for_oblique_motion() {
    let species = Species::proton();
    let v0 = [3.0e5, -1.0e5, 2.0e5];
    let speed0 = vec_len(v0);
    let field = UniformField {
        e: [ElectricField::new(0.0); 3],
        b: [
            MagneticFluxDensity::new(0.3),
            MagneticFluxDensity::new(-0.5),
            MagneticFluxDensity::new(1.2),
        ],
    };
    let traj = trajectory(&species, state([0.0; 3], v0), &field, 1e-9, 100_000);
    let last = traj.last().copied().unwrap_or(traj[0]);
    let speed = vec_len(uvw(last.velocity));
    assert!(
        (speed - speed0).abs() / speed0 < 1e-9,
        "speed drifted from {speed0} to {speed}"
    );
    // The lab-frame gamma of the state is the same as at the start.
    let g0 = lorentz_factor(Velocity::new(speed0));
    let g1 = lorentz_factor(Velocity::new(speed));
    assert!((g1 - g0).abs() / g0 < 1e-9);
}

/// E x B drift `E x B / B^2` for electrons and protons alike, with a parallel
/// electric field present. The average is taken over whole gyration periods.
///
/// Terms: PH-21-005
#[test]
fn exb_drift_is_the_same_for_electrons_and_protons() {
    let b0 = 1.0;
    let e0 = 1.0e3; // E/B = 1 km/s, classical regime
    let ez = 50.0; // parallel field: accelerates along B, must not change the drift
    let field = UniformField {
        e: [
            ElectricField::new(e0),
            ElectricField::new(0.0),
            ElectricField::new(ez),
        ],
        b: [
            MagneticFluxDensity::new(0.0),
            MagneticFluxDensity::new(0.0),
            MagneticFluxDensity::new(b0),
        ],
    };
    for species in [Species::electron(), Species::proton()] {
        let q = species.charge().value();
        let m = species.mass().value();
        let period = 2.0 * std::f64::consts::PI * m / (q.abs() * b0);
        let periods = 20usize;
        let steps_per = 400usize;
        let dt = period / steps_per as f64;
        let steps = periods * steps_per;
        let traj = trajectory(&species, state([0.0; 3], [0.0; 3]), &field, dt, steps);
        // Average velocity over whole periods (drop the start sample).
        let mut sum = [0.0f64; 3];
        for s in traj.iter().skip(1) {
            let v = uvw(s.velocity);
            for k in 0..3 {
                sum[k] += v[k];
            }
        }
        let avg = sum.map(|c| c / steps as f64);
        // E x B / B^2 with E = (e0, 0, ez), B = (0, 0, b0): (e0 * b0)(x-hat x z-hat)/b0^2 = -(e0/b0) y-hat.
        let expected_y = -e0 / b0;
        assert!(
            (avg[1] - expected_y).abs() / (e0 / b0) < 2e-3,
            "drift y {} vs {expected_y} for q={q}",
            avg[1]
        );
        assert!(avg[0].abs() / (e0 / b0) < 2e-3, "x drift {}", avg[0]);
        // Parallel motion: v_z(t) = (q ez / m) t. Compare at the last sample.
        let t_end = steps as f64 * dt;
        let vz = uvw(traj[steps].velocity)[2];
        let vz_exact = q * ez / m * t_end;
        assert!(
            (vz - vz_exact).abs() / vz_exact.abs() < 1e-6,
            "parallel velocity {vz} vs {vz_exact}"
        );
    }
}

/// Gradient drift `v = m v_perp^2 / (2 q B0 L) y-hat` for `B = B0 (1 + x/L) z-hat`.
/// The sign flips with the charge; electrons and protons are both checked.
///
/// The gyroradius is set to `r = 0.01 L`, because the drift per gyration is only
/// about `r / L` times the gyroradius. A tiny radius would be drowned by the
/// numerical phase error of the integrator.
///
/// Terms: PH-21-005
#[test]
fn gradient_drift_has_the_textbook_size_and_charge_sign() {
    let b0 = 1.0e-3;
    let l = 1.0;
    let field = GradientField {
        b0: MagneticFluxDensity::new(b0),
        scale_length: Length::new(l),
    };
    let v_par = 1.0e4;
    for species in [Species::electron(), Species::proton()] {
        let q = species.charge().value();
        let m = species.mass().value();
        let omega = q.abs() * b0 / m;
        let r_target = 0.01 * l;
        let v_perp = r_target * omega;
        let period = 2.0 * std::f64::consts::PI / omega;
        let periods = 20usize;
        let steps_per = 400usize;
        let dt = period / steps_per as f64;
        let steps = periods * steps_per;
        let start = state([0.0; 3], [v_perp, 0.0, v_par]);
        let traj = trajectory(&species, start, &field, dt, steps);
        let t_end = steps as f64 * dt;
        let y_end = xyz(traj[steps].position)[1];
        let drift_y = y_end / t_end;
        let expected = m * v_perp * v_perp / (2.0 * q * b0 * l);
        // The first-order correction in r / L is about 1 %.
        assert!(
            (drift_y - expected).abs() / expected.abs() < 3e-2,
            "gradient drift {drift_y} vs {expected} for q={q}"
        );
    }
}

/// Mirror reflection with the adiabatic invariant: `sin^2(alpha) / B` is constant, so a
/// particle with pitch `alpha` at the centre (B0) turns where `z_m = L cot(alpha)`.
/// With `B_max / B0 = 2` the loss cone is `alpha_c = 45 deg`.
///
/// Terms: PH-21-006
#[test]
fn mirror_turns_at_the_adiabatic_point_and_loss_cone_is_45_deg() {
    let b0 = 1.0;
    let l = 1.0;
    let field = MirrorField {
        b0: MagneticFluxDensity::new(b0),
        length: Length::new(l),
    };
    let run = |species: Species, speed: f64, alpha_deg: f64, steps: usize, dt: f64| {
        let a = alpha_deg.to_radians();
        let start = state([0.0; 3], [speed * a.sin(), 0.0, speed * a.cos()]);
        let mut s = start;
        let mut prev_z = 0.0;
        let mut prev_vz = speed * a.cos();
        for _ in 0..steps {
            let next = boris_push(&species, s, &field, Time::new(dt));
            let z = next.position[2].value();
            let vz = next.velocity[2].value();
            if prev_vz > 0.0 && vz <= 0.0 {
                // Reflection: linear interpolation of the sign change.
                let frac = prev_vz / (prev_vz - vz);
                return Some(prev_z + frac * (z - prev_z));
            }
            if z.abs() > 1.5 * l {
                return None; // escaped beyond the capped region
            }
            prev_z = z;
            prev_vz = vz;
            s = next;
        }
        None
    };
    // Electron at 1 keV (speed from the non-relativistic energy).
    let e_speed = (2.0 * 1.0e3 * ELEMENTARY_CHARGE / ELECTRON_MASS).sqrt();
    let omega_c = ELEMENTARY_CHARGE * b0 / ELECTRON_MASS;
    let dt = 2.0 * std::f64::consts::PI / omega_c / 400.0;
    let steps = 3_000_000;

    let z46 = run(Species::electron(), e_speed, 46.0, steps, dt).expect("46 deg must reflect");
    let expected46 = l / 46.0f64.to_radians().tan();
    assert!(
        (z46 - expected46).abs() / expected46 < 1e-3,
        "turning point {z46} vs {expected46}"
    );

    // 44 deg: below the loss cone, must escape through the capped region.
    assert!(
        run(Species::electron(), e_speed, 44.0, steps, dt).is_none(),
        "44 deg must escape"
    );

    // Charge sign does not change the mirror point (protons at a lower speed for a small gyroradius).
    let p_speed = 1.0e5;
    let omega_p = ELEMENTARY_CHARGE * b0 / PROTON_MASS;
    let dt_p = 2.0 * std::f64::consts::PI / omega_p / 400.0;
    let zp = run(Species::proton(), p_speed, 46.0, 4_000_000, dt_p)
        .expect("proton at 46 deg must reflect");
    assert!(
        (zp - expected46).abs() / expected46 < 3e-3,
        "proton turning point {zp} vs {expected46}"
    );
}
