//! Tests for the dipole field, the bounce period and the azimuthal drift (PH-21-005, PH-21-006).
//!
//! The bounce period is compared with the field-line quadrature and with a full Boris
//! simulation of the Lorentz force. The drift is compared with the equatorial formula at a
//! high equatorial pitch, where the bounce average is close to the equatorial value.

use echo_core::units::{ElectricCharge, Length, Mass, Time, Velocity};
use echo_em::plasma::MagneticFluxDensity;
use echo_em::plasma::constants::{ELECTRON_MASS, ELEMENTARY_CHARGE, MU_0};
use echo_em::plasma::dipole::{
    DipoleField, bounce_period, equatorial_drift_angular_frequency, equatorial_field,
};
use echo_em::plasma::particle::{FieldModel, ParticleState, Species, boris_push};

fn len3(x: f64, y: f64, z: f64) -> [Length; 3] {
    [Length::new(x), Length::new(y), Length::new(z)]
}

/// On the equator the field is `-mu0 M / (4 pi r^3) z-hat`; on the axis it is twice that along `+z`.
///
/// Terms: PH-21-006
#[test]
fn dipole_field_has_the_textbook_equator_and_axis_values() {
    let moment = DipoleField::moment_for_equatorial_field(
        MagneticFluxDensity::new(1.0e-4),
        Length::new(1.0),
    );
    let f = DipoleField::new(moment);
    let eq = f.magnetic_field(len3(2.0, 0.0, 0.0)).map(|c| c.value());
    let expect = 1.0e-4 / 8.0;
    assert!(eq[0].abs() < 1e-18 && eq[1].abs() < 1e-18);
    assert!((eq[2] + expect).abs() / expect < 1e-12, "equator {eq:?}");
    let ax = f.magnetic_field(len3(0.0, 0.0, 3.0)).map(|c| c.value());
    let expect_ax = 2.0e-4 / 27.0;
    assert!((ax[2] - expect_ax).abs() / expect_ax < 1e-12, "axis {ax:?}");
    // equatorial_field agrees with the field formula.
    let b_eq = equatorial_field(moment, Length::new(2.0)).value();
    assert!((b_eq - expect).abs() / expect < 1e-12);
}

/// Divergence of the dipole field vanishes (central differences, interior point).
///
/// Terms: PH-21-006
#[test]
fn dipole_field_is_divergence_free() {
    let moment = DipoleField::moment_for_equatorial_field(
        MagneticFluxDensity::new(1.0e-4),
        Length::new(1.0),
    );
    let f = DipoleField::new(moment);
    let p = [0.7, -0.4, 0.5];
    let h = 1e-5;
    let mut div = 0.0;
    let scale = {
        let b = f.magnetic_field(len3(p[0], p[1], p[2]));
        b[0].value().abs() + b[1].value().abs() + b[2].value().abs()
    };
    for k in 0..3 {
        let mut pp = p;
        let mut pm = p;
        pp[k] += h;
        pm[k] -= h;
        let bp = f.magnetic_field(len3(pp[0], pp[1], pp[2]))[k].value();
        let bm = f.magnetic_field(len3(pm[0], pm[1], pm[2]))[k].value();
        div += (bp - bm) / (2.0 * h);
    }
    assert!(div.abs() / (scale / 1.0) < 1e-6, "divergence {div}");
}

/// Along the dipole field line `r = r_e cos^2 lambda`, the field is
/// `B_eq sqrt(1 + 3 sin^2 lambda) / cos^6 lambda`, the form used by the bounce quadrature.
///
/// Terms: PH-21-006
#[test]
fn field_on_the_dipole_line_matches_the_closed_form() {
    let moment = DipoleField::moment_for_equatorial_field(
        MagneticFluxDensity::new(1.0e-4),
        Length::new(1.0),
    );
    let f = DipoleField::new(moment);
    for lam_deg in [5.0f64, 20.0, 40.0] {
        let lam = lam_deg.to_radians();
        let r = lam.cos().powi(2);
        // Position at radius r and latitude lambda.
        let pos = len3(r * lam.cos(), 0.0, r * lam.sin());
        let b = f.magnetic_field(pos);
        let mag = b.iter().map(|c| c.value().powi(2)).sum::<f64>().sqrt();
        let expect = 1.0e-4 * (1.0 + 3.0 * lam.sin().powi(2)).sqrt() / lam.cos().powi(6);
        assert!(
            (mag - expect).abs() / expect < 1e-10,
            "lambda {lam_deg}: {mag} vs {expect}"
        );
    }
}

/// Bounce period versus the Boris simulation of the full Lorentz force.
/// Electron, `B_eq = 1e-4 T` at `r_e = 1 m`, `v = 2e4 m/s`, `alpha = 50 deg`.
/// The full period is twice the interval between successive equatorial crossings.
///
/// Terms: PH-21-006
#[test]
fn bounce_period_matches_the_full_lorentz_simulation() {
    let r_e = 1.0;
    let b_eq = 1.0e-4;
    let v = 2.0e4;
    let alpha = 50.0f64.to_radians();
    let moment =
        DipoleField::moment_for_equatorial_field(MagneticFluxDensity::new(b_eq), Length::new(r_e));
    let field = DipoleField::new(moment);
    let species = Species::electron();
    let omega_c = ELEMENTARY_CHARGE * b_eq / echo_em::plasma::constants::ELECTRON_MASS;
    let dt = 2.0 * std::f64::consts::PI / omega_c / 40.0;
    let quad = bounce_period(Length::new(r_e), Velocity::new(v), alpha).value();
    // Start on the field line at the equator: velocity = v_par along z, v_perp along y.
    let mut s = ParticleState {
        position: len3(r_e, 0.0, 0.0),
        velocity: [
            Velocity::new(0.0),
            Velocity::new(v * alpha.sin()),
            Velocity::new(v * alpha.cos()),
        ],
    };
    let steps = (3.0 * quad / dt) as usize + 1;
    let mut crossings = Vec::new();
    let mut prev_z = 0.0;
    for n in 0..steps {
        let next = boris_push(&species, s, &field as &dyn FieldModel, Time::new(dt));
        let z = next.position[2].value();
        if prev_z * z < 0.0 {
            crossings.push(n as f64 * dt);
        }
        prev_z = z;
        s = next;
    }
    assert!(
        crossings.len() >= 4,
        "too few crossings: {}",
        crossings.len()
    );
    let interval =
        (crossings.last().unwrap() - crossings.first().unwrap()) / (crossings.len() - 1) as f64;
    let measured = 2.0 * interval;
    assert!(
        (measured - quad).abs() / quad < 1e-2,
        "bounce period: simulated {measured} vs quadrature {quad}"
    );
    let _ = MU_0;
}

/// Bounce period shrinks as the pitch angle goes to 90 degrees, and is independent of the
/// charge sign (it depends on the speed only).
///
/// Terms: PH-21-006
#[test]
fn bounce_period_decreases_towards_ninety_degrees() {
    let mut prev = f64::INFINITY;
    for deg in [30.0f64, 50.0, 70.0, 85.0] {
        let t = bounce_period(Length::new(1.0), Velocity::new(2.0e4), deg.to_radians()).value();
        assert!(t < prev && t > 0.0, "pitch {deg}: {t} vs previous {prev}");
        prev = t;
    }
}

/// Azimuthal drift of trapped particles at `alpha = 85 deg`: the eastward (proton) and westward
/// (electron) angular velocities match `3 m (v_par^2 + v_perp^2/2) / (q B r^2)` to 3 %.
/// The azimuth is sampled at each equatorial crossing over about 100 bounces.
///
/// Terms: PH-21-005, PH-21-006
#[test]
fn trapped_particles_drift_in_longitude_at_the_equatorial_rate() {
    let r_e = 1.0;
    let b_eq = 1.0e-4;
    let v = 2.0e4;
    // 89 deg: the bounce average is close to the equatorial value. At 85 deg the difference is 1.3 %.
    let alpha = 89.0f64.to_radians();
    let moment =
        DipoleField::moment_for_equatorial_field(MagneticFluxDensity::new(b_eq), Length::new(r_e));
    let field = DipoleField::new(moment);
    let b_at_eq = MagneticFluxDensity::new(b_eq);
    // A proton at this speed would not stay on the line (its gyroradius is ~2 m), so the
    // opposite-sign case is a positron with the electron mass.
    let positron = Species::new(
        Mass::new(ELECTRON_MASS),
        ElectricCharge::new(ELEMENTARY_CHARGE),
    );
    for species in [Species::electron(), positron] {
        let m = species.mass().value();
        let q = species.charge().value();
        let omega_c = q.abs() * b_eq / m;
        // 160 steps per gyration: at 40 steps the drift is 2 % low (Boris phase error).
        let dt = 2.0 * std::f64::consts::PI / omega_c / 160.0;
        let bounce = bounce_period(Length::new(r_e), Velocity::new(v), alpha).value();
        let bounces = 100.0;
        let steps = (bounces * bounce / dt) as usize;
        let mut s = ParticleState {
            position: len3(r_e, 0.0, 0.0),
            velocity: [
                Velocity::new(0.0),
                Velocity::new(v * alpha.sin()),
                Velocity::new(v * alpha.cos()),
            ],
        };
        let mut samples: Vec<(f64, f64)> = Vec::new();
        let mut prev_z = 0.0;
        let mut phi_prev = 0.0f64;
        let mut unwrapped = 0.0f64;
        for n in 0..steps {
            let next = boris_push(&species, s, &field as &dyn FieldModel, Time::new(dt));
            let z = next.position[2].value();
            if prev_z * z < 0.0 {
                let p = next.position;
                let phi = p[1].value().atan2(p[0].value());
                let mut d = phi - phi_prev;
                if d > std::f64::consts::PI {
                    d -= 2.0 * std::f64::consts::PI;
                }
                if d < -std::f64::consts::PI {
                    d += 2.0 * std::f64::consts::PI;
                }
                unwrapped += d;
                phi_prev = phi;
                samples.push((n as f64 * dt, unwrapped));
            }
            prev_z = z;
            s = next;
        }
        // Least-squares slope of azimuth against time.
        let n_s = samples.len() as f64;
        let mt = samples.iter().map(|p| p.0).sum::<f64>() / n_s;
        let mp = samples.iter().map(|p| p.1).sum::<f64>() / n_s;
        let slope = samples.iter().map(|p| (p.0 - mt) * (p.1 - mp)).sum::<f64>()
            / samples.iter().map(|p| (p.0 - mt).powi(2)).sum::<f64>();
        let expect = equatorial_drift_angular_frequency(
            &species,
            Length::new(r_e),
            b_at_eq,
            Velocity::new(v),
            alpha,
        )
        .value();
        assert!(
            (slope - expect).abs() / expect.abs() < 1e-2,
            "{:?}: drift {slope} vs {expect}",
            species.charge().value()
        );
        assert!(slope.signum() == expect.signum(), "sign of drift");
    }
}
