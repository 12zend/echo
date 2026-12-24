//! Tests of oblique bounce with friction (T-0337, PH-03-058).

use echo_core::units::{Acceleration, Length, Mass, Velocity};
use echo_mech::contact_motion::AngularVelocity;
use echo_mech::contact_motion::bounce::{
    BASE_RESTITUTION, ImpactBody, ImpactState, SOLID_SPHERE_KAPPA, impact_solid_sphere,
    simulate_bounce_sequence,
};

fn body(mu: f64, e: f64) -> ImpactBody {
    ImpactBody {
        mass: Mass::new(0.1),
        radius: Length::new(0.02),
        inertia_factor: SOLID_SPHERE_KAPPA,
        restitution: e,
        friction: mu,
    }
}

fn state(vx: f64, vz: f64, omega: f64) -> ImpactState {
    ImpactState {
        tangential_velocity: Velocity::new(vx),
        normal_velocity: Velocity::new(vz),
        angular_velocity: AngularVelocity::new(omega),
    }
}

#[test]
fn sliding_and_sticking_analytic_branches() {
    let b = body(0.3, BASE_RESTITUTION);
    let s = impact_solid_sphere(&b, state(2.0, -1.0, 0.0)).unwrap();
    assert!(s.sliding);
    let mu_jn = 0.3 * s.normal_impulse.value();
    assert!((s.tangential_impulse.value().abs() - mu_jn).abs() < 1e-12);
    assert!((s.post.normal_velocity.value() - 0.5).abs() < 1e-12);
    let l_rel = (s.angular_momentum_after.value() - s.angular_momentum_before.value()).abs()
        / s.angular_momentum_before.value().abs();
    assert!(l_rel < 1e-12);
    // Spin sign: friction to the left increases clockwise spin (positive here).
    assert!(s.post.angular_velocity.value() > 0.0);
    // Energy cannot increase.
    assert!(s.energy_after.value() <= s.energy_before.value() + 1e-12);

    let st = impact_solid_sphere(&b, state(1.0, -1.0, 0.0)).unwrap();
    assert!(!st.sliding);
    let u_after =
        st.post.tangential_velocity.value() - b.radius.value() * st.post.angular_velocity.value();
    assert!(u_after.abs() < 1e-12);
    let l_rel = (st.angular_momentum_after.value() - st.angular_momentum_before.value()).abs()
        / st.angular_momentum_before.value().abs();
    assert!(l_rel < 1e-12);
    // Analytic sticking impulse: -(2/7) m u.
    let expected = -(2.0 / 7.0) * b.mass.value() * 1.0;
    assert!((st.tangential_impulse.value() - expected).abs() < 1e-13);
}

#[test]
fn boundary_between_stick_and_slide_is_continuous() {
    let b = body(0.3, 0.5);
    let jn = b.mass.value() * (1.0 + b.restitution) * 1.0;
    let mu_jn = b.friction * jn;
    let u_crit = mu_jn * 3.5 / b.mass.value();
    let below = impact_solid_sphere(&b, state(u_crit * (1.0 - 1e-6), -1.0, 0.0)).unwrap();
    let above = impact_solid_sphere(&b, state(u_crit * (1.0 + 1e-6), -1.0, 0.0)).unwrap();
    assert!(!below.sliding);
    assert!(above.sliding);
    assert!(
        (below.post.angular_velocity.value() - above.post.angular_velocity.value()).abs() < 1e-3
    );
}

#[test]
fn sequence_is_deterministic_and_dissipates() {
    let b = body(0.3, 0.5);
    let g = Acceleration::new(9.8);
    let seq = simulate_bounce_sequence(state(2.0, -1.0, 0.0), &b, g, 5).unwrap();
    assert_eq!(seq.impacts.len(), 5);
    assert!(seq.points.len() >= 5 * 32);
    let again = simulate_bounce_sequence(state(2.0, -1.0, 0.0), &b, g, 5).unwrap();
    assert_eq!(seq, again);
    // Normal rebound speed decays by e each bounce.
    for pair in seq.impacts.windows(2) {
        let v_before = pair[0].post.normal_velocity.value();
        let v_after = pair[1].post.normal_velocity.value();
        // The next incoming speed equals the previous outgoing speed.
        assert!((v_after - b.restitution * v_before).abs() < 1e-9 * v_before);
    }
    assert!(simulate_bounce_sequence(state(1.0, 1.0, 0.0), &b, g, 1).is_err());
    assert!(simulate_bounce_sequence(state(1.0, -1.0, 0.0), &b, g, 0).is_err());
}
