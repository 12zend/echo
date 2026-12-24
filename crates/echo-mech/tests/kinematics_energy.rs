//! Model tests of work and energy conversion (PH-03-034, PH-03-035).

use core::f64::consts::{FRAC_PI_3, TAU};

use echo_core::units::{Acceleration, Dimensionless, Energy, Force, Length, Mass, Time, Velocity};
use echo_mech::kinematics::energy::{
    DampedSpring, SpringMass, constant_force_work, spring_energy, spring_force, weight,
    work_trapezoid,
};
use echo_mech::kinematics::{DampingCoefficient, Stiffness};

#[test]
fn work_integrals_match_closed_forms() {
    let f = Force::new(5.0);
    let d = Length::new(2.0);
    let angle = Dimensionless::new(FRAC_PI_3);
    let w_const = work_trapezoid(
        |_| Force::new(f.value() * angle.value().cos()),
        Length::new(0.0),
        d,
        50,
    )
    .unwrap();
    assert!((w_const.value() - constant_force_work(f, d, angle).value()).abs() < 1e-13);

    let k = Stiffness::new(12.0);
    let a = Length::new(0.3);
    let w_spring = work_trapezoid(|x| spring_force(k, x), Length::new(0.0), a, 500).unwrap();
    assert!((w_spring.value() + spring_energy(k, a).value()).abs() < 1e-13);

    let nonlinear = |x: Length| {
        let xv = x.value();
        Force::new(k.value() * xv * (1.0 + (xv / a.value()).powi(2)))
    };
    let expected = 0.75 * k.value() * a.value() * a.value();
    let w100 = work_trapezoid(nonlinear, Length::new(0.0), a, 100).unwrap();
    let w200 = work_trapezoid(nonlinear, Length::new(0.0), a, 200).unwrap();
    let order = ((w100.value() - expected).abs() / (w200.value() - expected).abs()).log2();
    assert!((order - 2.0).abs() < 0.05, "order {order}");
}

#[test]
fn spring_mass_conserves_energy_and_period() {
    let mass = Mass::new(1.0);
    let k = Stiffness::new(20.0);
    let spring = SpringMass { mass, stiffness: k };
    let amplitude = Length::new(0.2);
    let period = TAU * (mass.value() / k.value()).sqrt();
    let omega = spring.angular_frequency().unwrap().value();
    assert!((omega - (k.value() / mass.value()).sqrt()).abs() < 1e-14);
    let steps_per_period = 1000usize;
    let dt = Time::new(period / steps_per_period as f64);
    let mut x = amplitude;
    let mut v = Velocity::new(0.0);
    let e0 = 0.5 * k.value() * amplitude.value() * amplitude.value();
    let mut max_drift = 0.0_f64;
    for _ in 0..steps_per_period * 5 {
        let (xn, vn) = spring.verlet_step(x, v, dt);
        x = xn;
        v = vn;
        let e = spring.energy(x, v).value();
        max_drift = max_drift.max((e - e0).abs() / e0);
    }
    assert!(max_drift < 1e-4, "drift {max_drift}");
}

#[test]
fn damped_spring_budget_closes() {
    let mass = Mass::new(1.0);
    let k = Stiffness::new(20.0);
    let c = DampingCoefficient::new(0.4);
    let damped = DampedSpring {
        mass,
        stiffness: k,
        damping: c,
    };
    let amplitude = Length::new(0.2);
    let period = TAU * (mass.value() / k.value()).sqrt();
    let dt = Time::new(period / 2000.0);
    let mut x = amplitude;
    let mut v = Velocity::new(0.0);
    let e0 = 0.5 * k.value() * amplitude.value() * amplitude.value();
    let mut q = 0.0_f64;
    for _ in 0..4000 {
        let (xn, vn) = damped.step(x, v, dt);
        let p0 = damped.dissipated_power(v).value();
        let p1 = damped.dissipated_power(vn).value();
        q += 0.5 * (p0 + p1) * dt.value();
        x = xn;
        v = vn;
    }
    let e_end = damped.energy(x, v).value();
    assert!((e_end + q - e0).abs() / e0 < 1e-3);
    assert!(q > 0.0);
}

#[test]
fn rejects_bad_work_inputs() {
    let w = work_trapezoid(|_| Force::new(1.0), Length::new(0.0), Length::new(1.0), 0);
    assert!(w.is_err());
    let weight_value = weight(Mass::new(2.0), Acceleration::new(9.8));
    assert!((weight_value.value() - 19.6).abs() < 1e-12);
    let _: Energy = spring_energy(Stiffness::new(1.0), Length::new(1.0));
}
