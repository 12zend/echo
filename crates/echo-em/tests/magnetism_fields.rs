//! Tests for magnet shapes, dipole fields and inter-magnet forces
//! (PH-07-012, PH-07-022, PH-07-034).

use std::f64::consts::PI;

use echo_core::units::{ElectricCurrent, Length};
use echo_em::magnetism::constants::MU_0_CARD;
use echo_em::magnetism::dipole::{
    Dipole, DipoleEnsemble, circular_loop_axial_field, dipole_energy, dipole_field_at,
    dipole_field_offset, dipole_force, dipole_torque, finite_wire_field, infinite_wire_field,
};
use echo_em::magnetism::magnet::{CylinderMagnet, RectangularMagnet};
use echo_em::magnetism::{MagneticDipoleMoment, Magnetization};
use echo_em::plasma::constants::MU_0;

fn len3(x: f64, y: f64, z: f64) -> [Length; 3] {
    [Length::new(x), Length::new(y), Length::new(z)]
}

fn moment3(x: f64, y: f64, z: f64) -> [MagneticDipoleMoment; 3] {
    [
        MagneticDipoleMoment::new(x),
        MagneticDipoleMoment::new(y),
        MagneticDipoleMoment::new(z),
    ]
}

/// Cylinder on-axis field equals the integral of circular-loop fields (independent
/// quadrature of the surface-current sheet), has the right center value, and decays
/// to the point-dipole field far away.
#[test]
fn cylinder_axial_field_matches_loop_integral_center_and_dipole_tail() {
    let m = 9.0e5;
    let r = 0.012;
    let l = 0.04;
    let mag = CylinderMagnet::new(Magnetization::new(m), Length::new(r), Length::new(l))
        .expect("valid magnet");
    // Center: B = mu0 M/2 * L / sqrt(R^2 + (L/2)^2).
    let center = mag.axial_field(Length::new(0.0)).value();
    let center_exact = 0.5 * MU_0 * m * l / (r * r + 0.25 * l * l).sqrt();
    let center_rel = (center - center_exact).abs() / center_exact;
    assert!(center_rel < 1e-12, "center {center} vs {center_exact}");

    // Independent quadrature: circular loops of current M dz' stacked along z'.
    let simpson = |z: f64, n: usize| -> f64 {
        let dz = l / n as f64;
        let ch = |z_rel: f64| -> f64 {
            circular_loop_axial_field(ElectricCurrent::new(m), Length::new(r), Length::new(z_rel))
                .expect("valid loop")
                .value()
        };
        let mut sum = ch(z + 0.5 * l) + ch(z - 0.5 * l);
        for i in 1..n {
            let z_loop = -0.5 * l + i as f64 * dz;
            let w = if i % 2 == 0 { 2.0 } else { 4.0 };
            sum += w * ch(z - z_loop);
        }
        sum * dz / 3.0
    };
    let mut max_quad_err = 0.0f64;
    for z in [-0.03, 0.0, 0.017, 0.06] {
        let analytic = mag.axial_field(Length::new(z)).value();
        let numeric = simpson(z, 400);
        let rel = (analytic - numeric).abs() / analytic.abs();
        max_quad_err = max_quad_err.max(rel);
        assert!(
            rel < 1e-9,
            "z={z}: analytic {analytic} vs numeric {numeric}"
        );
    }

    // Far field approaches the point dipole with m = M pi R^2 L.
    let z_far = 2.0; // 50 lengths away
    let b = mag.axial_field(Length::new(z_far)).value();
    let dipole_m = mag.dipole_moment().value();
    let b_dip = MU_0 * dipole_m / (2.0 * PI * z_far.powi(3));
    let far_rel = (b - b_dip).abs() / b_dip;
    assert!(far_rel < 2e-3, "far {b} vs dipole {b_dip}");
    assert!((dipole_m - m * PI * r * r * l).abs() / dipole_m < 1e-14);
    println!(
        "cylinder: center_rel={center_rel:e}, max_loop_quad_rel={max_quad_err:e}, far_dipole_rel={far_rel:e}"
    );
}

/// Rectangular prism on-axis field matches an independent integration of rectangular
/// current loops (four finite wire segments each), and its far tail is the dipole.
#[test]
fn rectangular_axial_field_matches_wire_loop_stack_and_dipole_tail() {
    let m = 7.5e5;
    let a = 0.01;
    let b = 0.013;
    let l = 0.03;
    let mag = RectangularMagnet::new(
        Magnetization::new(m),
        Length::new(a),
        Length::new(b),
        Length::new(l),
    )
    .expect("valid prism");
    let corners = [[-a, -b], [a, -b], [a, b], [-a, b]];
    let loop_b = |z_loop: f64, z_eval: f64| -> f64 {
        let current = ElectricCurrent::new(m); // current per unit dz
        let mut bz = 0.0;
        for k in 0..4 {
            let p0 = corners[k];
            let p1 = corners[(k + 1) % 4];
            let field = finite_wire_field(
                current,
                len3(p0[0], p0[1], z_loop),
                len3(p1[0], p1[1], z_loop),
                len3(0.0, 0.0, z_eval),
            )
            .expect("valid segment");
            bz += field[2].value();
        }
        bz
    };
    let numeric = |z: f64, n: usize| -> f64 {
        let dz = l / n as f64;
        let mut sum = loop_b(-0.5 * l, z) + loop_b(0.5 * l, z);
        for i in 1..n {
            let zl = -0.5 * l + i as f64 * dz;
            let w = if i % 2 == 0 { 2.0 } else { 4.0 };
            sum += w * loop_b(zl, z);
        }
        sum * dz / 3.0
    };
    let mut max_rect_err = 0.0f64;
    for z in [-0.02, 0.0, 0.011, 0.05] {
        let analytic = mag.axial_field(Length::new(z)).value();
        let num = numeric(z, 200);
        let rel = (analytic - num).abs() / analytic.abs();
        max_rect_err = max_rect_err.max(rel);
        assert!(rel < 1e-6, "z={z}: analytic {analytic} vs numeric {num}");
    }
    // Far field: axial dipole B = mu0 m / (2 pi z^3).
    let z_far = 1.5;
    let b_far = mag.axial_field(Length::new(z_far)).value();
    let dipole_m = mag.dipole_moment().value();
    let expect = MU_0 * dipole_m / (2.0 * PI * z_far.powi(3));
    let far_rect_rel = (b_far - expect).abs() / expect;
    assert!(far_rect_rel < 5e-4);
    assert!((dipole_m - m * 4.0 * a * b * l).abs() / dipole_m < 1e-14);
    println!("prism: max_loop_quad_rel={max_rect_err:e}, far_dipole_rel={far_rect_rel:e}");
}

/// Dipole field is divergence free with second-order central-difference convergence.
#[test]
fn dipole_field_divergence_vanishes_second_order() {
    let m = moment3(0.7, -1.1, 0.4);
    let p = [Length::new(0.8), Length::new(-0.5), Length::new(0.6)];
    let div = |h: f64| -> f64 {
        let mut sum = 0.0;
        for k in 0..3 {
            let mut pp = p;
            let mut pm = p;
            let hh = Length::new(h);
            pp[k] = Length::new(pp[k].value() + hh.value());
            pm[k] = Length::new(pm[k].value() - hh.value());
            let bp = dipole_field_at(m, [Length::new(0.0); 3], pp).expect("field");
            let bm = dipole_field_at(m, [Length::new(0.0); 3], pm).expect("field");
            sum += (bp[k].value() - bm[k].value()) / (2.0 * h);
        }
        sum
    };
    let d1 = div(1.0e-2).abs();
    let d2 = div(5.0e-3).abs();
    let d3 = div(2.5e-3).abs();
    assert!(d2 < d1 && d3 < d2, "not converging: {d1} {d2} {d3}");
    let ratio = (d1 / d2) / (d2 / d3);
    assert!((ratio - 1.0).abs() < 0.2, "order check {d1} {d2} {d3}");
    // Expected truncation is O(h^2): with |B| ~ 1e-7 the divergence is tiny.
    assert!(d3 < 1.0e-6, "divergence too large: {d3}");
    println!("dipole div: h=1e-2 {d1:e}, 5e-3 {d2:e}, 2.5e-3 {d3:e}");
}

/// Ampere loop integral of the infinite-wire field equals mu0 I, and the finite
/// segment formula approaches the same field far from its ends.
#[test]
fn ampere_loop_integral_and_finite_wire_limit() {
    let current = ElectricCurrent::new(7.5);
    let radius = 0.3;
    let n = 720;
    let mut integral = 0.0;
    let h = 2.0 * PI * radius / n as f64;
    for i in 0..n {
        let phi = (i as f64 + 0.5) * h / radius;
        let x = radius * phi.cos();
        let y = radius * phi.sin();
        let b = infinite_wire_field(current, len3(x, y, 0.123)).expect("field");
        // dl = (-sin phi, cos phi) * h
        integral += (b[0].value() * -phi.sin() + b[1].value() * phi.cos()) * h;
    }
    let expect = MU_0 * current.value();
    let loop_rel = (integral - expect).abs() / expect;
    assert!(loop_rel < 1e-9, "loop {integral} vs {expect}");
    println!("ampere loop rel error={loop_rel:e}");

    // Finite wire of length 4000 m at r = 0.3 m agrees with the infinite wire.
    let half_l = 2000.0;
    let bf = finite_wire_field(
        current,
        len3(0.0, 0.0, -half_l),
        len3(0.0, 0.0, half_l),
        len3(radius, 0.0, 0.0),
    )
    .expect("segment");
    let bi = infinite_wire_field(current, len3(radius, 0.0, 0.0)).expect("wire");
    let finite_rel = (bf[1].value() - bi[1].value()).abs() / bi[1].value();
    assert!(finite_rel < 1e-6);
    println!("finite vs infinite wire rel={finite_rel:e}");
    assert!(bf[0].value().abs() < 1e-18 && bf[2].value().abs() < 1e-18);
}

/// Dipole pair force is opposite for the pair (action-reaction), matches the
/// finite-difference force from the energy, and the total torque plus `r x F` vanishes.
#[test]
fn dipole_forces_and_torques_obey_newton_and_energy_derivative() {
    let m1 = moment3(1.2, -0.4, 0.7);
    let m2 = moment3(-0.3, 0.9, 0.2);
    let sep = [0.4, 0.3, -0.5];
    let r = [
        Length::new(sep[0]),
        Length::new(sep[1]),
        Length::new(sep[2]),
    ];
    let f12 = dipole_force(m1, m2, r).expect("force");
    let f21 = dipole_force(
        m2,
        m1,
        [
            Length::new(-sep[0]),
            Length::new(-sep[1]),
            Length::new(-sep[2]),
        ],
    )
    .expect("force");
    let f_scale = f12.iter().map(|c| c.value().abs()).fold(0.0f64, f64::max);
    let mut third_law = 0.0f64;
    for k in 0..3 {
        let rel = (f12[k].value() + f21[k].value()).abs() / f_scale;
        third_law = third_law.max(rel);
        assert!(rel < 1e-14, "third law broken");
    }
    let mut fd_err = 0.0f64;
    // Energy derivative: F = -grad_r U with U = -m2 . B1(r).
    let h = 1.0e-5;
    let mut u_plus = 0.0;
    let mut u_minus = 0.0;
    for k in 0..3 {
        let mut rp = [0.0; 3];
        let mut rm = [0.0; 3];
        rp.copy_from_slice(&sep);
        rm.copy_from_slice(&sep);
        rp[k] += h;
        rm[k] -= h;
        let bp = dipole_field_offset(m1, rp.map(Length::new)).expect("field");
        let bm = dipole_field_offset(m1, rm.map(Length::new)).expect("field");
        let up = dipole_energy(m2, bp).value();
        let um = dipole_energy(m2, bm).value();
        if k == 0 {
            u_plus = up;
            u_minus = um;
        }
        let fd = -(up - um) / (2.0 * h);
        let rel = (f12[k].value() - fd).abs() / f_scale;
        fd_err = fd_err.max(rel);
        assert!(
            rel < 1e-6,
            "component {k}: force {} vs fd {fd}",
            f12[k].value()
        );
    }
    assert!(u_plus.is_finite() && u_minus.is_finite());

    // Total torque about dipole 1's position: tau1 + tau2 + r x F_on2 = 0.
    let b_on_1 = dipole_field_offset(m2, r.map(|c| Length::new(-c.value()))).expect("field");
    let b_on_2 = dipole_field_offset(m1, r).expect("field");
    let tau1 = dipole_torque(m1, b_on_1);
    let tau2 = dipole_torque(m2, b_on_2);
    let rxf = [
        r[1].value() * f12[2].value() - r[2].value() * f12[1].value(),
        r[2].value() * f12[0].value() - r[0].value() * f12[2].value(),
        r[0].value() * f12[1].value() - r[1].value() * f12[0].value(),
    ];
    let t_scale = tau1
        .iter()
        .map(|c| c.value().abs())
        .fold(0.0f64, f64::max)
        .max(1e-30);
    let mut torque_err = 0.0f64;
    for k in 0..3 {
        let total = tau1[k].value() + tau2[k].value() + rxf[k];
        let rel = total.abs() / t_scale;
        torque_err = torque_err.max(rel);
        assert!(rel < 1e-12, "torque component {k}: {total}");
    }
    println!(
        "dipoles: third_law_rel={third_law:e}, energy_fd_rel={fd_err:e}, torque_rel={torque_err:e}"
    );
}

/// Dipole ensemble is an exact linear superposition and reduces to a single dipole
/// of the summed moment at large distance.
#[test]
fn dipole_ensemble_superposes_and_far_field_adds_moments() {
    let d1 = Dipole {
        position: len3(-0.01, 0.0, 0.0),
        moment: moment3(0.5, 0.0, 0.2),
    };
    let d2 = Dipole {
        position: len3(0.02, 0.01, -0.01),
        moment: moment3(-0.1, 0.3, 0.4),
    };
    let mut ens = DipoleEnsemble::new();
    ens.push(d1).push(d2);
    let eval = len3(0.4, -0.2, 0.7);
    let sum = ens.field(eval).expect("superposition");
    let b1 = dipole_field_at(d1.moment, d1.position, eval).expect("field");
    let b2 = dipole_field_at(d2.moment, d2.position, eval).expect("field");
    for k in 0..3 {
        let expect = b1[k].value() + b2[k].value();
        assert!(
            (sum[k].value() - expect).abs() / expect.abs() < 1e-13,
            "component {k}"
        );
    }
    let far = len3(100.0, -40.0, 60.0);
    let b_far = ens.field(far).expect("far field");
    let total = ens.total_moment();
    let b_dip = dipole_field_at(total, [Length::new(0.0); 3], far).expect("dipole");
    let scale = b_dip.iter().map(|c| c.value().abs()).fold(0.0f64, f64::max);
    for k in 0..3 {
        assert!((b_far[k].value() - b_dip[k].value()).abs() / scale < 1e-3);
    }
    // The card constant differs from the CODATA 2022 value only by < 1e-8 relative.
    assert!((MU_0 - MU_0_CARD).abs() / MU_0_CARD < 1e-8);
}
