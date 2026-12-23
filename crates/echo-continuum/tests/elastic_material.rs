//! Constitutive tests for `echo_continuum::elastic::material`.
//!
//! Independent references: the isotropic Lamé relations
//! `E = 2G(1+ν) = 3K(1−2ν)`, the cubic compliance formula
//! `1/E(n) = S₁₁ − 2(S₁₁ − S₁₂ − S₄₄/2)(n₁²n₂² + n₂²n₃² + n₃²n₁²)`,
//! and the orthotropic compliance matrix built directly from the engineering
//! constants.
//!
//! Terms: PH-04-001, PH-04-042, PH-04-043

use echo_continuum::elastic::{Stiffness, Strain, Stress, zener_anisotropy};
use echo_core::math::{Quat, Vec3};
use echo_core::units::Pressure;

const GPA: f64 = 1e9;

fn rel_err(actual: f64, expected: f64) -> f64 {
    (actual - expected).abs() / expected.abs().max(1e-300)
}

fn assert_rel(actual: f64, expected: f64, tol: f64, what: &str) {
    let e = rel_err(actual, expected);
    assert!(
        e <= tol,
        "{what}: actual {actual:e}, expected {expected:e}, rel err {e:e} > {tol:e}"
    );
}

#[test]
fn isotropic_relations_hold_and_strain_stress_roundtrip() {
    let e = 200.0 * GPA;
    let nu = 0.3;
    let s = Stiffness::isotropic(Pressure::new(e), nu).unwrap();
    let (lambda, mu) = s.lame_constants().unwrap();

    // Relation checks using independently computed G and K.
    let g = e / (2.0 * (1.0 + nu));
    let k_bulk = e / (3.0 * (1.0 - 2.0 * nu));
    assert_rel(mu.value(), g, 1e-12, "shear modulus");
    assert_rel(
        lambda.value() + 2.0 * mu.value() / 3.0,
        k_bulk,
        1e-12,
        "bulk modulus K = lambda + 2 mu / 3",
    );
    assert_rel(2.0 * g * (1.0 + nu), e, 1e-12, "E = 2G(1+nu)");
    assert_rel(3.0 * k_bulk * (1.0 - 2.0 * nu), e, 1e-12, "E = 3K(1-2nu)");

    // Compliance is the inverse of C; read E and nu back from it.
    let comp = s.compliance().unwrap();
    assert_rel(1.0 / comp[0][0], e, 1e-12, "E from compliance");
    assert_rel(-comp[0][1] / comp[0][0], nu, 1e-12, "nu from compliance");

    // 3D Hooke's law on a mixed strain state, and inverse relation.
    let strain = Strain::new(1.0e-3, -4.0e-4, 2.0e-4, 3.0e-4, -1.0e-4, 5.0e-4);
    let stress = s.stress(&strain);
    let expect_vol = strain.volumetric();
    assert_rel(
        stress.xx.value(),
        lambda.value() * expect_vol + 2.0 * mu.value() * strain.xx,
        1e-12,
        "sigma_xx from Lame form",
    );
    assert_rel(
        stress.yz.value(),
        2.0 * mu.value() * strain.yz,
        1e-12,
        "tau_yz from Lame form",
    );
    let back = s.strain(&stress).unwrap();
    assert_rel(back.xx, strain.xx, 1e-12, "roundtrip xx");
    assert_rel(back.yz, strain.yz, 1e-12, "roundtrip yz");
    assert_rel(back.xy, strain.xy, 1e-12, "roundtrip xy");

    // Energy density = 1/2 sigma : epsilon (tensor inner product).
    let expected_energy = 0.5
        * (stress.xx.value() * strain.xx
            + stress.yy.value() * strain.yy
            + stress.zz.value() * strain.zz
            + 2.0 * stress.yz.value() * strain.yz
            + 2.0 * stress.zx.value() * strain.zx
            + 2.0 * stress.xy.value() * strain.xy);
    assert_rel(
        s.energy_density(&strain).value(),
        expected_energy,
        1e-12,
        "strain energy density",
    );
    assert!(s.energy_density(&strain).value() > 0.0);
}

#[test]
fn isotropic_young_modulus_is_independent_of_direction_after_rotation() {
    let s = Stiffness::isotropic(Pressure::new(70.0 * GPA), 0.33).unwrap();
    let e = 70.0 * GPA;
    let directions = [
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(1.0, 2.0, 2.0),
        Vec3::new(-0.3, 0.7, 0.2),
    ];
    for d in directions {
        let ed = s.young_modulus(d).unwrap().value();
        assert_rel(ed, e, 1e-10, "isotropic E(n)");
    }
    let q = Quat::from_axis_angle(Vec3::new(1.0, 2.0, -0.5), 0.7);
    let rotated = s.rotated(q).unwrap();
    let base = s.voigt();
    let rot = rotated.voigt();
    let scale = e;
    for (i, (rb, rr)) in base.iter().zip(rot.iter()).enumerate() {
        for (j, (b, r)) in rb.iter().zip(rr.iter()).enumerate() {
            let diff = (b.value() - r.value()).abs();
            assert!(
                diff <= 1e-10 * scale,
                "C[{i}][{j}] changed under rotation: {diff:e}"
            );
        }
    }
}

#[test]
fn poisson_ratio_range_is_enforced() {
    let e = Pressure::new(100.0 * GPA);
    assert!(Stiffness::isotropic(e, 0.5).is_err());
    assert!(Stiffness::isotropic(e, 0.6).is_err());
    assert!(Stiffness::isotropic(e, -1.0).is_err());
    assert!(Stiffness::isotropic(e, -1.2).is_err());
    assert!(Stiffness::isotropic(Pressure::new(-1.0), 0.3).is_err());
    assert!(Stiffness::isotropic(e, 0.49).is_ok());
    assert!(Stiffness::isotropic(e, -0.5).is_ok());
}

#[test]
fn cubic_crystal_directional_young_modulus_matches_compliance_formula() {
    let c11 = 200.0 * GPA;
    let c12 = 100.0 * GPA;
    let c44 = 80.0 * GPA;
    let s = Stiffness::cubic(Pressure::new(c11), Pressure::new(c12), Pressure::new(c44)).unwrap();

    // Analytic compliance of a cubic crystal.
    let denom = (c11 - c12) * (c11 + 2.0 * c12);
    let s11 = (c11 + c12) / denom;
    let s12 = -c12 / denom;
    let s44 = 1.0 / c44;

    // [100]: E = 1/S11.
    let e100 = s.young_modulus(Vec3::new(1.0, 0.0, 0.0)).unwrap().value();
    assert_rel(e100, 1.0 / s11, 1e-10, "[100] Young modulus");

    // [111]: 1/E = (S11 + 2 S12 + S44)/3.
    let e111 = s.young_modulus(Vec3::new(1.0, 1.0, 1.0)).unwrap().value();
    assert_rel(
        e111,
        3.0 / (s11 + 2.0 * s12 + s44),
        1e-10,
        "[111] Young modulus",
    );

    // General direction n = (1, 2, 2)/3:
    // n1²n2² + n2²n3² + n3²n1² = (4 + 16 + 4)/81 = 8/27.
    let sum = 8.0 / 27.0;
    let inv_e = s11 - 2.0 * (s11 - s12 - 0.5 * s44) * sum;
    let e_gen = s.young_modulus(Vec3::new(1.0, 2.0, 2.0)).unwrap().value();
    assert_rel(e_gen, 1.0 / inv_e, 1e-10, "general direction Young modulus");

    // Zener ratio = 2 C44/(C11 - C12) = 1.6.
    let a = zener_anisotropy(Pressure::new(c11), Pressure::new(c12), Pressure::new(c44)).unwrap();
    assert_rel(a, 1.6, 1e-12, "Zener anisotropy");

    // Isotropic limit A = 1: C44 = (C11 - C12)/2.
    let iso_c44 = 0.5 * (c11 - c12);
    let iso = Stiffness::cubic(
        Pressure::new(c11),
        Pressure::new(c12),
        Pressure::new(iso_c44),
    )
    .unwrap();
    let a_iso = zener_anisotropy(
        Pressure::new(c11),
        Pressure::new(c12),
        Pressure::new(iso_c44),
    )
    .unwrap();
    assert_rel(a_iso, 1.0, 1e-12, "isotropic Zener ratio");
    let e_iso = iso.young_modulus(Vec3::new(1.0, 2.0, 3.0)).unwrap().value();
    let e_iso_ref = 1.0 / s11;
    assert_rel(e_iso, e_iso_ref, 1e-10, "A=1 E(n)");
}

#[test]
fn orthotropic_axes_and_coupling_match_compliance() {
    let e1 = 10.0 * GPA;
    let e2 = 20.0 * GPA;
    let e3 = 30.0 * GPA;
    let nu12 = 0.2;
    let nu13 = 0.25;
    let nu23 = 0.3;
    let g12 = 4.0 * GPA;
    let g13 = 5.0 * GPA;
    let g23 = 6.0 * GPA;
    let s = Stiffness::orthotropic(
        [Pressure::new(e1), Pressure::new(e2), Pressure::new(e3)],
        [nu12, nu13, nu23],
        [Pressure::new(g12), Pressure::new(g13), Pressure::new(g23)],
    )
    .unwrap();

    assert_rel(
        s.young_modulus(Vec3::new(1.0, 0.0, 0.0)).unwrap().value(),
        e1,
        1e-10,
        "E1",
    );
    assert_rel(
        s.young_modulus(Vec3::new(0.0, 1.0, 0.0)).unwrap().value(),
        e2,
        1e-10,
        "E2",
    );
    assert_rel(
        s.young_modulus(Vec3::new(0.0, 0.0, 1.0)).unwrap().value(),
        e3,
        1e-10,
        "E3",
    );

    // Uniaxial stress along x: eps_yy = -nu12/E1 sigma, eps_zz = -nu13/E1 sigma.
    let sig = Stress::new(
        Pressure::new(1.0e6),
        Pressure::new(0.0),
        Pressure::new(0.0),
        Pressure::new(0.0),
        Pressure::new(0.0),
        Pressure::new(0.0),
    );
    let strain = s.strain(&sig).unwrap();
    assert_rel(strain.xx, 1.0e6 / e1, 1e-12, "eps_xx");
    assert_rel(
        strain.yy,
        -nu12 * 1.0e6 / e1,
        1e-12,
        "eps_yy = -nu12 sigma/E1",
    );
    assert_rel(
        strain.zz,
        -nu13 * 1.0e6 / e1,
        1e-12,
        "eps_zz = -nu13 sigma/E1",
    );

    // Shear: gamma_12 = tau_12 / G12.
    let tau = Stress::new(
        Pressure::new(0.0),
        Pressure::new(0.0),
        Pressure::new(0.0),
        Pressure::new(0.0),
        Pressure::new(0.0),
        Pressure::new(1.0e6),
    );
    let shear_strain = s.strain(&tau).unwrap();
    assert_rel(
        2.0 * shear_strain.xy,
        1.0e6 / g12,
        1e-12,
        "gamma_xy = tau_xy/G12",
    );

    // Rotate the material 90 degrees about z: global x samples material y.
    let q = Quat::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), core::f64::consts::FRAC_PI_2);
    let rotated = s.rotated(q).unwrap();
    assert_rel(
        rotated
            .young_modulus(Vec3::new(1.0, 0.0, 0.0))
            .unwrap()
            .value(),
        e2,
        1e-8,
        "rotated 90 deg about z: E_x = E2",
    );
    assert_rel(
        rotated
            .young_modulus(Vec3::new(0.0, 1.0, 0.0))
            .unwrap()
            .value(),
        e1,
        1e-8,
        "rotated 90 deg about z: E_y = E1",
    );

    // Unstable orthotropic data must be rejected.
    assert!(
        Stiffness::orthotropic(
            [Pressure::new(e1), Pressure::new(e2), Pressure::new(e3)],
            [0.9, nu13, nu23],
            [Pressure::new(g12), Pressure::new(g13), Pressure::new(g23)],
        )
        .is_err()
    );
}

#[test]
fn von_mises_matches_uniaxial_and_pure_shear() {
    let s = Stress::new(
        Pressure::new(100.0),
        Pressure::new(0.0),
        Pressure::new(0.0),
        Pressure::new(0.0),
        Pressure::new(0.0),
        Pressure::new(0.0),
    );
    assert_rel(s.von_mises().value(), 100.0, 1e-12, "uniaxial von Mises");
    let shear = Stress::new(
        Pressure::new(0.0),
        Pressure::new(0.0),
        Pressure::new(0.0),
        Pressure::new(0.0),
        Pressure::new(0.0),
        Pressure::new(50.0),
    );
    assert_rel(
        shear.von_mises().value(),
        3.0f64.sqrt() * 50.0,
        1e-12,
        "pure shear von Mises = sqrt(3) tau",
    );
}
