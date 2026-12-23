//! Adiabatic expansion/compression and Joule-Thomson effect.
//!
//! Terms: PH-06-040, PH-06-041, PH-06-042

use echo_core::units::{AmountOfSubstance, Pressure, Temperature, Volume};
use echo_thermo::kinetic::adiabatic::{
    ideal_gas_adiabatic_pressure, ideal_gas_adiabatic_temperature, ideal_gas_adiabatic_work_by_gas,
    ideal_gas_cp, ideal_gas_cv, ideal_gas_free_expansion_temperature, ideal_gas_internal_energy,
    van_der_waals_adiabatic_temperature, van_der_waals_adiabatic_work_per_mole,
    van_der_waals_molar_internal_energy,
};
use echo_thermo::kinetic::joule_thomson::VanDerWaals;
use echo_thermo::kinetic::{
    GAS_CONSTANT, KineticError, MolarCohesion, MolarHeatCapacity, MolarVolume,
};

fn rel_err(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

/// RK4 integration of dT/ds = -(gamma-1) T with s = ln(V).
fn rk4_ideal(t1: f64, s_end: f64, n: usize, gamma: f64) -> f64 {
    let h = s_end / n as f64;
    let f = |t: f64| -(gamma - 1.0) * t;
    let mut t = t1;
    for _ in 0..n {
        let k1 = f(t);
        let k2 = f(t + 0.5 * h * k1);
        let k3 = f(t + 0.5 * h * k2);
        let k4 = f(t + h * k3);
        t += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
    }
    t
}

#[test]
fn ideal_gas_adiabatic_relations_work_balance_and_rk4_convergence() {
    let p1 = Pressure::new(101_325.0);
    let v1 = Volume::new(0.024);
    let t1 = Temperature::new(300.0);
    for gamma in [5.0 / 3.0, 1.4] {
        for ratio in [2.5, 1.0 / 3.0, 5.0] {
            let v2 = Volume::new(v1.value() * ratio);
            let t2 = ideal_gas_adiabatic_temperature(t1, v1, v2, gamma)
                .expect("valid")
                .value();
            let p2 = ideal_gas_adiabatic_pressure(p1, v1, v2, gamma)
                .expect("valid")
                .value();
            let t2_ref = 300.0 * ratio.powf(-(gamma - 1.0));
            let p2_ref = 101_325.0 * ratio.powf(-gamma);
            assert!(rel_err(t2, t2_ref) < 1e-13, "T2={t2} ref={t2_ref}");
            assert!(rel_err(p2, p2_ref) < 1e-13, "p2={p2} ref={p2_ref}");

            // p V^gamma and T V^(gamma-1) are invariant.
            let pv1 = p1.value() * v1.value().powf(gamma);
            let pv2 = p2 * v2.value().powf(gamma);
            assert!(rel_err(pv2, pv1) < 1e-13);
            let tv1 = t1.value() * v1.value().powf(gamma - 1.0);
            let tv2 = t2 * v2.value().powf(gamma - 1.0);
            assert!(rel_err(tv2, tv1) < 1e-13);

            // Ideal gas law is preserved: p1 V1 / T1 = p2 V2 / T2.
            assert!(rel_err(p2 * v2.value() / t2, p1.value() * v1.value() / t1.value()) < 1e-12);

            // Work-energy balance W_by_gas = -Delta U.
            let w = ideal_gas_adiabatic_work_by_gas(p1, v1, v2, gamma)
                .expect("valid")
                .value();
            let n = p1.value() * v1.value() / (GAS_CONSTANT * t1.value());
            let cv = ideal_gas_cv(gamma).expect("valid").value();
            let u1 = ideal_gas_internal_energy(
                t1,
                AmountOfSubstance::new(n),
                MolarHeatCapacity::new(cv),
            )
            .expect("valid")
            .value();
            let u2 = ideal_gas_internal_energy(
                Temperature::new(t2),
                AmountOfSubstance::new(n),
                MolarHeatCapacity::new(cv),
            )
            .expect("valid")
            .value();
            let delta_u = u2 - u1;
            assert!(
                (w + delta_u).abs() / w.abs().max(1e-12) < 1e-10,
                "W={w} dU={delta_u}"
            );
            let cp = ideal_gas_cp(gamma).expect("valid").value();
            assert!(rel_err(cp / cv, gamma) < 1e-13);
        }
    }

    // Independent RK4 integration of dT/dV = -(gamma-1) T/V; check error and order.
    let gamma = 1.4;
    let s_end = (2.5_f64).ln();
    let exact_first = rk4_ideal(300.0, s_end, 10_000, gamma);
    let e10 = (rk4_ideal(300.0, s_end, 10, gamma) - exact_first).abs();
    let e20 = (rk4_ideal(300.0, s_end, 20, gamma) - exact_first).abs();
    let e40 = (rk4_ideal(300.0, s_end, 40, gamma) - exact_first).abs();
    let order20 = (e10 / e20).log2();
    let order40 = (e20 / e40).log2();
    eprintln!("RK4 convergence orders: {order20:.2}, {order40:.2}");
    assert!(
        order20 > 3.5 && order40 > 3.5,
        "orders {order20}, {order40}"
    );
    let api_t2 = ideal_gas_adiabatic_temperature(
        Temperature::new(300.0),
        Volume::new(1.0),
        Volume::new(2.5),
        gamma,
    )
    .expect("valid")
    .value();
    assert!(rel_err(rk4_ideal(300.0, s_end, 400, gamma), api_t2) < 1e-8);

    // Free expansion of an ideal gas: no temperature change.
    let free_t = ideal_gas_free_expansion_temperature(t1)
        .expect("valid")
        .value();
    assert!((free_t - t1.value()).abs() < 1e-12);

    assert!(matches!(
        ideal_gas_adiabatic_temperature(t1, v1, Volume::new(0.0), gamma),
        Err(KineticError::OutOfRange { .. })
    ));
    assert!(matches!(
        ideal_gas_adiabatic_temperature(t1, v1, Volume::new(0.02), 1.0),
        Err(KineticError::OutOfRange { .. })
    ));
}

fn rk4_vdw(t1: f64, v1: f64, v2: f64, cv: f64, b: f64, n: usize) -> f64 {
    // s = ln(V), dT/ds = -R T / cv * V / (V - b).
    let s_end = (v2 / v1).ln();
    let h = s_end / n as f64;
    let f = |s: f64, t: f64| {
        let v = v1 * s.exp();
        -(GAS_CONSTANT / cv) * t * v / (v - b)
    };
    let mut t = t1;
    let mut s = 0.0;
    for _ in 0..n {
        let k1 = f(s, t);
        let k2 = f(s + 0.5 * h, t + 0.5 * h * k1);
        let k3 = f(s + 0.5 * h, t + 0.5 * h * k2);
        let k4 = f(s + h, t + h * k3);
        t += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
        s += h;
    }
    t
}

#[test]
fn van_der_waals_adiabatic_matches_independent_ode_and_energy_balance() {
    // Test values for CO2-like vdW constants (not a material database entry).
    let a = 0.3658;
    let b = 4.286e-5;
    let vdw = VanDerWaals::new(MolarCohesion::new(a), MolarVolume::new(b)).expect("valid");
    let cv = MolarHeatCapacity::new(2.5 * GAS_CONSTANT);
    let t1 = Temperature::new(350.0);
    let vm1 = MolarVolume::new(0.020);
    let vm2 = MolarVolume::new(0.060);

    let t2 = van_der_waals_adiabatic_temperature(t1, vm1, vm2, cv, vdw)
        .expect("valid")
        .value();
    let t2_ref = 350.0 * ((0.020 - b) / (0.060 - b)).powf(GAS_CONSTANT / cv.value());
    assert!(rel_err(t2, t2_ref) < 1e-13, "T2={t2} ref={t2_ref}");

    let e100 = (rk4_vdw(350.0, 0.020, 0.060, cv.value(), b, 100) - t2_ref).abs();
    let e200 = (rk4_vdw(350.0, 0.020, 0.060, cv.value(), b, 200) - t2_ref).abs();
    let order = (e100 / e200).log2();
    eprintln!("vdW RK4 error: {e200:.3e} K, order ~ {order:.2}");
    assert!(rel_err(rk4_vdw(350.0, 0.020, 0.060, cv.value(), b, 800), t2) < 1e-7);
    assert!(order > 3.5, "RK4 order = {order}");

    // Work by the gas equals minus the internal-energy change.
    let w = van_der_waals_adiabatic_work_per_mole(t1, vm1, vm2, cv, vdw)
        .expect("valid")
        .value();
    let u1 = van_der_waals_molar_internal_energy(t1, vm1, cv, vdw)
        .expect("valid")
        .value();
    let u2 = van_der_waals_molar_internal_energy(Temperature::new(t2), vm2, cv, vdw)
        .expect("valid")
        .value();
    assert!(
        (w + (u2 - u1)).abs() / w.abs() < 1e-12,
        "W={w} dU={}",
        u2 - u1
    );
    assert!(w > 0.0, "expansion should do positive work, W={w}");

    // The cohesion parameter a cancels from the T-V relation.
    let vdw0 = VanDerWaals::new(MolarCohesion::new(0.0), MolarVolume::new(b)).expect("valid");
    let t2_no_a = van_der_waals_adiabatic_temperature(t1, vm1, vm2, cv, vdw0)
        .expect("valid")
        .value();
    assert!(rel_err(t2_no_a, t2) < 1e-14);

    // Compression warms the gas (t2 > t1).
    let t_comp = van_der_waals_adiabatic_temperature(t1, vm2, vm1, cv, vdw)
        .expect("valid")
        .value();
    assert!(t_comp > t1.value(), "compression T = {t_comp}");

    assert!(matches!(
        van_der_waals_adiabatic_temperature(t1, MolarVolume::new(b * 0.9), vm2, cv, vdw),
        Err(KineticError::OutOfRange { .. })
    ));
}

#[test]
fn joule_thomson_low_density_inversion_temperature_and_throttling() {
    // Nitrogen-like test constants from a textbook table (test-local values).
    let a = 0.137;
    let b = 3.87e-5;
    let vdw = VanDerWaals::new(MolarCohesion::new(a), MolarVolume::new(b)).expect("valid");
    let cp = MolarHeatCapacity::new(3.5 * GAS_CONSTANT);

    // Low-density closed form vs exact vdW coefficient; difference vanishes as p -> 0.
    let mut prev_err = f64::INFINITY;
    for p_pa in [1.0e4, 1.0e3, 1.0e2, 1.0e1] {
        let mut max_err: f64 = 0.0;
        for t_k in [200.0, 300.0, 500.0, 700.0] {
            let mu_low = vdw
                .joule_thomson_low_density(Temperature::new(t_k), cp)
                .expect("valid")
                .value();
            let mu_exact = vdw
                .joule_thomson(Temperature::new(t_k), Pressure::new(p_pa), cp)
                .expect("valid")
                .value();
            let mu_ref = (2.0 * a / (GAS_CONSTANT * t_k) - b) / cp.value();
            assert!(rel_err(mu_low, mu_ref) < 1e-14);
            let rel = rel_err(mu_exact, mu_low);
            max_err = max_err.max(rel);
        }
        eprintln!("p={p_pa:e} Pa: max rel err exact vs low-density = {max_err:.3e}");
        assert!(
            max_err < prev_err,
            "error did not decrease with pressure: {max_err} vs {prev_err}"
        );
        prev_err = max_err;
    }
    let mu_10 = vdw
        .joule_thomson(Temperature::new(300.0), Pressure::new(10.0), cp)
        .expect("valid")
        .value();
    let mu_10_low = vdw
        .joule_thomson_low_density(Temperature::new(300.0), cp)
        .expect("valid")
        .value();
    assert!(rel_err(mu_10, mu_10_low) < 1e-5);

    // Inversion temperature from the closed form; exact vdW zero approaches it.
    let t_inv = vdw
        .inversion_temperature_low_density()
        .expect("valid")
        .value();
    let t_inv_ref = 2.0 * a / (GAS_CONSTANT * b);
    assert!(rel_err(t_inv, t_inv_ref) < 1e-14, "T_inv={t_inv}");
    let mu_below = vdw
        .joule_thomson(Temperature::new(0.9 * t_inv), Pressure::new(100.0), cp)
        .expect("valid")
        .value();
    let mu_above = vdw
        .joule_thomson(Temperature::new(1.1 * t_inv), Pressure::new(100.0), cp)
        .expect("valid")
        .value();
    assert!(mu_below > 0.0, "mu below inversion = {mu_below}");
    assert!(mu_above < 0.0, "mu above inversion = {mu_above}");

    let mut prev_gap = f64::INFINITY;
    for p_pa in [1.0e4, 1.0e3, 1.0e2] {
        let t_root = vdw
            .upper_inversion_temperature(Pressure::new(p_pa))
            .expect("valid")
            .value();
        let gap = (t_inv - t_root).abs() / t_inv;
        eprintln!("p={p_pa:e} Pa: T_inv(p) = {t_root:.5} K, rel gap = {gap:.3e}");
        assert!(gap < prev_gap, "gap did not shrink: {gap} vs {prev_gap}");
        assert!(gap < 5e-3, "finite-pressure gap too large: {gap}");
        prev_gap = gap;
    }

    // Isenthalpic throttling: enthalpy is conserved, entropy increases.
    let t1 = Temperature::new(300.0);
    let p1 = Pressure::new(5.0e6);
    let p2 = Pressure::new(1.0e5);
    let t2 = vdw
        .isenthalpic_outlet_temperature(t1, p1, p2, cp)
        .expect("valid")
        .value();
    let h1 = vdw.molar_enthalpy(t1, p1, cp).expect("valid").value();
    let h2 = vdw
        .molar_enthalpy(Temperature::new(t2), p2, cp)
        .expect("valid")
        .value();
    assert!(rel_err(h2, h1) < 1e-9, "H1={h1} H2={h2}");
    assert!(t2 < 300.0, "below inversion should cool: T2={t2}");

    let cv = MolarHeatCapacity::new(cp.value() - GAS_CONSTANT);
    let vm1 = vdw.molar_volume(t1, p1).expect("valid");
    let vm2 = vdw.molar_volume(Temperature::new(t2), p2).expect("valid");
    let s1 = vdw.molar_entropy(t1, vm1, cv).expect("valid").value();
    let s2 = vdw
        .molar_entropy(Temperature::new(t2), vm2, cv)
        .expect("valid")
        .value();
    assert!(s2 > s1, "throttling must increase entropy: {s1} -> {s2}");

    // Above the inversion temperature the same pressure drop warms the gas.
    let t_hot = Temperature::new(1000.0);
    let p_hot1 = Pressure::new(1.0e6);
    let p_hot2 = Pressure::new(1.0e5);
    let t_hot2 = vdw
        .isenthalpic_outlet_temperature(t_hot, p_hot1, p_hot2, cp)
        .expect("valid")
        .value();
    assert!(t_hot2 > 1000.0, "above inversion should warm: T2={t_hot2}");

    // Small pressure drop reproduces the local mu_JT to first order.
    let p_a = Pressure::new(2.0e5);
    let p_b = Pressure::new(1.99e5);
    let t_small = vdw
        .isenthalpic_outlet_temperature(t1, p_a, p_b, cp)
        .expect("valid")
        .value();
    let mu_local = vdw
        .joule_thomson(t1, Pressure::new(1.995e5), cp)
        .expect("valid")
        .value();
    let mu_fd = (t_small - 300.0) / (p_b.value() - p_a.value());
    assert!(
        rel_err(mu_fd, mu_local) < 1e-3,
        "mu_fd={mu_fd} mu_local={mu_local}"
    );

    // Ideal-gas limit: a -> 0, b -> 0 gives mu_JT = 0 and no temperature change.
    let ideal_like =
        VanDerWaals::new(MolarCohesion::new(0.0), MolarVolume::new(1e-12)).expect("valid");
    let mu_ideal = ideal_like
        .joule_thomson_low_density(t1, cp)
        .expect("valid")
        .value();
    assert!(mu_ideal.abs() < 1e-7, "ideal-like mu = {mu_ideal}");
    let t_ideal = ideal_like
        .isenthalpic_outlet_temperature(t1, Pressure::new(1.0e5), Pressure::new(1.0e4), cp)
        .expect("valid")
        .value();
    assert!((t_ideal - 300.0).abs() / 300.0 < 1e-6, "T_ideal={t_ideal}");
}

#[test]
fn joule_thomson_depends_on_parameters_and_rejects_bad_states() {
    let cp = MolarHeatCapacity::new(3.5 * GAS_CONSTANT);
    let vdw_a =
        VanDerWaals::new(MolarCohesion::new(0.137), MolarVolume::new(3.87e-5)).expect("valid");
    let vdw_b =
        VanDerWaals::new(MolarCohesion::new(0.3658), MolarVolume::new(4.286e-5)).expect("valid");
    let t = Temperature::new(300.0);
    let mu_a = vdw_a
        .joule_thomson(t, Pressure::new(1.0e5), cp)
        .expect("valid")
        .value();
    let mu_b = vdw_b
        .joule_thomson(t, Pressure::new(1.0e5), cp)
        .expect("valid")
        .value();
    assert_ne!(mu_a, mu_b);
    let t_inv_a = vdw_a
        .inversion_temperature_low_density()
        .expect("valid")
        .value();
    let t_inv_b = vdw_b
        .inversion_temperature_low_density()
        .expect("valid")
        .value();
    assert!(
        (t_inv_b - t_inv_a).abs() / t_inv_a > 0.5,
        "different a,b should give different inversion temperatures"
    );

    assert!(matches!(
        VanDerWaals::new(MolarCohesion::new(-1.0), MolarVolume::new(1.0)),
        Err(KineticError::OutOfRange { .. })
    ));
    assert!(matches!(
        vdw_a.pressure(t, MolarVolume::new(3.87e-5)),
        Err(KineticError::OutOfRange { .. })
    ));
    assert!(matches!(
        vdw_a.joule_thomson(Temperature::new(0.0), Pressure::new(1.0e5), cp),
        Err(KineticError::OutOfRange { .. })
    ));
    assert!(matches!(
        vdw_a.joule_thomson(
            t,
            Pressure::new(1.0e5),
            MolarHeatCapacity::new(GAS_CONSTANT)
        ),
        Err(KineticError::OutOfRange { .. })
    ));
    assert!(matches!(
        vdw_a.upper_inversion_temperature(Pressure::new(1.0e8)),
        Err(KineticError::OutOfRange { .. })
    ));
}
