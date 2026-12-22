//! Hydrostatic equilibrium checks for `echo_atmos`.
//!
//! - The closed-form layer pressures (doc p.12, eq. 33a/33b) are compared with a
//!   numerical integration of the hydrostatic equation (doc p.7, eq. 5), using the
//!   geometric height and the gravity of eq. (17). The two paths share the constants but
//!   not the formulas.
//! - An isothermal atmosphere with a constant molar mass has a closed-form solution
//!   (`P = P0 exp(-M g0 H / (R T))`), which checks the integrator alone.
//! - The column identity `integral of n m g dZ = P0 - P(top)` holds exactly for any
//!   hydrostatic atmosphere; a constant-gravity estimate of the same column does not,
//!   which is checked so that the test cannot pass by ignoring gravity.
//!
//! Terms: PH-09-001

use echo_atmos::hydrostatic::integrate_hydrostatic;
use echo_atmos::{GeometricAltitude, GeopotentialAltitude, UsStandardAtmosphere};
use echo_core::units::{Acceleration, Length, Pressure, Temperature};

fn atmosphere() -> UsStandardAtmosphere {
    UsStandardAtmosphere::us1976().expect("the embedded US1976 data must load")
}

fn geometric(z_m: f64) -> GeometricAltitude {
    GeometricAltitude::new(Length::new(z_m))
}

/// Inverse-square gravity (doc p.8, eq. 17) used by the standard.
fn gravity_of(atm: &UsStandardAtmosphere) -> impl Fn(GeometricAltitude) -> Acceleration {
    let g0 = atm.constants().g0_m_per_s2;
    let r0 = atm.earth_radius().value();
    move |z: GeometricAltitude| {
        let f = r0 / (r0 + z.length().value());
        Acceleration::new(g0 * f * f)
    }
}

#[test]
fn closed_form_pressure_matches_hydrostatic_integration_to_1e8() {
    let atm = atmosphere();
    let gravity = gravity_of(&atm);
    let r = atm.gas_constant();
    let bases = atm.layer_bases();

    // Integrate across each layer separately, starting from the closed-form pressure at
    // the base, so each layer is checked on its own (the integrand has a kink at a base).
    for b in 0..bases.len() - 1 {
        let h_lo = bases[b];
        let h_hi = bases[b + 1];
        let z_lo = atm.to_geometric(h_lo);
        let z_hi = atm.to_geometric(h_hi);
        let p_lo = atm
            .state_at_geopotential(h_lo)
            .expect("base is in range")
            .pressure;
        let p_hi_closed = atm
            .state_at_geopotential(h_hi)
            .expect("base is in range")
            .pressure;

        let p_hi_numeric = integrate_hydrostatic(
            r,
            p_lo,
            z_lo,
            z_hi,
            20_000,
            &gravity,
            |z: GeometricAltitude| {
                let s = atm.state_at_geometric(z).expect("inside the layer");
                (s.temperature, s.molar_mass)
            },
        );

        let rel = (p_hi_numeric.value() - p_hi_closed.value()).abs() / p_hi_closed.value();
        assert!(
            rel < 1e-8,
            "layer {b}: integrated P = {} Pa, closed form = {} Pa, relative difference {rel:e}",
            p_hi_numeric.value(),
            p_hi_closed.value()
        );
    }
}

#[test]
fn isothermal_constant_molar_mass_matches_exponential_closed_form() {
    let atm = atmosphere();
    let r = atm.gas_constant();
    let gravity = gravity_of(&atm);
    let t = 250.0;
    let m = atm.sea_level_molar_mass();
    let p0 = Pressure::new(atm.constants().p0_pa);
    let g0 = atm.constants().g0_m_per_s2;
    let r0 = atm.earth_radius().value();

    for z_m in [500.0, 5_000.0, 20_000.0, 60_000.0, 86_000.0] {
        let p_numeric = integrate_hydrostatic(
            r,
            p0,
            geometric(0.0),
            geometric(z_m),
            4_000,
            &gravity,
            |_z: GeometricAltitude| (Temperature::new(t), m),
        )
        .value();
        // Exact solution: dlnP/dZ = -g(Z) M / (R T) and g(Z) dZ = g0 dH with H = r0 Z / (r0 + Z).
        let h = r0 * z_m / (r0 + z_m);
        let exact = p0.value() * (-m.value() * g0 * h / (r.value() * t)).exp();
        let rel = (p_numeric - exact).abs() / exact;
        assert!(
            rel < 1e-9,
            "Z = {z_m} m: integrated {p_numeric}, exact {exact}, rel {rel:e}"
        );
    }
}

#[test]
fn column_identity_with_gravity_variation_holds_and_constant_gravity_does_not() {
    // Integral over 0-86 km of n(Z) m g(Z) dZ equals P0 - P(86 km), where n = P/(kT)
    // and m = M/N_A, so n m = rho. With constant gravity g0, the same column would be
    // P0/g0 times the mean of g/g0, which differs from the exact value.
    let atm = atmosphere();
    let gravity = gravity_of(&atm);
    let g0 = atm.constants().g0_m_per_s2;
    let top = 86_000.0_f64;
    let n_steps = 8_600_usize;
    let dz = top / n_steps as f64;

    let mut weighted = 0.0_f64; // integral of rho g dZ
    let mut column_mass_const_g = 0.0_f64; // integral of rho dZ
    for i in 0..=n_steps {
        let z = i as f64 * dz;
        let s = atm
            .state_at_geometric(geometric(z))
            .expect("inside the range");
        let rho = s.density.value();
        let g = gravity(geometric(z)).value();
        let w = if i == 0 || i == n_steps { 0.5 } else { 1.0 };
        weighted += w * rho * g * dz;
        column_mass_const_g += w * rho * dz;
    }

    let p0 = atm.constants().p0_pa;
    let p_top = atm
        .state_at_geometric(geometric(top))
        .expect("86 km")
        .pressure
        .value();
    let exact = p0 - p_top;
    let rel = (weighted - exact).abs() / exact;
    assert!(
        rel < 1e-6,
        "integral of rho g dZ = {weighted} Pa, P0 - P(86 km) = {exact} Pa, rel {rel:e}"
    );

    // Constant-gravity estimate of the same column mass, compared with the exact weighted one.
    let naive = column_mass_const_g * g0;
    let naive_rel = (naive - exact).abs() / exact;
    assert!(
        naive_rel > 1e-3,
        "the constant-gravity column should differ from the exact one by more than 0.1%, got {naive_rel:e}"
    );
}

#[test]
fn sea_level_molar_mass_recomputed_from_table_3_composition() {
    // Table 3 (doc p.3 / PDF p.19) and eq. (21) (doc p.9): M0 = sum(F_i M_i) / sum(F_i).
    // Molecular weights in kg/kmol, fractional volumes (dimensionless).
    const TABLE3: [(f64, f64); 10] = [
        (28.0134, 0.78084),
        (31.9988, 0.209476),
        (39.948, 0.00934),
        (44.00995, 0.000314),
        (20.183, 0.00001818),
        (4.0026, 0.00000524),
        (83.80, 0.00000114),
        (131.30, 0.000000087),
        (16.04303, 0.000002),
        (2.01594, 0.0000005),
    ];
    let num: f64 = TABLE3.iter().map(|(m, f)| m * f).sum();
    let den: f64 = TABLE3.iter().map(|(_, f)| f).sum();
    // The printed fractions sum to 0.99999715, not 1. The sum of F_i M_i alone gives 28.96443,
    // which matches the document's 28.9644 (doc p.9). Dividing by the sum gives 28.96451, a
    // relative difference of 3.8e-6 that does not change any printed table value.
    assert!(
        (num - 28.9644).abs() < 0.00005,
        "sum F_i M_i = {num} kg/kmol, document 28.9644"
    );
    let normalised = num / den;
    assert!(
        (normalised - 28.9644).abs() < 2e-4,
        "normalised M0 from Table 3 = {normalised} kg/kmol"
    );

    let atm = atmosphere();
    let m0 = atm.sea_level_molar_mass();
    assert!(
        (m0.value() * 1000.0 - 28.9644).abs() < 1e-9,
        "stored M0 = {} kg/mol",
        m0.value()
    );
}

#[test]
fn boltzmann_constant_is_gas_constant_over_avogadro() {
    // Table 2 (doc p.2 / PDF p.18): k = 1.380622e-23 J/K, R* = 8.31432e3 J/(kmol K), N_A = 6.022169e26 /kmol.
    let atm = atmosphere();
    let c = atm.constants();
    let k_from_r = c.gas_constant_j_per_mol_k / c.avogadro_per_mol;
    let rel = (k_from_r - c.boltzmann_j_per_k).abs() / c.boltzmann_j_per_k;
    // The document itself says R* is "not exactly consistent with the cited values of k and
    // N_A" (doc p.3). The printed values differ by 2.3e-6; the standard's adopted k is used.
    assert!(
        rel < 3e-6,
        "R/N_A = {k_from_r}, k = {}, rel {rel:e}",
        c.boltzmann_j_per_k
    );
    assert!(
        rel > 1e-7,
        "the documented inconsistency should be visible, rel {rel:e}"
    );
}

#[test]
fn layer_bases_are_consistent_with_lapse_rates() {
    // Table 4 (doc p.3): the temperature at the top of the 0-71 km layers, starting from T0.
    // T_M(47 km) = 270.65 K and T_M(71 km) = 214.65 K are printed in Table I as well.
    let atm = atmosphere();
    let t_m_47 = atm
        .molecular_scale_temperature(GeopotentialAltitude::new(Length::new(47000.0)))
        .expect("in range")
        .value();
    let t_m_71 = atm
        .molecular_scale_temperature(GeopotentialAltitude::new(Length::new(71000.0)))
        .expect("in range")
        .value();
    assert!((t_m_47 - 270.65).abs() < 1e-9, "T_M(47 km) = {t_m_47}");
    assert!((t_m_71 - 214.65).abs() < 1e-9, "T_M(71 km) = {t_m_71}");
}
