//! Verification tests for the Low-Mach variable-density thermal-fluid and flame solver.
//!
//! Terms: PH-05-029, PH-05-030, PH-06-003, PH-12-004, PH-12-008, PH-12-009, PH-12-010

use echo_chem::combustion::diffusion::mixture::{METHANE, MOLAR_MASS_CH4};
use echo_core::units::{Length, Temperature, Time};
use echo_fluid::convection::{
    Boundary, BurnerPatch, ChemilumBand, CombustionParams, GasProperties, LowMachSolver, SootParams,
};
use echo_fluid::incompressible::Grid;

fn test_soot_params() -> SootParams {
    SootParams {
        nuc_volume_rate: 5.0e-5,
        nuc_number_rate: 5.0e14,
        t_act_nuc: 10_000.0,
        growth_rate: 120.0,
        t_act_growth: 6_000.0,
        oxidation_rate: 500.0,
        t_act_ox: 8_000.0,
        coagulation: 1.0e-15,
    }
}

fn test_chemilum_bands() -> [ChemilumBand; 2] {
    [
        ChemilumBand {
            centre: Length::new(431.0e-9),
            sigma: Length::new(8.0e-9),
            yield_per_burn_rate: 2.5e3,
        },
        ChemilumBand {
            centre: Length::new(516.0e-9),
            sigma: Length::new(10.0e-9),
            yield_per_burn_rate: 1.2e3,
        },
    ]
}

fn make_2d_grid(nx: usize, ny: usize, lx: f64, ly: f64) -> Grid {
    Grid::new(
        [nx, ny, 1],
        [
            Length::new(lx / nx as f64),
            Length::new(ly / ny as f64),
            Length::new(1.0),
        ],
        [false, false, true],
    )
    .expect("valid 2D grid")
}

#[test]
fn isothermal_incompressible_limit_has_zero_divergence() {
    let grid = make_2d_grid(16, 16, 0.2, 0.2);
    let mut solver = LowMachSolver::new(grid, GasProperties::dry_air(), CombustionParams::inert());
    let rep = solver.step(Time::new(1e-3)).expect("step ok");
    assert!(
        rep.max_divergence_error < 1e-12,
        "max_div = {:e}",
        rep.max_divergence_error
    );
    assert!(
        rep.net_boundary_volume_flux.abs() < 1e-14,
        "flux = {:e}",
        rep.net_boundary_volume_flux
    );
    assert!((rep.max_temperature.value() - 300.0).abs() < 1e-12);
}

#[test]
fn thermal_expansion_divergence_and_outflow_flux_are_exact() {
    let (nx, ny) = (20, 20);
    let grid = make_2d_grid(nx, ny, 0.2, 0.2);
    let mut solver = LowMachSolver::new(grid, GasProperties::dry_air(), CombustionParams::inert());
    let mut q = vec![0.0; nx * ny];
    for j in 8..12 {
        for i in 8..12 {
            q[i + nx * j] = 2.0e5; // W/m^3 localized heat source
        }
    }
    solver.set_external_heat(q);
    let rep = solver.step(Time::new(1e-3)).expect("step ok");
    assert!(
        rep.integral_divergence_source > 0.0,
        "expected positive thermal expansion source"
    );
    assert!(
        rep.max_divergence_error < 1e-10,
        "max_divergence_error = {:e}",
        rep.max_divergence_error
    );
    let flux_err = (rep.net_boundary_volume_flux - rep.integral_divergence_source).abs();
    assert!(
        flux_err < 1e-10,
        "outflow flux {} != integral S_div {} (err {:e})",
        rep.net_boundary_volume_flux,
        rep.integral_divergence_source,
        flux_err
    );
}

#[test]
fn schlieren_gradient_matches_exact_linear_profile() {
    let (nx, ny) = (12, 10);
    let (lx, ly) = (0.24, 0.20);
    let grid = make_2d_grid(nx, ny, lx, ly);
    let gas = GasProperties::dry_air();
    let rho0 = gas.rho_inf.value();
    let t0 = gas.t_inf.value();
    let k_gd = gas.gladstone_dale;
    let a_x = -1.2; // kg m^-4
    let a_y = 0.8; // kg m^-4

    let mut solver = LowMachSolver::new(grid, gas, CombustionParams::inert());
    // Choose T(x, y) so rho(x, y) = rho0 * t0 / T(x, y) = rho0 + a_x * x + a_y * y is exact.
    solver.set_temperature_field(|p| {
        let rho = rho0 + a_x * p[0].value() + a_y * p[1].value();
        Temperature::new(rho0 * t0 / rho)
    });

    let expected = [k_gd * a_x, k_gd * a_y, 0.0];
    let check_cells = [
        [5, 4, 0],      // interior
        [0, 4, 0],      // left boundary
        [nx - 1, 4, 0], // right boundary
        [5, 0, 0],      // bottom boundary
        [5, ny - 1, 0], // top boundary
        [0, 0, 0],      // corner
        [nx - 1, ny - 1, 0],
    ];
    for cell in check_cells {
        let g = solver.schlieren_gradient(cell);
        for axis in 0..2 {
            let rel = (g[axis] - expected[axis]).abs() / expected[axis].abs();
            // Subtracting `1 + O(2.6e-4)` across `2 * h = 0.04 m` amplifies f64 rounding to ~2e-11.
            assert!(
                rel < 1e-10,
                "cell {cell:?} axis {axis}: got {:.15e}, expected {:.15e} (rel {rel:e})",
                g[axis],
                expected[axis]
            );
        }
        assert_eq!(g[2], 0.0);
    }
}

#[test]
fn adiabatic_combustion_conserves_mixture_fraction_and_enthalpy() {
    let grid = make_2d_grid(4, 4, 0.04, 0.04);
    let gas = GasProperties::dry_air();
    // Caller supplies explicit bilinear pre-exponential; real LHV and stoichiometry come from
    // `CombustionParams::methane_air` / `echo_chem`.
    let mut comb = CombustionParams::methane_air(2.5e8);
    assert!(
        (comb.heat_of_combustion - 802.3e3 / MOLAR_MASS_CH4).abs() < 1e-6,
        "expected NIST methane LHV ~50.009 MJ/kg, got {}",
        comb.heat_of_combustion
    );
    assert!(
        (comb.stoich_o2_per_fuel - METHANE.oxygen_per_fuel_mass()).abs() < 1e-12
            && (comb.y_ox_ambient - METHANE.air_oxygen_mass_fraction()).abs() < 1e-12
    );
    comb.gas_absorption = 0.0;
    comb.soot_rad_coeff = 0.0;
    comb.soot = None;
    let s = comb.stoich_o2_per_fuel;
    let dh = comb.heat_of_combustion;
    let cp = gas.cp;
    let yf0 = 0.055;
    let yo0 = comb.y_ox_ambient;
    let t0 = 1200.0;

    let mut solver = LowMachSolver::new(grid, gas, comb);
    for a in 0..2 {
        for side in 0..2 {
            solver.set_boundary(
                a,
                side,
                Boundary::Wall {
                    temperature: echo_fluid::convection::Wall::Adiabatic,
                },
            );
        }
    }
    solver.set_temperature_field(|_| Temperature::new(t0));
    solver.set_species_field(|_| (yf0, yo0));

    let z0 = solver.mixture_fraction([1, 1, 0]).value();
    let h0 = cp * t0 + dh * yf0;
    for _ in 0..20 {
        solver.step(Time::new(5e-4)).expect("step ok");
    }
    let z1 = solver.mixture_fraction([1, 1, 0]).value();
    let t1 = solver.temperature([1, 1, 0]).value();
    let yf1 = solver.fuel_mass_fraction([1, 1, 0]).value();
    let yo1 = solver.oxidizer_mass_fraction([1, 1, 0]).value();
    let h1 = cp * t1 + dh * yf1;
    let max_burn = yf0.min(yo0 / s);
    let t_ad = t0 + dh * max_burn / cp;

    assert!(
        (z1 - z0).abs() < 1e-12,
        "mixture fraction drift: {:e}",
        (z1 - z0).abs()
    );
    assert!(
        ((h1 - h0) / h0).abs() < 1e-12,
        "enthalpy drift: {:e}",
        ((h1 - h0) / h0).abs()
    );
    assert!(yf1 >= 0.0 && yo1 >= 0.0);
    assert!(
        t1 > t0 + 1000.0 && t1 <= t_ad + 1e-9,
        "t1 = {t1}, t_ad = {t_ad}"
    );
}

#[test]
fn boussinesq_small_delta_t_buoyancy_acceleration_matches() {
    let (nx, ny) = (16, 16);
    let grid = make_2d_grid(nx, ny, 0.2, 0.2);
    let gas = GasProperties::dry_air();
    let t_inf = gas.t_inf.value();
    let g = gas.gravity.value();
    let mut solver = LowMachSolver::new(grid, gas, CombustionParams::inert());
    // Uniform small heating gives a clean hydrostatic pressure balance check vs local buoyancy.
    // On a single small step with a horizontal cosine mode, vertical velocity at the hot column
    // accelerates upward while the cold column accelerates downward.
    solver.set_temperature_field(|p| {
        let x = p[0].value() / 0.2;
        Temperature::new(t_inf + 1.0 * (2.0 * std::f64::consts::PI * x).sin())
    });
    let dt = 1e-4;
    let rep = solver.step(Time::new(dt)).expect("step ok");
    assert!(rep.max_divergence_error < 1e-11);
    let v_hot = solver.face_velocity(1, [nx / 4, ny / 2, 0]).value();
    let v_cold = solver.face_velocity(1, [3 * nx / 4, ny / 2, 0]).value();
    assert!(v_hot > 0.0, "hot fluid must rise: {v_hot}");
    assert!(v_cold < 0.0, "cold fluid must sink: {v_cold}");
    // Analytical peak buoyancy acceleration g * (1 K / 300 K) ~ 0.0327 m/s^2; in 1D periodic
    // limit pressure cancels the mean, leaving exact upward acceleration at the warm peak.
    let expected = g * (1.0 / t_inf) * dt;
    assert!(
        v_hot > 0.5 * expected && v_hot < 1.05 * expected,
        "v_hot = {v_hot:e}, expected ~ {expected:e}"
    );
}

#[test]
fn buoyant_diffusion_flame_plume_physics_and_optics() {
    let (nx, ny) = (24, 36);
    let (lx, ly) = (0.12, 0.18);
    let grid = make_2d_grid(nx, ny, lx, ly);
    let gas = GasProperties::dry_air();
    let mut comb = CombustionParams::methane_air(8.0e7);
    comb.gas_absorption = 0.15;
    comb.soot = Some(test_soot_params());
    let bands = test_chemilum_bands();
    let t_inf = gas.t_inf.value();
    let mut solver = LowMachSolver::new(grid, gas, comb);
    solver.set_boundary(
        1,
        0,
        Boundary::Wall {
            temperature: echo_fluid::convection::Wall::Dirichlet(t_inf),
        },
    );
    solver.add_burner(BurnerPatch {
        axis: 1,
        side: 0,
        t0: [0.045, 0.075],
        t1: [0.0, 1.0],
        velocity: 0.35,
        temperature: 400.0,
        y_fuel: 0.18,
        y_ox: 0.0,
    });
    // Seed a hot ignition kernel above the nozzle.
    solver.set_temperature_field(|p| {
        let dx = p[0].value() - 0.06;
        let dy = p[1].value() - 0.025;
        let r2 = dx * dx + dy * dy;
        let bump = 1300.0 * (-r2 / (0.018 * 0.018)).exp();
        Temperature::new(t_inf + bump)
    });
    solver.set_species_field(|p| {
        let dx = p[0].value() - 0.06;
        let dy = p[1].value() - 0.025;
        let r2 = dx * dx + dy * dy;
        let yf = 0.08 * (-r2 / (0.018 * 0.018)).exp();
        (yf, comb.y_ox_ambient)
    });

    let mut last = None;
    for _ in 0..30 {
        let dt = solver.stable_dt(0.35).value().min(1.5e-3);
        last = Some(solver.step(Time::new(dt)).expect("step ok"));
    }
    let rep = last.expect("ran steps");
    assert!(
        rep.max_divergence_error < 1e-8,
        "div_err = {:e}",
        rep.max_divergence_error
    );
    assert!(
        rep.max_temperature.value() > 1200.0,
        "expected hot flame > 1200 K, got {}",
        rep.max_temperature.value()
    );
    assert!(rep.total_heat_release_rate > 0.0);

    // Upward buoyant plume velocity above the flame core.
    let v_plume = solver.face_velocity(1, [nx / 2, ny / 3, 0]).value();
    assert!(v_plume > 0.0, "expected upward plume, got {v_plume}");

    // Non-negative state invariants.
    for j in 0..ny {
        for i in 0..nx {
            let c = [i, j, 0];
            assert!(solver.fuel_mass_fraction(c).value() >= 0.0);
            assert!(solver.oxidizer_mass_fraction(c).value() >= 0.0);
            assert!(solver.soot_volume_fraction(c).value() >= 0.0);
            assert!(solver.soot_number_density(c) >= 0.0);
        }
    }

    // Gladstone-Dale refractive index drop in hot plume vs ambient air.
    let n_amb = 1.0 + gas.gladstone_dale * gas.rho_inf.value();
    let mut n_min = n_amb;
    let mut max_grad = 0.0_f64;
    for j in 0..ny {
        for i in 0..nx {
            let c = [i, j, 0];
            n_min = n_min.min(solver.refractive_index(c));
            let g = solver.schlieren_gradient(c);
            let gm = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
            max_grad = max_grad.max(gm);
        }
    }
    assert!(
        n_min < n_amb - 1e-4,
        "expected significant index drop: n_min={n_min}, n_amb={n_amb}"
    );
    assert!(max_grad > 1e-3, "expected non-zero schlieren gradient");

    // Spectral orthographic rendering produces visible emission.
    let img = solver.render_orthographic_srgb(2, 1.0, &bands);
    assert_eq!(img.len(), nx * ny);
    let max_lum = img
        .iter()
        .map(|rgb| rgb[0].max(rgb[1]).max(rgb[2]))
        .fold(0.0_f64, f64::max);
    assert!(max_lum > 0.0, "expected non-zero rendered flame radiance");
}

#[test]
fn low_mach_solver_is_deterministic() {
    let run = || {
        let grid = make_2d_grid(12, 16, 0.1, 0.15);
        let mut comb = CombustionParams::methane_air(8.0e7);
        comb.gas_absorption = 0.15;
        comb.soot = Some(test_soot_params());
        let mut s = LowMachSolver::new(grid, GasProperties::dry_air(), comb);
        s.set_temperature_field(|p| {
            let dx = p[0].value() - 0.05;
            let dy = p[1].value() - 0.04;
            Temperature::new(300.0 + 1100.0 * (-(dx * dx + dy * dy) / 4e-4).exp())
        });
        s.set_species_field(|p| {
            let dx = p[0].value() - 0.05;
            let dy = p[1].value() - 0.04;
            (0.06 * (-(dx * dx + dy * dy) / 4e-4).exp(), 0.2329)
        });
        for _ in 0..8 {
            s.step(Time::new(1e-3)).expect("step ok");
        }
        (
            s.temperatures().to_vec(),
            s.component_values(1).to_vec(),
            s.soot_volume_fraction([6, 4, 0]).value().to_bits(),
        )
    };
    let a = run();
    let b = run();
    assert_eq!(a.0, b.0);
    assert_eq!(a.1, b.1);
    assert_eq!(a.2, b.2);
}
