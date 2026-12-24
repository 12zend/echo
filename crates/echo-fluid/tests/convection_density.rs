//! Buoyancy with the density of water near its maximum (IAPWS-IF97), in a small cavity with walls
//! at 0 °C (x = 0) and 8 °C (x = 1), against a linear equation of state with the same walls.
//!
//! Setup: L = 0.02 m, adiabatic top and bottom, no-slip walls, ν and α from IAPWS at the density
//! maximum (T_max ≈ 277.1 K), g = 9.81 m/s². Boussinesq buoyancy a(T) = −g (ρ(T) − ρ0)/ρ0 with ρ0
//! the density at T_max, and ρ(T) from IAPWS through a table (0.05 K nodes; its error is reported).
//!
//! Physics: both walls are lighter than the 4 °C core, so the wall fluid rises and the core sinks.
//! With the linear law (ρ decreasing with T) the stratification is monotone and the box holds a single
//! roll. The vorticity signs at the two roll centres are the test quantity.
//!
//! Terms: PH-05-029, PH-05-030, PH-06-003

use echo_core::units::{Density, Length, Pressure, Temperature, Time};
use echo_fluid::convection::{Boussinesq, Energy, Wall};
use echo_fluid::incompressible::{Grid, KinematicViscosity, Solver};
use echo_thermo::water::{liquid, phase, transport};

const G: f64 = 9.81;
const T_COLD: f64 = 273.15;
const T_HOT: f64 = 281.15;

/// Density table of IAPWS liquid water at 1 atm on [T_COLD, T_HOT] with 0.05 K nodes.
fn iapws_density_table(p: Pressure) -> (Vec<f64>, Vec<f64>) {
    let n = ((T_HOT - T_COLD) / 0.05).round() as usize;
    let temps: Vec<f64> = (0..=n).map(|i| T_COLD + i as f64 * 0.05).collect();
    let rho: Vec<f64> = temps
        .iter()
        .map(|&t| {
            liquid::properties(Temperature::new(t), p)
                .expect("liquid range")
                .density
                .value()
        })
        .collect();
    (temps, rho)
}

/// Linear interpolation in the density table (clamped to the table range).
fn lookup(temps: &[f64], rho: &[f64], t: f64) -> f64 {
    let t = t.clamp(temps[0], temps[temps.len() - 1]);
    let i = (((t - temps[0]) / 0.05) as usize).min(temps.len() - 2);
    let w = (t - temps[i]) / (temps[i + 1] - temps[i]);
    rho[i] + w * (rho[i + 1] - rho[i])
}

/// Result of one cavity run.
struct Cavity {
    /// Vorticity at the centres of the two rolls on the horizontal midline, (left, right).
    vorticity_rolls: (f64, f64),
    /// Largest asymmetry |u(x,y) + u(1−x,y)| relative to the largest |u|.
    asymmetry: f64,
    max_speed: f64,
    steps: usize,
}

/// Run the cavity to `t_end` with the density law `rho_of(T)` (kg/m³) and reference ρ0.
fn run(
    n: usize,
    t_end: f64,
    rho_of: impl Fn(f64) -> f64 + 'static,
    rho0: f64,
    nu: f64,
    alpha: f64,
) -> Cavity {
    let h = 0.02 / n as f64;
    let grid = Grid::new(
        [n, n, 1],
        [Length::new(h), Length::new(h), Length::new(1.0)],
        [false, false, true],
    )
    .expect("valid grid");
    let mut solver = Solver::new(
        grid.clone(),
        Density::new(rho0),
        KinematicViscosity::new(nu),
    );
    solver.set_pressure_tolerance(1e-8);
    let mut energy = Energy::new(grid, KinematicViscosity::new(alpha));
    energy.set_wall(0, 0, Wall::Dirichlet(T_COLD));
    energy.set_wall(0, 1, Wall::Dirichlet(T_HOT));
    energy.set_field(|x| Temperature::new(T_COLD + (T_HOT - T_COLD) * x[0].value() / 0.02));
    let mut m = Boussinesq::new(solver, energy, move |t| -G * (rho_of(t) - rho0) / rho0);
    let mut t = 0.0;
    let mut steps = 0usize;
    while t < t_end {
        let mut umax: f64 = 0.0;
        for i in 0..=n {
            for j in 0..n {
                umax = umax.max(m.solver().face_velocity(0, [i, j, 0]).value().abs());
            }
        }
        for i in 0..n {
            for j in 0..=n {
                umax = umax.max(m.solver().face_velocity(1, [i, j, 0]).value().abs());
            }
        }
        let diffusive = 0.2 * h * h / nu.max(alpha);
        let advective = if umax > 0.0 {
            0.3 * h / umax
        } else {
            f64::INFINITY
        };
        let dt = diffusive.min(advective).min(t_end - t);
        m.step(Time::new(dt)).expect("converges");
        t += dt;
        steps += 1;
    }
    // Velocities at cell centres and the vorticity ∂v/∂x − ∂u/∂y by central differences.
    let u = |i: usize, j: usize| m.solver().cell_velocity([i, j, 0])[0].value();
    let v = |i: usize, j: usize| m.solver().cell_velocity([i, j, 0])[1].value();
    let vort =
        |i: usize, j: usize| (v(i + 1, j) - v(i - 1, j) - (u(i, j + 1) - u(i, j - 1))) / (2.0 * h);
    let mid = n / 2;
    let q = n / 4;
    let left = vort(q, mid);
    let right = vort(n - 1 - q, mid);
    let mut asym: f64 = 0.0;
    let mut umax: f64 = 0.0;
    for i in 0..n {
        for j in 0..n {
            asym = asym.max((u(i, j) + u(n - 1 - i, j)).abs());
            umax = umax.max(u(i, j).abs()).max(v(i, j).abs());
        }
    }
    Cavity {
        vorticity_rolls: (left, right),
        asymmetry: asym / umax.max(1e-300),
        max_speed: umax,
        steps,
    }
}

#[test]
#[ignore = "about 50 s in release; run with --release --ignored"]
fn density_maximum_gives_two_rolls_and_linear_law_gives_one() {
    let p = Pressure::new(101_325.0);
    let t_max = phase::density_maximum_temperature(p)
        .expect("density maximum")
        .value();
    let (temps, rho_table) = iapws_density_table(p);
    let rho0 = liquid::properties(Temperature::new(t_max), p)
        .expect("rho0")
        .density
        .value();
    let nu = transport::dynamic_viscosity(Temperature::new(t_max), p)
        .expect("viscosity")
        .value()
        / rho0;
    let cp = liquid::properties(Temperature::new(t_max), p)
        .expect("cp")
        .isobaric_heat_capacity
        .value();
    let k = transport::thermal_conductivity(Temperature::new(t_max), p)
        .expect("k")
        .value();
    let alpha = k / (rho0 * cp);
    // Table error at 0.025 K offsets (midpoints between nodes).
    let table_err = (0..200)
        .map(|i| {
            let t = T_COLD + 0.025 + i as f64 * 0.04;
            let exact = liquid::properties(Temperature::new(t), p)
                .expect("liquid")
                .density
                .value();
            (lookup(&temps, &rho_table, t) - exact).abs()
        })
        .fold(0.0, f64::max);
    eprintln!(
        "T_max = {t_max:.3} K, rho0 = {rho0:.3} kg/m³, nu = {nu:.4e} m²/s, alpha = {alpha:.4e} m²/s, density table max error {table_err:.2e} kg/m³"
    );
    // Linear law with the same density at the two walls' mean (4 °C) and the same end values as IAPWS.
    let slope = (liquid::properties(Temperature::new(T_HOT), p)
        .expect("rho hot")
        .density
        .value()
        - liquid::properties(Temperature::new(T_COLD), p)
            .expect("rho cold")
            .density
            .value())
        / (T_HOT - T_COLD);
    let linear = move |t: f64| rho0 + slope * (t - t_max);
    let t_end = 900.0;
    let iapws = run(
        24,
        t_end,
        move |t| lookup(&temps, &rho_table, t),
        rho0,
        nu,
        alpha,
    );
    let lin = run(24, t_end, linear, rho0, nu, alpha);
    eprintln!(
        "IAPWS: vorticity at roll centres (left {:.3e}, right {:.3e}) 1/s, asymmetry {:.3e}, max speed {:.3e} m/s, steps {}",
        iapws.vorticity_rolls.0,
        iapws.vorticity_rolls.1,
        iapws.asymmetry,
        iapws.max_speed,
        iapws.steps
    );
    eprintln!(
        "linear: vorticity at roll centres (left {:.3e}, right {:.3e}) 1/s, asymmetry {:.3e}, max speed {:.3e} m/s, steps {}",
        lin.vorticity_rolls.0, lin.vorticity_rolls.1, lin.asymmetry, lin.max_speed, lin.steps
    );
    assert!(
        iapws.max_speed > 1e-6 && lin.max_speed > 1e-6,
        "both runs should move"
    );
    assert!(
        iapws.vorticity_rolls.0 * iapws.vorticity_rolls.1 < 0.0,
        "density maximum should give two counter-rotating rolls"
    );
    assert!(
        lin.vorticity_rolls.0 * lin.vorticity_rolls.1 > 0.0,
        "linear law should give one roll"
    );
    // The IAPWS density is symmetric about T_max only to first order, so the flow is symmetric
    // about the vertical midline to a few per cent, and the linear law is not symmetric at all.
    assert!(
        iapws.asymmetry < 0.1,
        "IAPWS flow asymmetry {}",
        iapws.asymmetry
    );
    assert!(
        lin.asymmetry > 0.5,
        "linear-law flow should be asymmetric, {}",
        lin.asymmetry
    );
}
