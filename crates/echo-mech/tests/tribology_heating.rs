//! Tests for `echo_mech::tribology::heating` (frictional heating, card PH-25-009).
//!
//! The reference for the interface temperature and the partition is an independent
//! one-dimensional finite-volume simulation written in this file. At the interface a
//! zero-capacity surface node receives the flux `q` and shares it between the two
//! half-cells: `T_f = (q + G₁T₁ + G₂T₂)/(G₁ + G₂)`, with `G_i = 2k_i/dx`. Each body is
//! insulated at its far end, which is out of reach of the heat front in the test time.
//!
//! Checks:
//! - the partition `e₁/(e₁+e₂)` of the energy into body 1 (from the simulated stored energy),
//! - the interface temperature rise `2q√(t/π)/(e₁+e₂)`,
//! - the energy balance `E₁ + E₂ = q t` (exact for the scheme),
//! - the integral of `µ p v` over a Hertz contact equals `µ F v`.
//!
//! Terms: PH-25-009, PH-25-002

use echo_core::units::Force;
use echo_core::units::{Dimensionless, Length, Pressure, Time, Velocity};
use echo_mech::tribology::heating::{
    HeatFlux, Solid, ThermalConductivity, VolumetricHeatCapacity, friction_heat_flux,
    interface_temperature_rise, partition_into_first,
};
use echo_mech::tribology::hertz::{ElasticBody, sphere_on_plane};
use std::f64::consts::PI;

fn solid(k: f64, rho_c: f64) -> Solid {
    Solid {
        conductivity: ThermalConductivity::new(k),
        volumetric_heat_capacity: VolumetricHeatCapacity::new(rho_c),
    }
}

/// Test materials (values chosen for the test only, not as data):
/// body 1: k = 50 W/(m K), ρc = 4.0e6 J/(m³ K);  body 2: k = 80, ρc = 8.0e6.
fn bodies() -> (Solid, Solid) {
    (solid(50.0, 4.0e6), solid(80.0, 8.0e6))
}

struct Simulation {
    /// Temperature of the interface after time `t` (K).
    interface_temperature: f64,
    /// Energy stored in body 1 per unit area (J m⁻²).
    energy_1: f64,
    /// Energy stored in body 2 per unit area (J m⁻²).
    energy_2: f64,
}

/// One-dimensional explicit finite-volume simulation of a constant surface flux `q`
/// entering the interface between two half-bodies (insulated at the far ends).
fn simulate(b1: Solid, b2: Solid, q: f64, t_end: f64, dx: f64, half_cells: usize) -> Simulation {
    let k1 = b1.conductivity.value();
    let k2 = b2.conductivity.value();
    let c1 = b1.volumetric_heat_capacity.value();
    let c2 = b2.volumetric_heat_capacity.value();
    let alpha_max = (k1 / c1).max(k2 / c2);
    let dt = 0.4 * dx * dx / alpha_max;
    let steps = (t_end / dt).round() as usize;
    let dt = t_end / steps as f64; // exact end time

    // Index 0 is the far end; index n−1 is the cell next to the interface.
    let n = half_cells;
    let mut t1 = vec![0.0_f64; n];
    let mut t2 = vec![0.0_f64; n];
    let g1 = 2.0 * k1 / dx;
    let g2 = 2.0 * k2 / dx;
    for _ in 0..steps {
        // Surface node with zero heat capacity.
        let tf = (q + g1 * t1[n - 1] + g2 * t2[0]) / (g1 + g2);
        let q1 = g1 * (tf - t1[n - 1]); // into body 1
        let q2 = g2 * (tf - t2[0]); // into body 2

        let mut new1 = t1.clone();
        let mut new2 = t2.clone();
        for j in 0..n {
            let mut flux_in = 0.0;
            if j + 1 < n {
                flux_in += k1 * (t1[j + 1] - t1[j]) / dx;
            } else {
                flux_in += q1;
            }
            if j > 0 {
                flux_in += k1 * (t1[j - 1] - t1[j]) / dx;
            }
            new1[j] = t1[j] + dt * flux_in / (c1 * dx);
        }
        for j in 0..n {
            let mut flux_in = 0.0;
            if j == 0 {
                flux_in += q2;
            } else {
                flux_in += k2 * (t2[j - 1] - t2[j]) / dx;
            }
            if j + 1 < n {
                flux_in += k2 * (t2[j + 1] - t2[j]) / dx;
            }
            new2[j] = t2[j] + dt * flux_in / (c2 * dx);
        }
        t1 = new1;
        t2 = new2;
    }

    // Final interface temperature from the surface balance at the end time.
    let tf = (q + g1 * t1[n - 1] + g2 * t2[0]) / (g1 + g2);
    let energy_1: f64 = t1.iter().map(|t| c1 * dx * t).sum();
    let energy_2: f64 = t2.iter().map(|t| c2 * dx * t).sum();
    Simulation {
        interface_temperature: tf,
        energy_1,
        energy_2,
    }
}

fn grid_for(t_end: f64, b1: Solid, b2: Solid) -> (f64, usize) {
    // Domain half-length 8√(α t) keeps the reflection from the insulated end at e^{−64}.
    let alpha_max = (b1.conductivity.value() / b1.volumetric_heat_capacity.value())
        .max(b2.conductivity.value() / b2.volumetric_heat_capacity.value());
    let half_len = 8.0 * (alpha_max * t_end).sqrt();
    let dx = 5.0e-7;
    (dx, (half_len / dx).ceil() as usize)
}

#[test]
fn partition_uses_effusivity_and_matches_simulated_energy() {
    let (b1, b2) = bodies();
    let t_end = 4.0e-4;
    let q = 1.0e8;
    let (dx, n) = grid_for(t_end, b1, b2);
    let sim = simulate(b1, b2, q, t_end, dx, n);

    // Energy balance is exact for the scheme.
    let total = sim.energy_1 + sim.energy_2;
    assert!(
        (total - q * t_end).abs() / (q * t_end) < 1e-9,
        "total {total}"
    );

    // Partition: e₁ = √(50·4e6) and e₂ = √(80·8e6); fraction e₁/(e₁+e₂).
    let e1 = (50.0_f64 * 4.0e6).sqrt();
    let e2 = (80.0_f64 * 8.0e6).sqrt();
    let expected = e1 / (e1 + e2);
    let predicted = partition_into_first(b1, b2).value();
    assert!((predicted - expected).abs() < 1e-12);
    let measured = sim.energy_1 / (q * t_end);
    assert!(
        (measured - expected).abs() < 1e-4,
        "measured {measured} expected {expected}"
    );
}

#[test]
fn interface_temperature_matches_finite_volume_simulation() {
    let (b1, b2) = bodies();
    let t_end = 4.0e-4;
    let q = 1.0e8;
    let (dx, n) = grid_for(t_end, b1, b2);
    let sim = simulate(b1, b2, q, t_end, dx, n);
    let formula = interface_temperature_rise(HeatFlux::new(q), Time::new(t_end), b1, b2).value();
    let rel = (sim.interface_temperature - formula).abs() / formula;
    assert!(
        rel < 1e-4,
        "simulated {} vs formula {formula}, rel {rel}",
        sim.interface_temperature
    );
}

#[test]
fn interface_temperature_scales_as_sqrt_time() {
    let (b1, b2) = bodies();
    let q = HeatFlux::new(1.0e8);
    let t1 = interface_temperature_rise(q, Time::new(1.0e-4), b1, b2).value();
    let t4 = interface_temperature_rise(q, Time::new(4.0e-4), b1, b2).value();
    assert!((t4 / t1 - 2.0).abs() < 1e-12);
}

#[test]
fn friction_flux_and_total_power_over_hertz_contact() {
    // Friction flux µ p v, and its integral over the Hertz pressure of PH-25-002 equals µ F v.
    let mu = Dimensionless::new(0.5);
    let v = Velocity::new(1.0);
    let steel = ElasticBody {
        youngs_modulus: Pressure::new(200.0e9),
        poisson_ratio: 0.3,
    };
    assert!((friction_heat_flux(mu, Pressure::new(1.0e9), v).value() - 5.0e8).abs() < 1e-3);

    let force = 100.0;
    let c = sphere_on_plane(Force::new(force), Length::new(10.0e-3), [steel, steel]).unwrap();
    let a = c.contact_radius.value();
    let p0 = c.max_pressure.value();
    // ∫ µ p v dA = µ v · 2π ∫ p r dr (midpoint rule, r = a sin θ removes the edge singularity).
    let n = 20_000;
    let h = (PI / 2.0) / n as f64;
    let power: f64 = (0..n)
        .map(|i| {
            let theta = (i as f64 + 0.5) * h;
            let r = a * theta.sin();
            let p = p0 * (1.0 - (r / a) * (r / a)).sqrt();
            let q = friction_heat_flux(mu, Pressure::new(p), v).value();
            2.0 * PI * q * r * a * theta.cos() * h
        })
        .sum();
    let expected = 0.5 * force * 1.0;
    assert!((power - expected).abs() / expected < 1e-6, "power {power}");
}
