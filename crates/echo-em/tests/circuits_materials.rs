//! Materials and fields: image charge of a point charge above a grounded plane,
//! Joule heating and the Drude model, and Debye dielectric loss.
//!
//! The dielectric heating is checked against a direct time integration of the
//! Debye polarisation ODE (a route independent of the closed form). The image charge
//! is checked by quadrature of the induced charge against `−q`.
//!
//! Terms: PH-07-004, PH-07-006, PH-07-007, PH-07-008, PH-07-028, PH-07-035, PH-07-037

use core::f64::consts::PI;

use echo_core::units::{Area, Density, Frequency, Length, Temperature, Time};
use echo_core::units::{ElectricCharge, ElectricCurrent};
use echo_em::circuits::complex::Complex;
use echo_em::circuits::dielectric::{angular, debye, heating_density};
use echo_em::circuits::electrostatic::{image_force, induced_surface_charge};
use echo_em::circuits::joule::{
    adiabatic_heating_rate, drift_velocity, drude_relaxation_time, fermi_velocity, joule_density,
    joule_power, matthiessen, mean_free_path, resistivity_at, wire_resistance,
};
use echo_em::circuits::{
    Conductivity, CurrentDensity, ElectricField, InverseTemperature, NumberDensity, Resistivity,
    SpecificHeat,
};
use echo_em::plasma::constants::EPSILON_0;

/// Simpson's rule on `[lo, hi]` with `n` intervals (`n` even).
fn simpson(lo: f64, hi: f64, n: usize, f: impl Fn(f64) -> f64) -> f64 {
    let h = (hi - lo) / n as f64;
    let mut s = f(lo) + f(hi);
    for i in 1..n {
        let w = if i % 2 == 1 { 4.0 } else { 2.0 };
        s += w * f(lo + i as f64 * h);
    }
    s * h / 3.0
}

#[test]
fn induced_charge_on_the_plane_is_minus_q() {
    // ∫ σ 2πr dr = −q. Substituting r = d·tanθ gives 2πr dr = 2π d² tanθ sec²θ dθ.
    let (q, d) = (1e-9, 0.1);
    let theta_max = PI / 2.0 - 1e-7;
    let total = simpson(0.0, theta_max, 20_000, |th| {
        let r = d * th.tan();
        let sigma = induced_surface_charge(ElectricCharge::new(q), Length::new(d), Length::new(r))
            .unwrap()
            .value();
        sigma * 2.0 * PI * d * d * th.tan() / (th.cos() * th.cos())
    });
    // The truncated tail beyond θ_max is 1 − cos θ_max ≈ 10⁻⁷ of q.
    assert!(
        ((total + q) / q).abs() < 1e-6,
        "∫σ dA = {total:.6e} C, expected −q = {:.6e} C",
        -q
    );
}

#[test]
fn image_force_falls_as_inverse_square_and_matches_the_coulomb_form() {
    let q = ElectricCharge::new(1e-9);
    let f1 = image_force(q, Length::new(0.1)).unwrap().value();
    let f2 = image_force(q, Length::new(0.2)).unwrap().value();
    assert!(((f1 / f2) - 4.0).abs() < 1e-12);
    // q²/(4πε₀ (2d)²) written out directly: 2.2468 × 10⁻⁷ N.
    let direct = 1e-18 / (4.0 * PI * EPSILON_0 * 0.04);
    assert!(((f1 - direct) / direct).abs() < 1e-12);
    assert!((f1 - 2.2468e-7).abs() < 1e-11, "F = {f1:.6e}");
}

#[test]
fn drift_velocity_and_drude_values_for_copper() {
    // Copper: n = 8.49 × 10²⁸ m⁻³, σ = 5.96 × 10⁷ S m⁻¹, J = 1 MA m⁻² (1 A in 1 mm²).
    let n = NumberDensity::new(8.49e28);
    let v = drift_velocity(CurrentDensity::new(1e6), n).unwrap().value();
    assert!(((v - 7.35e-5) / 7.35e-5).abs() < 2e-3, "v_d = {v:.4e} m/s");

    let tau = drude_relaxation_time(n, Conductivity::new(5.96e7))
        .unwrap()
        .value();
    assert!(
        ((tau - 2.49e-14) / 2.49e-14).abs() < 2e-3,
        "τ = {tau:.4e} s"
    );

    let vf = fermi_velocity(n).unwrap().value();
    assert!(((vf - 1.57e6) / 1.57e6).abs() < 5e-3, "v_F = {vf:.4e} m/s");

    // ℓ = v_F τ = 39 nm (copper).
    let l = mean_free_path(fermi_velocity(n).unwrap(), Time::new(tau)).value();
    assert!(((l - 39.1e-9) / 39.1e-9).abs() < 2e-2, "ℓ = {l:.4e} m");
}

#[test]
fn matthiessen_rule_tends_to_the_impurity_limit() {
    // T → 0: τ_ph → ∞, so τ → τ_imp. The rule gives 1/τ = 1/τ_ph + 1/τ_imp.
    let tau_imp = Time::new(1e-14);
    let mut last = 0.0;
    for ratio in [1e2, 1e4, 1e6] {
        let tau_ph = Time::new(ratio * 1e-14);
        let tau = matthiessen(tau_ph, tau_imp).unwrap().value();
        assert!(
            tau < 1e-14 && tau > last,
            "τ must rise toward τ_imp as τ_ph grows"
        );
        last = tau;
    }
    let tau_ph = Time::new(1e8 * 1e-14);
    let tau = matthiessen(tau_ph, tau_imp).unwrap().value();
    assert!(((tau - 1e-14) / 1e-14).abs() < 1e-6);
}

#[test]
fn joule_heating_has_one_value_by_three_routes() {
    // 1 A through 1 m of 1 mm² copper (ρ = 1.7241 × 10⁻⁸ Ω m, IEC 60028). Routes:
    // (a) P = I²R with R = ρL/A; (b) q = P/V; (c) q = σE² with σ = 1/ρ, E = J/σ.
    let rho = Resistivity::new(1.7241e-8);
    let area = Area::new(1e-6);
    let length = Length::new(1.0);
    let r = wire_resistance(rho, length, area).unwrap();
    let i = ElectricCurrent::new(1.0);
    let p = joule_power(i, r).value();
    let q_a = p / (area.value() * length.value());

    let sigma = Conductivity::new(1.0 / 1.7241e-8);
    let j = i.value() / area.value();
    let e = j / sigma.value();
    let q_c = joule_density(sigma, ElectricField::new(e)).value();
    assert!(((q_a - q_c) / q_c).abs() < 1e-12, "{q_a} vs {q_c}");
    assert!(
        ((q_a - 1.724e4) / 1.724e4).abs() < 1e-3,
        "q = {q_a:.6e} W/m³"
    );
}

#[test]
fn adiabatic_rise_rate_for_copper_wire() {
    // q = 1.724 × 10⁴ W m⁻³, ρ_m = 8960 kg m⁻³, c_p = 385 J kg⁻¹ K⁻¹: dT/dt = 5.00 × 10⁻³ K s⁻¹.
    let rate = adiabatic_heating_rate(
        echo_em::circuits::PowerDensity::new(1.724e4),
        Density::new(8960.0),
        SpecificHeat::new(385.0),
    )
    .unwrap()
    .value();
    assert!(
        ((rate - 5.00e-3) / 5.00e-3).abs() < 1e-3,
        "dT/dt = {rate:.6e} K/s"
    );
}

#[test]
fn resistivity_temperature_law_is_linear_near_the_reference() {
    let rho0 = Resistivity::new(1.68e-8);
    let alpha = InverseTemperature::new(3.93e-3);
    let t0 = Temperature::new(293.15);
    let rho_at = |t: f64| {
        resistivity_at(rho0, alpha, t0, Temperature::new(t))
            .unwrap()
            .value()
    };
    // Equal steps give equal increments (linearity).
    let d1 = rho_at(313.15) - rho_at(293.15);
    let d2 = rho_at(333.15) - rho_at(313.15);
    assert!(((d1 - d2) / d1).abs() < 1e-12);
    assert!((rho_at(293.15) - 1.68e-8).abs() < 1e-20);
}

#[test]
fn debye_limits_and_the_maximum_loss() {
    let (es, einf) = (78.4, 5.2);
    let tau = Time::new(8.3e-12);
    let low = debye(es, einf, tau, Frequency::new(1e-6 / tau.value())).unwrap();
    assert!((low.real - es).abs() < 1e-9);
    let high = debye(es, einf, tau, Frequency::new(1e6 / tau.value())).unwrap();
    assert!((high.real - einf).abs() < 1e-7);

    // Dense scan of ε'' over ωτ: the maximum is (ε_s − ε∞)/2 at ωτ = 1.
    let mut best = (0.0, 0.0);
    for k in 1..200_000 {
        let wt = k as f64 * 1e-4;
        let w = Frequency::new(wt / tau.value());
        let eps = debye(es, einf, tau, w).unwrap();
        if eps.loss > best.1 {
            best = (wt, eps.loss);
        }
    }
    assert!((best.0 - 1.0).abs() < 2e-4, "maximum at ωτ = {}", best.0);
    assert!(((best.1 - (es - einf) / 2.0) / ((es - einf) / 2.0)).abs() < 1e-7);
}

/// Direct time integration of the Debye polarisation,
/// `τ dP/dt = Δχ ε₀ E(t) − P`, `E = E₀ cos ωt`, with RK4. Returns the time-averaged
/// `⟨E · dP/dt⟩`, which is the power per unit volume absorbed by the medium.
fn absorbed_power_by_ode(delta_chi: f64, tau: f64, omega: f64, e0: f64) -> f64 {
    let period = 2.0 * PI / omega;
    let steps_per_period = 4000;
    let dt = period / steps_per_period as f64;
    let total_periods = 40;
    let rhs = |t: f64, p: f64| (delta_chi * EPSILON_0 * e0 * (omega * t).cos() - p) / tau;
    let mut p = 0.0;
    let mut t = 0.0;
    let mut sum = 0.0;
    let mut count = 0usize;
    let warm = (total_periods - 4) * steps_per_period;
    for step in 0..total_periods * steps_per_period {
        let k1 = rhs(t, p);
        let k2 = rhs(t + 0.5 * dt, p + 0.5 * dt * k1);
        let k3 = rhs(t + 0.5 * dt, p + 0.5 * dt * k2);
        let k4 = rhs(t + dt, p + dt * k3);
        let dp = dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        // E · dP/dt at the start of the step.
        if step >= warm {
            let e = e0 * (omega * t).cos();
            sum += e * k1;
            count += 1;
        }
        p += dp;
        t += dt;
    }
    sum / count as f64
}

#[test]
fn dielectric_heating_matches_direct_time_integration_of_the_debye_ode() {
    // Water-like numbers (Kaatze 1989, not yet verified against the source; used only for shape):
    // ε_s − ε∞ = 73.2, τ = 8.3 ps, f = 2.45 GHz (ωτ = 0.1278).
    let (es, einf) = (78.4, 5.2);
    let tau = 8.3e-12;
    let f = 2.45e9;
    let omega = 2.0 * PI * f;
    let e0 = 1000.0;

    let eps = debye(es, einf, Time::new(tau), angular(f)).unwrap();
    assert!((eps.real - 77.2).abs() < 0.05, "ε' = {}", eps.real);
    assert!((eps.loss - 9.20).abs() < 0.01, "ε'' = {}", eps.loss);
    assert!((eps.loss_tangent() - 0.119).abs() < 1e-3);

    // Closed form: p = ½ ω ε₀ ε'' E₀² = 6.27 × 10⁵ W m⁻³.
    let e_rms = ElectricField::new(e0 / 2f64.sqrt());
    let p_closed = heating_density(angular(f), eps.loss, e_rms)
        .unwrap()
        .value();
    assert!(
        ((p_closed - 6.27e5) / 6.27e5).abs() < 2e-3,
        "p = {p_closed:.6e}"
    );
    // The same power from the ODE (independent of the closed form).
    let p_ode = absorbed_power_by_ode(es - einf, tau, omega, e0);
    assert!(
        ((p_ode - p_closed) / p_closed).abs() < 1e-4,
        "ODE {p_ode:.6e} vs closed {p_closed:.6e}"
    );
}

#[test]
fn complex_permittivity_convention_is_consistent() {
    // Debye in complex form: ε − ε∞ = (ε_s − ε∞)/(1 + jωτ) must match ε' and ε''.
    let (es, einf, tau) = (78.4, 5.2, 8.3e-12);
    let w = 2.0 * PI * 2.45e9;
    let z = Complex::real(es - einf) / Complex::new(1.0, w * tau);
    let eps = debye(es, einf, Time::new(tau), Frequency::new(w)).unwrap();
    assert!((z.re + einf - eps.real).abs() < 1e-10);
    assert!(
        (-z.im - eps.loss).abs() < 1e-10,
        "ε'' sign convention: ε = ε' − jε''"
    );
}
