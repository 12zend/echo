//! Model tests for T-0345 (droplets, spray, imbibition, Stokes, coffee ring,
//! impact and suspension).

use std::f64::consts::PI;

use echo_fluid::drops_and_spray as ds;

fn rel(actual: f64, expected: f64, tol: f64) -> bool {
    (actual - expected).abs() <= tol * expected.abs().max(1e-300)
}

#[test]
fn breakup_and_coalescence_checks() {
    let we = ds::weber_number(1.204, 30.0, 0.002, 0.0728).unwrap();
    assert!(we > 12.0);
    let we2 = ds::weber_number(1.204, 60.0, 0.002, 0.0728).unwrap();
    assert!(rel(we2 / we, 4.0, 1e-12));
    let oh = ds::ohnesorge_number(0.001002, 998.0, 0.0728, 0.002).unwrap();
    let oh4 = ds::ohnesorge_number(0.001002, 998.0, 0.0728, 0.0005).unwrap();
    assert!(rel(oh4 / oh, 2.0, 1e-12));
    let eps0 = 8.854_187_812_8e-12;
    let qr = ds::rayleigh_charge_limit(0.0728, 0.001, eps0).unwrap();
    assert!(rel(qr, 6.38e-10, 2e-3), "qr={qr}");
    assert!(ds::droplet_breaks_up(we, 12.0).unwrap());

    let r = ds::coalesced_radius(0.001, 0.001).unwrap();
    assert!(rel(r / 0.001, 2.0_f64.cbrt(), 1e-14));
    let h = ds::film_drainage_height(2e-7, 1e-6, 0.001002, 0.0006, 0.01).unwrap();
    let rate = 1e-6 / (6.0 * PI * 0.001002 * 0.0006 * 0.0006);
    assert!(rel(h, 2e-7 * (-rate * 0.01).exp(), 1e-14));
    assert!(rel(
        ds::film_drainage_height(2e-7, 0.0, 0.001, 0.001, 1.0).unwrap(),
        2e-7,
        1e-14
    ));
    let r1 = ds::inertial_neck_radius(0.0728, 998.0, 0.001, 1e-4, 1.0).unwrap();
    let r4 = ds::inertial_neck_radius(0.0728, 998.0, 0.001, 4e-4, 1.0).unwrap();
    assert!(rel(r4 / r1, 2.0, 1e-12));
    let v1 = ds::viscous_neck_radius(0.0728, 0.001, 1e-4, 1.0).unwrap();
    let v2 = ds::viscous_neck_radius(0.0728, 0.001, 2e-4, 1.0).unwrap();
    assert!(rel(v2 / v1, 2.0, 1e-12));
}

#[test]
fn spray_distribution_and_drag_checks() {
    let x = 5e-5;
    let q = 2.0;
    assert!(rel(
        ds::sauter_mean_diameter(x, q).unwrap() / x,
        1.3293,
        2e-4
    ));
    assert!(rel(
        ds::rosin_rammler_median(x, q).unwrap() / x,
        0.8326,
        2e-4
    ));
    assert!(rel(
        ds::sauter_mean_diameter(x, 3.0).unwrap() / x,
        1.1077,
        2e-4
    ));
    assert!(rel(
        ds::sauter_mean_diameter(x, 4.0).unwrap() / x,
        1.0371,
        2e-4
    ));
    assert!(rel(ds::schiller_naumann_cd(1.0).unwrap(), 27.6, 1e-12));
    assert!(rel(ds::schiller_naumann_cd(100.0).unwrap(), 1.09, 5e-3));
    assert!(ds::schiller_naumann_cd(900.0).is_err());
    let integral: f64 = (1..=2000)
        .map(|i| {
            let d = 5.0 * x * (i as f64 - 0.5) / 2000.0;
            ds::rosin_rammler_pdf(d, x, q).unwrap() * (5.0 * x / 2000.0)
        })
        .sum();
    assert!(rel(integral, 1.0, 1e-5), "integral={integral}");
}

#[test]
fn imbibition_and_stokes_card_checks() {
    let l = ds::washburn_distance(0.0728, 0.001002, 1e-5, 0.0, 1.0, 1.0).unwrap();
    assert!(rel(l, 0.01906, 2e-3), "L={l}");
    let l_quarter_t = ds::washburn_distance(0.0728, 0.001002, 1e-5, 0.0, 0.25, 1.0).unwrap();
    assert!(rel(l / l_quarter_t, 2.0, 1e-12));
    let l90 = ds::washburn_distance(0.0728, 0.001002, 1e-5, PI / 2.0, 1.0, 1.0).unwrap();
    assert_eq!(l90, 0.0);
    let lnw = ds::washburn_distance(0.0728, 0.001002, 1e-5, 2.0, 1.0, 1.0).unwrap();
    assert_eq!(lnw, 0.0);
    let rate = ds::green_ampt_rate(1e-5, 0.1, 0.3, 0.01).unwrap();
    assert!(rel(rate, 1e-5 * (1.0 + 0.1 * 0.3 / 0.01), 1e-12));

    let f = ds::stokes_drag(0.001002, 1e-6, 1e-3, 1.0).unwrap();
    assert!(rel(f, 1.889e-11, 1e-3), "F={f}");
    let v = ds::stokes_terminal_velocity(1000.0, 9.80665, 1e-6, 0.001002, 1.0).unwrap();
    assert!(rel(v, 2.17e-6, 5e-3), "v={v}");
    let o = ds::oseen_drag_factor(0.1).unwrap();
    assert!(rel(o, 1.0375, 1e-12));
}

#[test]
fn coffee_ring_evaporation_and_flow_sign() {
    let r = 0.003;
    let j0 = 1e-7;
    let lam = 0.5;
    let total = ds::total_evaporation(j0, r, lam).unwrap();
    assert!(rel(total, PI * r * r * j0 / (1.0 - lam), 1e-14));
    let v = ds::surface_radial_velocity(j0, r, 0.5 * r, 1.0 - 0.25, lam).unwrap();
    assert!(v > 0.0, "v={v}");
    let v0 = ds::surface_radial_velocity(j0, r, 0.5 * r, 0.75, -1.0).unwrap();
    assert!(v0.abs() < 1e-15, "v0={v0}");
    let j = ds::evaporation_flux(j0, r, 0.5 * r, lam).unwrap();
    assert!(rel(j, j0 * 0.75_f64.powf(-lam), 1e-14));
    assert!(ds::total_evaporation(j0, r, 1.0).is_err());
}

#[test]
fn impact_and_suspension_card_checks() {
    let d = 0.002;
    let v = 1.0;
    let theta = PI / 2.0;
    let we = ds::impact_weber(998.0, v, d, 0.0728).unwrap();
    let re = ds::impact_reynolds(998.0, v, d, 0.001).unwrap();
    let oh = ds::impact_oh(0.001, 998.0, 0.0728, d).unwrap();
    let k = ds::splash_parameter(oh, re).unwrap();
    assert!(rel(we, 27.0, 3e-2));
    assert!(rel(re, 2000.0, 1e-2));
    assert!(rel(oh, 2.6e-3, 2e-2));
    assert!(rel(k, 35.0, 5e-2));
    assert!((oh - we.sqrt() / re).abs() < 1e-12);
    let beta = ds::max_spread_ratio(we, re, theta).unwrap();
    assert!(rel(beta, 2.7, 3e-2), "beta={beta}");
    assert!(ds::max_spread_ratio(0.5, re, theta).is_err());

    const KB: f64 = 1.380_649e-23;
    let a = 5e-7;
    let dcoef = ds::suspension_diffusivity(KB, 293.15, 0.001, a, 1.0).unwrap();
    assert!(rel(dcoef, 4.294e-13, 1e-3), "D={dcoef}");
    let dm = 50.0 * (4.0 / 3.0) * PI * a.powi(3);
    let h = ds::perrin_height(KB, 293.15, dm, 9.80665, 1.0).unwrap();
    assert!(rel(h, 1.5765e-5, 2e-3), "H={h}");
    let pe = ds::suspension_peclet(KB, 293.15, dm, 9.80665, a).unwrap();
    assert!(rel(a / h, pe, 1e-10));
    let mu_e = ds::suspension_viscosity_einstein(0.001, 0.01, 2.5).unwrap();
    let mu_b = ds::suspension_viscosity_batchelor(0.001, 0.01, 2.5, 6.2).unwrap();
    assert!(rel((mu_b - mu_e) / 0.001, 6.2 * 0.0001, 1e-12));
}
