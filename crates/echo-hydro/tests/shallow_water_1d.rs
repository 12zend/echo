//! One-dimensional shallow-water tests (T-0238): exact Riemann/dam-break solutions,
//! well-balanced lake at rest, wet/dry mass conservation, parabolic-bowl seiche,
//! hydraulic jump and open-channel relations, tsunami speed and Green's law, and
//! convergence order.
//!
//! Constants not taken from the API are written here with their status:
//! g = 9.81 m s^-2 is used where the acceptance cards quote g = 9.81 (or 9.80665
//! where the standard gravity is quoted); Manning n = 0.03 s m^-1/3 is the card's
//! test value. Literature attributions (Chow 1959, Thacker 1981, Carrier & Greenspan
//! 1958, Audusse et al. 2004) are unverified against the original texts.

use echo_core::units::{Acceleration, Frequency, Length, Time, Velocity};
use echo_hydro::shallow_water::channel::{
    conjugate_depth, critical_depth, gvf_profile_wide_rk4, gvf_slope_wide, hydraulic_jump,
    hydraulic_jump_energy_loss, manning_velocity_wide, momentum_function, normal_depth_rectangular,
    normal_depth_wide, specific_energy,
};
use echo_hydro::shallow_water::riemann::{RiemannState, exact_riemann_sample};
use echo_hydro::shallow_water::solver::ShallowWater2D;
use echo_hydro::shallow_water::tsunami::{
    carrier_greenspan_linear_eta, carrier_greenspan_linear_velocity, dispersion_phase_speed_error,
    green_law_amplitude, wave_speed,
};
use echo_hydro::shallow_water::{
    Boundaries, BoundaryCondition, Grid, ManningRoughness, ShallowWaterConfig, SpatialOrder,
    UnitDischarge,
};

const G: f64 = 9.81;

fn gravity() -> Acceleration<f64> {
    Acceleration::new(G)
}

fn rel_err(a: f64, b: f64) -> f64 {
    if b == 0.0 {
        a.abs()
    } else {
        ((a - b) / b).abs()
    }
}

fn one_d_grid(n: usize, length: f64) -> Grid {
    Grid::new(
        n,
        1,
        Length::new(length / n as f64),
        Length::new(length / n as f64),
    )
    .unwrap()
}

#[test]
fn exact_riemann_dam_break_wet_and_dry_matches_analytic_symmetries() {
    let g = gravity();
    // Wet-bed dam break: at xi=0 (the initial discontinuity) the star state sits
    // between the two waves; symmetry is broken (h_L != h_R, u_L != u_R).
    let left = RiemannState::new(Length::new(1.0), Velocity::new(0.0));
    let right = RiemannState::new(Length::new(0.2), Velocity::new(0.0));
    let (h_star, u_star) = exact_riemann_sample(left, right, g, 0.0);
    // Independent check: Riemann invariants / Rankine-Hugoniot in the star region.
    assert!(h_star.value() > 0.2 && h_star.value() < 1.0);
    assert!(u_star.value() > 0.0);
    // Left rarefaction invariant u + 2c = 2 c_L.
    let c_l = (G * 1.0f64).sqrt();
    let c_star = (G * h_star.value()).sqrt();
    assert!(rel_err(u_star.value() + 2.0 * c_star, 2.0 * c_l) < 1.0e-11);
    // Right shock Rankine-Hugoniot: u_star = (h_star - h_R) sqrt(g(h_star+h_R)/(2 h_star h_R)).
    let jump =
        (h_star.value() - 0.2) * (0.5 * G * (h_star.value() + 0.2) / (h_star.value() * 0.2)).sqrt();
    assert!(rel_err(u_star.value(), jump) < 1.0e-11);

    // Far left and far right recover the initial states.
    let (hl, ul) = exact_riemann_sample(left, right, g, -100.0);
    let (hr, ur) = exact_riemann_sample(left, right, g, 100.0);
    assert_eq!((hl.value(), ul.value()), (1.0, 0.0));
    assert_eq!((hr.value(), ur.value()), (0.2, 0.0));

    // Dry-bed dam break: rarefaction into vacuum, front at u_L + 2 c_L.
    let dry = RiemannState::new(Length::new(0.0), Velocity::new(0.0));
    let wet = RiemannState::new(Length::new(1.0), Velocity::new(0.0));
    let c = (G * 1.0f64).sqrt();
    let front = 2.0 * c;
    let (h_front, _) = exact_riemann_sample(wet, dry, g, front * 1.0001);
    assert_eq!(h_front.value(), 0.0);
    let (h_mid, u_mid) = exact_riemann_sample(wet, dry, g, c);
    // xi = c: h = (1/(9g))(2c - xi)^2 = c^2/(9g) = h_L/9; u = (2/3)(c + xi) = 4c/3.
    assert!(rel_err(h_mid.value(), 1.0 / 9.0) < 1.0e-12);
    assert!(rel_err(u_mid.value(), 4.0 * c / 3.0) < 1.0e-12);
    // Left dry, right wet is the mirror image.
    let (h_mirror, u_mirror) = exact_riemann_sample(dry, wet, g, -c);
    assert!(rel_err(h_mirror.value(), 1.0 / 9.0) < 1.0e-12);
    assert!(rel_err(u_mirror.value(), -4.0 * c / 3.0) < 1.0e-12);

    // Vacuum gap between two diverging wet streams (u_R - u_L > 2(c_L + c_R)).
    let div_l = RiemannState::new(Length::new(1.0), Velocity::new(-8.0));
    let div_r = RiemannState::new(Length::new(1.0), Velocity::new(8.0));
    let (h_vac, _) = exact_riemann_sample(div_l, div_r, g, 0.0);
    assert_eq!(h_vac.value(), 0.0);
}

#[test]
fn dam_break_wet_and_dry_converge_to_exact_and_conserve_mass() {
    for &(h_r, label) in &[(0.1, "wet"), (0.0, "dry")] {
        let length = 3.0;
        let dam_x = 1.4;
        let t_end = 0.18;
        let h_l = 1.0;
        let config = |order| {
            let mut c = ShallowWaterConfig::new(gravity());
            c.order = order;
            c.cfl = 0.35;
            c
        };
        let mut errors = Vec::new();
        for &nx in &[60usize, 120, 240] {
            let grid = one_d_grid(nx, length);
            let bed = vec![Length::new(0.0); nx];
            let depth: Vec<Length<f64>> = (0..nx)
                .map(|i| {
                    let x = grid.centre_x(i).value();
                    Length::new(if x < dam_x { h_l } else { h_r })
                })
                .collect();
            let mut state = ShallowWater2D::new(grid, &bed, config(SpatialOrder::First)).unwrap();
            state.set_depth(&depth).unwrap();
            let mass0 = state.total_mass().value();
            state.advance(Time::new(t_end)).unwrap();
            assert!(
                state.min_depth().value() >= 0.0,
                "{label}: negative depth {} at nx={nx}",
                state.min_depth().value()
            );
            let mass1 = state.total_mass().value();
            assert!(
                rel_err(mass1, mass0) < 1.0e-12,
                "{label}: mass {mass1} vs {mass0} at nx={nx}"
            );
            let mut l1 = 0.0;
            let dx = length / nx as f64;
            for i in 0..nx {
                let x = grid.centre_x(i).value();
                let xi = (x - dam_x) / t_end;
                let (exact, _) = exact_riemann_sample(
                    RiemannState::new(Length::new(h_l), Velocity::new(0.0)),
                    RiemannState::new(Length::new(h_r), Velocity::new(0.0)),
                    gravity(),
                    xi,
                );
                l1 += (state.depth_at(i, 0).value() - exact.value()).abs() * dx;
            }
            errors.push(l1);
        }
        let order1 = (errors[0] / errors[1]).log2();
        let order2 = (errors[1] / errors[2]).log2();
        assert!(
            errors[2] < errors[0],
            "{label}: L1 error did not decrease: {errors:?}"
        );
        assert!(
            order1 > 0.45 && order2 > 0.45,
            "{label}: first-order dam-break L1 order too low ({order1:.3}, {order2:.3}) errors={errors:?}"
        );
    }
}

#[test]
fn lake_at_rest_over_bumpy_bathymetry_with_dry_parts() {
    let nx = 160;
    let length = 4.0;
    let level = 1.0;
    let bed_fn = |x: f64| -> f64 {
        // Non-symmetric hills and a depression; part of the bed rises above the lake
        // level so islands/shorelines are dry.
        0.55 + 0.35 * (1.7 * x).sin()
            + 0.25 * (0.9 * x + 0.4).cos()
            + 0.35 * ((x - 1.3) * 2.2).exp() * if x > 1.0 { 1.0 } else { 0.0 }
    };
    for &order in &[SpatialOrder::First, SpatialOrder::Second] {
        let mut config = ShallowWaterConfig::new(gravity());
        config.order = order;
        let grid = one_d_grid(nx, length);
        let bed: Vec<Length<f64>> = (0..nx)
            .map(|i| Length::new(bed_fn(grid.centre_x(i).value())))
            .collect();
        let depth: Vec<Length<f64>> = bed
            .iter()
            .map(|b| Length::new((level - b.value()).max(0.0)))
            .collect();
        let mut state = ShallowWater2D::new(grid, &bed, config).unwrap();
        state.set_depth(&depth).unwrap();
        let initial = state.depths();
        assert!(
            initial.iter().any(|h| h.value() == 0.0),
            "test needs dry cells"
        );
        for _ in 0..40 {
            let dt = state.max_stable_dt().value() * 0.9;
            state.step(Time::new(dt)).unwrap();
        }
        let mut max_dh: f64 = 0.0;
        let mut max_vel: f64 = 0.0;
        for (i, h_initial) in initial.iter().enumerate() {
            max_dh = max_dh.max((state.depth_at(i, 0).value() - h_initial.value()).abs());
            let (u, v) = state.velocity_at(i, 0);
            max_vel = max_vel.max(u.value().abs()).max(v.value().abs());
        }
        assert!(
            max_dh < 1.0e-12,
            "{order:?}: lake moved, max |dh| = {max_dh:e}"
        );
        assert!(max_vel < 1.0e-12, "{order:?}: lake velocity = {max_vel:e}");
    }
}

struct BowlExact {
    omega: f64,
    c: f64,
    a0: f64,
    b0: f64,
    u0: f64,
}

impl BowlExact {
    fn new(g: f64, omega: f64, a0: f64, b0: f64, u0: f64) -> Self {
        Self {
            omega,
            c: omega * omega / (2.0 * g),
            a0,
            b0,
            u0,
        }
    }
    fn state(&self, t: f64) -> (f64, f64, f64) {
        let (w, g) = (self.omega, G);
        let (a0, b0, u0) = (self.a0, self.b0, self.u0);
        let cos = (w * t).cos();
        let sin = (w * t).sin();
        let b = b0 * cos + (w * u0 / g) * sin;
        let u = u0 * cos - (g * b0 / w) * sin;
        let sin2 = (2.0 * w * t).sin();
        let cos2 = (2.0 * w * t).cos();
        let integral = u0 * b0 * sin2 / (2.0 * w)
            + (w * u0 * u0 / g - g * b0 * b0 / w) * (1.0 - cos2) / (4.0 * w);
        (a0 - integral, b, u)
    }
    fn depth(&self, x: f64, t: f64) -> f64 {
        let (a, b, _) = self.state(t);
        (a + b * x - self.c * x * x).max(0.0)
    }
}

#[test]
fn parabolic_bowl_seiche_matches_thacker_exact_solution() {
    // Exact solution of the nonlinear shallow-water equations in a parabolic bowl with
    // a planar free surface and uniform velocity. The ansatz
    // h = A(t) + B(t) x - c x^2, u = U(t), b = c x^2 gives A' = -U B,
    // B' = 2 c U, U' = -g B, with frequency omega = sqrt(2 c g). This is the
    // non-rotating planar-bowl member of Thacker's (1981) exact solutions (citation
    // unverified against the original text); the derivation is checked here by
    // substituting the analytic h,u into the PDE residuals independently.
    let g = G;
    let exact = BowlExact::new(g, 1.0, 0.12, 0.03, 0.05);
    let t_check = 0.73;
    let (a, b, u) = exact.state(t_check);
    let eps = 1.0e-6;
    let dt = 1.0e-6;
    let x = 0.37;
    let h = |x: f64, t: f64| exact.depth(x, t);
    let h_t = (h(x, t_check + dt) - h(x, t_check - dt)) / (2.0 * dt);
    let h_x = (h(x + eps, t_check) - h(x - eps, t_check)) / (2.0 * eps);
    // Continuity: h_t + (h u)_x = 0 (u is spatially uniform).
    assert!(rel_err(h_t + u * h_x, 0.0) < 1.0e-5, "continuity residual");
    // Momentum: u_t + g eta_x = 0 with eta_x = B(t).
    let u_t = (exact.state(t_check + dt).2 - exact.state(t_check - dt).2) / (2.0 * dt);
    assert!(rel_err(u_t + g * b, 0.0) < 1.0e-4, "momentum residual");
    let _ = a;

    let length = 4.0;
    let mut errors = Vec::new();
    for &nx in &[64usize, 128, 256] {
        let config_builder = || {
            let mut c = ShallowWaterConfig::new(gravity());
            c.order = SpatialOrder::Second;
            c.cfl = 0.35;
            c.dry_threshold = Length::new(1.0e-10);
            c
        };
        let grid = one_d_grid(nx, length);
        let bed: Vec<Length<f64>> = (0..nx)
            .map(|i| {
                let x = grid.centre_x(i).value() - 2.0;
                Length::new(exact.c * x * x)
            })
            .collect();
        let depth: Vec<Length<f64>> = (0..nx)
            .map(|i| {
                let x = grid.centre_x(i).value() - 2.0;
                Length::new(exact.depth(x, 0.0))
            })
            .collect();
        let vel: Vec<Velocity<f64>> = (0..nx)
            .map(|i| {
                let x = grid.centre_x(i).value() - 2.0;
                let u0 = if exact.depth(x, 0.0) > 0.0 {
                    exact.u0
                } else {
                    0.0
                };
                Velocity::new(u0)
            })
            .collect();
        let mut state = ShallowWater2D::new(grid, &bed, config_builder()).unwrap();
        state
            .set_fields(&depth, &vel, &vec![Velocity::new(0.0); nx])
            .unwrap();
        let mass0 = state.total_mass().value();
        let t_end = 0.7;
        state.advance(Time::new(t_end)).unwrap();
        assert!(
            state.min_depth().value() >= 0.0,
            "negative depth at nx={nx}"
        );
        assert!(
            rel_err(state.total_mass().value(), mass0) < 1.0e-12,
            "mass not conserved at nx={nx}"
        );
        let dx = length / nx as f64;
        let mut l1 = 0.0;
        for i in 0..nx {
            let x = grid.centre_x(i).value() - 2.0;
            let ex = exact.depth(x, t_end);
            l1 += (state.depth_at(i, 0).value() - ex).abs() * dx;
        }
        errors.push(l1);
    }
    let order = (errors[1] / errors[2]).log2();
    assert!(
        errors[2] < errors[0] * 0.4,
        "parabolic bowl error did not converge: {errors:?}"
    );
    assert!(
        order > 0.7,
        "parabolic bowl convergence order too low: {order:.3} errors={errors:?}"
    );
    // Non-degenerate check: the analytic solution really moves.
    assert!((exact.depth(0.0, 0.7) - exact.depth(0.0, 0.0)).abs() > 1.0e-3);
}

#[test]
fn hydraulic_jump_belanger_momentum_and_energy() {
    let g = gravity();
    let y1 = 0.1;
    let fr1 = 3.0;
    let y2 = conjugate_depth(Length::new(y1), fr1).unwrap();
    assert!(rel_err(y2.value(), 0.37720) < 2.0e-4, "y2={}", y2.value());

    // Card check: q = Fr * sqrt(g) y1^(3/2); momentum function equal on both sides.
    let q = fr1 * G.sqrt() * y1.powf(1.5);
    let qty = UnitDischarge::new(q);
    let m1 = momentum_function(Length::new(y1), qty, g).unwrap();
    let m2 = momentum_function(y2, qty, g).unwrap();
    assert!(rel_err(m2.value(), m1.value()) < 1.0e-12);

    // Energy loss equals E1 - E2 and the closed-form (y2-y1)^3/(4 y1 y2).
    let e1 = specific_energy(Length::new(y1), qty, g).unwrap();
    let e2 = specific_energy(y2, qty, g).unwrap();
    let loss_formula = hydraulic_jump_energy_loss(Length::new(y1), y2).unwrap();
    assert!(
        rel_err(loss_formula.value(), 0.1412) < 1.5e-3,
        "loss={}",
        loss_formula.value()
    );
    assert!(rel_err(e1.value() - e2.value(), loss_formula.value()) < 1.0e-12);

    // Limits: Fr=1 gives no jump; large Fr has y2/y1 ~ sqrt(2) Fr.
    assert!((conjugate_depth(Length::new(y1), 1.0).unwrap().value() - y1).abs() < 1.0e-14);
    assert!(conjugate_depth(Length::new(y1), 0.9).is_err());
    let big = 1.0e8;
    let ratio = conjugate_depth(Length::new(1.0), big).unwrap().value();
    assert!(rel_err(ratio / big, 2.0f64.sqrt()) < 1.0e-7);

    // Independent numerical solution of M(y) = M(y1) by bisection on (y1, 10 y1).
    let target = m1.value();
    let mut lo = y1;
    let mut hi = 10.0 * y1;
    let mfun = |y: f64| q * q / (G * y) + 0.5 * y * y;
    assert!(mfun(hi) > target);
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if mfun(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let y2_numeric = 0.5 * (lo + hi);
    assert!(
        rel_err(y2_numeric, y2.value()) < 1.0e-10,
        "numeric conjugate depth mismatch"
    );

    let jump = hydraulic_jump(Length::new(y1), Velocity::new(fr1 * (G * y1).sqrt()), g).unwrap();
    assert!(rel_err(jump.downstream_depth.value(), y2.value()) < 1.0e-14);
    assert!(jump.downstream_froude < 1.0);
    assert!(
        rel_err(
            jump.energy_loss.value(),
            hydraulic_jump_energy_loss(Length::new(y1), jump.downstream_depth)
                .unwrap()
                .value()
        ) < 1.0e-14
    );
}

#[test]
fn manning_critical_depth_and_gradually_varied_flow() {
    let g = gravity();
    let n = ManningRoughness::new(0.03);
    // Card check: wide channel R_h ~ y = 1 m, S = 1e-3, n = 0.03 -> V = 1.054 m/s.
    let v = manning_velocity_wide(Length::new(1.0), 1.0e-3, n).unwrap();
    assert!(rel_err(v.value(), 1.0541) < 1.0e-3, "V={}", v.value());

    // Normal depth and Manning velocity are consistent; q = (1/n) y^(5/3) sqrt(S).
    let q = UnitDischarge::new(1.0);
    let yn = normal_depth_wide(q, 2.0e-3, n).unwrap();
    let vn = manning_velocity_wide(yn, 2.0e-3, n).unwrap();
    assert!(rel_err(yn.value() * vn.value(), 1.0) < 1.0e-12);

    // Rectangular finite width differs from the wide-channel value and reduces to it
    // for a very wide channel.
    let v_rect = echo_hydro::shallow_water::channel::manning_velocity_rectangular(
        Length::new(1.0),
        Length::new(1.0),
        1.0e-3,
        n,
    )
    .unwrap();
    assert!(v_rect.value() < v.value());
    let v_wide = echo_hydro::shallow_water::channel::manning_velocity_rectangular(
        Length::new(1.0),
        Length::new(1.0e5),
        1.0e-3,
        n,
    )
    .unwrap();
    assert!(rel_err(v_wide.value(), v.value()) < 1.0e-4);
    let yn_rect = normal_depth_rectangular(q, Length::new(2.0), 2.0e-3, n).unwrap();
    let vn_rect = echo_hydro::shallow_water::channel::manning_velocity_rectangular(
        yn_rect,
        Length::new(2.0),
        2.0e-3,
        n,
    )
    .unwrap();
    assert!(rel_err(yn_rect.value() * vn_rect.value(), 1.0) < 1.0e-12);

    // Critical depth card check: q = 1 -> y_c = (1/g)^(1/3) ~ 0.4672 m.
    let yc = critical_depth(q, g).unwrap();
    assert!(rel_err(yc.value(), 0.4672) < 2.0e-4, "yc={}", yc.value());

    // GVF: zero slope at normal depth; singular at critical depth; both subcritical
    // and supercritical sides.
    assert!(
        gvf_slope_wide(yn, q, g, 2.0e-3, n).unwrap().abs() < 1.0e-12,
        "dy/dx at normal depth"
    );
    let yc_q = critical_depth(q, g).unwrap();
    assert!(gvf_slope_wide(yc_q, q, g, 2.0e-3, n).is_err());
    // Slope changes sign across the normal depth for a mild slope (M1/M2 profiles).
    let mild_bed = 2.0e-3;
    let above = gvf_slope_wide(Length::new(yn.value() * 1.5), q, g, mild_bed, n).unwrap();
    let below = gvf_slope_wide(Length::new(yn.value() * 0.9), q, g, mild_bed, n).unwrap();
    assert!(above > 0.0 && below < 0.0, "above={above}, below={below}");

    // Compare RK4 integration of dy/dx with an independent Simpson quadrature of
    // dx/dy = 1 / (dy/dx) between two depths (different method, same analytic ODE).
    let y_start = yn.value() * 1.4;
    let delta_x = 50.0;
    let y_end = gvf_profile_wide_rk4(
        Length::new(y_start),
        q,
        g,
        mild_bed,
        n,
        Length::new(delta_x),
        400,
    )
    .unwrap()
    .value();
    let integrate_dx = |y_end_candidate: f64, panels: usize| -> f64 {
        let a = y_start;
        let b = y_end_candidate;
        let hstep = (b - a) / panels as f64;
        let f =
            |y: f64| -> f64 { 1.0 / gvf_slope_wide(Length::new(y), q, g, mild_bed, n).unwrap() };
        let mut s = f(a) + f(b);
        for k in 1..panels {
            let y = a + k as f64 * hstep;
            s += if k % 2 == 0 { 2.0 } else { 4.0 } * f(y);
        }
        s * hstep / 3.0
    };
    // delta_x equals the integral from y_start to y_end of dx/dy = 1/(dy/dx); on a
    // mild slope the M1 profile deepens downstream (y_end > y_start).
    let mut a = y_start;
    let mut b = yn.value() * 2.0;
    while integrate_dx(b, 2000) < delta_x {
        b *= 1.5;
    }
    for _ in 0..80 {
        let mid = 0.5 * (a + b);
        let val = integrate_dx(mid, 2000);
        if val < delta_x {
            a = mid;
        } else {
            b = mid;
        }
    }
    let y_end_quad = 0.5 * (a + b);
    assert!(
        rel_err(y_end, y_end_quad) < 1.0e-4,
        "y_end={y_end}, quad={y_end_quad}"
    );
}

#[test]
fn tsunami_speed_green_law_and_dispersion_estimate() {
    let g = Acceleration::new(9.80665);
    let c = wave_speed(Length::new(4000.0), g).unwrap();
    assert!(rel_err(c.value(), 198.06) < 1.0e-3, "c={}", c.value());
    let c_wrong = wave_speed(Length::new(1.0), g).unwrap();
    assert!(rel_err(c_wrong.value(), 9.80665f64.sqrt()) < 1.0e-12);

    let a = green_law_amplitude(Length::new(1.0), Length::new(4.0), Length::new(1.0)).unwrap();
    assert!(rel_err(a.value(), 2.0f64.sqrt()) < 1.0e-12);
    assert!(green_law_amplitude(Length::new(1.0), Length::new(0.0), Length::new(1.0)).is_err());

    // Dispersion error of the nondispersive approximation scales as (kh)^2/6.
    let h = 10.0;
    let lambda = 1000.0;
    let kh = 2.0 * std::f64::consts::PI * h / lambda;
    let err = dispersion_phase_speed_error(Length::new(h), Length::new(lambda)).unwrap();
    assert!(rel_err(err, kh * kh / 6.0) < 5.0e-3, "err={err}");
}

#[test]
fn smooth_periodic_wave_shows_second_order_convergence() {
    let h0 = 1.0;
    let amplitude = 1.0e-4;
    let length = 1.0;
    let k = 2.0 * std::f64::consts::PI / length;
    let omega = (G * h0).sqrt() * k;
    let t_end = 0.05;
    let errors: Vec<f64> = [32usize, 64, 128, 256]
        .iter()
        .map(|&nx| {
            let mut config = ShallowWaterConfig::new(gravity());
            config.order = SpatialOrder::Second;
            config.cfl = 0.3;
            config.boundaries = Boundaries::periodic();
            let grid = one_d_grid(nx, length);
            let bed = vec![Length::new(0.0); nx];
            let depth: Vec<Length<f64>> = (0..nx)
                .map(|i| {
                    let x = grid.centre_x(i).value();
                    Length::new(h0 + amplitude * (k * x).cos())
                })
                .collect();
            let mut state = ShallowWater2D::new(grid, &bed, config).unwrap();
            state.set_depth(&depth).unwrap();
            let dx = length / nx as f64;
            let dt = state.max_stable_dt().value() * 0.8;
            let nsteps = (t_end / dt).ceil() as usize;
            for _ in 0..nsteps {
                state.step(Time::new(t_end / nsteps as f64)).unwrap();
            }
            let mut l1 = 0.0;
            for i in 0..nx {
                let x = grid.centre_x(i).value();
                let exact = h0 + amplitude * (k * x).cos() * (omega * t_end).cos();
                l1 += (state.depth_at(i, 0).value() - exact).abs() * dx;
            }
            l1
        })
        .collect();
    let orders: Vec<f64> = errors.windows(2).map(|w| (w[0] / w[1]).log2()).collect();
    assert!(
        orders.iter().all(|&o| o > 1.75),
        "second-order convergence not observed: errors={errors:?}, orders={orders:?}"
    );
    assert!(
        errors[3] < errors[0] * 0.03,
        "errors did not shrink: {errors:?}"
    );
}

#[test]
fn carrier_greenspan_linear_standing_wave_and_runup_on_plane_beach() {
    // Linear Carrier-Greenspan standing wave on a plane beach (bed = beta x, sea at
    // x < 0, still shoreline at x = 0). Small amplitude compared with the depth keeps
    // the nonlinear solver in the linear regime; the exact shoreline elevation is
    // eta(0,t) = eta_max sin(omega t - psi), with horizontal excursion eta_max / beta.
    let beta = 0.02; // gentle beach
    let omega = 0.1 * std::f64::consts::PI; // period 20 s, quarter period 5 s
    let eta_max = 0.01; // small compared with the offshore depth (>= 0.5 m)
    let phase = 0.0;
    let x_min = -45.0;
    let x_max = 1.5;
    let nx = 465;
    let length = x_max - x_min;
    let dx = length / nx as f64;
    let grid = one_d_grid(nx, length);
    let mut config = ShallowWaterConfig::new(gravity());
    config.order = SpatialOrder::Second;
    config.cfl = 0.35;
    config.dry_threshold = Length::new(1.0e-10);
    config.boundaries = Boundaries {
        west: BoundaryCondition::Transmissive,
        east: BoundaryCondition::Closed,
        south: BoundaryCondition::Closed,
        north: BoundaryCondition::Closed,
    };
    let mut bed = Vec::with_capacity(nx);
    let mut depth = Vec::with_capacity(nx);
    let mut vel = Vec::with_capacity(nx);
    for i in 0..nx {
        let x = grid.centre_x(i).value() + x_min;
        let b = beta * x;
        bed.push(Length::new(b));
        let h_still = (-b).max(0.0);
        let eta = carrier_greenspan_linear_eta(
            Length::new(eta_max),
            Length::new(x.min(0.0)),
            Time::new(0.0),
            gravity(),
            beta,
            Frequency::new(omega),
            phase,
        )
        .unwrap()
        .value();
        let h = (h_still + eta).max(0.0);
        depth.push(Length::new(h));
        let u = if x < -1.0e-9 && h_still > 0.0 {
            carrier_greenspan_linear_velocity(
                Length::new(eta_max),
                Length::new(x),
                Time::new(0.0),
                gravity(),
                beta,
                Frequency::new(omega),
                phase,
            )
            .unwrap()
            .value()
        } else {
            0.0
        };
        vel.push(Velocity::new(u));
    }
    let mut state = ShallowWater2D::new(grid, &bed, config).unwrap();
    state
        .set_fields(&depth, &vel, &vec![Velocity::new(0.0); nx])
        .unwrap();

    // Fixed interior probe (depth 0.3 m) compares with the exact linear solution.
    let probe_x = -15.0;
    let probe_i = ((probe_x - x_min) / dx - 0.5).round() as usize;
    let probe_x_actual = grid.centre_x(probe_i).value() + x_min;
    let t_end = 5.0; // quarter period: shoreline elevation reaches +eta_max
    let steps = 400;
    let mut max_shore_eta: f64 = 0.0;
    let mut max_x_wet: f64 = -1.0;
    let mut max_probe_err: f64 = 0.0;
    for s in 1..=steps {
        let t = t_end * s as f64 / steps as f64;
        state.advance(Time::new(t_end / steps as f64)).unwrap();
        let probe_surface = state.surface_at(probe_i, 0).value();
        let analytic_eta = carrier_greenspan_linear_eta(
            Length::new(eta_max),
            Length::new(probe_x_actual),
            Time::new(t),
            gravity(),
            beta,
            Frequency::new(omega),
            phase,
        )
        .unwrap()
        .value();
        max_probe_err = max_probe_err.max((probe_surface - analytic_eta).abs());

        let mut max_x = -1.0;
        let mut eta_shore = 0.0;
        for i in 0..nx {
            let h = state.depth_at(i, 0).value();
            if h > 0.0 {
                let x = grid.centre_x(i).value() + x_min;
                if x > max_x {
                    max_x = x;
                    eta_shore = state.surface_at(i, 0).value();
                }
            }
        }
        if eta_shore > max_shore_eta {
            max_shore_eta = eta_shore;
        }
        if max_x > max_x_wet {
            max_x_wet = max_x;
        }
    }
    // Runup displacement estimate from the rightmost wet cell (add half a cell for
    // the shoreline position) versus the linear eta_max / beta = 0.5 m.
    let x_shore_est = max_x_wet + 0.5 * dx;
    assert!(
        max_probe_err < 0.25 * eta_max,
        "probe error {max_probe_err:e} vs eta_max {eta_max}"
    );
    assert!(
        x_shore_est > 0.3 && x_shore_est < 0.8,
        "shoreline horizontal runup {x_shore_est} m vs exact {} m",
        eta_max / beta
    );
    assert!(
        (max_shore_eta - eta_max).abs() < 0.3 * eta_max,
        "shoreline elevation amplitude: max={max_shore_eta}, exact={eta_max}"
    );
}

#[test]
fn uniform_manning_flow_is_a_discrete_steady_state() {
    let n = ManningRoughness::new(0.03);
    let bed_slope = 2.0e-3;
    let q = UnitDischarge::new(1.0);
    let yn = normal_depth_wide(q, bed_slope, n).unwrap().value();
    let vn = manning_velocity_wide(Length::new(yn), bed_slope, n)
        .unwrap()
        .value();
    let nx = 160;
    let length = 16.0;
    let grid = one_d_grid(nx, length);
    let mut config = ShallowWaterConfig::new(gravity());
    config.order = SpatialOrder::Second;
    config.cfl = 0.3;
    config.manning = Some(n);
    config.boundaries = Boundaries {
        west: BoundaryCondition::Transmissive,
        east: BoundaryCondition::Transmissive,
        south: BoundaryCondition::Closed,
        north: BoundaryCondition::Closed,
    };
    let bed: Vec<Length<f64>> = (0..nx)
        .map(|i| Length::new(bed_slope * (length - grid.centre_x(i).value())))
        .collect();
    let depth = vec![Length::new(yn); nx];
    let u = vec![Velocity::new(vn); nx];
    let mut state = ShallowWater2D::new(grid, &bed, config).unwrap();
    state
        .set_fields(&depth, &u, &vec![Velocity::new(0.0); nx])
        .unwrap();
    for _ in 0..60 {
        let dt = state.max_stable_dt().value() * 0.6;
        state.step(Time::new(dt)).unwrap();
    }
    let mut max_err: f64 = 0.0;
    for i in 0..nx {
        let h = state.depth_at(i, 0).value();
        let (uu, _) = state.velocity_at(i, 0);
        max_err = max_err
            .max((h - yn).abs() / yn)
            .max((uu.value() - vn).abs() / vn);
    }
    assert!(
        max_err < 1.0e-9,
        "uniform Manning flow drifted: relative error {max_err:e}"
    );
}

#[test]
fn d_alembert_linear_wave_speed_matches_sqrt_gh() {
    let length = 220.0;
    let nx = 440;
    let depth_still = 4.0;
    let amplitude = 0.01;
    let x0 = 100.0;
    let sigma = 6.0;
    let t_end = 10.0;
    let c = (G * depth_still).sqrt();
    let grid = one_d_grid(nx, length);
    let mut config = ShallowWaterConfig::new(gravity());
    config.order = SpatialOrder::Second;
    config.cfl = 0.35;
    config.boundaries = Boundaries {
        west: BoundaryCondition::Transmissive,
        east: BoundaryCondition::Transmissive,
        south: BoundaryCondition::Closed,
        north: BoundaryCondition::Closed,
    };
    let bed = vec![Length::new(-depth_still); nx];
    let depth: Vec<Length<f64>> = (0..nx)
        .map(|i| {
            let x = grid.centre_x(i).value();
            let eta = amplitude * (-((x - x0) * (x - x0)) / (2.0 * sigma * sigma)).exp();
            Length::new(depth_still + eta)
        })
        .collect();
    let mut state = ShallowWater2D::new(grid, &bed, config).unwrap();
    state.set_depth(&depth).unwrap();
    state.advance(Time::new(t_end)).unwrap();
    let dx = length / nx as f64;
    let mut l1 = 0.0;
    for i in 0..nx {
        let x = grid.centre_x(i).value();
        let left = amplitude
            * 0.5
            * (-((x - x0 + c * t_end) * (x - x0 + c * t_end)) / (2.0 * sigma * sigma)).exp();
        let right = amplitude
            * 0.5
            * (-((x - x0 - c * t_end) * (x - x0 - c * t_end)) / (2.0 * sigma * sigma)).exp();
        let exact = left + right;
        l1 += (state.surface_at(i, 0).value() - exact).abs() * dx;
    }
    // Relative to amplitude * sigma sqrt(2 pi) area of one half-packet.
    assert!(
        l1 < 0.05 * amplitude * sigma * (2.0 * std::f64::consts::PI).sqrt(),
        "d'Alembert L1 error {l1:e}"
    );
}

#[test]
fn green_law_is_reproduced_by_slowly_shoaling_bathymetry() {
    let length = 240.0;
    let nx = 600;
    let dx = length / nx as f64;
    let depth0 = 1.0;
    let bed_slope = 0.0025; // depth 1.0 m at x=0 down to 0.4 m at x=240 m
    let amplitude = 0.004;
    let x0 = 30.0;
    let width = 10.0;
    let h_still = |x: f64| -> f64 { depth0 - bed_slope * x };
    let grid = one_d_grid(nx, length);
    let mut config = ShallowWaterConfig::new(gravity());
    config.order = SpatialOrder::Second;
    config.cfl = 0.35;
    config.boundaries = Boundaries {
        west: BoundaryCondition::Transmissive,
        east: BoundaryCondition::Transmissive,
        south: BoundaryCondition::Closed,
        north: BoundaryCondition::Closed,
    };
    let mut bed = Vec::with_capacity(nx);
    let mut depth = Vec::with_capacity(nx);
    let mut vel = Vec::with_capacity(nx);
    for i in 0..nx {
        let x = grid.centre_x(i).value();
        let h0 = h_still(x);
        let eta = amplitude * (-((x - x0) / width).powi(2)).exp();
        bed.push(Length::new(-h0));
        depth.push(Length::new(h0 + eta));
        // Linear right-going long wave: u = (g/c) eta = sqrt(g/h) eta.
        vel.push(Velocity::new(eta * (G / h0).sqrt()));
    }
    let mut state = ShallowWater2D::new(grid, &bed, config).unwrap();
    state
        .set_fields(&depth, &vel, &vec![Velocity::new(0.0); nx])
        .unwrap();
    let gauge_x = [100.0, 180.0];
    let gauge_i = gauge_x.map(|x| ((x / dx) - 0.5).round() as usize);
    let xg = gauge_i.map(|i| grid.centre_x(i).value());
    let mut max_eta = [0.0_f64, 0.0_f64];
    let t_end = 70.0;
    let steps = 1400;
    for s in 1..=steps {
        let _t = t_end * s as f64 / steps as f64;
        state.advance(Time::new(t_end / steps as f64)).unwrap();
        for g in 0..2 {
            let eta = state.surface_at(gauge_i[g], 0).value();
            max_eta[g] = max_eta[g].max(eta);
        }
    }
    let h1 = h_still(xg[0]);
    let h2 = h_still(xg[1]);
    let expected_ratio = (h2 / h1).powf(-0.25);
    let measured_ratio = max_eta[1] / max_eta[0];
    assert!(
        rel_err(measured_ratio, expected_ratio) < 0.04,
        "Green ratio measured {measured_ratio}, expected {expected_ratio}, gauges {max_eta:?}"
    );
    // Absolute amplification relative to the source depth h_still(x0).
    let h0_at_source = h_still(x0);
    let expected_amp2 = amplitude * (h2 / h0_at_source).powf(-0.25);
    assert!(
        rel_err(max_eta[1], expected_amp2) < 0.12,
        "Green amplitude at x={}: measured {}, expected {}",
        xg[1],
        max_eta[1],
        expected_amp2
    );
}

/// A periodic, flat, uniform film slows down by Manning friction alone: `du/dt = −K u²` with
/// `K = g n² / h^{4/3}`, so `u = u₀ / (1 + K u₀ t)`.
fn slowed_film(depth: f64, dt: f64, steps: usize) -> (f64, f64) {
    let (n, u0) = (0.03, 1.5);
    let mut config = ShallowWaterConfig::new(gravity());
    config.manning = Some(ManningRoughness::new(n));
    config.boundaries = Boundaries {
        west: BoundaryCondition::Periodic,
        east: BoundaryCondition::Periodic,
        south: BoundaryCondition::Closed,
        north: BoundaryCondition::Closed,
    };
    let cells = 8;
    let mut state =
        ShallowWater2D::new(one_d_grid(cells, 80.0), &[Length::new(0.0); 8], config).unwrap();
    state
        .set_fields(
            &vec![Length::new(depth); cells],
            &vec![Velocity::new(u0); cells],
            &vec![Velocity::new(0.0); cells],
        )
        .unwrap();
    for _ in 0..steps {
        state.step(Time::new(dt)).unwrap();
    }
    let k = G * n * n / depth.powf(4.0 / 3.0);
    let exact = u0 / (1.0 + k * u0 * dt * steps as f64);
    (state.velocity_at(3, 0).0.value(), exact)
}

#[test]
fn manning_friction_is_second_order_and_stable_in_thin_water() {
    // Resolved friction: second order in the time step.
    let error = |steps: usize| {
        let (u, exact) = slowed_film(0.1, 4.0 / steps as f64, steps);
        (u - exact).abs()
    };
    let (e1, e2, e3) = (error(20), error(40), error(80));
    let (o1, o2) = ((e1 / e2).log2(), (e2 / e3).log2());
    println!("friction errors {e1:.2e} {e2:.2e} {e3:.2e}, orders {o1:.2} {o2:.2}");
    assert!(o1 > 1.8 && o2 > 1.8, "orders {o1} {o2}");

    // Very thin water: the friction rate is about 6e3 per second and the step 0.05 s, 300 times the
    // explicit limit. The film must slow down without reversing or growing.
    let mut last = 1.5;
    for steps in [1, 2, 5, 50] {
        let (u, exact) = slowed_film(1.0e-4, 0.05, steps);
        assert!(
            u > 0.0 && u < last,
            "after {steps} steps: {u} (exact {exact})"
        );
        last = u;
    }
}

/// With bed friction the front on a dry bed stays behind the frictionless one (`2 √(g h₀) t`), and
/// no thin cell gets an unphysical speed.
#[test]
fn rough_dry_bed_dam_break_stays_bounded() {
    let cells = 200;
    let mut config = ShallowWaterConfig::new(gravity());
    config.manning = Some(ManningRoughness::new(0.05));
    let grid = one_d_grid(cells, 20.0);
    let mut state = ShallowWater2D::new(grid, &vec![Length::new(0.0); cells], config).unwrap();
    let depth: Vec<_> = (0..cells)
        .map(|i| Length::new(if i < cells / 2 { 1.0 } else { 0.0 }))
        .collect();
    state.set_depth(&depth).unwrap();
    let mass = state.total_mass().value();
    state.advance(Time::new(1.2)).unwrap();
    assert!(rel_err(state.total_mass().value(), mass) < 1.0e-12);
    let limit = 2.0 * G.sqrt();
    assert!(state.max_speed().value() < limit);
    let front = (0..cells)
        .rev()
        .find(|&i| state.depth_at(i, 0).value() > 1.0e-6)
        .map(|i| grid.centre_x(i).value() - 10.0)
        .unwrap();
    println!("front at {front:.2} m, frictionless {:.2} m", limit * 1.2);
    assert!(front > 1.0 && front < 0.8 * limit * 1.2, "front {front}");
}

/// A step far beyond the stability limit must fail and leave the state as it was. Setting the
/// negative depths to zero instead would create water.
#[test]
fn an_unstable_step_is_an_error_and_keeps_the_state() {
    let cells = 50;
    let config = ShallowWaterConfig::new(gravity());
    let grid = one_d_grid(cells, 5.0);
    let mut state = ShallowWater2D::new(grid, &vec![Length::new(0.0); cells], config).unwrap();
    let depth: Vec<_> = (0..cells)
        .map(|i| Length::new(if i < 20 { 1.0 } else { 0.05 }))
        .collect();
    state.set_depth(&depth).unwrap();
    let before = state.depths();
    let limit = state.max_stable_dt().value();
    assert!(state.step(Time::new(40.0 * limit)).is_err());
    assert_eq!(before, state.depths());
    state.step(Time::new(limit)).unwrap();
}

/// The sea outside drives a small step into still water with the height `η` that it has outside (it moves with
/// `η √(g/h)`), on all four sides, and a hump inside leaves without coming back.
#[test]
fn a_sea_outside_sends_waves_in_and_lets_them_out() {
    let (h, high, n) = (5.0, 0.01, 200usize);
    let c = (G * h).sqrt();
    let sea = |up: f64| BoundaryCondition::Sea {
        surface: Length::new(up),
        inflow: Velocity::new(up * (G / h).sqrt()),
    };
    for side in 0..4 {
        for up in [high, 0.0] {
            let along_x = side < 2;
            let (nx, ny) = if along_x { (n, 3) } else { (3, n) };
            let grid = Grid::new(nx, ny, Length::new(1.0), Length::new(1.0)).unwrap();
            let mut config = ShallowWaterConfig::new(gravity());
            config.boundaries = Boundaries::all(BoundaryCondition::Closed);
            *match side {
                0 => &mut config.boundaries.west,
                1 => &mut config.boundaries.east,
                2 => &mut config.boundaries.south,
                _ => &mut config.boundaries.north,
            } = sea(up);
            let bed = vec![Length::new(-h); nx * ny];
            // Distance from the open side to the cell `k`.
            let off = |k: usize| {
                let q = if along_x { k % nx } else { k / nx };
                if side % 2 == 0 { q } else { n - 1 - q }
            };
            // With still water outside, a hump inside that splits in two: one half leaves at once, the
            // other after the wall has turned it back.
            let hump = |k: usize| {
                if up > 0.0 {
                    return 0.0;
                }
                high * (-((off(k) as f64 - 60.0) / 10.0).powi(2)).exp()
            };
            let depth: Vec<_> = (0..nx * ny).map(|k| Length::new(h + hump(k))).collect();
            let mut flow = ShallowWater2D::new(grid, &bed, config).unwrap();
            flow.set_depth(&depth).unwrap();
            let time = if up > 0.0 { 100.0 / c } else { 460.0 / c };
            flow.advance(Time::new(time)).unwrap();
            for k in 0..nx * ny {
                let y = flow.surface_at(k % nx, k / nx).value();
                let want = if up > 0.0 && off(k) < 85 { high } else { 0.0 };
                if up == 0.0 || off(k) < 85 || off(k) > 115 {
                    assert!((y - want).abs() < 0.02 * high, "side {side}: {k} {y}");
                }
            }
        }
    }
}

/// Water at rest up to a rising shore stays at rest beside a sea at rest.
#[test]
fn a_calm_sea_stays_calm() {
    let (nx, ny) = (30, 20);
    let grid = Grid::new(nx, ny, Length::new(1.0), Length::new(1.0)).unwrap();
    let mut config = ShallowWaterConfig::new(gravity());
    config.boundaries = Boundaries::all(BoundaryCondition::Closed);
    config.boundaries.south = BoundaryCondition::Sea {
        surface: Length::new(0.0),
        inflow: Velocity::new(0.0),
    };
    let bed: Vec<_> = (0..nx * ny)
        .map(|k| Length::new(-4.0 + 0.3 * (k / nx) as f64 + 0.2 * ((k % nx) as f64).sin()))
        .collect();
    let depth: Vec<_> = bed
        .iter()
        .map(|b| Length::new((-b.value()).max(0.0)))
        .collect();
    let mut flow = ShallowWater2D::new(grid, &bed, config).unwrap();
    flow.set_depth(&depth).unwrap();
    flow.advance(Time::new(20.0)).unwrap();
    assert!(flow.max_speed().value() < (G * 4.21f64).sqrt() + 1e-9);
    for k in 0..nx * ny {
        let (u, v) = flow.velocity_at(k % nx, k / nx);
        assert!(u.value().hypot(v.value()) < 1e-9, "{k}");
    }
}
