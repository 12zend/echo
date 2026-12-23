//! Two-dimensional shallow-water tests (T-0238): well-balanced lake at rest with dry
//! regions, 2D dam break into a dry bed (mass conservation and positivity), circular
//! parabolic bowl exact solution, axis interchange, 45-degree diagonal flow, and
//! determinism across thread counts.

use echo_core::units::{Acceleration, Length, Time, Velocity};
use echo_hydro::shallow_water::solver::ShallowWater2D;
use echo_hydro::shallow_water::{Boundaries, Grid, ShallowWaterConfig, SpatialOrder};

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

#[test]
fn two_dimensional_lake_at_rest_over_rough_bathymetry_with_dry_parts() {
    let nx = 48;
    let ny = 40;
    let lx = 3.2;
    let ly = 2.7;
    let grid = Grid::new(
        nx,
        ny,
        Length::new(lx / nx as f64),
        Length::new(ly / ny as f64),
    )
    .unwrap();
    let level = 1.0;
    let bed_fn = |x: f64, y: f64| -> f64 {
        0.55 + 0.30 * (1.3 * x + 0.2 * y).sin()
            + 0.25 * (0.9 * y - 0.35 * x).cos()
            + 0.38 * (-((x - 1.1).powi(2) + (y - 1.9).powi(2)) / 0.25).exp()
            - 0.12 * (-((x - 2.2).powi(2) + (y - 0.6).powi(2)) / 0.18).exp()
    };
    let mut bed = Vec::with_capacity(nx * ny);
    let mut depth = Vec::with_capacity(nx * ny);
    for j in 0..ny {
        for i in 0..nx {
            let x = grid.centre_x(i).value();
            let y = grid.centre_y(j).value();
            let b = bed_fn(x, y);
            bed.push(Length::new(b));
            depth.push(Length::new((level - b).max(0.0)));
        }
    }
    assert!(
        depth.iter().any(|h| h.value() == 0.0) && depth.iter().any(|h| h.value() > 0.1),
        "test bathymetry must have both wet and dry cells"
    );
    for &order in &[SpatialOrder::First, SpatialOrder::Second] {
        let mut config = ShallowWaterConfig::new(gravity());
        config.order = order;
        let mut state = ShallowWater2D::new(grid, &bed, config).unwrap();
        state.set_depth(&depth).unwrap();
        let initial = state.depths();
        for _ in 0..20 {
            let dt = state.max_stable_dt().value() * 0.9;
            state.step(Time::new(dt)).unwrap();
        }
        let mut max_dh: f64 = 0.0;
        let mut max_vel: f64 = 0.0;
        for j in 0..ny {
            for i in 0..nx {
                let k = j * nx + i;
                max_dh = max_dh.max((state.depth_at(i, j).value() - initial[k].value()).abs());
                let (u, v) = state.velocity_at(i, j);
                max_vel = max_vel.max(u.value().abs()).max(v.value().abs());
            }
        }
        assert!(
            max_dh < 1.0e-12,
            "{order:?}: 2D lake moved, max |dh| = {max_dh:e}"
        );
        assert!(
            max_vel < 1.0e-12,
            "{order:?}: 2D lake velocity = {max_vel:e}"
        );
    }
}

#[test]
fn two_dimensional_dam_break_into_dry_bed_conserves_mass_and_stays_nonnegative() {
    let nx = 40;
    let ny = 32;
    let lx = 4.0;
    let ly = 3.2;
    let grid = Grid::new(
        nx,
        ny,
        Length::new(lx / nx as f64),
        Length::new(ly / ny as f64),
    )
    .unwrap();
    let bed = vec![Length::new(0.0); nx * ny];
    let mut config = ShallowWaterConfig::new(gravity());
    config.order = SpatialOrder::Second;
    config.cfl = 0.35;
    config.dry_threshold = Length::new(1.0e-10);
    let mut depth = vec![Length::new(0.0); nx * ny];
    // Off-centre, non-square wet patch so x/y symmetry is not used.
    for j in 0..ny {
        for i in 0..nx {
            let x = grid.centre_x(i).value();
            let y = grid.centre_y(j).value();
            let h = if x > 0.7 && x < 2.1 && y > 0.5 && y < 2.0 {
                1.0
            } else if x > 2.1 && x < 2.5 && y > 0.9 && y < 1.4 {
                0.35
            } else {
                0.0
            };
            depth[j * nx + i] = Length::new(h);
        }
    }
    let mut state = ShallowWater2D::new(grid, &bed, config).unwrap();
    state.set_depth(&depth).unwrap();
    let mass0 = state.total_mass().value();
    for _ in 0..25 {
        let dt = state.max_stable_dt().value() * 0.8;
        state.step(Time::new(dt)).unwrap();
        assert!(state.min_depth().value() >= 0.0);
    }
    let mass1 = state.total_mass().value();
    assert!(
        rel_err(mass1, mass0) < 1.0e-12,
        "2D dry dam-break mass {mass1} vs {mass0}"
    );
    // Some water must have spread into the initially dry part (non-degenerate test).
    let mut wetted_new = false;
    for j in 0..ny {
        for i in 0..nx {
            if depth[j * nx + i].value() == 0.0 && state.depth_at(i, j).value() > 1.0e-4 {
                wetted_new = true;
            }
        }
    }
    assert!(wetted_new, "water did not advance into the dry bed");
}

struct Bowl2DExact {
    omega: f64,
    c: f64,
    a0: f64,
    bx0: f64,
    by0: f64,
    ux0: f64,
    uy0: f64,
}

impl Bowl2DExact {
    fn new(g: f64, omega: f64, a0: f64, bx0: f64, by0: f64, ux0: f64, uy0: f64) -> Self {
        Self {
            omega,
            c: omega * omega / (2.0 * g),
            a0,
            bx0,
            by0,
            ux0,
            uy0,
        }
    }
    fn state(&self, t: f64) -> (f64, f64, f64, f64, f64) {
        let (w, g) = (self.omega, G);
        let cos = (w * t).cos();
        let sin = (w * t).sin();
        let bx = self.bx0 * cos + (w * self.ux0 / g) * sin;
        let by = self.by0 * cos + (w * self.uy0 / g) * sin;
        let ux = self.ux0 * cos - (g * self.bx0 / w) * sin;
        let uy = self.uy0 * cos - (g * self.by0 / w) * sin;
        let sin2 = (2.0 * w * t).sin();
        let cos2 = (2.0 * w * t).cos();
        let pair_integral = |u0: f64, b0: f64| -> f64 {
            u0 * b0 * sin2 / (2.0 * w)
                + (w * u0 * u0 / g - g * b0 * b0 / w) * (1.0 - cos2) / (4.0 * w)
        };
        let a = self.a0 - pair_integral(self.ux0, self.bx0) - pair_integral(self.uy0, self.by0);
        (a, bx, by, ux, uy)
    }
    fn depth(&self, x: f64, y: f64, t: f64) -> f64 {
        let (a, bx, by, _, _) = self.state(t);
        (a + bx * x + by * y - self.c * (x * x + y * y)).max(0.0)
    }
}

#[test]
fn circular_parabolic_bowl_seiche_matches_exact_solution() {
    // Two-dimensional version of the planar-surface Thacker solution in a circular
    // parabolic bowl b = c(x^2 + y^2), with uniform velocity (Ux, Uy).
    let g = G;
    let exact = Bowl2DExact::new(g, 1.0, 0.14, 0.02, -0.015, 0.03, -0.02);
    // Check the analytic solution satisfies continuity/momentum at a non-degenerate
    // point and time by finite differences independently of the solver.
    let (x, y, t, eps, dt) = (0.31, -0.44, 0.41, 1.0e-6, 1.0e-6);
    let h = |x: f64, y: f64, t: f64| exact.depth(x, y, t);
    let (_, bx, by, ux, uy) = exact.state(t);
    let ht = (h(x, y, t + dt) - h(x, y, t - dt)) / (2.0 * dt);
    let hx = (h(x + eps, y, t) - h(x - eps, y, t)) / (2.0 * eps);
    let hy = (h(x, y + eps, t) - h(x, y - eps, t)) / (2.0 * eps);
    let continuity = ht + (ux * hx + uy * hy);
    assert!(
        rel_err(continuity, 0.0) < 1.0e-5,
        "continuity residual {continuity}"
    );
    let (_, _, _, ux_p, _) = exact.state(t + dt);
    let (_, _, _, ux_m, _) = exact.state(t - dt);
    let ut = (ux_p - ux_m) / (2.0 * dt);
    assert!(rel_err(ut + g * bx, 0.0) < 1.0e-4);
    let _ = (by, uy);

    let nx = 44;
    let ny = 44;
    let lx = 3.0;
    let ly = 3.0;
    let grid = Grid::new(
        nx,
        ny,
        Length::new(lx / nx as f64),
        Length::new(ly / ny as f64),
    )
    .unwrap();
    let mut bed = vec![Length::new(0.0); nx * ny];
    let mut depth = vec![Length::new(0.0); nx * ny];
    let mut vel_x = vec![Velocity::new(0.0); nx * ny];
    let mut vel_y = vec![Velocity::new(0.0); nx * ny];
    for j in 0..ny {
        for i in 0..nx {
            let x = grid.centre_x(i).value() - 1.5;
            let y = grid.centre_y(j).value() - 1.5;
            let k = j * nx + i;
            bed[k] = Length::new(exact.c * (x * x + y * y));
            let h0 = exact.depth(x, y, 0.0);
            depth[k] = Length::new(h0);
            if h0 > 0.0 {
                vel_x[k] = Velocity::new(exact.ux0);
                vel_y[k] = Velocity::new(exact.uy0);
            }
        }
    }
    let mut config = ShallowWaterConfig::new(gravity());
    config.order = SpatialOrder::Second;
    config.cfl = 0.3;
    config.dry_threshold = Length::new(1.0e-10);
    let mut state = ShallowWater2D::new(grid, &bed, config).unwrap();
    state.set_fields(&depth, &vel_x, &vel_y).unwrap();
    let mass0 = state.total_mass().value();
    let t_end = 0.5;
    state.advance(Time::new(t_end)).unwrap();
    assert!(state.min_depth().value() >= 0.0);
    assert!(rel_err(state.total_mass().value(), mass0) < 1.0e-12);
    let mut l1 = 0.0;
    let mut wet_cells = 0usize;
    let dxdy = (lx / nx as f64) * (ly / ny as f64);
    for j in 0..ny {
        for i in 0..nx {
            let x = grid.centre_x(i).value() - 1.5;
            let y = grid.centre_y(j).value() - 1.5;
            let ex = exact.depth(x, y, t_end);
            l1 += (state.depth_at(i, j).value() - ex).abs() * dxdy;
            if ex > 1.0e-4 {
                wet_cells += 1;
            }
        }
    }
    let initial_volume = mass0 / (lx / nx as f64) / (ly / ny as f64); // sum h
    let rel_l1 = l1 / initial_volume;
    assert!(wet_cells > 100, "test should have a substantial wet region");
    assert!(rel_l1 < 0.02, "2D circular bowl relative L1 error {rel_l1}");
}

#[test]
fn axis_swap_matches_transposed_solution() {
    let nx = 24;
    let ny = 18;
    let dx = 0.15;
    let dy = 0.11;
    let make = |transpose: bool| -> (ShallowWater2D, Vec<f64>) {
        let (gx, gy) = if transpose { (ny, nx) } else { (nx, ny) };
        let (sx, sy) = if transpose { (dy, dx) } else { (dx, dy) };
        let grid = Grid::new(gx, gy, Length::new(sx), Length::new(sy)).unwrap();
        let mut bed = vec![Length::new(0.0); gx * gy];
        let mut depth = vec![Length::new(0.0); gx * gy];
        let mut u = vec![Velocity::new(0.0); gx * gy];
        let mut v = vec![Velocity::new(0.0); gx * gy];
        let bed_fn = |x: f64, y: f64| -> f64 {
            0.25 + 0.18 * (1.1 * x + 0.3 * y).sin() + 0.12 * (1.7 * y - 0.2 * x).cos()
        };
        let h_fn = |x: f64, y: f64| -> f64 {
            0.8 + 0.25 * (-((x - 1.1).powi(2) + (y - 0.8).powi(2)) / 0.25).exp()
                - 0.1 * (0.7 * x).sin()
        };
        for j in 0..gy {
            for i in 0..gx {
                let x = grid.centre_x(i).value();
                let y = grid.centre_y(j).value();
                // Original coordinates: transpose maps (x,y) -> (y,x).
                let (ox, oy) = if transpose { (y, x) } else { (x, y) };
                let k = j * gx + i;
                bed[k] = Length::new(bed_fn(ox, oy));
                depth[k] = Length::new(h_fn(ox, oy).max(0.05));
                // Non-axis-aligned velocity field with both components.
                let uu = 0.3 + 0.1 * (0.9 * oy).sin();
                let vv = -0.15 + 0.08 * (1.2 * ox).cos();
                let (u_use, v_use) = if transpose { (vv, uu) } else { (uu, vv) };
                u[k] = Velocity::new(u_use);
                v[k] = Velocity::new(v_use);
            }
        }
        let mut config = ShallowWaterConfig::new(gravity());
        config.order = SpatialOrder::Second;
        config.cfl = 0.35;
        let mut state = ShallowWater2D::new(grid, &bed, config).unwrap();
        state.set_fields(&depth, &u, &v).unwrap();
        let mut depths = Vec::new();
        for _ in 0..10 {
            let dt = state.max_stable_dt().value() * 0.7;
            state.step(Time::new(dt)).unwrap();
        }
        for j in 0..gy {
            for i in 0..gx {
                let (ox, oy) = if transpose { (j, i) } else { (i, j) };
                depths.push((ox, oy, state.depth_at(i, j).value()));
            }
        }
        (state, depths.into_iter().map(|(_, _, h)| h).collect())
    };
    let (s1, _d1) = make(false);
    let (s2, _d2) = make(true);
    // Compare swapped indices explicitly.
    let mut max_diff: f64 = 0.0;
    for j in 0..ny {
        for i in 0..nx {
            let a = s1.depth_at(i, j).value();
            let b = s2.depth_at(j, i).value();
            max_diff = max_diff.max((a - b).abs());
            let (u1, v1) = s1.velocity_at(i, j);
            let (u2, v2) = s2.velocity_at(j, i);
            max_diff = max_diff.max((u1.value() - v2.value()).abs());
            max_diff = max_diff.max((v1.value() - u2.value()).abs());
        }
    }
    assert!(
        max_diff < 1.0e-12,
        "axis-swap mismatch max diff {max_diff:e}"
    );
}

#[test]
fn diagonal_forty_five_degree_uniform_flow_is_preserved() {
    let nx = 20;
    let ny = 20;
    let dx = 0.1;
    let dy = 0.1;
    let grid = Grid::new(nx, ny, Length::new(dx), Length::new(dy)).unwrap();
    let bed = vec![Length::new(0.0); nx * ny];
    let depth = vec![Length::new(1.2); nx * ny];
    let speed = 0.6_f64;
    let u = vec![Velocity::new(speed); nx * ny];
    let v = vec![Velocity::new(speed); nx * ny];
    let mut config = ShallowWaterConfig::new(gravity());
    config.order = SpatialOrder::Second;
    config.cfl = 0.35;
    config.boundaries = Boundaries::periodic();
    let mut state = ShallowWater2D::new(grid, &bed, config).unwrap();
    state.set_fields(&depth, &u, &v).unwrap();
    for _ in 0..30 {
        let dt = state.max_stable_dt().value() * 0.7;
        state.step(Time::new(dt)).unwrap();
    }
    let mass0 = 1.2 * f64::from(nx as u32) * f64::from(ny as u32) * dx * dy;
    assert!(rel_err(state.total_mass().value(), mass0) < 1.0e-12);
    let mut max_dev: f64 = 0.0;
    for j in 0..ny {
        for i in 0..nx {
            let h = state.depth_at(i, j).value();
            let (uu, vv) = state.velocity_at(i, j);
            max_dev = max_dev
                .max((h - 1.2).abs())
                .max((uu.value() - speed).abs())
                .max((vv.value() - speed).abs());
        }
    }
    assert!(
        max_dev < 1.0e-12,
        "45-degree uniform flow drifted by {max_dev:e}"
    );
}

#[test]
fn deterministic_and_thread_count_independent_results_are_bit_identical() {
    let build_and_run = || -> Vec<u64> {
        let nx = 28;
        let ny = 24;
        let grid = Grid::new(nx, ny, Length::new(0.1), Length::new(0.12)).unwrap();
        let mut bed = Vec::new();
        let mut depth = Vec::new();
        for j in 0..ny {
            for i in 0..nx {
                let x = grid.centre_x(i).value();
                let y = grid.centre_y(j).value();
                bed.push(Length::new(0.2 + 0.15 * (2.0 * x + y).sin()));
                depth.push(Length::new(
                    (0.6 + 0.2 * (-((x - 1.0).powi(2) + (y - 0.9).powi(2)) / 0.3).exp()).max(0.0),
                ));
            }
        }
        let mut config = ShallowWaterConfig::new(gravity());
        config.order = SpatialOrder::Second;
        config.cfl = 0.35;
        config.manning = Some(echo_hydro::shallow_water::ManningRoughness::new(0.02));
        config.coriolis_frequency = echo_core::units::Frequency::new(0.1);
        let mut state = ShallowWater2D::new(grid, &bed, config).unwrap();
        state.set_depth(&depth).unwrap();
        let mut u = vec![Velocity::new(0.0); nx * ny];
        let mut v = vec![Velocity::new(0.0); nx * ny];
        for j in 0..ny {
            for i in 0..nx {
                let k = j * nx + i;
                u[k] = Velocity::new(0.1 * (j as f64 / ny as f64));
                v[k] = Velocity::new(-0.05 * (i as f64 / nx as f64));
            }
        }
        state.set_velocity(&u, &v).unwrap();
        state.advance(Time::new(0.3)).unwrap();
        let mut bits = Vec::with_capacity(nx * ny * 2);
        for j in 0..ny {
            for i in 0..nx {
                bits.push(state.depth_at(i, j).value().to_bits());
                let (uu, _) = state.velocity_at(i, j);
                bits.push(uu.value().to_bits());
            }
        }
        bits
    };
    let a = build_and_run();
    let b = build_and_run();
    assert_eq!(a, b, "two sequential runs differ");
    let handle1 = std::thread::spawn(build_and_run);
    let handle2 = std::thread::spawn(build_and_run);
    let c = handle1.join().unwrap();
    let d = handle2.join().unwrap();
    assert_eq!(a, c, "threaded run 1 differs");
    assert_eq!(a, d, "threaded run 2 differs");
}

#[test]
fn coriolis_rotates_uniform_flow_inertially() {
    // Flat bottom, periodic, spatially uniform velocity. Exact linear solution of
    // du/dt = f v, dv/dt = -f u: u = U0 cos(ft) + V0 sin(ft), v = V0 cos(ft) - U0 sin(ft).
    let nx = 6;
    let ny = 6;
    let dx = 0.1;
    let grid = Grid::new(nx, ny, Length::new(dx), Length::new(dx)).unwrap();
    let bed = vec![Length::new(0.0); nx * ny];
    let h0 = 1.0;
    let depth = vec![Length::new(h0); nx * ny];
    let u0 = 0.2;
    let v0 = -0.1;
    let f = 0.5;
    let u = vec![Velocity::new(u0); nx * ny];
    let v = vec![Velocity::new(v0); nx * ny];
    let mut config = ShallowWaterConfig::new(gravity());
    config.order = SpatialOrder::Second;
    config.cfl = 0.3;
    config.coriolis_frequency = echo_core::units::Frequency::new(f);
    config.boundaries = Boundaries::periodic();
    let mut state = ShallowWater2D::new(grid, &bed, config).unwrap();
    state.set_fields(&depth, &u, &v).unwrap();
    let t_end = 0.4;
    state.advance(Time::new(t_end)).unwrap();
    let u_exact = u0 * (f * t_end).cos() + v0 * (f * t_end).sin();
    let v_exact = v0 * (f * t_end).cos() - u0 * (f * t_end).sin();
    let (uu, vv) = state.velocity_at(2, 2);
    assert!(
        rel_err(uu.value(), u_exact) < 1.0e-4,
        "u={} exact={u_exact}",
        uu.value()
    );
    assert!(
        rel_err(vv.value(), v_exact) < 1.0e-4,
        "v={} exact={v_exact}",
        vv.value()
    );
    // Water depth stays uniform.
    for j in 0..ny {
        for i in 0..nx {
            assert!((state.depth_at(i, j).value() - h0).abs() < 1.0e-10);
        }
    }
}

#[test]
fn two_dimensional_smooth_wave_converges_second_order() {
    let amplitude = 1.0e-4;
    let h0 = 1.0;
    let kx = 2.0 * std::f64::consts::PI;
    let ky = 2.0 * std::f64::consts::PI;
    let omega = (G * h0 * (kx * kx + ky * ky)).sqrt();
    let t_end = 0.015;
    let mut errors = Vec::new();
    for &n in &[8usize, 16, 32] {
        let dx = 1.0 / n as f64;
        let grid = Grid::new(n, n, Length::new(dx), Length::new(dx)).unwrap();
        let bed = vec![Length::new(0.0); n * n];
        let depth: Vec<Length<f64>> = (0..n * n)
            .map(|k| {
                let i = k % n;
                let j = k / n;
                let x = grid.centre_x(i).value();
                let y = grid.centre_y(j).value();
                Length::new(h0 + amplitude * (kx * x).cos() * (ky * y).cos())
            })
            .collect();
        let mut config = ShallowWaterConfig::new(gravity());
        config.order = SpatialOrder::Second;
        config.cfl = 0.3;
        config.boundaries = Boundaries::periodic();
        let mut state = ShallowWater2D::new(grid, &bed, config).unwrap();
        state.set_depth(&depth).unwrap();
        // Halve dx and dt together (fixed CFL and fixed time per cell crossing).
        let steps = n / 2;
        let dt = t_end / steps as f64;
        assert!(dt < state.max_stable_dt().value());
        for _ in 0..steps {
            state.step(Time::new(dt)).unwrap();
        }
        let mut l1 = 0.0;
        for j in 0..n {
            for i in 0..n {
                let x = grid.centre_x(i).value();
                let y = grid.centre_y(j).value();
                let exact =
                    h0 + amplitude * (kx * x).cos() * (ky * y).cos() * (omega * t_end).cos();
                l1 += (state.depth_at(i, j).value() - exact).abs() * dx * dx;
            }
        }
        errors.push(l1);
    }
    let orders: Vec<f64> = errors.windows(2).map(|w| (w[0] / w[1]).log2()).collect();
    assert!(
        orders.iter().all(|&o| o > 1.6),
        "2D second-order convergence not observed: errors={errors:?}, orders={orders:?}"
    );
}
