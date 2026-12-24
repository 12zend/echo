//! Labs of T-0441: faults and their waves, lava, worn and built-up land, moving slopes, sinking
//! ground and sand on the move, on the models `seismic`, `volcanic`, `landscape`, `slope` and
//! `aeolian`.

use core::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::Quantity as Q;
use echo_lab::color::{planck, xyz_of};
use echo_lab::quick::{
    analytic, at_pixels, converged, curve, fail, integrate, invariant, log_slope, map, measured,
    solve,
};
use echo_lab::{Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

use crate::aeolian::flux::{BagnoldParams, bagnold_flux, threshold_friction_velocity};
use crate::aeolian::linear::{fastest_growth, linear_growth};
use crate::aeolian::{AeolianModel, DuneField};
use crate::landscape::initial::value_noise_dem;
use crate::landscape::{Dem, Landscape, LandscapeParams, flow};
use crate::seismic::elastic::ElasticMedium;
use crate::seismic::fault::{StaticFaultGrid, StrikeSlipFault};
use crate::seismic::fd::{PsvBoundary, PsvGrid};
use crate::slope::{bingham, consolidation, infinite, rockfall};
use crate::volcanic::{crust, film, viscosity};

const G: f64 = 9.806_65;
const YEAR: f64 = 3.155_76e7;

/// Ground of the reflectance `tone` lit by a sun 40 degrees high in the upper left, from the
/// heights `z` (row 0 at the bottom) of cells `cell` metres wide.
fn shaded(
    name: &str,
    caption: &str,
    (nx, ny): (usize, usize),
    cell: f64,
    z: &[f64],
    zoom: usize,
    tone: impl Fn(f64) -> f64,
) -> Result<LabImage, LabError> {
    let sun = xyz_of(|nm| planck(nm, 5772.0));
    let soil = xyz_of(|nm| planck(nm, 5772.0) * tone(nm));
    let (w, h) = (nx * zoom, ny * zoom);
    let light = {
        let (e, a) = (40.0_f64.to_radians(), 135.0_f64.to_radians());
        [e.cos() * a.cos(), e.cos() * a.sin(), e.sin()]
    };
    let at = |i: usize, j: usize| z[j.min(ny - 1) * nx + i.min(nx - 1)];
    let xyz: Vec<[f64; 3]> = at_pixels(w, h, |x, y| {
        // Slope between the cell centres, evened out over a pixel.
        let (u, v) = (
            (x * nx as f64 - 0.5).clamp(0.0, nx as f64 - 1.001),
            (y * ny as f64 - 0.5).clamp(0.0, ny as f64 - 1.001),
        );
        let (i, j) = (u as usize, v as usize);
        let (f, g) = (u - i as f64, v - j as f64);
        let sx =
            ((at(i + 1, j) - at(i, j)) * (1.0 - g) + (at(i + 1, j + 1) - at(i, j + 1)) * g) / cell;
        let sy =
            ((at(i, j + 1) - at(i, j)) * (1.0 - f) + (at(i + 1, j + 1) - at(i + 1, j)) * f) / cell;
        let n = (1.0 + sx * sx + sy * sy).sqrt();
        let direct = ((-sx * light[0] - sy * light[1] + light[2]) / n).max(0.0);
        soil.map(|c| c * (0.85 * direct / light[2] + 0.15))
    });
    LabImage::from_xyz_balanced(name, caption, w, h, &xyz, sun)
}

fn quake(p: &ParamSet) -> Result<LabOutput, LabError> {
    const F: &[&str] = &["PH-13-004"];
    const W: &[&str] = &["PH-13-005"];
    let slip = p.si_value("geo.existing_s13_a.slip")?;
    let depth = p.si_value("geo.existing_s13_a.source_depth")?;
    let fault = StrikeSlipFault::new(Q::new(1.5e4), Q::new(slip)).map_err(fail)?;
    // The same fault on a grid, relaxed to rest.
    let mut grid = StaticFaultGrid::new(
        161,
        81,
        Q::new(1.2e5),
        Q::new(6.0e4),
        Q::new(1.5e4),
        Q::new(2.0),
    )
    .map_err(fail)?;
    grid.solve(1.9, 1e-7, 20_000).map_err(fail)?;
    let known = StrikeSlipFault::new(Q::new(1.5e4), Q::new(2.0)).map_err(fail)?;
    let near = grid
        .x_coordinates()
        .iter()
        .zip(grid.surface_displacement())
        .filter(|(x, _)| (5.0e3..2.0e4).contains(&x.value().abs()))
        .map(|(x, u)| {
            (u.value().abs()
                - known
                    .surface_displacement(*x)
                    .map_or(f64::NAN, |v| v.value().abs()))
            .abs()
        })
        .fold(0.0, f64::max);
    let size = |slip: f64| -> Result<f64, LabError> {
        let m = crate::seismic::seismic_moment(Q::new(3.0e10), Q::new(slip), Q::new(5.0e4 * 1.5e4))
            .map_err(fail)?;
        crate::seismic::moment_magnitude(m).map_err(fail)
    };
    // Waves from a sudden squeeze and twist at the source, in 20 km x 10 km of rock.
    let rock = ElasticMedium::from_vp_vs_rho(Q::new(5200.0), Q::new(3000.0), Q::new(2700.0))
        .map_err(fail)?;
    let h = 100.0;
    let (nx, nz) = (200, 100);
    let dt = rock
        .cfl_time_step(Q::new(h), Q::new(h), 0.6)
        .map_err(fail)?;
    let shake = |depth: f64, end: f64| -> Result<(PsvGrid, Vec<f64>), LabError> {
        let edge = PsvBoundary::FreeSurfaceAbsorbing {
            width: 20,
            strength: 0.015,
        };
        let mut g = PsvGrid::new(nx, nz, Q::new(h), Q::new(h), dt, &rock, edge).map_err(fail)?;
        let (i, j) = (nx / 2, (depth / h) as usize);
        let mut heard = Vec::new();
        for s in 0..(end / dt.value()) as usize {
            let t = s as f64 * dt.value();
            let a = (PI * 1.5 * (t - 0.7)).powi(2);
            let push = (1.0 - 2.0 * a) * (-a).exp() * dt.value();
            g.add_velocity_z(i, j, Q::new(push));
            g.step();
            heard.push(g.velocity_z(i, 0).value());
        }
        Ok((g, heard))
    };
    let (now, _) = shake(depth, 2.2)?;
    let (_, heard) = shake(6000.0, 2.6)?;
    // The first strong push straight above the source is the P wave.
    let top = (0..heard.len())
        .max_by(|a, b| heard[*a].abs().total_cmp(&heard[*b].abs()))
        .unwrap_or(0);
    let time = top as f64 * dt.value() - 0.7;
    let strong = (0..nx * nz)
        .map(|k| now.velocity_z(k % nx, k / nx).value().abs())
        .fold(0.0, f64::max);
    Ok(LabOutput {
        images: vec![map(
            "waves_in_the_ground",
            "地下の震源から広がる波（断面、幅 20 km、深さ 10 km、2.2 秒後）。上下の速さ（最大の ±20 %）",
            (200, 100),
            (-0.2, 0.2),
            |x, y| {
                let (i, j) = ((x * nx as f64) as usize, ((1.0 - y) * nz as f64) as usize);
                now.velocity_z(i.min(nx - 1), j.min(nz - 1)).value() / strong
            },
        )?],
        series: vec![
            curve(
                "ground_moved_by_the_fault",
                "distance from the fault (km)",
                "shift along the fault (m)",
                (-60.0, 60.0, 121),
                |x| {
                    fault
                        .surface_displacement(Q::new(1e3 * x))
                        .map_or(f64::NAN, |u| u.value())
                },
            ),
            curve(
                "magnitude",
                "slip (m)",
                "moment magnitude",
                (0.1 * slip, slip, 20),
                |s| size(s).unwrap_or(f64::NAN),
            ),
        ],
        checks: vec![
            converged(
                "largest gap of the shift between grid and formula, 5-20 km away (m)",
                F,
                "Savage and Burford: (s / pi) atan(d / x) for 2 m of slip",
                near,
                0.0,
                0.05,
            ),
            measured(
                "magnitude of 3 m of slip on 50 km x 15 km (1)",
                F,
                "7.1-7.2 (Kobe 1995 was 6.9 with about 1-2 m)",
                size(3.0)?,
                7.15,
                0.08,
            ),
            converged(
                "time of the first strong push above a source 6 km deep (s)",
                W,
                "depth over the speed of P waves",
                time,
                6000.0 / 5200.0,
                0.06,
            ),
            analytic(
                "speed of P waves over S waves (1)",
                W,
                "sqrt((lambda + 2 mu) / mu)",
                rock.vp().value() / rock.vs().value(),
                ((rock.lambda.value() + 2.0 * rock.mu.value()) / rock.mu.value()).sqrt(),
                1e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

fn lava(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-13-011"];
    let temp = p.si_value("geo.existing_s13_a.lava_temperature")?;
    // Basalt melt (Vogel law, rounded after Giordano et al. 2008; unverified).
    let melt = viscosity::Vft::new(-4.55, 6000.0, Q::new(600.0)).map_err(fail)?;
    let thick = |t: f64| melt.viscosity(Q::new(t)).map_or(f64::NAN, |v| v.value());
    let speed = |t: f64, depth: f64| {
        film::jeffreys_mean_velocity(
            Q::new(2700.0),
            Q::new(G),
            Q::new(depth),
            0.05,
            Q::new(thick(t)),
        )
        .map_or(f64::NAN, |v| v.value())
    };
    // Profile of the flow integrated from the ground up.
    let own = {
        let n = 1000;
        let eta = thick(1420.0);
        let s = solve([0.0, 0.0], 1.0 / f64::from(n), n as usize, move |z, y| {
            [2700.0 * G * 0.05_f64.sin() * (1.0 - z) / eta, y[0]]
        });
        s[n as usize].1[1]
    };
    let stop = |strength: f64| {
        film::bingham_stop_thickness(Q::new(2700.0), Q::new(G), 0.1, Q::new(strength))
            .map_or(f64::NAN, |h| h.value())
    };
    // Solid crust on top of the flow.
    let stone = crust::CrustMaterial {
        conductivity: Q::new(1.5),
        density: Q::new(2700.0),
        specific_heat: Q::new(1100.0),
        latent_heat: Q::new(3.5e5),
        melt_temperature: Q::new(1340.0),
    };
    let lambda = crust::neumann_lambda(crust::stefan_number(&stone, Q::new(400.0)).map_err(fail)?)
        .map_err(fail)?;
    let spread = 1.5_f64 / (2700.0 * 1100.0);
    let mut column =
        crust::CrustColumn::new(stone, Q::new(0.6), 150, Q::new(1340.5), Q::new(400.0))
            .map_err(fail)?;
    let dt = column.max_stable_step().value() * 0.9;
    let steps = (43_200.0 / dt) as usize;
    for _ in 0..steps {
        column.step(Q::new(dt)).map_err(fail)?;
    }
    let exact = 2.0 * lambda * (spread * steps as f64 * dt).sqrt();
    Ok(LabOutput {
        series: vec![
            curve(
                "speed_of_the_flow",
                "depth of the flow (m)",
                "mean speed (m/s)",
                (0.1, 3.0, 30),
                |h| speed(temp, h),
            ),
            curve(
                "stiffness_over_temperature",
                "temperature (C)",
                "log10 of the viscosity (Pa s)",
                (temp - 473.15, temp - 273.15, 30),
                |t| thick(t + 273.15).log10(),
            ),
        ],
        checks: vec![
            measured(
                "viscosity of basalt at 1420 K (Pa s)",
                T,
                "30-300 (Hawaii, unverified)",
                thick(1420.0),
                590.0,
                560.0,
            ),
            converged(
                "mean speed of a flow 1 m deep on a slope of 0.05 (m/s)",
                T,
                "profile added up from the ground: rho g h^2 sin(a) / (3 eta) (Jeffreys 1925)",
                speed(1420.0, 1.0),
                own,
                2e-3 * own,
            ),
            measured(
                "thickness at which lava with a strength of 2000 Pa stops (m)",
                T,
                "yield stress / (rho g sin a) = 0.76 m on 0.1 rad; flows are 0.5-5 m thick",
                stop(2000.0),
                0.757,
                0.01,
            ),
            converged(
                "crust after twelve hours (cm)",
                T,
                "Neumann's solution of the freezing front",
                100.0 * column.front_depth().value(),
                100.0 * exact,
                0.6,
            ),
        ],
        ..LabOutput::default()
    })
}

fn land(p: &ParamSet) -> Result<LabOutput, LabError> {
    const E: &[&str] = &["PH-13-013"];
    const T: &[&str] = &["PH-13-014"];
    let uplift = p.si_value("geo.existing_s13_a.uplift")?;
    let wear = 5.0e-6 / YEAR;
    let make = |uplift: f64,
                n: usize,
                cell: f64,
                creep: f64,
                dt: f64,
                steps: usize|
     -> Result<(Landscape, f64, f64), LabError> {
        let mut dem = value_noise_dem(n, n, Q::new(cell), 13_013, Q::new(20.0), Q::new(3000.0), 5)
            .map_err(fail)?;
        for i in 0..n {
            dem.set_outlet(i, 0);
            dem.set_outlet(i, n - 1);
            dem.set_outlet(0, i);
            dem.set_outlet(n - 1, i);
        }
        let params = LandscapeParams {
            uplift: Q::new(uplift),
            erodibility: wear,
            area_exponent_m: 0.5,
            slope_exponent_n: 1.0,
            hillslope_diffusivity: Q::new(creep / YEAR),
            transport_length: Q::new(f64::INFINITY),
        };
        let mut l = Landscape::new(dem, params).map_err(fail)?;
        let before = l.volume().value();
        l.run(Q::new(dt * YEAR), steps).map_err(fail)?;
        let raised = uplift * l.uplifted_nodes() as f64 * cell * cell * steps as f64 * dt * YEAR;
        let gone = l.total_outflow().value();
        let left = (l.volume().value() - before - raised + gone) / raised;
        Ok((l, left, gone / raised))
    };
    let (now, _, _) = make(uplift, 128, 60.0, 0.1, 5.0e3, 600)?;
    let (old, balance, share) = make(3.0e-11, 64, 150.0, 0.01, 1.0e4, 1500)?;
    // Slope of the rivers against the land they drain.
    let z = old.dem().heights();
    let net = flow::route(z, 64, 64, 150.0, old.dem().outlets());
    let points: Vec<(f64, f64)> = (0..64 * 64)
        .filter(|k| net.area[*k] > 6.0e5 && net.receiver[*k] != *k)
        .map(|k| {
            (
                net.area[k].ln(),
                ((z[k] - z[net.receiver[k]]) / net.dist[k]).max(1e-9).ln(),
            )
        })
        .collect();
    let n = points.len() as f64;
    let (mx, my) = points
        .iter()
        .fold((0.0, 0.0), |m, q| (m.0 + q.0 / n, m.1 + q.1 / n));
    let steep = points.iter().map(|q| (q.0 - mx) * (q.1 - my)).sum::<f64>()
        / points.iter().map(|q| (q.0 - mx).powi(2)).sum::<f64>();
    let high = |l: &Landscape| l.dem().heights().iter().copied().fold(0.0, f64::max);
    let middle: Vec<f64> = (0..128)
        .map(|i| now.dem().elevation(i, 64).value())
        .collect();
    Ok(LabOutput {
        images: vec![shaded(
            "worn_mountains",
            "持ち上がりながら川に削られた山地（幅 7.7 km、300 万年）を真上から見た写真。光は左上から",
            (128, 128),
            60.0,
            now.dem().heights(),
            2,
            |nm| 0.16 + 0.1 * (nm - 400.0) / 300.0,
        )?],
        series: vec![Series::new(
            "profile",
            "place (km)",
            "height (m)",
            middle
                .iter()
                .enumerate()
                .map(|(i, z)| (0.06 * i as f64, *z))
                .collect(),
        )],
        checks: vec![
            converged(
                "power of the drained area in the slope of the rivers (1)",
                E,
                "-1/2 where erosion keeps up with the uplift: S = U / (K A^m) (Hack 1957; Flint 1974)",
                steep,
                -0.5,
                0.06,
            ),
            invariant(
                "rock raised minus rock left and carried away (relative)",
                T,
                "mass balance",
                balance,
                0.0,
                1e-9,
            ),
            converged(
                "rock carried away over rock raised in 15 million years (1)",
                T,
                "tends to 1: a land in balance",
                share,
                0.97,
                0.04,
            ),
            invariant(
                "height of the old land stays below its limit (1)",
                E,
                "the mountains stop growing",
                f64::from(u8::from(high(&old) < 1500.0)),
                1.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

fn fan(p: &ParamSet) -> Result<LabOutput, LabError> {
    const D: &[&str] = &["PH-13-015"];
    const F: &[&str] = &["PH-13-034"];
    let travel = p.si_value("geo.existing_s13_a.plain_travel")?;
    let (nx, ny, front, notch, cell) = (121_usize, 81_usize, 30_usize, 40_usize, 100.0);
    let build = |travel: f64, steps: usize| -> Result<(Vec<f64>, f64, f64), LabError> {
        let start = |i: usize, j: usize| {
            if i < front {
                60.0 + 200.0 * (front - i) as f64 / front as f64 + 15.0 * j.abs_diff(notch) as f64
            } else {
                0.0
            }
        };
        let mut dem =
            Dem::from_fn(nx, ny, Q::new(cell), |i, j| Q::new(start(i, j))).map_err(fail)?;
        for j in 0..ny {
            dem.set_outlet(nx - 1, j);
        }
        let params = LandscapeParams {
            uplift: Q::new(0.0),
            erodibility: 1.0e-5 / YEAR,
            area_exponent_m: 0.5,
            slope_exponent_n: 1.0,
            hillslope_diffusivity: Q::new(1.0e-2 / YEAR),
            transport_length: Q::new(travel),
        };
        let mut l = Landscape::new(dem, params).map_err(fail)?;
        let lift: Vec<_> = (0..nx * ny)
            .map(|k| Q::new(if k % nx < front { 1.0e-4 / YEAR } else { 0.0 }))
            .collect();
        l.set_uplift_field(&lift).map_err(fail)?;
        let reach: Vec<_> = (0..nx * ny)
            .map(|k| {
                Q::new(if k % nx < front {
                    f64::INFINITY
                } else {
                    travel
                })
            })
            .collect();
        l.set_transport_length_field(&reach).map_err(fail)?;
        let before = l.volume().value();
        let dt = 200.0 * YEAR;
        let raised = l.uplift_rates().iter().sum::<f64>() * dt * steps as f64 * cell * cell;
        l.run(Q::new(dt), steps).map_err(fail)?;
        let left = l.volume().value() - before - raised + l.total_outflow().value();
        let z = l.dem().heights().to_vec();
        let laid = z
            .iter()
            .enumerate()
            .filter(|(k, _)| (front..front + 20).contains(&(k % nx)))
            .map(|(_, z)| z.max(0.0))
            .sum::<f64>()
            * cell
            * cell;
        Ok((z, left / laid, laid))
    };
    let (z, _, _) = build(travel, 300)?;
    let (test, balance, laid) = build(500.0, 300)?;
    let (_, _, loose) = build(5000.0, 300)?;
    let line = |z: &[f64], i: usize| z[notch * nx + front + i];
    // Height at the same distance from the notch along the axis and along 30 degrees.
    let ring = |r: f64, a: f64| {
        let (x, y) = (front as f64 + r * a.cos(), notch as f64 + r * a.sin());
        test[y.round() as usize * nx + x.round() as usize]
    };
    Ok(LabOutput {
        images: vec![map(
            "alluvial_fan",
            "谷の出口（左の端の中央）にできた扇状地の高さ（9 km × 8 km、6 万年。ふもとの高さを 1 とした 0–1）",
            (178, 160),
            (0.0, 1.0),
            |x, y| {
                let (i, j) = ((x * (nx - front) as f64) as usize, (y * ny as f64) as usize);
                z[j.min(ny - 1) * nx + front + i.min(nx - front - 1)] / line(&z, 0)
            },
        )?],
        series: vec![Series::new(
            "profile_of_the_fan",
            "distance from the valley mouth (km)",
            "height (m)",
            (0..80).map(|i| (0.1 * i as f64, line(&z, i))).collect(),
        )],
        checks: vec![
            invariant(
                "rock laid down, left and carried away against rock raised (relative)",
                D,
                "mass balance",
                balance,
                0.0,
                1e-6,
            ),
            invariant(
                "more settles in the first 2 km when grains travel a shorter way (1)",
                D,
                "transport length 500 m against 5000 m",
                f64::from(u8::from(laid > 1.2 * loose)),
                1.0,
                0.0,
            ),
            invariant(
                "the fan is steep at its head and flat at its foot (1)",
                F,
                "concave profile",
                f64::from(u8::from(
                    line(&test, 1) - line(&test, 6) > 1.5 * (line(&test, 12) - line(&test, 17)),
                )),
                1.0,
                0.0,
            ),
            converged(
                "height 1 km from the mouth at 30 degrees over that on the axis (1)",
                F,
                "contour lines are arcs around the valley mouth",
                ring(10.0, 0.52) / ring(10.0, 0.0),
                1.0,
                0.3,
            ),
        ],
        ..LabOutput::default()
    })
}

fn slopes(p: &ParamSet) -> Result<LabOutput, LabError> {
    const L: &[&str] = &["PH-13-016"];
    const M: &[&str] = &["PH-13-017"];
    const S: &[&str] = &["PH-13-028"];
    const R: &[&str] = &["PH-13-029"];
    let angle = p.si_value("geo.existing_s13_a.slope")?;
    let mud = p.si_value("geo.existing_s13_a.mud_depth")?;
    let load = p.si_value("geo.existing_s13_a.load_pressure")?;
    let soil =
        infinite::InfiniteSlope::new(Q::new(4000.0), 34.0_f64.to_radians(), Q::new(18_500.0))
            .map_err(fail)?;
    // Ground water stands `wet` of the 2 m deep soil high and flows along the slope.
    let safety = |angle: f64, wet: f64| {
        let u = 9810.0 * wet * 2.0 * angle.cos().powi(2);
        soil.factor_of_safety(angle, Q::new(2.0), Q::new(u))
            .map_or(f64::NAN, |f| f.value())
    };
    let sand = infinite::InfiniteSlope::new(Q::new(0.0), 34.0_f64.to_radians(), Q::new(18_500.0))
        .map_err(fail)?;
    let flowing = |angle: f64| {
        bingham::BinghamFlow::new(
            Q::new(2000.0),
            Q::new(G),
            angle,
            Q::new(1500.0),
            Q::new(200.0),
        )
        .map_err(fail)
    };
    let stream = flowing(0.15)?;
    let speed = |h: f64, z: f64| {
        stream
            .velocity(Q::new(h), Q::new(z))
            .map_or(f64::NAN, |v| v.value())
    };
    // Clay layer, 5 m deep to the sand that drains it.
    let clay = consolidation::Consolidation::new(Q::new(2.0 / YEAR), Q::new(5.0)).map_err(fail)?;
    let sink = |load: f64, years: f64| {
        clay.settlement(
            Q::new(10.0),
            Q::new(load),
            Q::new(8.0e-7),
            Q::new(years * YEAR),
        )
        .map_or(f64::NAN, |s| s.value())
    };
    let own = {
        // Water pressure in the clay, layer by layer, for ten years.
        let n = 100;
        let h = 10.0 / n as f64;
        let c = 2.0 / YEAR;
        let dt = 0.4 * h * h / c;
        let mut u = vec![1.0; n + 1];
        for _ in 0..(10.0 * YEAR / dt) as usize {
            u[0] = 0.0;
            u[n] = 0.0;
            let old = u.clone();
            for i in 1..n {
                u[i] += 0.4 * (old[i - 1] - 2.0 * old[i] + old[i + 1]);
            }
        }
        1.0 - u.iter().sum::<f64>() * h / 10.0
    };
    // Boulder of 0.5 m radius that falls 10 m onto the slope and leaps on.
    let rock = rockfall::Rockfall::new(Q::new(G), Q::new(0.5), 0.35, 0.5).map_err(fail)?;
    let leaps = |angle: f64| -> Result<Vec<(f64, f64, f64)>, LabError> {
        let v = rockfall::free_fall_speed(Q::new(G), Q::new(10.0))
            .map_err(fail)?
            .value();
        let mut s = rockfall::RockState {
            normal_velocity: Q::new(-v * angle.cos()),
            slope_velocity: Q::new(v * angle.sin()),
            spin: Q::new(0.0),
        };
        let mut at = 0.0;
        let mut out = vec![(0.0, 0.0, f64::NAN)];
        for _ in 0..12 {
            let energy = |s: &rockfall::RockState| {
                s.normal_velocity.value().powi(2)
                    + s.slope_velocity.value().powi(2)
                    + 0.4 * 0.25 * s.spin.value().powi(2)
            };
            let before = energy(&s);
            s = rock.impact(&s).map_err(fail)?;
            let kept = energy(&s) / before;
            let up = s.normal_velocity.value();
            let t = 2.0 * up / (G * angle.cos());
            let along = s.slope_velocity.value() * t + 0.5 * G * angle.sin() * t * t;
            for k in 1..=8 {
                let q = t * f64::from(k) / 8.0;
                let x = at + s.slope_velocity.value() * q + 0.5 * G * angle.sin() * q * q;
                out.push((x, up * q - 0.5 * G * angle.cos() * q * q, kept));
            }
            at += along;
            s = rock.velocity_at(&s, angle, Q::new(t));
        }
        Ok(out)
    };
    let falling = leaps(angle)?;
    let test = leaps(0.6)?;
    Ok(LabOutput {
        series: vec![
            curve(
                "safety_of_the_slope",
                "wet share of the soil (1)",
                "strength over load: below 1 it slides",
                (0.0, 1.0, 40),
                |w| safety(angle, w),
            ),
            curve(
                "mud_flow",
                "height above the bed (m)",
                "speed (m/s)",
                (0.0, mud, 40),
                |z| speed(mud, z),
            ),
            curve(
                "sinking_ground",
                "time (years)",
                "sunk by (m)",
                (0.0, 40.0, 40),
                |t| sink(load, t),
            ),
            Series::new(
                "leaping_boulder",
                "way down the slope (m)",
                "height above the slope (m)",
                falling.iter().map(|q| (q.0, q.1)).collect(),
            ),
        ],
        checks: vec![
            analytic(
                "steepest angle at which dry sand rests (degrees)",
                L,
                "the angle of friction: strength over load is tan(phi) / tan(a)",
                (0..8000)
                    .map(|i| 1e-4 * f64::from(i) + 0.01)
                    .find(|a| {
                        sand.factor_of_safety(*a, Q::new(2.0), Q::new(0.0))
                            .map_or(0.0, |f| f.value())
                            < 1.0
                    })
                    .map_or(f64::NAN, f64::to_degrees),
                34.0,
                5e-4,
            ),
            invariant(
                "rain brings a slope of 32 degrees down that holds when dry (1)",
                L,
                "strength over load above and below one",
                f64::from(u8::from(
                    safety(0.5585, 0.0) > 1.2 && safety(0.5585, 1.0) < 1.0,
                )),
                1.0,
                0.0,
            ),
            converged(
                "flow of mud 2 m deep, added up over the depth (m^2/s)",
                M,
                "Bingham's formula with a stiff plug on top",
                integrate(0.0, 2.0, 4000, |z| speed(2.0, z)),
                stream.flux_per_width(Q::new(2.0)).map_err(fail)?.value(),
                1e-3,
            ),
            analytic(
                "mud stops when it is thinner than (m)",
                M,
                "strength / (rho g sin a)",
                stream.yield_depth().value(),
                1500.0 / (2000.0 * G * 0.15_f64.sin()),
                1e-9,
            ),
            converged(
                "share of the sinking done after ten years (1)",
                S,
                "Terzaghi against the water pressure layer by layer",
                sink(5.0e4, 10.0) / sink(5.0e4, 1.0e4),
                own,
                2e-3,
            ),
            invariant(
                "largest share of its energy a boulder keeps at a bounce (1)",
                R,
                "a bounce never adds energy",
                test.iter()
                    .map(|q| q.2)
                    .filter(|k| k.is_finite())
                    .fold(0.0, f64::max)
                    .max(1.0),
                1.0,
                0.0,
            ),
            measured(
                "speed after a free fall of 10 m (m/s)",
                R,
                "14.0",
                rockfall::free_fall_speed(Q::new(G), Q::new(10.0))
                    .map_err(fail)?
                    .value(),
                14.0,
                0.01,
            ),
        ],
        warnings: vec!["地盤の値は代表的なもの。実際の斜面や土地の安全の判断には使えない".into()],
        ..LabOutput::default()
    })
}

fn sand(p: &ParamSet) -> Result<LabOutput, LabError> {
    const D: &[&str] = &["PH-13-031"];
    const R: &[&str] = &["PH-13-032"];
    let wind = p.si_value("geo.existing_s13_a.wind_drag")?;
    let start = threshold_friction_velocity(
        Q::new(2.5e-4),
        Q::new(2650.0),
        Q::new(1.2),
        Q::new(G),
        Q::new(0.1),
    )
    .map_err(fail)?;
    let grains = || BagnoldParams {
        coefficient: Q::new(1.8),
        air_density: Q::new(1.2),
        gravity: Q::new(G),
        reference_diameter: Q::new(2.5e-4),
        grain_diameter: Q::new(2.5e-4),
        threshold_u_star: start,
    };
    // Distance over which the flying sand gets used to the wind: 1 m for dunes.
    let model = |wind: f64, reach: f64| AeolianModel {
        bagnold: grains(),
        wind_u_star: Q::new(wind),
        relief_response: Q::new(0.5),
        slope_response: Q::new(0.2),
        saturation_length: Q::new(reach),
        bed_density: Q::new(1590.0),
    };
    let blown = |wind: f64| bagnold_flux(Q::new(wind), &grains()).map_or(f64::NAN, |f| f.value());
    let ripple = fastest_growth(&model(0.5, 0.01)).map_err(fail)?;
    let dune = fastest_growth(&model(0.5, 1.0)).map_err(fail)?;
    let grow =
        |k: f64| linear_growth(Q::new(k), &model(0.5, 0.01)).map_or(f64::NAN, |g| g.growth.value());
    let (nx, nz) = (64_usize, 48_usize);
    let rng = Rng::new(13_031, 0);
    let dx = 0.04 * ripple.wavelength.value();
    // Bed of small bumps under the wind; steep faces slide.
    let bed = |wind: f64| -> Result<(Vec<f64>, f64, f64), LabError> {
        let heights = (0..nx * nz)
            .map(|k| Q::new(0.05 + 2.0e-4 * rng.uniform_f64(k as u32, 0, 0)))
            .collect();
        let mut f = DuneField::new(nx, nz, Q::new(dx), Q::new(dx), heights).map_err(fail)?;
        let before = f.total_mass(Q::new(1590.0)).map_err(fail)?.value();
        let m = model(wind, 0.01);
        let dt = 0.02 / ripple.growth.value();
        for _ in 0..600 {
            // The wind law is linear in the slope: stop before the faces get steep.
            let steep = f
                .heights()
                .windows(2)
                .map(|w| (w[1].value() - w[0].value()).abs() / dx)
                .fold(0.0, f64::max);
            if steep > 0.12 {
                break;
            }
            f.step(Q::new(dt), &m).map_err(fail)?;
            f.avalanche(Q::new(0.6), Q::new(1e-9), 200).map_err(fail)?;
        }
        let after = f.total_mass(Q::new(1590.0)).map_err(fail)?.value();
        Ok((
            f.heights().iter().map(|h| h.value()).collect(),
            after / before,
            dt,
        ))
    };
    let (z, kept, _) = bed(wind)?;
    let steepest = (0..nx * nz)
        .map(|k| {
            let (i, j) = (k % nx, k / nx);
            (z[k] - z[j * nx + (i + 1) % nx]).abs() / dx
        })
        .fold(0.0, f64::max);
    Ok(LabOutput {
        images: vec![shaded(
            "sand_ripples",
            "左からの風でできた砂の風紋を真上から見た写真。光は左上から",
            (nx, nz),
            dx,
            &z,
            4,
            |nm| 0.25 + 0.25 * (nm - 400.0) / 300.0,
        )?],
        series: vec![
            curve(
                "sand_blown",
                "friction speed of the wind (m/s)",
                "sand carried (kg/m/s)",
                (0.1, wind, 40),
                blown,
            ),
            curve(
                "growth_of_bumps",
                "wavelength (m)",
                "growth rate (1/s)",
                (
                    0.3 * ripple.wavelength.value(),
                    4.0 * ripple.wavelength.value(),
                    60,
                ),
                |l| grow(2.0 * PI / l),
            ),
        ],
        checks: vec![
            measured(
                "friction speed at which sand of 0.25 mm starts to fly (m/s)",
                D,
                "0.2-0.25 (Bagnold 1941)",
                start.value(),
                0.23,
                0.02,
            ),
            converged(
                "power of the wind in the sand carried by strong wind (1)",
                D,
                "3 (Bagnold)",
                log_slope(&[(2.0, blown(2.0)), (4.0, blown(4.0))]),
                3.0,
                0.02,
            ),
            invariant(
                "fastest growing dune over ripple, wavelengths (1)",
                D,
                "both scale with the distance in which the sand flow adapts",
                dune.wavelength.value() / ripple.wavelength.value(),
                100.0,
                1e-3,
            ),
            converged(
                "growth at the fastest wavelength against a search (1)",
                R,
                "largest value of the growth curve",
                ripple.growth.value()
                    / (1..4000)
                        .map(|i| grow(f64::from(i) * 0.002 * ripple.wavenumber.value()))
                        .fold(0.0, f64::max),
                1.0,
                1e-5,
            ),
            invariant(
                "sand after over before (1)",
                R,
                "wind and slides only move it",
                kept,
                1.0,
                1e-9,
            ),
            invariant(
                "steepest face of the ripples is at most the slope of rest (1)",
                R,
                "steeper faces slide",
                steepest.max(0.6),
                0.6,
                1e-3,
            ),
        ],
        warnings: vec![
            "風紋の成長の係数は模型の量。砂丘と風紋の仕組みを同じ式で近似している".into(),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "geo.earthquake",
            title: "断層運動と地震波伝播",
            terms: &["PH-13-004", "PH-13-005"],
            params: &["geo.existing_s13_a.slip", "geo.existing_s13_a.source_depth"],
            run: quake,
        },
        Lab {
            id: "geo.lava_flow",
            title: "溶岩流",
            terms: &["PH-13-011"],
            params: &["geo.existing_s13_a.lava_temperature"],
            run: lava,
        },
        Lab {
            id: "geo.worn_land",
            title: "侵食と運搬",
            terms: &["PH-13-013", "PH-13-014"],
            params: &["geo.existing_s13_a.uplift"],
            run: land,
        },
        Lab {
            id: "geo.fan",
            title: "堆積と扇状地",
            terms: &["PH-13-015", "PH-13-034"],
            params: &["geo.existing_s13_a.plain_travel"],
            run: fan,
        },
        Lab {
            id: "geo.slopes",
            title: "地すべり、土石流、地盤沈下、落石",
            terms: &["PH-13-016", "PH-13-017", "PH-13-028", "PH-13-029"],
            params: &[
                "geo.existing_s13_a.slope",
                "geo.existing_s13_a.mud_depth",
                "geo.existing_s13_a.load_pressure",
            ],
            run: slopes,
        },
        Lab {
            id: "geo.blown_sand",
            title: "砂丘と風紋",
            terms: &["PH-13-031", "PH-13-032"],
            params: &["geo.existing_s13_a.wind_drag"],
            run: sand,
        },
    ]
}
