//! Weather of a landscape: hazy ridges, the front of a sea breeze, clouds over the ridges of a valley, the wall
//! of a foehn, gusts over grass, and a warm shower.

use std::f64::consts::PI;

use echo_atmos::air::saturation_pressure;
use echo_atmos::cloud::coalescence::{BinnedSpectrum, GolovinKernel, MassGrid};
use echo_atmos::ice::fall_speed::terminal_velocity_sphere;
use echo_atmos::local_winds::sea_breeze::{SeaBreezeSettings, sea_breeze};
use echo_atmos::local_winds::slope_wind::{SlopeWindSettings, slope_wind};
use echo_atmos::local_winds::terrain_wind::log_wind_speed;
use echo_atmos::local_winds::turbulence::{GustSettings, synthesize_gusts};
use echo_atmos::moist::thermo::{
    MoistThermoConstants, dry_adiabatic_lapse_rate, foehn_pseudo_adiabatic,
    lifting_condensation_level, moist_adiabatic_lapse_rate, saturation_mixing_ratio,
};
use echo_atmos::{GeometricAltitude, UsStandardAtmosphere};
use echo_core::rng::Rng;
use echo_core::units::{
    Acceleration, Density, Dimensionless, Frequency, Length, Mass, Pressure, Quantity, Temperature,
    Time, Velocity,
};
use echo_light::geometry::HerdCopy;
use echo_light::integrator::extended::Volume;

use super::common::{conifers, earth, painted, step, vista, water, water_colour};
use super::kit::facing;
use super::tools::text;
use crate::fields::stretched;
use crate::gallery::{Light, View};
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::{Cx, Group, Parts, Phenomenon, flat, input, phases, rgb, stuff};

/// Radius of the drops of a cloud, m (representative).
const DROP: f64 = 10e-6;

const HAZE: ([f64; 3], [f64; 3]) = ([0.0, 1560.0, 0.0], [0.0, 1500.0, -1000.0]);
const BREEZE: ([f64; 3], [f64; 3]) = ([-1500.0, 2300.0, 9500.0], [2600.0, 900.0, 0.0]);
const VALLEY: ([f64; 3], [f64; 3]) = ([0.0, 420.0, 0.0], [0.0, 640.0, -1000.0]);
const WALL: ([f64; 3], [f64; 3]) = ([0.0, 130.0, 0.0], [60.0, 330.0, -1000.0]);
const SHOWER: ([f64; 3], [f64; 3]) = ([0.0, 25.0, 0.0], [0.0, 1180.0, -6000.0]);

/// Extinction (1/m) of `load` kg/m³ of drops of the radius `r`: twice their cross-section.
fn murk(load: f64, r: f64) -> f64 {
    3.0 * load / (2.0 * 1000.0 * r)
}

/// Cloud of drops with the extinction `sigma` (1/m) at the density 1. Three quarters of the light, which goes
/// on almost straight, count as not scattered (δ scaling: Joseph, Wiscombe & Weinman 1976).
fn vapour(
    bounds: (V, V),
    n: [usize; 3],
    sigma: f64,
    f: impl Fn(V) -> f64 + Sync,
) -> Result<Volume, String> {
    stretched(
        bounds,
        n,
        f,
        flat(0.0),
        flat(0.25 * sigma),
        phases::hg((0.86 - 0.75) / 0.25)?,
    )
}

/// Round bulges with sharp creases, 0 to about 1.
fn puffs(seed: u64, p: V) -> f64 {
    super::common::billow(seed, p, 5)
}

fn moist(cx: &Cx) -> Result<MoistThermoConstants, String> {
    let r = cx.gas_constant()?;
    Ok(MoistThermoConstants {
        gravity: Acceleration::new(cx.si("env.planet.surface_gravity")?),
        // Heat capacity and latent heat of the tables (unverified).
        cp_dry: Quantity::new(1005.0),
        rd: Quantity::new(r / 0.028_965),
        rv: Quantity::new(r / 0.018_015),
        latent_heat: Quantity::new(2.5e6),
        reference_pressure: Pressure::new(1e5),
    })
}

/// Air that rises from the ground.
struct Rise {
    /// Height at which its vapour condenses, m.
    base: f64,
    /// Drops (kg/m³) gained with each metre above that.
    gain: f64,
}

/// Terms: PH-09-039
fn rising(c: &MoistThermoConstants, t: f64, p: f64, r: f64) -> Result<Rise, String> {
    let l = lifting_condensation_level(
        c,
        &saturation_pressure,
        Temperature::new(t),
        Pressure::new(p),
        Dimensionless::new(r),
    )
    .map_err(text)?;
    let dry = dry_adiabatic_lapse_rate(c).map_err(text)?.value();
    let wet = moist_adiabatic_lapse_rate(c, &saturation_pressure, l.temperature, l.pressure)
        .map_err(text)?
        .value();
    let rho = l.pressure.value() / (c.rd.value() * l.temperature.value());
    Ok(Rise {
        base: (t - l.temperature.value()) / dry,
        // The heat that keeps the wet air warmer than the dry air comes from the vapour.
        gain: rho * c.cp_dry.value() / c.latent_heat.value() * (dry - wet),
    })
}

/// Vapour (kg/kg) of air of the relative humidity `rh`.
fn vapour_of(c: &MoistThermoConstants, t: f64, p: f64, rh: f64) -> Result<f64, String> {
    Ok(rh
        * saturation_mixing_ratio(
            c,
            &saturation_pressure,
            Temperature::new(t),
            Pressure::new(p),
        )
        .map_err(text)?
        .value())
}

/// Values over the ground at the nodes of a grid, read in between: what many heights share is found once.
struct Sheet {
    lo: [f64; 2],
    cell: [f64; 2],
    n: [usize; 2],
    values: Vec<f64>,
}

impl Sheet {
    fn new(lo: [f64; 2], hi: [f64; 2], n: [usize; 2], f: impl Fn(f64, f64) -> f64 + Sync) -> Self {
        use rayon::prelude::*;
        let cell = [
            (hi[0] - lo[0]) / (n[0] - 1) as f64,
            (hi[1] - lo[1]) / (n[1] - 1) as f64,
        ];
        let values = (0..n[0] * n[1])
            .into_par_iter()
            .map(|k| {
                f(
                    lo[0] + (k % n[0]) as f64 * cell[0],
                    lo[1] + (k / n[0]) as f64 * cell[1],
                )
            })
            .collect();
        Self {
            lo,
            cell,
            n,
            values,
        }
    }

    fn at(&self, x: f64, z: f64) -> f64 {
        let place = |k: usize, x: f64| {
            let q = ((x - self.lo[k]) / self.cell[k]).clamp(0.0, (self.n[k] - 1) as f64);
            let i = (q as usize).min(self.n[k] - 2);
            (i, q - i as f64)
        };
        let ((i, a), (j, b)) = (place(0, x), place(1, z));
        let v = |i: usize, j: usize| self.values[j * self.n[0] + i];
        let low = v(i, j) + (v(i + 1, j) - v(i, j)) * a;
        let high = v(i, j + 1) + (v(i + 1, j + 1) - v(i, j + 1)) * a;
        low + (high - low) * b
    }
}

/// Mountains: ridges with sharp crests and side ridges, 0 to about 1.
fn ridged(seed: u64, x: f64, z: f64, size: f64) -> f64 {
    let (mut sum, mut a, mut w, mut f) = (0.0, 0.55, 1.0, 1.0 / size);
    for o in 0..8u64 {
        let n = 1.0
            - (1.9 * noise(seed + o, v(x * f, 7.3, z * f), 1))
                .abs()
                .min(1.0);
        let n = n * n * w;
        sum += a * n;
        w = (1.7 * n).clamp(0.0, 1.0);
        a *= 0.5;
        f *= 2.05;
    }
    sum
}

/// Extinction of haze at the relative humidity `rh`: grains swell as they take up water.
///
/// Terms: PH-09-023
fn swollen(dry: f64, gamma: f64, rh: f64) -> f64 {
    dry * (1.0 - rh).powf(-gamma)
}

fn haze(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let beta = swollen(
        cx.si("atmos.s09b.haze_beta_dry")?,
        cx.si("atmos.s09b.haze_gamma")?,
        0.01 * cx.get("humidity"),
    );
    let height = |x: f64, z: f64| {
        let near = step(300.0, 1500.0, x.hypot(z));
        let far = step(2e3, 3e4, -z);
        let low = 350.0 + 250.0 * noise(seed + 9, v(x, 0.0, z) * (1.0 / 5e3), 3);
        low * (0.4 + 0.6 * near)
            + (600.0 + 1500.0 * far) * ridged(seed, x, z, 7200.0) * near
            + (1.0 - near) * (1330.0 - 0.75 * x.hypot(z)).max(0.0)
    };
    let ground = vista(HAZE, (4.0, 9e4), (900, 620), height);
    let rng = Rng::new(seed, 0x4A2E);
    let trees: Vec<(V, f64)> = (0..5200u32)
        .filter_map(|i| {
            let u = |k| rng.uniform_f64(i, 0, k);
            let r = 60.0 + 1900.0 * u(0).powf(1.3);
            let a = 1.5 * (u(1) - 0.5);
            let (x, z) = (r * a.sin(), -r * a.cos());
            (noise(seed + 5, v(x, 0.0, z) * (1.0 / 130.0), 3) > -0.15)
                .then(|| (v(x, height(x, z) - 0.4, z), 9.0 + 13.0 * u(2)))
        })
        .collect();
    let mut primitives = painted(
        &ground,
        |p, n| usize::from(n.y < 0.72 && p.y > 1300.0),
        vec![
            stuff::hillside(5401)?,
            stuff::cliff("rock_limestone", 5403)?,
        ],
    )?;
    primitives.extend(conifers(&rng, 40, &trees, |_| v(0.0, 0.0, 0.0))?);
    // The haze thins upwards; wavelength exponent 1.3 (Ångström 1929) with its value at 550 nm.
    let deep = 1e3 * cx.get("scale");
    let grey = rgb::sampled(move |l| beta * (l.value() / 550e-9).powf(-1.3));
    let bounds = (v(-7e4, 0.0, -9.5e4), v(7e4, 9000.0, 9e3));
    let air = stretched(
        bounds,
        [2, 60, 2],
        |p| (-p.y / deep).exp(),
        flat(0.0),
        grey,
        phases::hg(0.65)?,
    )?;
    // The air itself: optical depth 0.0088 λ^−4.05 (µm) over 8 km (Hansen & Travis 1974, rounded).
    let blue = stretched(
        bounds,
        [2, 30, 2],
        |p| (-p.y / 8e3).exp(),
        flat(0.0),
        rgb::sampled(|l| 0.0088 * (l.value() * 1e6).powf(-4.05) / 8e3),
        echo_light::integrator::extended::Phase::Rayleigh,
    )?;
    Ok(Parts {
        primitives,
        volumes: vec![air, blue],
        ..Parts::default()
    })
}

/// How far the front of the sea breeze has come inland and how fast the wind blows, `hour` hours after sunrise.
/// The front is taken to move as fast as the wind behind it.
///
/// Terms: PH-09-005
fn inland(cx: &Cx, hour: f64) -> Result<(f64, f64), String> {
    let si = |k: &str| cx.si(&format!("atmos.local_winds.{k}"));
    let dt = 60.0;
    // Warm air of the depth H over land pulls with `g ΔT/T · H / L` over the distance L on which it turns cool:
    // the model takes the whole of `g ΔT/T`, so the ratio goes in with the gravity.
    let share = 500.0 / 50e3;
    let run = sea_breeze(
        &SeaBreezeSettings {
            land_heat_capacity: Quantity::new(si("land_heat_capacity")?),
            sea_heat_capacity: Quantity::new(si("sea_heat_capacity")?),
            relaxation: Quantity::new(si("sea_breeze_relaxation")?),
            solar_flux_amplitude: Quantity::new(cx.get("flux")),
            gravity: Acceleration::new(share * cx.si("env.planet.surface_gravity")?),
            air_temperature: Temperature::new(295.0),
            coriolis: Frequency::new(si("coriolis_parameter")?),
            drag_rate: Frequency::new(si("sea_breeze_drag")?),
            period: Time::new(86_400.0),
            time_step: Time::new(dt),
        },
        6,
    )
    .map_err(text)?;
    let last = ((hour * 3600.0 / dt) as usize).min(run.len() - 1);
    let way = run[..=last]
        .iter()
        .map(|s| s.wind_onshore.value().max(0.0) * dt)
        .sum();
    Ok((way, run[last].wind_onshore.value()))
}

fn breeze(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let (way, _) = inland(cx, cx.get("hour") + cx.time / 3600.0)?;
    let c = moist(cx)?;
    let (t, p) = (273.15 + cx.get("air"), 101_325.0);
    let up = rising(&c, t, p, vapour_of(&c, t, p, 0.01 * cx.get("humidity"))?)?;
    let sigma = |z: f64| murk(up.gain * z, DROP);
    // Land on the right, sea on the left.
    let shore = |z: f64| 900.0 * noise(seed, v(0.0, 0.0, z / 5200.0), 5) - 300.0;
    let height = |x: f64, z: f64| {
        let s = x - shore(z);
        if s < 0.0 {
            return (0.02 * s).max(-30.0);
        }
        2.0 + 0.004 * s.min(4000.0)
            + 60.0
                * step(2500.0, 12e3, s)
                * (0.6 + noise(seed + 1, v(x, 0.0, z) * (1.0 / 3000.0), 5))
    };
    let ground = vista(BREEZE, (12.0, 9e4), (1000, 620), height);
    let mut primitives = painted(
        &ground,
        |p, _| {
            let s = p.x - shore(p.z);
            if s < 45.0 {
                return 0;
            }
            // Woods, meadows and fields in long lots.
            let lot = (0.35f64).sin_cos();
            let (a, b) = (p.x * lot.1 + p.z * lot.0, p.z * lot.1 - p.x * lot.0);
            let i = ((a / 330.0).floor() as i64, (b / 170.0).floor() as i64);
            let rng = Rng::new(seed + 3, 0xF1E1);
            let u = rng.uniform_f64(i.0 as u32, i.1 as u32, 0);
            if noise(seed + 2, p * (1.0 / 2600.0), 5) > 0.08 {
                1
            } else {
                2 + (u * 3.0) as usize
            }
        },
        vec![
            earth(
                &[[0.40, 0.34, 0.25], [0.56, 0.50, 0.39]],
                60.0,
                0.4,
                0.05,
                5411,
            )?,
            earth(
                &[[0.018, 0.032, 0.012], [0.042, 0.066, 0.024]],
                45.0,
                9.0,
                3.0,
                5412,
            )?,
            earth(
                &[[0.06, 0.10, 0.032], [0.10, 0.15, 0.05]],
                60.0,
                1.0,
                0.1,
                5413,
            )?,
            earth(
                &[[0.22, 0.18, 0.085], [0.33, 0.27, 0.13]],
                70.0,
                1.0,
                0.1,
                5414,
            )?,
            earth(
                &[[0.12, 0.085, 0.055], [0.19, 0.14, 0.095]],
                60.0,
                1.0,
                0.1,
                5415,
            )?,
        ],
    )?;
    let far = 9e4;
    primitives.push(
        facing(
            Surf::grid(8, 8, false, |a, b| {
                v(-far + 2.0 * far * a, 0.0, far - 2.0 * far * b)
            }),
            v(0.0, 1.0, 0.0),
        )
        .round(water(water_colour(0.6, 0.0005), 26.0, 0.45, 0.10, 5416)?)?,
    );
    // Air over the land rises in scattered thermals; ahead of the front it is lifted in a line. Behind it the
    // cool air from the sea keeps the sky clear.
    let line = |z: f64| shore(z) * 0.55 + way + 420.0 * noise(seed + 4, v(0.0, 0.0, z / 2300.0), 4);
    let tall = cx.get("tall");
    let field = move |p: V| {
        let y = p.y - up.base;
        if y < 0.0 {
            return 0.0;
        }
        let s = p.x - line(p.z);
        let along = noise(seed + 5, v(p.x / 2600.0, 0.0, p.z / 1500.0), 3);
        let front = (1.0 - (s / 850.0).powi(2)) * (0.60 + 0.55 * along) * tall;
        let cells = noise(seed + 6, v(p.x / 1500.0, 0.0, p.z / 1500.0), 3);
        let small = if s > 1300.0 {
            (3.0 * cells - 0.85) * 0.55 * tall
        } else {
            -1e3
        };
        let top = front.max(small);
        if top < 0.0 {
            return 0.0;
        }
        let bulge = puffs(seed + 7, v(p.x, 1.15 * p.y, p.z) * (1.0 / 620.0));
        let d = top - y + 0.55 * tall * (bulge - 0.52);
        (d / 60.0).clamp(0.0, 1.0) * (y / 40.0).clamp(0.0, 1.0) * sigma(y.min(700.0)) / sigma(700.0)
    };
    let (z0, z1) = (-26e3, 7000.0);
    let cloud = vapour(
        (
            v(-3000.0, up.base - 50.0, z0),
            v(19e3, up.base + 2.2 * tall, z1),
        ),
        [400, 60, 480],
        sigma(700.0),
        field,
    )?;
    Ok(Parts {
        primitives,
        volumes: vec![cloud, clear_air(1.0)?],
        ..Parts::default()
    })
}

/// Air of a clear day: molecules, and a little haze below 1.5 km.
fn clear_air(part: f64) -> Result<Volume, String> {
    stretched(
        (v(-7e4, 0.0, -9e4), v(7e4, 9000.0, 3e4)),
        [2, 40, 2],
        move |p| part * (-p.y / 4e3).exp(),
        flat(0.0),
        // Rayleigh over 8 km as in `haze`, and 1.5·10⁻⁵ /m of fine haze, together over one height.
        rgb::sampled(|l| 0.0088 * (l.value() * 1e6).powf(-4.05) / 6e3 + 1.5e-5),
        echo_light::integrator::extended::Phase::Rayleigh,
    )
}

fn valley(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let si = |k: &str| cx.si(&format!("atmos.local_winds.{k}"));
    let c = moist(cx)?;
    // Standard air at the floor of the valley, 600 m above the sea, warmer by the given amount.
    let air = UsStandardAtmosphere::us1976()
        .map_err(text)?
        .state_at_geometric(GeometricAltitude::new(Length::new(600.0)))
        .map_err(text)?;
    let (t, p) = (
        air.temperature.value() + cx.get("warmer"),
        air.pressure.value(),
    );
    let up = rising(&c, t, p, vapour_of(&c, t, p, 0.01 * cx.get("humidity"))?)?;
    // Wind up the slopes at the given hour.
    let wind = slope_wind(
        &SlopeWindSettings {
            slope_angle: Dimensionless::new(0.45),
            aspect: Dimensionless::new(si("slope_aspect")?),
            solar_flux: Quantity::new(si("slope_solar_flux")?),
            longwave_cooling: Quantity::new(si("slope_longwave_cooling")?),
            heat_capacity: Quantity::new(si("slope_heat_capacity")?),
            relaxation: Quantity::new(si("slope_relaxation")?),
            drag_rate: Frequency::new(si("slope_drag")?),
            air_temperature: Temperature::new(t),
            gravity: c.gravity,
            period: Time::new(86_400.0),
            time_step: Time::new(60.0),
            latitude: Dimensionless::new(0.7),
        },
        3,
    )
    .map_err(text)?;
    let hour = cx.get("hour");
    let start = wind[0].time.value();
    let now = wind
        .iter()
        .find(|s| s.time.value() - start >= hour * 3600.0)
        .ok_or("no such hour")?
        .wind
        .value();
    let height = |x: f64, z: f64| {
        let bend = 700.0 * noise(seed, v(0.0, 0.0, z / 4200.0), 2) * step(300.0, 4e3, -z);
        let off = (x - bend).abs();
        let wall = step(250.0, 3000.0, off);
        let end = step(9e3, 16e3, -z);
        let q = wall.max(end);
        30.0 * noise(seed + 9, v(x, 0.0, z) * (1.0 / 700.0), 3)
            + 420.0 * step(500.0, 0.0, x.hypot(z)).max(0.0) * 0.95
            + q * (520.0 + 1250.0 * ridged(seed + 1, x, z, 4300.0))
    };
    let ground = vista(VALLEY, (3.0, 4e4), (1000, 620), height);
    let mut primitives = painted(
        &ground,
        |p, n| {
            let line = 950.0 + 160.0 * noise(seed + 6, p * (1.0 / 500.0), 4);
            if n.y < 0.70 && p.y > 620.0 {
                2
            } else if p.y > line || p.y < 130.0 {
                1
            } else {
                0
            }
        },
        vec![
            stuff::hillside(5421)?,
            earth(
                &[[0.055, 0.080, 0.028], [0.11, 0.145, 0.052]],
                80.0,
                1.2,
                0.3,
                5422,
            )?,
            stuff::cliff("rock_limestone", 5403)?,
        ],
    )?;
    let rng = Rng::new(seed, 0x7A11);
    let trees: Vec<(V, f64)> = (0..9000u32)
        .filter_map(|i| {
            let u = |k| rng.uniform_f64(i, 0, k);
            let r = 60.0 + 2600.0 * u(0).powf(1.2);
            let a = 1.9 * (u(1) - 0.5);
            let (x, z) = (r * a.sin(), -r * a.cos());
            let y = height(x, z);
            (noise(seed + 5, v(x, 0.0, z) * (1.0 / 160.0), 3) > -0.05 && y < 900.0)
                .then(|| (v(x, y - 0.4, z), 9.0 + 14.0 * u(2)))
        })
        .collect();
    primitives.extend(conifers(&rng, 60, &trees, |_| v(0.0, 0.0, 0.0))?);
    let sigma = murk(up.gain * 500.0, DROP);
    let drift = now.max(0.0) * cx.time;
    let tall = cx.get("tall");
    // Crests below, smoothed over some hundreds of metres.
    let crests = Sheet::new([-8e3, -19e3], [8e3, 1500.0], [300, 360], |x, z| {
        [
            (0.0, 0.0),
            (260.0, 0.0),
            (-260.0, 0.0),
            (0.0, 260.0),
            (0.0, -260.0),
        ]
        .iter()
        .map(|(a, b)| height(x + a, z + b))
        .sum::<f64>()
            / 5.0
    });
    // Air streams up both walls and meets over the crests; no cloud where the wind blows down.
    let field = move |p: V| {
        let y = p.y - up.base;
        if y < 0.0 || now <= 0.0 {
            return 0.0;
        }
        let crest = crests.at(p.x, p.z);
        let cell = noise(seed + 7, v(p.x / 1500.0, 0.0, p.z / 1500.0), 3);
        let top = tall * (step(820.0, 1350.0, crest) * (0.75 + 1.5 * cell) - 0.12);
        if top < 0.0 {
            return 0.0;
        }
        let bulge = puffs(seed + 8, v(p.x, 1.1 * (p.y - drift), p.z) * (1.0 / 480.0));
        let d = top - y + 0.75 * tall * (bulge - 0.52);
        (d / 45.0).clamp(0.0, 1.0) * (y / 30.0).clamp(0.0, 1.0) * (y / 500.0).min(1.0)
    };
    let cloud = vapour(
        (
            v(-8e3, up.base - 40.0, -19e3),
            v(8e3, up.base + 2.1 * tall, 1500.0),
        ),
        [300, 56, 360],
        sigma,
        field,
    )?;
    Ok(Parts {
        primitives,
        volumes: vec![cloud, clear_air(1.0)?],
        ..Parts::default()
    })
}

/// Heights of the cloud base before and behind a ridge of the height `crest`, m, and the warming, K. The share
/// `kept` of the condensed water stays in the air.
///
/// Terms: PH-09-007
fn foehn_bases(
    c: &MoistThermoConstants,
    t: f64,
    p: f64,
    rh: f64,
    crest: f64,
    kept: f64,
) -> Result<(f64, f64, f64), String> {
    let r = vapour_of(c, t, p, rh)?;
    let before = rising(c, t, p, r)?.base;
    // Pressure at the crest for air of an even temperature.
    let top = p * (-c.gravity.value() * crest / (c.rd.value() * (t - 0.003 * crest))).exp();
    let f = foehn_pseudo_adiabatic(
        c,
        &saturation_pressure,
        Temperature::new(t),
        Pressure::new(p),
        Dimensionless::new(r),
        Pressure::new(top),
    )
    .map_err(text)?;
    let left = f.crest_mixing_ratio.value() + kept * f.rained_out.value();
    let warm = f.leeward_temperature.value() - kept * f.warming.value();
    let behind = rising(c, warm, p, left)?.base;
    Ok((before, behind, warm - t))
}

fn wall(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let c = moist(cx)?;
    let (t, p) = (273.15 + cx.get("air"), 95_000.0);
    let crest = 1500.0;
    let (before, behind, _) = foehn_bases(
        &c,
        t,
        p,
        0.01 * cx.get("humidity"),
        crest,
        0.01 * cx.get("kept"),
    )?;
    let up = rising(&c, t, p, vapour_of(&c, t, p, 0.01 * cx.get("humidity"))?)?;
    let ridge_z = |x: f64| -6200.0 + 500.0 * noise(seed, v(x / 5e3, 0.0, 0.0), 3);
    let height = |x: f64, z: f64| {
        let s = z - ridge_z(x);
        let k = if s > 0.0 {
            step(4300.0, 0.0, s)
        } else {
            step(-7000.0, 0.0, s)
        };
        let side = ridged(seed + 1, x, z, 3400.0);
        25.0 * noise(seed + 9, v(x, 0.0, z) * (1.0 / 500.0), 4)
            + 90.0 * step(420.0, 60.0, x.hypot(z))
            + k * (crest * 0.80 + 620.0 * (side - 0.45))
            + 260.0 * step(0.02, 0.4, k) * (side - 0.3)
    };
    let ground = vista(WALL, (2.0, 3.5e4), (1000, 620), height);
    let mut primitives = painted(
        &ground,
        |p, n| {
            let line = 900.0 + 150.0 * noise(seed + 6, p * (1.0 / 400.0), 4);
            if n.y < 0.72 && p.y > 500.0 {
                2
            } else if p.y > line || p.y < 110.0 {
                1
            } else {
                0
            }
        },
        vec![
            stuff::hillside(5431)?,
            earth(
                &[[0.07, 0.085, 0.032], [0.14, 0.15, 0.06]],
                60.0,
                0.9,
                0.2,
                5432,
            )?,
            stuff::cliff("rock_limestone", 5403)?,
        ],
    )?;
    let rng = Rng::new(seed, 0xF0E2);
    let trees: Vec<(V, f64)> = (0..5000u32)
        .filter_map(|i| {
            let u = |k| rng.uniform_f64(i, 0, k);
            let r = 90.0 + 2700.0 * u(0).powf(1.1);
            let a = 1.7 * (u(1) - 0.5);
            let (x, z) = (r * a.sin(), -r * a.cos());
            (noise(seed + 5, v(x, 0.0, z) * (1.0 / 210.0), 3) > 0.08)
                .then(|| (v(x, height(x, z) - 0.4, z), 9.0 + 12.0 * u(2)))
        })
        .collect();
    primitives.extend(conifers(&rng, 80, &trees, |_| v(0.0, 0.0, 0.0))?);
    let wind = cx.get("wind");
    let sigma = murk(
        up.gain * 0.01 * cx.get("kept").max(1.0) * (crest - before).max(50.0),
        DROP,
    );
    let lands = Sheet::new([-11e3, -13e3], [11e3, -3000.0], [560, 340], height);
    let field = move |q: V| {
        let s = q.z - ridge_z(q.x);
        let land = lands.at(q.x, q.z);
        // Air flows over the ridge and follows the ground down; its streamlines sink with it.
        let over = q.y - land;
        let deep = 480.0
            + 130.0
                * noise(
                    seed + 3,
                    v(q.x / 2600.0, 0.0, (s - wind * cx.time) / 2600.0),
                    3,
                );
        // Before the crest there is cloud above the lower base, behind it only down to the higher one.
        let fall = step(-300.0, 700.0, s);
        let base =
            before + (behind - before) * fall + 90.0 * noise(seed + 4, q * (1.0 / 420.0), 3) * fall;
        let bulge = puffs(
            seed + 5,
            v(q.x, 1.5 * q.y, q.z - wind * cx.time) * (1.0 / 560.0),
        );
        let top = deep - over + 330.0 * (bulge - 0.45);
        let far = step(-6500.0, -4500.0, s);
        (top / 70.0).clamp(0.0, 1.0) * ((q.y - base) / 70.0).clamp(0.0, 1.0) * far
    };
    let cloud = vapour(
        (v(-11e3, 350.0, -13e3), v(11e3, 2700.0, -3000.0)),
        [420, 90, 260],
        sigma,
        field,
    )?;
    Ok(Parts {
        primitives,
        volumes: vec![cloud, clear_air(1.0)?],
        ..Parts::default()
    })
}

/// Wind at the top of the grass (m/s) when the mast at 10 m shows `mean`.
///
/// Terms: PH-09-004
fn at_grass(mean: f64, high: f64, k: f64) -> Result<(f64, f64), String> {
    // Grass moves the ground up by 0.7 and has the roughness 0.12 of its height (Brutsaert 1982, rounded,
    // unverified).
    let (lift, rough) = (0.7 * high, 0.12 * high);
    let star = mean * k / ((10.0 - lift) / rough).ln();
    let u = log_wind_speed(
        Velocity::new(star),
        Length::new(rough),
        Length::new(high - lift),
        Dimensionless::new(k),
    )
    .map_err(text)?;
    Ok((u.value(), star))
}

fn gusts(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let mean = cx.get("wind");
    let high = cx.get("grass");
    let (slow, star) = at_grass(mean, high, cx.si("atmos.local_winds.von_karman")?)?;
    // Records of the wind on lines two gusts apart. The gusts are carried along by the wind at their height.
    let rate = 8.0;
    let lines: Vec<Vec<f64>> = (0..14u64)
        .map(|k| {
            synthesize_gusts(&GustSettings {
                mean_wind: Velocity::new(mean),
                friction_velocity: Velocity::new(star),
                height: Length::new(10.0),
                sample_rate: Frequency::new(rate),
                samples: 1600,
                band_low: Frequency::new(0.02),
                band_high: Frequency::new(2.0),
                modes: 60,
                seed: seed * 100 + k,
                direction: Dimensionless::new(0.0),
            })
            .map(|g| g.fluctuation.iter().map(|u| u.value()).collect())
            .map_err(text)
        })
        .collect::<Result<_, _>>()?;
    let wide = 9.0;
    let gust = |x: f64, z: f64| {
        let q = (z / wide + 40.0).rem_euclid(14.0);
        let (i, f) = (q as usize, q.fract());
        let t = (cx.time - x / mean + 100.0) * rate;
        let at = |line: &Vec<f64>| {
            let t = t.rem_euclid(1599.0);
            let j = t as usize;
            line[j] + (line[j + 1] - line[j]) * t.fract()
        };
        // Weights whose squares add up to one keep the strength of the gusts.
        let (s, c) = (0.5 * PI * f).sin_cos();
        c * at(&lines[i]) + s * at(&lines[(i + 1) % 14])
    };
    let rng = Rng::new(seed, 0x64A5);
    let hill = |x: f64, z: f64| {
        1.7 * noise(seed + 1, v(x, 0.0, z) * (1.0 / 45.0), 3)
            + 5.0 * step(25.0, 160.0, -z) * (0.5 + noise(seed + 2, v(x, 0.0, z) * (1.0 / 120.0), 3))
    };
    // Tufts: bent blades and stalks with ears, for several strengths of the wind.
    let bends = 7u32;
    let blade = |bend: f64, set: u32| {
        let mut s = Surf::default();
        for i in 0..26u32 {
            let u = |k| rng.uniform_f64(i, 50 + set, k);
            let (sin, cos) = (2.0 * PI * u(0)).sin_cos();
            let foot = v(0.11 * u(1).sqrt() * cos, 0.0, 0.11 * u(1).sqrt() * sin);
            let long = 0.62 + 0.42 * u(2);
            let own = 0.5 * (u(3) - 0.5);
            let side = 0.5 * (u(4) - 0.5);
            let n = 7;
            // The blade turns evenly from its foot towards the wind.
            let last = bend * (0.8 + 0.4 * u(5));
            let mut p = foot;
            let mut path = vec![p];
            for j in 1..=n {
                let a = last * f64::from(j) / f64::from(n);
                let d = v(a.sin() + own * 0.4, a.cos().max(-0.2), side * 0.5).normalized();
                p = p + d * (long / f64::from(n));
                path.push(p);
            }
            let ear = i % 4 == 0;
            let half = if ear { 0.0014 } else { 0.0036 };
            let across = v(-sin, 0.0, cos);
            s.add(Surf::grid(1, n as usize, false, |a, b| {
                let j = (b * f64::from(n)).round() as usize;
                let w = if ear && j + 1 >= n as usize {
                    0.006
                } else {
                    half * (1.0 - 0.8 * b * b)
                };
                path[j] + across * (w * (2.0 * a - 1.0))
            }));
        }
        shared(s, false)
    };
    let kinds: Vec<_> = (0..bends * 3)
        .map(|k| {
            blade(
                1.75 * f64::from(k % bends) / f64::from(bends - 1) + 0.08,
                k / bends,
            )
        })
        .collect::<Result<_, _>>()?;
    let stiff = cx.get("stiff");
    let tufts: Vec<HerdCopy> = (0..150_000u32)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, 0, k);
            // Even over the picture: more tufts near the eye.
            let z = 8.6 - 88.0 * u(0).powf(1.9);
            let x = (2.0 + 0.62 * (10.0 - z)) * (2.0 * u(1) - 1.0);
            // Drag grows with the square of the wind; the blade lies flat for much more than `stiff`.
            // The strength of the gusts hardly changes with the height near the ground, the mean does.
            let now = (slow + gust(x, z)).max(0.0);
            let angle = 1.75 * (1.0 - (-(now / stiff).powi(2)).exp());
            let k = (angle / 1.75 * f64::from(bends - 1) + u(2))
                .floor()
                .min(f64::from(bends - 1));
            HerdCopy {
                mesh: k as u32 + bends * ((u(3) * 3.0) as u32 % 3),
                rotation: upright(v(0.0, 1.0, 0.0), 0.7 * (u(4) - 0.5)),
                scale: high * (0.85 + 0.3 * u(5)),
                position: v(x, hill(x, z) - 0.01, z),
            }
        })
        .collect();
    let ground = vista(
        ([0.0, 0.0, 10.0], [0.0, 0.0, 0.0]),
        (0.15, 2500.0),
        (400, 260),
        |x, z| {
            let far = step(-90.0, -700.0, z);
            hill(x, z) + far * (28.0 + 30.0 * noise(seed + 3, v(x, 0.0, z) * (1.0 / 420.0), 4))
        },
    );
    let mut primitives = painted(
        &ground,
        |p, _| usize::from(p.z < -110.0),
        vec![
            earth(
                &[[0.05, 0.055, 0.02], [0.10, 0.10, 0.04]],
                1.5,
                0.02,
                0.01,
                5441,
            )?,
            stuff::hillside(5442)?,
        ],
    )?;
    primitives.push(herd(
        kinds,
        tufts,
        stuff::leaf(
            &[
                [0.10, 0.125, 0.035],
                [0.20, 0.205, 0.075],
                [0.33, 0.29, 0.14],
            ],
            5443,
        )?,
    ));
    Ok(primitives.into())
}

/// Share of the water of a cloud in drops of more than 0.1 mm, and the mean radius (by mass over cross-section)
/// of those, after the drops have met for `time` seconds. `load` kg/m³ in drops of the radius `r`.
///
/// Terms: PH-09-018
fn grown(load: f64, r: f64, time: f64) -> Result<(f64, f64, f64), String> {
    let mass = |r: f64| 4.0 / 3.0 * PI * 1000.0 * r.powi(3);
    let first = mass(2e-6);
    let grid = MassGrid::geometric(Mass::new(first), Dimensionless::new(2f64.sqrt()), 100)
        .map_err(text)?;
    let own = mass(r);
    let at = |k: usize| first * 2f64.powf(0.5 * k as f64);
    // Exponential spectrum around the mean mass.
    let mut numbers: Vec<f64> = (0..100)
        .map(|k| {
            let m = at(k);
            let (lo, hi) = (m * 2f64.powf(-0.25), m * 2f64.powf(0.25));
            (-lo / own).exp() - (-hi / own).exp()
        })
        .collect();
    let sum: f64 = numbers.iter().enumerate().map(|(k, n)| n * at(k)).sum();
    numbers.iter_mut().for_each(|n| *n *= load / sum);
    let given: Vec<_> = numbers.iter().map(|&n| Quantity::new(n)).collect();
    let mut s = BinnedSpectrum::new(grid, &given).map_err(text)?;
    // Golovin (1963): 1.5 m³/(kg s) for drops of a cloud (cited from memory, unverified).
    let kernel = GolovinKernel {
        rate: Quantity::new(1.5),
    };
    let steps = 240;
    for _ in 0..steps {
        s.step_rk4(&kernel, Time::new(time / f64::from(steps)))
            .map_err(text)?;
    }
    let (mut rain, mut all, mut squares, mut count) = (0.0, 0.0, 0.0, 0.0);
    for (k, n) in s.numbers().iter().enumerate() {
        let n = n.value();
        let m = at(k);
        let r = (m / (4.0 / 3.0 * PI * 1000.0)).cbrt();
        all += n * m;
        count += n;
        if r > 1e-4 {
            rain += n * m;
            squares += n * r * r;
        }
    }
    let mean = if rain > 0.0 {
        // Σ n r³ over Σ n r².
        rain / (4.0 / 3.0 * PI * 1000.0) / squares
    } else {
        1e-4
    };
    Ok((rain / all, mean, count))
}

fn shower(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let c = moist(cx)?;
    let (t, p) = (273.15 + cx.get("air"), 101_325.0);
    let up = rising(&c, t, p, vapour_of(&c, t, p, 0.01 * cx.get("humidity"))?)?;
    let tall = 1e3 * cx.get("tall");
    // Vapour that settles on the given number of drops, then drops that meet.
    let mixed = 0.35;
    let load = mixed * up.gain * 0.5 * tall;
    let radius = (3.0 * load / (4.0 * PI * 1000.0 * 1e6 * cx.get("drops"))).cbrt();
    let (share, drop, _) = grown(load, radius, 60.0 * cx.get("minutes"))?;
    let g = cx.si("env.planet.surface_gravity")?;
    let fall = terminal_velocity_sphere(
        Length::new(2.0 * drop),
        Density::new(1000.0),
        Density::new(1.15),
        Quantity::new(1.81e-5),
        Acceleration::new(g),
    )
    .map_err(text)?
    .value();
    let rain = murk(load * share, drop);
    let thick = murk(load * (1.0 - share), radius);
    let middle = v(-300.0, 0.0, -8200.0);
    let heaps: [(f64, f64, f64, f64); 6] = [
        (0.0, 0.0, 1500.0, 1.0),
        (-1500.0, 500.0, 1050.0, 0.62),
        (1450.0, -300.0, 1150.0, 0.74),
        (2750.0, 500.0, 800.0, 0.42),
        (-2700.0, -200.0, 800.0, 0.34),
        (700.0, 900.0, 900.0, 0.5),
    ];
    let base = up.base;
    let field = move |p: V| {
        let y = p.y - base;
        if y < 0.0 {
            return 0.0;
        }
        let q = p - middle;
        let top = heaps
            .iter()
            .map(|(x, z, r, h)| {
                let d2 = ((q.x - x).powi(2) + (q.z - z).powi(2)) / (r * r);
                // Towers lean and narrow upwards.
                tall * h * (1.0 - d2.powf(1.4))
            })
            .fold(-1e4, f64::max);
        let bulge = puffs(seed, v(p.x, 1.1 * p.y - 2.0 * cx.time, p.z) * (1.0 / 950.0));
        let d = top - y + 1500.0 * (bulge - 0.5);
        (d / 90.0).clamp(0.0, 1.0)
            * (y / 50.0).clamp(0.0, 1.0)
            * (0.25 + 0.75 * (y / 900.0).min(1.0))
    };
    let high = base + 1.35 * tall;
    let cloud = vapour(
        (v(-4600.0, base - 40.0, -10.6e3), v(4300.0, high, -5900.0)),
        [230, 110, 125],
        thick,
        field,
    )?;
    let wind = cx.get("wind");
    let curtain = vapour(
        (v(-3200.0, 0.0, -9800.0), v(2600.0, base + 250.0, -6600.0)),
        [230, 40, 130],
        rain,
        |p| {
            // Drops from the base have been carried along on the way down.
            let back = wind * (base - p.y).max(0.0) / fall;
            let q = v(p.x - middle.x + back, 0.0, p.z - middle.z);
            let streak = 0.5
                + 1.3
                    * noise(
                        seed + 3,
                        v((q.x - wind * cx.time) / 330.0, p.y / 9e3, q.z / 330.0),
                        4,
                    );
            let d = 1.0 - (q.x / 1150.0).powi(2) - (q.z / 1050.0).powi(2) + 0.5 * (streak - 0.5);
            (d * 2.2).clamp(0.0, 1.0) * streak.clamp(0.08, 1.4)
        },
    )?;
    let sea = vista(SHOWER, (1.2, 6e4), (900, 560), |x, z| {
        let r = x.hypot(z - 0.0);
        let k = step(9000.0, 500.0, r);
        k * 0.9 * noise(seed + 11, v(x / 26.0 - 0.1 * cx.time, 0.0, z / 11.0), 4)
    });
    Ok(Parts {
        primitives: vec![sea.round(water(water_colour(0.15, 0.0), 7.0, 0.22, 0.07, 5451)?)?],
        volumes: vec![cloud, curtain, clear_air(1.0)?],
        ..Parts::default()
    })
}

const SEED: crate::Input = input("seed", "地形と乱れの種", "1", 1.0, 0.0, 999.0);

const fn wide(view: ([f64; 3], [f64; 3]), fov: f64, light: Light) -> View {
    View::new(view.0, view.1, fov, light)
}

pub(super) const RIDGES: Phenomenon = Phenomenon {
    id: "hazy_ridges",
    label: "もやにかすむ山並み",
    group: Group::Air,
    terms: &["PH-09-023", "PH-08-023"],
    about: "遠い尾根ほど、間の空気が散らした光が重なって淡く青白く見える。空気の分子の散乱と、湿度でふくらむ細かい粒（もや）の散乱を、山までの道のりにそって計算する。もやの濃さは湿度の式で、吸湿の指数と波長の指数は代表値。山の形は乱数",
    inputs: &[
        input("humidity", "湿度", "%", 40.0, 0.0, 98.0),
        input("scale", "もやの厚さ", "km", 1.2, 0.2, 5.0),
        SEED,
    ],
    duration: None,
    view: wide(HAZE, 42.0, Light::Sky(20.0, 200.0)),
    build: haze,
};

pub(super) const BREEZE_FRONT: Phenomenon = Phenomenon {
    id: "sea_breeze_front",
    label: "海風の先に並ぶ雲",
    group: Group::Air,
    terms: &["PH-09-005"],
    about: "昼、陸は海より早く温まり、海から涼しい風が入る。海風の先では陸の暖かい空気が持ち上げられて雲が海岸にそって並び、その後ろの海側は晴れる。陸と海の温度と風を一日分解いて先端の位置を求め（先端は風と同じ速さで進み、押す空気の層は厚さ 500 m・幅 50 km とする。代表値）、雲の底の高さは気温と湿度から求める。雲の高さは代表値、雲と地面の形は乱数で、上昇する流れは解かない",
    inputs: &[
        input("hour", "日の出からの時間", "時間", 7.5, 0.0, 12.0),
        input("flux", "昼の熱の強さ", "W/m²", 300.0, 50.0, 600.0),
        input("air", "気温", "℃", 26.0, 5.0, 40.0),
        input("humidity", "湿度", "%", 58.0, 20.0, 95.0),
        input("tall", "雲の厚さ", "m", 900.0, 200.0, 2500.0),
        SEED,
    ],
    duration: Some(1200.0),
    view: wide(BREEZE, 48.0, Light::Sky(48.0, 150.0)),
    build: breeze,
};

pub(super) const RIDGE_CLOUDS: Phenomenon = Phenomenon {
    id: "ridge_clouds",
    label: "谷風が尾根に作る雲",
    group: Group::Air,
    terms: &["PH-09-006", "PH-09-039", "PH-09-038"],
    about: "昼、日の当たる斜面で温まった空気が斜面を昇り、尾根の上で雲になる。谷の上は晴れたまま。雲の底は、標準大気の谷の気温から空気が乾いたまま冷えて湿度が 100 % になる高さ。中の水の量は湿った空気と乾いた空気の冷え方の差から求める。斜面の風が下向きの時刻には雲を出さない。雲の厚さは代表値、山と雲の形は乱数で、流れは解かない",
    inputs: &[
        input("hour", "時刻", "時", 13.0, 0.0, 23.9),
        input("warmer", "標準大気より暖かい分", "K", 9.0, -10.0, 20.0),
        input("humidity", "谷の湿度", "%", 52.0, 20.0, 95.0),
        input("tall", "雲の厚さ", "m", 600.0, 100.0, 2000.0),
        SEED,
    ],
    duration: Some(300.0),
    view: wide(VALLEY, 50.0, Light::Sky(50.0, 215.0)),
    build: valley,
};

pub(super) const FOEHN: Phenomenon = Phenomenon {
    id: "foehn_wall",
    label: "フェーンの壁雲",
    group: Group::Air,
    terms: &["PH-09-007"],
    about: "湿った風が山の向こう側を昇って雲になり、雨を落とす。尾根を越えて下る空気は、水を失った分だけ早く乾いて温まり、雲は尾根のすぐ下で消える。手前からは、尾根に白い壁がかぶさって見える。向こうの雲の底と、こちらで雲の消える高さは、湿った空気の温度の式から求める。落ちずに残る水の割合は代表値、山と雲の形は乱数で、流れは解かない",
    inputs: &[
        input("air", "風上のふもとの気温", "℃", 18.0, 0.0, 35.0),
        input("humidity", "風上の湿度", "%", 72.0, 30.0, 98.0),
        input("kept", "雨にならずに残る水", "%", 30.0, 0.0, 100.0),
        input("wind", "尾根の風", "m/s", 15.0, 0.0, 40.0),
        SEED,
    ],
    duration: Some(120.0),
    view: wide(WALL, 46.0, Light::Sky(38.0, 130.0)),
    build: wall,
};

pub(super) const GRASS: Phenomenon = Phenomenon {
    id: "gusts_on_grass",
    label: "草原を渡る風",
    group: Group::Air,
    terms: &["PH-09-066", "PH-09-004"],
    about: "風の息が草をなびかせ、波のように渡っていく。10 m の高さの風から、草の頂の風を対数の分布で求め、息は測定にもとづく風のゆらぎの強さの分布から作る（乱数）。息は形を変えずに風に流されるとした。息の強さは地面の近くでも変わらないとした。草は風の力（速さの二乗）で曲がり、曲がりにくさは代表値。息の横の幅と、草の配置は決めた値と乱数。草が揺れ返す動きは入れない",
    inputs: &[
        input("wind", "10 m の高さの風", "m/s", 8.0, 1.0, 20.0),
        input("grass", "草の高さ", "m", 0.6, 0.2, 1.2),
        input("stiff", "草が大きく曲がる風", "m/s", 1.9, 0.5, 8.0),
        SEED,
    ],
    duration: Some(8.0),
    view: View::new(
        [0.0, 3.2, 12.0],
        [0.0, 1.0, -8.0],
        44.0,
        Light::Sky(24.0, 215.0),
    ),
    build: gusts,
};

pub(super) const WARM_RAIN: Phenomenon = Phenomenon {
    id: "warm_rain",
    label: "暖かい海のにわか雨",
    group: Group::Air,
    terms: &["PH-09-015", "PH-09-017", "PH-09-018"],
    about: "凍らない雲の中で、水蒸気がついて育った雲粒どうしが、ぶつかって合わさり雨粒になる。雲粒の大きさは昇る空気から出る水の量と粒の数から、合わさって育つ雨粒の割合と大きさは衝突の式を時間で解いて求め、雲の濃さと雨の幕の濃さにする。粒の数を増やす（空気が汚れる）と雨になりにくい。まわりの空気と混ざって残る水の割合、衝突の速さ、雲の形は代表値と乱数",
    inputs: &[
        input("air", "気温", "℃", 28.0, 10.0, 35.0),
        input("humidity", "湿度", "%", 78.0, 40.0, 98.0),
        input("tall", "雲の厚さ", "km", 3.0, 0.5, 5.0),
        input("drops", "雲粒の数", "個/cm³", 80.0, 20.0, 1500.0),
        input("minutes", "雲ができてからの時間", "分", 30.0, 1.0, 60.0),
        input("wind", "風", "m/s", 4.0, 0.0, 20.0),
        SEED,
    ],
    duration: Some(300.0),
    view: wide(SHOWER, 44.0, Light::Sky(34.0, 140.0)),
    build: shower,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn cx(e: &'static Phenomenon) -> Cx<'static> {
        Cx::new(crate::library::params(), e.inputs, &[], 0.0).unwrap()
    }

    /// 125 m for each kelvin between the temperature and the dew point; the dew point of Magnus.
    #[test]
    fn clouds_begin_where_the_rule_of_thumb_puts_them() {
        let c = moist(&cx(&BREEZE_FRONT)).unwrap();
        let (t, p) = (299.15, 101_325.0);
        let up = rising(&c, t, p, vapour_of(&c, t, p, 0.58).unwrap()).unwrap();
        let g = 0.58f64.ln() + 17.62 * 26.0 / (243.12 + 26.0);
        let dew = 243.12 * g / (17.62 - g);
        assert!(
            (up.base / (125.0 * (26.0 - dew)) - 1.0).abs() < 0.04,
            "{}",
            up.base
        );
        // Adiabatic water of a warm cloud: about 2 g/m³ for each kilometre.
        assert!((1.5e-6..2.8e-6).contains(&up.gain), "{}", up.gain);
    }

    /// The warming is the latent heat of what rained out, and behind the ridge the base is higher.
    #[test]
    fn the_foehn_is_warmer_and_drier() {
        let c = moist(&cx(&FOEHN)).unwrap();
        let (before, behind, warm) = foehn_bases(&c, 291.15, 95_000.0, 0.72, 1500.0, 0.3).unwrap();
        assert!(before < behind && behind < 1700.0, "{before} {behind}");
        // Rise dry to the base, then wet at about 5 K/km, and fall dry: the difference, less the part kept.
        let wet = moist_adiabatic_lapse_rate(
            &c,
            &saturation_pressure,
            Temperature::new(283.0),
            Pressure::new(85_000.0),
        )
        .unwrap()
        .value();
        let want = 0.7 * (0.00976 - wet) * (1500.0 - before);
        assert!((warm / want - 1.0).abs() < 0.15, "{warm} {want}");
        let (_, same, none) = foehn_bases(&c, 291.15, 95_000.0, 0.72, 1500.0, 1.0).unwrap();
        assert!(
            (same / before - 1.0).abs() < 0.03 && none.abs() < 0.2,
            "{same} {none}"
        );
    }

    /// Golovin's kernel: the number falls as `exp(−b L t)`, the water stays.
    #[test]
    fn drops_meet_as_golovin_says() {
        let (load, time) = (1.5e-3, 600.0);
        let (_, _, before) = grown(load, 12e-6, 1e-6).unwrap();
        let (_, _, after) = grown(load, 12e-6, time).unwrap();
        let want = (-1.5 * load * time).exp();
        assert!(
            (after / before / want - 1.0).abs() < 0.03,
            "{} {want}",
            after / before
        );
        // More drops of the same water rain less.
        let clean = grown(load, 16e-6, 1500.0).unwrap().0;
        let dirty = grown(load, 7e-6, 1500.0).unwrap().0;
        assert!(clean > dirty, "{clean} {dirty}");
    }

    /// Koschmieder: haze of 0.1 /km at 0 % and the exponent 1/2 doubles at 75 %.
    #[test]
    fn haze_swells() {
        assert!((swollen(1e-4, 0.5, 0.75) / 2e-4 - 1.0).abs() < 1e-12);
    }

    /// The breeze comes in by day, some tens of kilometres at most (Simpson 1994).
    #[test]
    fn the_breeze_reaches_inland() {
        let c = cx(&BREEZE_FRONT);
        let (near, _) = inland(&c, 7.0).unwrap();
        let (far, wind) = inland(&c, 11.0).unwrap();
        assert!(near < far && (3e3..8e4).contains(&far), "{near} {far}");
        assert!((0.5..12.0).contains(&wind), "{wind}");
    }

    /// The log law read back at 10 m.
    #[test]
    fn grass_feels_a_part_of_the_wind() {
        let (u, star) = at_grass(8.0, 0.6, 0.4).unwrap();
        assert!((star / 0.4 * ((10.0 - 0.42) / 0.072f64).ln() - 8.0).abs() < 1e-9);
        assert!((u / (star / 0.4 * (0.18f64 / 0.072).ln()) - 1.0).abs() < 1e-9);
        assert!(u < 2.0);
    }
}
