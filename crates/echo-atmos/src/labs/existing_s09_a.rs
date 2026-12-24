//! Labs of T-0435: pressure and wind, the foehn, stability, clouds, rain and freezing drops, on
//! the models `us1976`, `moist`, `cloud` and `ice`.

use core::f64::consts::PI;

use echo_core::units::{Dimensionless, Pressure, Quantity as Q, Temperature};
use echo_lab::quick::{
    analytic, converged, curve, fail, integrate, invariant, log_slope, map, measured, path_curve,
    root, solve,
};
use echo_lab::{Lab, LabError, LabOutput, Series};
use echo_params::ParamSet;

use crate::cloud::coalescence::{BinnedSpectrum, GolovinKernel, MassGrid};
use crate::cloud::{CloudConstants, KohlerCurve, growth};
use crate::moist::thermo::{self, MoistThermoConstants};
use crate::moist::{parcel, wind};
use crate::{GeometricAltitude, ice};

const G: f64 = 9.806_65;
const SPIN: f64 = 7.292_115e-5;

/// Vapour pressure over water (Pa), Magnus form with the WMO coefficients.
fn over_water(t: Temperature) -> Pressure {
    let c = t.value() - 273.15;
    Q::new(611.2 * (17.62 * c / (243.12 + c)).exp())
}

/// Vapour pressure over ice (Pa), Magnus form.
fn over_ice(t: Temperature) -> Pressure {
    let c = t.value() - 273.15;
    Q::new(611.2 * (22.46 * c / (272.62 + c)).exp())
}

fn moist() -> MoistThermoConstants {
    MoistThermoConstants {
        gravity: Q::new(G),
        cp_dry: Q::new(1005.0),
        rd: Q::new(287.05),
        rv: Q::new(461.5),
        latent_heat: Q::new(2.5e6),
        reference_pressure: Q::new(1.0e5),
    }
}

fn pressure_and_wind(p: &ParamSet) -> Result<LabOutput, LabError> {
    const P: &[&str] = &["PH-09-001"];
    const W: &[&str] = &["PH-09-002"];
    const E: &[&str] = &["PH-09-003"];
    const B: &[&str] = &["PH-09-010"];
    let slope = p.si_value("atmos.existing_s09_a.pressure_slope")?;
    let latitude = p.si_value("atmos.existing_s09_a.latitude")?;
    let altitude = p.si_value("atmos.existing_s09_a.altitude")?;
    let rough = p.si_value("atmos.existing_s09_a.roughness")?;
    let standard = crate::UsStandardAtmosphere::us1976().map_err(fail)?;
    let press = |z: f64| {
        standard
            .state_at_geometric(GeometricAltitude::new(Q::new(z)))
            .map_or(f64::NAN, |s| s.pressure.value())
    };
    // Weight of the air above, with 6.5 K/km and gravity that fades with height.
    let weighed = {
        let end = solve([101_325.0_f64.ln(), 0.0], 5.0, 1000, |z, _| {
            let r = 6_356_766.0;
            let h = r * z / (r + z);
            [
                -G * (r / (r + z)).powi(2) / (287.053 * (288.15 - 0.0065 * h)),
                0.0,
            ]
        });
        end[1000].1[0].exp()
    };
    // Air set free in a pressure slope: it turns until it blows along the lines of pressure.
    let coriolis = |lat: f64| 2.0 * SPIN * lat.sin();
    let blow = move |slope: f64, lat: f64, drag: f64| {
        let f = coriolis(lat);
        solve([0.0, 0.0], 30.0, 20_000, move |_, y| {
            [
                f * y[1] - drag * y[0],
                -f * y[0] - drag * y[1] + slope / 1.2,
            ]
        })
    };
    let path = blow(slope, latitude, 2e-5);
    let test = blow(0.002, 0.7, 2e-5);
    let last = test[20_000].1;
    let balance = wind::geostrophic_wind(
        wind::pressure_gradient(0.0, -0.002),
        Q::new(1.2),
        Q::new(coriolis(0.7)),
    )
    .map_err(fail)?;
    let start = test[10].1;
    // Wind near the ground turned by friction: Ekman's layer with a mixing of 5 m^2/s.
    let ekman = {
        let (n, h) = (400, 10.0);
        let f = coriolis(0.7);
        let (mut u, mut v) = (vec![10.0; n], vec![0.0; n]);
        let dt = 0.4 * h * h / 5.0;
        for _ in 0..60_000 {
            u[0] = 0.0;
            v[0] = 0.0;
            let (a, b) = (u.clone(), v.clone());
            for i in 1..n - 1 {
                u[i] += dt * (5.0 / (h * h) * (a[i - 1] - 2.0 * a[i] + a[i + 1]) + f * b[i]);
                v[i] +=
                    dt * (5.0 / (h * h) * (b[i - 1] - 2.0 * b[i] + b[i + 1]) - f * (a[i] - 10.0));
            }
        }
        (v[1] / u[1]).atan()
    };
    let near = |z: f64, rough: f64| {
        thermo::wind_speed_log_law(Q::new(0.4), Q::new(rough), Q::new(z), Q::new(0.4))
            .map_or(f64::NAN, |v| v.value())
    };
    // Round low: depth 20 hPa, 400 km across; wind of the balance with the turning.
    let low = |x: f64, y: f64| {
        let r = f64::hypot(x, y).max(1e3);
        let g = 2000.0 * r / 2.0e5_f64.powi(2) * (-0.5 * (r / 2.0e5).powi(2)).exp();
        wind::gradient_wind_speed(
            Q::new(g * slope / 0.002),
            Q::new(1.2),
            Q::new(coriolis(latitude)),
            Q::new(r),
            wind::PressureSystem::Low,
        )
        .map_or(f64::NAN, |v| v.value())
    };
    Ok(LabOutput {
        images: vec![map(
            "wind_of_a_low",
            "低気圧（2000 km 四方）の中の風の速さ（0–30 m/s）",
            (128, 128),
            (0.0, 30.0),
            |x, y| low(2.0e6 * (x - 0.5), 2.0e6 * (y - 0.5)),
        )?],
        series: vec![
            curve(
                "pressure",
                "height (m)",
                "pressure (Pa)",
                (0.0, altitude, 40),
                press,
            ),
            Series::new(
                "path_of_the_wind",
                "speed along the pressure lines (m/s)",
                "speed towards the low (m/s)",
                path.iter()
                    .step_by(50)
                    .take(300)
                    .map(|s| (s.1[0], s.1[1]))
                    .collect(),
            ),
            curve(
                "wind_near_the_ground",
                "height (m)",
                "wind (m/s)",
                (3.0, 100.0, 40),
                |z| near(z, rough),
            ),
        ],
        checks: vec![
            converged(
                "pressure at 5000 m (hPa)",
                P,
                "weight of the air above, step by step",
                press(5000.0) / 100.0,
                weighed / 100.0,
                0.05,
            ),
            measured(
                "height at which half of the pressure is left (m)",
                P,
                "about 5500 m (US Standard Atmosphere 1976)",
                root(4000.0, 7000.0, |z| press(z) - 50_662.5)?,
                5480.0,
                40.0,
            ),
            converged(
                "first push of the wind towards the low over slope / density (1)",
                W,
                "Newton's law before the turning matters",
                start[1] / (300.0 * 0.002 / 1.2),
                1.0,
                0.01,
            ),
            converged(
                "wind along the pressure lines after a week (m/s)",
                E,
                "geostrophic wind, reduced by the small friction",
                last[0],
                balance.east.value() / (1.0 + (2e-5 / coriolis(0.7)).powi(2)),
                1e-3,
            ),
            converged(
                "angle between the wind at the ground and that aloft (rad)",
                B,
                "45 degrees in Ekman's layer (1905)",
                ekman,
                0.25 * PI,
                0.03,
            ),
            analytic(
                "wind at 100 m over that at 10 m above grass (1)",
                B,
                "ln(100 / z0) / ln(10 / z0)",
                near(100.0, 0.03) / near(10.0, 0.03),
                (100.0_f64 / 0.03).ln() / (10.0_f64 / 0.03).ln(),
                1e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Humid air lifted along the path on which condensed water falls out: temperature (K) at `p1`
/// for a parcel that is saturated at `p0` and `t0`; integrated here on its own.
fn lifted(t0: f64, p0: f64, p1: f64) -> f64 {
    let n = 2000;
    solve([t0], (p1 - p0) / f64::from(n), n as usize, move |dp, y| {
        let p = p0 + dp;
        let e = over_water(Q::new(y[0])).value();
        let r = 0.622 * e / (p - e);
        let (rd, l) = (287.05, 2.5e6);
        [(rd * y[0] + l * r) / (p * (1005.0 + l * l * r * 0.622 / (rd * y[0] * y[0])))]
    })[n as usize]
        .1[0]
}

fn mountain(p: &ParamSet) -> Result<LabOutput, LabError> {
    const F: &[&str] = &["PH-09-007"];
    const S: &[&str] = &["PH-09-012"];
    const C: &[&str] = &["PH-09-013"];
    let humidity = p.si_value("atmos.existing_s09_a.humidity")?;
    let crest = p.si_value("atmos.existing_s09_a.crest")?;
    let ground = p.si_value("atmos.existing_s09_a.ground_warming")?;
    let k = moist();
    let es = over_water;
    let water = |t: f64, rh: f64| {
        let e = rh * over_water(Q::new(t)).value();
        0.622 * e / (1.0e5 - e)
    };
    let foehn = |rh: f64, crest: f64| {
        thermo::foehn_pseudo_adiabatic(
            &k,
            &es,
            Q::new(293.15),
            Q::new(1.0e5),
            Q::new(water(293.15, rh)),
            Q::new(crest),
        )
        .map_err(fail)
    };
    let test = foehn(0.8, 7.0e4)?;
    // Own route: dry to the cloud base, moist to the crest, dry down.
    let own = {
        let (tl, pl) = (test.lcl.temperature.value(), test.lcl.pressure.value());
        lifted(tl, pl, 7.0e4) * (1.0e5_f64 / 7.0e4).powf(287.05 / 1005.0)
    };
    // Air pushed up in still air whose temperature falls by 6.5 K/km swings about its level.
    let n2 = thermo::brunt_vaisala_squared_dry(&k, Q::new(288.15), Q::new(0.0065))
        .map_err(fail)?
        .value();
    let swing = solve([100.0, 0.0], 1.0, 2000, |_, y| {
        // Buoyancy from the temperatures of the parcel (9.76 K/km) and of the air around it.
        let (own, air) = (288.15 - G / 1005.0 * y[0], 288.15 - 0.0065 * y[0]);
        [y[1], G * (own - air) / air]
    });
    let period = {
        let c = swing
            .windows(2)
            .filter(|w| w[0].1[0] < 0.0 && w[1].1[0] >= 0.0)
            .map(|w| w[0].0)
            .collect::<Vec<_>>();
        (c[c.len() - 1] - c[0]) / (c.len() - 1) as f64
    };
    // Afternoon air: 6.5 K/km above the ground layer; the parcel starts at the ground.
    let standard = crate::UsStandardAtmosphere::us1976().map_err(fail)?;
    let around = |warm: f64| -> Result<parcel::EnvironmentProfile, LabError> {
        let levels = (0..=60)
            .map(|i| {
                let z = 250.0 * f64::from(i);
                let s = standard
                    .state_at_geometric(GeometricAltitude::new(Q::new(z)))
                    .map_err(fail)?;
                Ok(parcel::EnvironmentLevel {
                    altitude: Q::new(z),
                    pressure: s.pressure,
                    temperature: Q::new(s.temperature.value() + warm),
                    mixing_ratio: Q::new(0.0),
                })
            })
            .collect::<Result<Vec<_>, LabError>>()?;
        parcel::EnvironmentProfile::new(levels).map_err(fail)
    };
    let rise = |ground: f64, rh: f64| -> Result<parcel::ParcelAnalysis, LabError> {
        parcel::analyze_parcel(
            &k,
            &es,
            &around(8.0)?,
            Q::new(ground),
            Q::new(water(ground, rh)),
            Q::new(50.0),
        )
        .map_err(fail)
    };
    let base = |ground: f64, rh: f64| -> Result<f64, LabError> {
        Ok(rise(ground, rh)?
            .lcl_altitude
            .map_or(f64::NAN, |z| z.value()))
    };
    let own_base = {
        // Dry air cools by 9.8 K/km and its dew point falls by 1.8 K/km: about 125 m per kelvin.
        let e = 0.5 * over_water(Q::new(303.15)).value();
        let dew = root(250.0, 303.15, |t| over_water(Q::new(t)).value() - e)?;
        125.0 * (303.15 - dew)
    };
    let day = rise(ground, humidity)?;
    let hot = rise(303.15, 0.55)?;
    Ok(LabOutput {
        series: vec![
            curve(
                "foehn_warming",
                "pressure at the crest (hPa)",
                "warmer behind the mountain by (K)",
                (0.01 * crest, 950.0, 20),
                |c| foehn(humidity, 100.0 * c).map_or(f64::NAN, |f| f.warming.value()),
            ),
            Series::new(
                "rising_air",
                "height (m)",
                "temperature of the parcel (C)",
                day.states
                    .iter()
                    .step_by(4)
                    .map(|s| (s.altitude.value(), s.temperature.value() - 273.15))
                    .collect(),
            ),
            path_curve(
                "swinging_air",
                "time (s)",
                "height above its level (m)",
                &swing,
                0,
            ),
        ],
        checks: vec![
            converged(
                "temperature behind the mountain (K)",
                F,
                "the same path integrated separately",
                test.leeward_temperature.value(),
                own,
                0.1,
            ),
            measured(
                "warming behind a mountain of 3000 m with 80 % humidity (K)",
                F,
                "5-15 K are observed (textbooks)",
                test.warming.value(),
                9.0,
                4.0,
            ),
            converged(
                "period of the swing of displaced air (s)",
                S,
                "2 pi / N",
                period,
                2.0 * PI / n2.sqrt(),
                3.0,
            ),
            converged(
                "cloud base over ground air of 30 C and 50 % (m)",
                C,
                "125 m for each kelvin of the dew point spread (Espy 1836)",
                base(303.15, 0.5)?,
                own_base,
                90.0,
            ),
            measured(
                "energy of rising air on a hot humid day (J/kg)",
                C,
                "1000-4000 J/kg on thunderstorm days",
                hot.cape.value(),
                2500.0,
                1500.0,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Masses (kg), numbers (1/m^3), number before and after, and water (kg/m^3).
type Merged = (Vec<f64>, Vec<f64>, [f64; 2], f64);

fn drops(p: &ParamSet) -> Result<LabOutput, LabError> {
    const N: &[&str] = &["PH-09-014"];
    const D: &[&str] = &["PH-09-015"];
    const R: &[&str] = &["PH-09-017"];
    const M: &[&str] = &["PH-09-018"];
    let dry = p.si_value("atmos.existing_s09_a.nucleus")?;
    let water = p.si_value("atmos.existing_s09_a.cloud_water")?;
    let k = CloudConstants::reference();
    let grain =
        |dry: f64| KohlerCurve::new(&k, Q::new(283.15), Q::new(dry), Q::new(0.61)).map_err(fail);
    let excess = |dry: f64| -> Result<f64, LabError> {
        Ok((grain(dry)?
            .critical_point()
            .map_err(fail)?
            .saturation_ratio
            .value()
            - 1.0)
            * 100.0)
    };
    let mine = grain(dry)?;
    // A drop grows by vapour: r^2 rises evenly.
    let resistance = growth::resistance_terms(
        &k,
        Q::new(283.15),
        Q::new(8.0e4),
        over_water(Q::new(283.15)),
    )
    .map_err(fail)?
    .total();
    let grow = |seconds: f64| {
        solve([1.0e-6], seconds / 2000.0, 2000, move |_, y| {
            [growth::radius_rate(resistance, Q::new(y[0]), Q::new(1.002), Q::new(1.0)).value()]
        })
    };
    let vapour = grow(1200.0);
    let square = |i: usize| vapour[i].1[0].powi(2);
    // Drops that meet and merge: kernel proportional to the summed mass (Golovin 1963).
    let merge = |water: f64, seconds: f64| -> Result<Merged, LabError> {
        let first = 4.0 / 3.0 * PI * 1000.0 * (1.0e-5_f64).powi(3);
        let grid = MassGrid::geometric(Q::new(first / 32.0), Q::new(2.0_f64.powf(0.5)), 72)
            .map_err(fail)?;
        let m: Vec<f64> = grid.masses().iter().map(|m| m.value()).collect();
        // Exponential spectrum with the mean mass of a 10 um drop.
        let raw: Vec<f64> = m.iter().map(|m| m * (-m / first).exp()).collect();
        let sum: f64 = raw.iter().zip(&m).map(|(n, m)| n * m).sum();
        let start: Vec<_> = raw.iter().map(|n| Q::new(n * water / sum)).collect();
        let mut s = BinnedSpectrum::new(grid, &start).map_err(fail)?;
        let before = s.total_number().value();
        let kernel = GolovinKernel { rate: Q::new(1.5) };
        for _ in 0..(seconds / 2.0) as usize {
            s.step_rk4(&kernel, Q::new(2.0)).map_err(fail)?;
        }
        let now: Vec<f64> = s.numbers().iter().map(|n| n.value()).collect();
        Ok((
            m,
            now,
            [before, s.total_number().value()],
            s.total_mass().value(),
        ))
    };
    let shown = merge(water, 900.0)?;
    let test = merge(1.0e-3, 900.0)?;
    let radius = |m: f64| (m / (4.0 / 3.0 * PI * 1000.0)).cbrt();
    let rain = {
        // Fall of a 1 mm drop against the rise of 1 m/s that carries the cloud.
        let v = ice::terminal_velocity_sphere(
            Q::new(2.0e-3),
            Q::new(1000.0),
            Q::new(1.2),
            Q::new(1.8e-5),
            Q::new(G),
        )
        .map_err(fail)?;
        v.value()
    };
    let cloud = ice::terminal_velocity_sphere(
        Q::new(2.0e-5),
        Q::new(1000.0),
        Q::new(1.2),
        Q::new(1.8e-5),
        Q::new(G),
    )
    .map_err(fail)?
    .value();
    Ok(LabOutput {
        series: vec![
            curve(
                "koehler_curve",
                "log10 of the radius of the wet drop (m)",
                "relative humidity in balance (%)",
                (dry.log10() + 0.3, -5.0, 60),
                |r| 100.0 * mine.saturation_ratio(Q::new(10.0_f64.powf(r))).value(),
            ),
            path_curve("growth_by_vapour", "time (s)", "radius (m)", &vapour, 0),
            Series::new(
                "water_after_15_minutes",
                "log10 of the radius (m)",
                "water in the size class (g/m^3)",
                shown
                    .0
                    .iter()
                    .zip(&shown.1)
                    .map(|(m, n)| (radius(*m).log10(), 1e3 * m * n))
                    .collect(),
            ),
        ],
        checks: vec![
            measured(
                "excess humidity that wakes a sulfate nucleus of 100 nm (%)",
                N,
                "0.12-0.2 % (Petters and Kreidenweis 2007 with kappa 0.61)",
                excess(5.0e-8)?,
                0.15,
                0.04,
            ),
            converged(
                "power of the size of the nucleus in that excess (1)",
                N,
                "-3/2 (Koehler 1936)",
                log_slope(&[(1.0e-7, excess(1.0e-7)?), (2.0e-7, excess(2.0e-7)?)]),
                -1.5,
                0.02,
            ),
            converged(
                "gain of the squared radius in the second over the first ten minutes (1)",
                D,
                "growth by vapour: r^2 rises evenly",
                (square(2000) - square(1000)) / (square(1000) - square(0)),
                1.0,
                1e-6,
            ),
            invariant(
                "vapour alone makes no rain drop in twenty minutes (1)",
                R,
                "stays below 30 um; rain needs drops that merge or ice",
                f64::from(u8::from(vapour[2000].1[0] < 3.0e-5)),
                1.0,
                0.0,
            ),
            converged(
                "drops left after 15 minutes of merging over the start (log)",
                M,
                "Golovin: -b L t",
                (test.2[1] / test.2[0]).ln(),
                -1.5 * 1.0e-3 * 900.0,
                0.03,
            ),
            invariant(
                "water in all drops after merging (g/m^3)",
                M,
                "mass conservation",
                1e3 * test.3,
                1.0,
                1e-6,
            ),
            measured(
                "fall of a 2 mm rain drop (m/s)",
                R,
                "6.5 (Gunn and Kinzer 1949)",
                rain,
                6.5,
                0.5,
            ),
            measured(
                "fall of a cloud drop of 10 um radius (cm/s)",
                R,
                "1.2 (Stokes)",
                100.0 * cloud,
                1.21,
                0.05,
            ),
        ],
        warnings: vec![
            "合体の速さは解析解のある簡単な形（Golovin）で、実際の衝突の効率ではない".into(),
        ],
        ..LabOutput::default()
    })
}

/// Homogeneous freezing rate of water (1/m^3/s) near 236 K (Murray et al. 2010, unverified).
fn seeds(t: Temperature) -> ice::NucleationRate {
    Q::new(1e6 * (-4.0106 * t.value() + 967.549).min(200.0).exp())
}

fn freezing(p: &ParamSet) -> Result<LabOutput, LabError> {
    const C: &[&str] = &["PH-09-016"];
    const F: &[&str] = &["PH-09-019"];
    const S: &[&str] = &["PH-09-020"];
    const I: &[&str] = &["PH-09-021"];
    let radius = p.si_value("atmos.existing_s09_a.drop_size")?;
    let air = p.si_value("atmos.existing_s09_a.air_temperature")?;
    // Drops cooled at 1 K per minute: share still liquid.
    let liquid = |radius: f64, end: f64| -> f64 {
        let volume = 4.0 / 3.0 * PI * radius.powi(3);
        let mut a = ice::FreezingAccumulator::new();
        let steps = 4000;
        for i in 0..steps {
            let t = 245.0 + (end - 245.0) * (f64::from(i) + 0.5) / f64::from(steps);
            let dt = (245.0 - end) * 60.0 / f64::from(steps);
            if a.advance(seeds(Q::new(t)), Q::new(volume), Q::new(dt))
                .is_err()
            {
                return f64::NAN;
            }
        }
        a.survival().value()
    };
    let half = |radius: f64| root(230.0, 244.0, |t| liquid(radius, t) - 0.5).map(|t| t - 273.15);
    let excess = |t: f64| over_water(Q::new(t)).value() - over_ice(Q::new(t)).value();
    let peak =
        ice::peak_supersaturation_over_ice(Q::new(240.0), Q::new(272.0), &over_water, &over_ice)
            .map_err(fail)?;
    // Plate crystal of 0.1 mm in air saturated over water.
    let plate = |t: f64, radius: f64| -> Result<f64, LabError> {
        let c = ice::plate_capacitance(Q::new(radius), Q::new(0.05 * radius)).map_err(fail)?;
        let s: Dimensionless = Q::new(over_water(Q::new(t)).value() / over_ice(Q::new(t)).value());
        ice::ice_crystal_mass_rate(
            c,
            s,
            Q::new(t),
            over_ice(Q::new(t)),
            Q::new(0.0227),
            Q::new(2.0e-5),
            Q::new(461.5),
            Q::new(2.834e6),
        )
        .map(|m| m.value())
        .map_err(fail)
    };
    let disc = ice::plate_capacitance(Q::new(1.0), Q::new(1e-6))
        .map_err(fail)?
        .value();
    let icing = |t: f64, water: f64| {
        ice::icing::surface_icing(
            Q::new(water),
            Q::new(80.0),
            Q::new(0.5),
            Q::new(1.0),
            Q::new(300.0),
            Q::new(t),
            Q::new(273.15),
            Q::new(4218.0),
            Q::new(3.337e5),
        )
    };
    let frozen = |t: f64, w: f64| icing(t, w).map_or(f64::NAN, |s| s.freezing_fraction.value());
    let caught = icing(263.15, 5e-4).map_err(fail)?;
    Ok(LabOutput {
        images: vec![map(
            "rime_and_glaze",
            "80 m/s で飛ぶ翼に付く水のうち、その場で凍る割合（0–1）。横は気温 -20〜0 ℃、縦は雲の水 0–2 g/m³",
            (160, 128),
            (0.0, 1.0),
            |x, y| frozen(253.15 + 19.99 * x, 2.0e-3 * y),
        )?],
        series: vec![
            curve(
                "drops_still_liquid",
                "temperature (C)",
                "share still liquid (1)",
                (-40.0, -33.0, 70),
                |t| liquid(radius, t + 273.15),
            ),
            curve(
                "crystal_growth",
                "temperature (C)",
                "mass gained by a 0.2 mm plate (kg/s)",
                (-30.0, -1.0, 58),
                |t| plate(t + 273.15, 1e-4).unwrap_or(f64::NAN),
            ),
            curve(
                "frozen_share",
                "cloud water (g/m^3)",
                "share that freezes at once (1)",
                (0.05, 2.0, 40),
                |w| frozen(air, w * 1e-3),
            ),
        ],
        checks: vec![
            measured(
                "temperature at which half of the cloud drops of 10 um are frozen (C)",
                F,
                "-36 to -38 C without any nuclei",
                half(1.0e-5)?,
                -36.7,
                1.0,
            ),
            converged(
                "later freezing of drops ten times smaller (K)",
                S,
                "ln(1000) over the steepness 4.01 per kelvin of the rate",
                half(1.0e-5)? - half(1.0e-6)?,
                1000.0_f64.ln() / 4.0106,
                0.03,
            ),
            measured(
                "temperature of the largest vapour excess over ice (C)",
                C,
                "-12 C: crystals grow at the cost of the drops (Wegener, Bergeron, Findeisen)",
                peak.temperature.value() - 273.15,
                -11.8,
                0.4,
            ),
            converged(
                "the same by a direct search (Pa)",
                C,
                "largest difference of the two curves",
                (0..3200)
                    .map(|i| excess(240.0 + 0.01 * f64::from(i)))
                    .fold(0.0, f64::max),
                peak.difference.value(),
                1e-3,
            ),
            analytic(
                "electrical size of a thin disc over its radius (1)",
                C,
                "2 / pi",
                disc,
                2.0 / PI,
                1e-3,
            ),
            invariant(
                "ice plus water that runs off over the water caught (1)",
                I,
                "mass balance",
                (caught.ice_mass_flux.value() + caught.runoff_flux.value())
                    / caught.impingement_flux.value(),
                1.0,
                1e-12,
            ),
            invariant(
                "cold thin cloud makes rime, warm wet cloud makes glaze (1)",
                I,
                "all drops freeze at once, or part of the water flows",
                f64::from(u8::from(
                    frozen(253.15, 1e-4) > 0.999 && frozen(271.15, 2e-3) < 0.3,
                )),
                1.0,
                0.0,
            ),
            analytic(
                "ice on the wing in 10 minutes at -10 C, frozen share times catch (kg/m^2)",
                I,
                "integral of the constant rate",
                integrate(0.0, 600.0, 10, |_| caught.ice_mass_flux.value()),
                600.0 * caught.freezing_fraction.value() * 5e-4 * 80.0 * 0.5,
                1e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "atmos.pressure_and_wind",
            title: "気圧、気圧傾度風、地衡風、大気境界層",
            terms: &["PH-09-001", "PH-09-002", "PH-09-003", "PH-09-010"],
            params: &[
                "atmos.existing_s09_a.pressure_slope",
                "atmos.existing_s09_a.latitude",
                "atmos.existing_s09_a.altitude",
                "atmos.existing_s09_a.roughness",
            ],
            run: pressure_and_wind,
        },
        Lab {
            id: "atmos.rising_air",
            title: "フェーン、大気安定度、対流雲",
            terms: &["PH-09-007", "PH-09-012", "PH-09-013"],
            params: &[
                "atmos.existing_s09_a.humidity",
                "atmos.existing_s09_a.crest",
                "atmos.existing_s09_a.ground_warming",
            ],
            run: mountain,
        },
        Lab {
            id: "atmos.cloud_drops",
            title: "雲凝結核、雲粒の成長、合体、降水",
            terms: &["PH-09-014", "PH-09-015", "PH-09-017", "PH-09-018"],
            params: &[
                "atmos.existing_s09_a.nucleus",
                "atmos.existing_s09_a.cloud_water",
            ],
            run: drops,
        },
        Lab {
            id: "atmos.freezing_drops",
            title: "氷晶、凍結、過冷却、着氷",
            terms: &["PH-09-016", "PH-09-019", "PH-09-020", "PH-09-021"],
            params: &[
                "atmos.existing_s09_a.drop_size",
                "atmos.existing_s09_a.air_temperature",
            ],
            run: freezing,
        },
    ]
}
