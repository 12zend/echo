//! Phase functions of drops and ice crystals, computed once per process.

use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use echo_core::rng::Rng;
use echo_core::units::Length;
use echo_light::integrator::extended::{Phase, Settled, SpectralPhase, SunSky};
use echo_light::volume::HenyeyGreenstein;
use echo_light::volume::heterogeneous::TabulatedPhase;
use echo_optmat::droplet_optics::phase::mixture_phase;
use echo_optmat::fresnel::ComplexIor;
use echo_optmat::ice_halo::{HaloModel, HexPrism, OrientationDistribution, TraceConfig};
use echo_optmat::transparent::table::SpectralTable;
use rayon::prelude::*;

use crate::library;

fn cached(
    key: String,
    make: impl FnOnce() -> Result<SpectralPhase, String>,
) -> Result<Phase, String> {
    static KNOWN: OnceLock<Mutex<HashMap<String, Arc<SpectralPhase>>>> = OnceLock::new();
    let known = KNOWN.get_or_init(Mutex::default);
    let hit = known
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .get(&key)
        .cloned();
    let table = match hit {
        Some(t) => t,
        None => {
            let t = Arc::new(make()?);
            known
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(key, t.clone());
            t
        }
    };
    Ok(Phase::Table(table))
}

/// Water drops of the mean radius `radius` (m) with a relative spread, by Mie theory. Unpolarized.
///
/// Terms: PH-08-014, PH-08-053, PH-08-055
pub(crate) fn drops(radius: f64, spread: f64) -> Result<Phase, String> {
    cached(format!("drops {radius} {spread}"), || {
        let water = library::clear("water")?;
        // Nodes per degree must resolve the forward peak and the bow, both of the width x^(-2/3).
        let x = 2.0 * PI * radius / 0.55e-6;
        let nodes = ((8.0 * x.powf(2.0 / 3.0)) as usize).clamp(721, 3601);
        // Fine nodes near the forward direction, where the diffraction peak has the width 1/x.
        let thetas: Vec<f64> = (0..nodes)
            .map(|i| {
                let u = i as f64 / (nodes - 1) as f64;
                PI * (0.25 * u.powi(3) + 0.75 * u)
            })
            .collect();
        let sizes: Vec<(Length, f64)> = (-4..=4)
            .map(|i| {
                let t = f64::from(i) / 2.0;
                (
                    Length::new(radius * (1.0 + spread * t)),
                    (-0.5 * t * t).exp(),
                )
            })
            .collect();
        let tables = (0..20)
            .into_par_iter()
            .map(|i| {
                let nm = 370.0 + 20.0 * f64::from(i);
                let l = Length::new(nm * 1e-9);
                let n = water.refractive_index(l).map_err(|e| format!("{e:?}"))?;
                let m = mixture_phase(&sizes, l, ComplexIor { n, k: 0.0 }, 1.0, &thetas)
                    .map_err(|e| format!("{e:?}"))?;
                let mut mu: Vec<f64> = thetas.iter().rev().map(|t| t.cos()).collect();
                mu[0] = -1.0;
                mu[nodes - 1] = 1.0;
                let p: Vec<f64> = m.differential.iter().rev().map(|a| a.value()).collect();
                let t = TabulatedPhase::new(&mu, &p).map_err(|e| format!("{e:?}"))?;
                Ok((nm, t))
            })
            .collect::<Result<Vec<_>, String>>()?;
        SpectralPhase::new(tables).map_err(|e| format!("{e:?}"))
    })
}

/// Hexagonal ice columns in all orientations, by ray tracing, with the forward diffraction peak
/// left out (that light goes on as if it had not been scattered).
///
/// Terms: PH-08-054
pub(crate) fn ice() -> Result<Phase, String> {
    cached("ice".into(), || {
        let table = ice_index()?;
        let shape = HexPrism::column(Length::new(20e-6), Length::new(60e-6))
            .map_err(|e| format!("{e:?}"))?;
        let trace = TraceConfig {
            max_internal_hits: 12,
            min_power: 1e-4,
        };
        let model = HaloModel::new(shape, OrientationDistribution::random(), trace)
            .map_err(|e| format!("{e:?}"))?;
        const BINS: usize = 360;
        let tables = (0..12)
            .into_par_iter()
            .map(|i| {
                let nm = 375.0 + 35.0 * f64::from(i);
                let index = |l: Length| table.n_at(l).unwrap_or(1.31);
                // The same crystals for all wavelengths, so that noise does not make colours.
                let e = model
                    .scatter_at(
                        0.3,
                        Length::new(nm * 1e-9),
                        &index,
                        400_000,
                        &Rng::new(8054, 0),
                    )
                    .map_err(|e| format!("{e:?}"))?;
                let mut sum = [0.0; BINS];
                for r in &e.rays {
                    let a = r.direction.dot(e.sun_direction).clamp(-1.0, 1.0).acos();
                    sum[((a / PI * BINS as f64) as usize).min(BINS - 1)] += r.s0;
                }
                let edge = |k: usize| (PI * k as f64 / BINS as f64).cos();
                let value = |k: usize| sum[k] / (edge(k) - edge(k + 1));
                // The first bins hold light that goes straight through parallel faces.
                let mut mu = vec![-1.0];
                let mut p = vec![value(BINS - 1)];
                for k in (0..BINS).rev() {
                    mu.push((PI * (k as f64 + 0.5) / BINS as f64).cos());
                    p.push(value(k.max(2)));
                }
                mu.push(1.0);
                p.push(value(2));
                let t = TabulatedPhase::new(&mu, &p).map_err(|e| format!("{e:?}"))?;
                Ok((nm, t))
            })
            .collect::<Result<Vec<_>, String>>()?;
        SpectralPhase::new(tables).map_err(|e| format!("{e:?}"))
    })
}

fn ice_index() -> Result<SpectralTable, String> {
    SpectralTable::from_csv_str(include_str!(
        "../../../data/optics/liquid/ice_warren2008.csv"
    ))
    .map_err(|e| format!("{e:?}"))
}

/// Flat hexagonal plates that fall with their faces level, tilted by about 2°: sundogs beside the Sun,
/// the arc around the zenith and the pillar of glints. Light from the sky, which comes from all sides, is
/// scattered as by crystals in every orientation.
///
/// Terms: PH-08-113, PH-08-115
pub(crate) fn plates() -> Result<Phase, String> {
    let Phase::Table(around) = ice()? else {
        return Err("ice has a table".into());
    };
    Ok(Phase::Settled(Settled::new(around, |elevation| {
        static KNOWN: OnceLock<Mutex<HashMap<i32, Arc<SunSky>>>> = OnceLock::new();
        let key = (elevation.to_degrees() * 10.0).round() as i32;
        let known = KNOWN.get_or_init(Mutex::default);
        let lock = || known.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(m) = lock().get(&key) {
            return Some(m.clone());
        }
        let map = Arc::new(plate_sky((f64::from(key) * 0.1).to_radians()).ok()?);
        lock().insert(key, map.clone());
        Some(map)
    })))
}

/// Map of the sky for level plates with the Sun at `elevation` (rad), by ray tracing.
fn plate_sky(elevation: f64) -> Result<SunSky, String> {
    let table = ice_index()?;
    let text = |e| format!("{e:?}");
    let shape = HexPrism::plate(Length::new(60e-6), Length::new(20e-6)).map_err(text)?;
    let trace = TraceConfig {
        max_internal_hits: 12,
        min_power: 1e-4,
    };
    // Rms tilt √(2/κ).
    let tilt = 2.0 / 2f64.to_radians().powi(2);
    let level = OrientationDistribution::around_zenith(tilt).map_err(text)?;
    let model = HaloModel::new(shape, level, trace).map_err(text)?;
    let (rows, columns) = (360usize, 360usize);
    let wavelengths_nm: Vec<f64> = (0..12).map(|i| 375.0 + 35.0 * f64::from(i)).collect();
    let planes = wavelengths_nm
        .par_iter()
        .map(|nm| {
            let index = |l: Length| table.n_at(l).unwrap_or(1.31);
            // The same crystals for all wavelengths, so that noise does not make colours.
            let e = model
                .scatter_at(
                    elevation,
                    Length::new(nm * 1e-9),
                    &index,
                    400_000,
                    &Rng::new(8113, 0),
                )
                .map_err(text)?;
            let mut sum = vec![0.0f64; rows * columns];
            for r in &e.rays {
                // Light that goes straight through parallel faces has not been scattered.
                if r.direction.dot(e.sun_direction) > 0.9998 {
                    continue;
                }
                let d = r.direction;
                let cell = |x: f64, n: usize| ((x * n as f64).max(0.0) as usize).min(n - 1);
                let row = cell(d.z.clamp(-1.0, 1.0).asin() / PI + 0.5, rows);
                sum[cell(d.y.atan2(d.x).abs() / PI, columns) + columns * row] += r.s0;
            }
            let all: f64 = sum.iter().sum();
            Ok(sum
                .iter()
                .enumerate()
                .map(|(i, s)| {
                    let edge = |k: usize| (PI * (k as f64 / rows as f64 - 0.5)).sin();
                    let row = i / columns;
                    // Both sides of the Sun share a cell.
                    let size = (edge(row + 1) - edge(row)) * 2.0 * PI / columns as f64;
                    (s / all / size) as f32
                })
                .collect::<Vec<f32>>())
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(SunSky {
        wavelengths_nm,
        rows,
        columns,
        values: planes.concat(),
    })
}

/// Henyey–Greenstein phase function.
pub(crate) fn hg(g: f64) -> Result<Phase, String> {
    Ok(Phase::HenyeyGreenstein(
        HenyeyGreenstein::new(g).map_err(|e| format!("{e:?}"))?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// With the Sun at 20° the dogs stand 23.4° beside it in azimuth, at its height, red inside.
    #[test]
    fn sundogs_stand_beside_the_sun() {
        let e = 20f64.to_radians();
        let sky = plate_sky(e).unwrap();
        let sun = crate::shapes::v(e.cos(), e.sin(), 0.0);
        let peak = |nm: f64| {
            (150..400)
                .map(|i| f64::from(i) * 0.1)
                .map(|a| {
                    let (s, c) = a.to_radians().sin_cos();
                    let d = crate::shapes::v(e.cos() * c, e.sin(), e.cos() * s);
                    (a, sky.value(Length::new(nm * 1e-9), d, sun))
                })
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap()
        };
        let (red, blue) = (peak(650.0), peak(450.0));
        assert!((22.0..25.0).contains(&red.0), "{red:?}");
        assert!(blue.0 >= red.0, "{red:?} {blue:?}");
        // Much brighter than light sent evenly to all sides.
        assert!(red.1 > 10.0 / (4.0 * PI), "{red:?}");
    }

    /// The primary bow of drops of 0.3 mm is at 137.5° in the red and further back in the blue
    /// (Lee & Fraser), and each colour has its own maximum.
    #[test]
    fn the_rainbow_has_colours() {
        let p = drops(0.3e-3, 0.15).unwrap();
        let peak = |nm: f64| {
            (1340..1450)
                .map(|i| f64::from(i) * 0.1)
                .map(|d| (d, p.value(Length::new(nm * 1e-9), d.to_radians().cos())))
                .max_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap()
        };
        let (red, blue) = (peak(650.0), peak(450.0));
        assert!((137.0..139.5).contains(&red.0) && blue.0 > red.0 + 0.7);
    }
}
