//! Phase functions of drops and ice crystals, computed once per process.

use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use echo_core::rng::Rng;
use echo_core::units::Length;
use echo_light::integrator::extended::{Phase, SpectralPhase};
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
        let table = SpectralTable::from_csv_str(include_str!(
            "../../../data/optics/liquid/ice_warren2008.csv"
        ))
        .map_err(|e| format!("{e:?}"))?;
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

/// Henyey–Greenstein phase function.
pub(crate) fn hg(g: f64) -> Result<Phase, String> {
    Ok(Phase::HenyeyGreenstein(
        HenyeyGreenstein::new(g).map_err(|e| format!("{e:?}"))?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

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
