//! Density fields for the catalogue.

use echo_core::spectral::Spectrum;
use echo_core::units::Length;
use echo_light::integrator::extended::{Phase, Volume};
use echo_light::volume::heterogeneous::Lattice;
use rayon::prelude::*;

use crate::shapes::{V, v};

/// Table of `f` over the box `lo..hi` with about `n` nodes along the longest side.
pub(crate) fn tabulate(
    lo: V,
    hi: V,
    n: usize,
    f: impl Fn(V) -> f64 + Sync,
) -> Result<Lattice, String> {
    let s = hi - lo;
    let h = s.x.max(s.y).max(s.z) / (n - 1) as f64;
    let dims = [s.x, s.y, s.z]
        .map(|a| (a / h).round() as usize + 1)
        .map(|d| d.max(2));
    let mut values = vec![0.0; dims[0] * dims[1] * dims[2]];
    values
        .par_chunks_mut(dims[0] * dims[1])
        .enumerate()
        .for_each(|(k, slab)| {
            for (i, x) in slab.iter_mut().enumerate() {
                let p = v((i % dims[0]) as f64, (i / dims[0]) as f64, k as f64);
                *x = f(lo + p * h);
            }
        });
    Lattice::new(lo, Length::new(h), dims, values).map_err(|e| format!("{e:?}"))
}

/// Box filled evenly.
pub(crate) fn filled(
    lo: V,
    hi: V,
    absorption: Spectrum,
    scattering: Spectrum,
    phase: Phase,
) -> Result<Volume, String> {
    // The lattice has one spacing; a box of other proportions is stretched into place.
    let ones = Lattice::new(v(0.0, 0.0, 0.0), Length::new(1.0), [2, 2, 2], vec![1.0; 8])
        .map_err(|e| format!("{e:?}"))?;
    let s = hi - lo;
    let map = echo_light::integrator::extended::ToLocal {
        linear: echo_core::math::Mat3::from_rows([
            [1.0 / s.x, 0.0, 0.0],
            [0.0, 1.0 / s.y, 0.0],
            [0.0, 0.0, 1.0 / s.z],
        ]),
        translation: v(-lo.x / s.x, -lo.y / s.y, -lo.z / s.z),
    };
    Ok(Volume::lattice(ones, absorption, scattering, phase)
        .map_err(|e| format!("{e:?}"))?
        .placed(&map))
}

/// Volume on a lattice.
pub(crate) fn cloud(
    density: Lattice,
    absorption: Spectrum,
    scattering: Spectrum,
    phase: Phase,
) -> Result<Volume, String> {
    Volume::lattice(density, absorption, scattering, phase).map_err(|e| format!("{e:?}"))
}

/// Density `f` on `n` nodes along each side of the box `lo..hi`, whose cells need not be cubes: for wide
/// or long clouds.
pub(crate) fn stretched(
    (lo, hi): (V, V),
    n: [usize; 3],
    f: impl Fn(V) -> f64 + Sync,
    absorption: Spectrum,
    scattering: Spectrum,
    phase: Phase,
) -> Result<Volume, String> {
    let s = hi - lo;
    let cell = [s.x, s.y, s.z];
    let step: [f64; 3] = std::array::from_fn(|k| cell[k] / (n[k] - 1) as f64);
    let values = (0..n[0] * n[1] * n[2])
        .into_par_iter()
        .map(|i| {
            let k = [i % n[0], i / n[0] % n[1], i / (n[0] * n[1])];
            f(lo + v(
                k[0] as f64 * step[0],
                k[1] as f64 * step[1],
                k[2] as f64 * step[2],
            ))
        })
        .collect();
    let l = Lattice::new(v(0.0, 0.0, 0.0), Length::new(1.0), n, values)
        .map_err(|e| format!("{e:?}"))?;
    let map = echo_light::integrator::extended::ToLocal {
        linear: echo_core::math::Mat3::from_rows([
            [1.0 / step[0], 0.0, 0.0],
            [0.0, 1.0 / step[1], 0.0],
            [0.0, 0.0, 1.0 / step[2]],
        ]),
        translation: v(-lo.x / step[0], -lo.y / step[1], -lo.z / step[2]),
    };
    Ok(cloud(l, absorption, scattering, phase)?.placed(&map))
}
