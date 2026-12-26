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
