//! Radiation and electrons made visible: tracks of drops, glowing gas, phosphor screens.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::spectral::Spectrum;
use echo_core::units::{Length, SpectralRadiance};
use echo_light::integrator::extended::ScalarField;
use echo_light::integrator::texture::{Image, Placement, SpectralMap, Wrap};
use echo_light::integrator::{Material, Primitive};
use echo_light::volume::heterogeneous::Lattice;

use crate::shapes::{Surf, V, v};
use crate::surfaces::{bare, layer, matte};
use crate::{library, rgb};

#[path = "rays_beam.rs"]
mod beam;
#[path = "rays_cloud.rs"]
mod cloud;
#[path = "rays_globe.rs"]
mod globe;
#[path = "rays_screen.rs"]
mod screen;

pub(super) use beam::ELECTRON_BEAM_RING;
pub(super) use cloud::CLOUD_CHAMBER;
pub(super) use globe::PLASMA_GLOBE;
pub(super) use screen::{DOUBLE_SLIT, ELECTRON_DIFFRACTION};

/// Lattice that small round clouds are added to.
struct Grid {
    lo: V,
    step: f64,
    dims: [usize; 3],
    values: Vec<f64>,
}

impl Grid {
    fn new(lo: V, hi: V, step: f64) -> Self {
        let s = hi - lo;
        let dims = [s.x, s.y, s.z].map(|a| (a / step).ceil() as usize + 1);
        Self {
            lo,
            step,
            dims,
            values: vec![0.0; dims[0] * dims[1] * dims[2]],
        }
    }

    /// Adds `amount`, spread as a Gaussian of the width `sigma` around `p`: the integral of the field
    /// over space grows by `amount`. What falls outside is lost.
    fn blob(&mut self, p: V, amount: f64, sigma: f64) {
        let q = (p - self.lo) * (1.0 / self.step);
        let (q, s) = ([q.x, q.y, q.z], sigma / self.step);
        let reach = 3.0 * s;
        if (0..3).any(|k| q[k] < -reach || q[k] > self.dims[k] as f64 + reach) {
            return;
        }
        let weights: [(usize, Vec<f64>); 3] = std::array::from_fn(|k| {
            let from = (q[k] - reach).ceil().max(0.0) as usize;
            let to = ((q[k] + reach).floor().max(-1.0) + 1.0) as usize;
            let w = (from..to.min(self.dims[k]))
                .map(|i| (-0.5 * ((i as f64 - q[k]) / s).powi(2)).exp())
                .collect();
            (from, w)
        });
        let peak = amount / ((2.0 * PI).powf(1.5) * sigma.powi(3));
        for (k, wz) in weights[2].1.iter().enumerate() {
            for (j, wy) in weights[1].1.iter().enumerate() {
                let row = (weights[2].0 + k) * self.dims[1] + weights[1].0 + j;
                for (i, wx) in weights[0].1.iter().enumerate() {
                    self.values[row * self.dims[0] + weights[0].0 + i] += peak * wx * wy * wz;
                }
            }
        }
    }

    fn lattice(self) -> Result<Lattice, String> {
        Lattice::new(self.lo, Length::new(self.step), self.dims, self.values)
            .map_err(|e| format!("{e:?}"))
    }
}

/// Thin glass: one surface that reflects like its two faces.
fn thin_glass() -> Result<Material, String> {
    let glass = library::clear("N-BK7")?;
    Ok(bare(vec![layer(
        move |l| glass.refractive_index(l).unwrap_or(f64::NAN),
        ScalarField::Uniform(1e-3),
    )]))
}

/// Lit panel of a lamp of the radiance `power` (W m⁻² sr⁻¹ in the visible) with its middle at `at`, turned
/// to `to`.
fn lamp(at: V, to: V, half: f64, power: f64) -> Result<Primitive, String> {
    let n = (to - at).normalized();
    let a = crate::shapes::perpendicular(n) * half;
    let b = n.cross(a);
    let total: f64 = (380..780)
        .map(|nm| rgb::d65(Length::new(f64::from(nm) * 1e-9)))
        .sum::<f64>()
        * 1e-9;
    Surf::grid(1, 1, false, |u, w| {
        at + a * (2.0 * u - 1.0) + b * (2.0 * w - 1.0)
    })
    .with(matte([0.5; 3]).with_emission_spectrum(rgb::sampled(|l| power / total * rgb::d65(l))))
}

/// Surface that glows with the picture `at(u, w)` (relative, rows from the top) in the colour `light`
/// (W m⁻² sr⁻¹ m⁻¹ where the picture is 1). `uv` gives the place in the picture of a point of the surface.
fn glowing(
    s: Surf,
    n: usize,
    values: &[f32],
    uv: impl Fn(V) -> [f64; 2],
    light: Spectrum,
    ground: Spectrum,
) -> Result<Primitive, String> {
    let uvs =
        s.t.iter()
            .map(|t| t.map(|i| uv(s.v[i as usize]).map(|x| x as f32)))
            .collect();
    let texels = values.iter().map(|&x| [x, 0.0, 0.0, 1.0]).collect();
    let image = Image::new(n, n, texels).ok_or("picture size")?;
    let zero = crate::flat(0.0);
    let map = SpectralMap {
        placement: Placement {
            image: Arc::new(image),
            uvs: Arc::new(uvs),
            transform: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            wrap: [Wrap::Clamp; 2],
        },
        basis: Arc::new([light, zero.clone(), zero]),
    };
    s.with(
        Material::lambertian(ground)
            .with_emission(SpectralRadiance::new(1.0))
            .with_emission_map(map),
    )
}

/// Turns a body of revolution about `y` so that its axis looks along `+z`.
fn forward(mut s: Surf) -> Surf {
    s.map(|p| v(p.x, -p.z, p.y));
    s
}
