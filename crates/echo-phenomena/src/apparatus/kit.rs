//! Parts that the apparatus share: pictures on films and cards, a dim laboratory, lamps.

use std::sync::Arc;

use echo_core::spectral::{Spectrum, cie1931_2deg};
use echo_core::units::{Length, SpectralRadiance};
use echo_light::integrator::extended::ScalarField;
use echo_light::integrator::texture::{Image, Placement, SpectralMap, Wrap};
use echo_light::integrator::{Material, Primitive};
use rayon::prelude::*;

use crate::shapes::{Surf, V, v};
use crate::surfaces::{bare, layer, matte, metal};
use crate::{flat, library, rgb, stuff};

pub(super) const SEED: crate::Input = crate::input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

pub(super) fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

/// Lumens per watt-weighted spectrum: `683 ∫ s ȳ dλ`.
pub(super) fn lumens(s: impl Fn(Length) -> f64) -> f64 {
    (360..=830)
        .map(|nm| {
            let l = Length::new(f64::from(nm) * 1e-9);
            683.0 * s(l) * cie1931_2deg().eval(l)[1] * 1e-9
        })
        .sum()
}

/// Spectral radiance of daylight-white light (D65) with the luminance `nits`, W m⁻² sr⁻¹ m⁻¹.
pub(super) fn white(nits: f64) -> Spectrum {
    let y = lumens(rgb::d65);
    rgb::sampled(|l| nits * rgb::d65(l) / y)
}

/// Spectrum with the shape `f` whose integral over the rendered wavelengths is `total`.
pub(super) fn scaled(total: f64, f: impl Fn(f64) -> f64) -> Spectrum {
    // The spectrum is interpolated on a grid of 5 nm: the sum over that grid is its integral.
    let sum: f64 = (0..=94).map(|i| f(360.0 + 5.0 * f64::from(i))).sum::<f64>() * 5e-9;
    rgb::sampled(|l| total / sum * f(l.value() * 1e9))
}

/// Light of narrow `lines` (nm, relative power) with the integral `total`. Lines are far narrower than the grid
/// of the spectra, so they are widened to 4 nm.
pub(super) fn lines(total: f64, lines: &[(f64, f64)]) -> Spectrum {
    scaled(total, |nm| {
        lines
            .iter()
            .map(|(at, w)| w * (-0.5 * ((nm - at) / 4.0).powi(2)).exp())
            .sum()
    })
}

/// How the numbers of a picture turn into light.
pub(super) enum Ink {
    /// Linear sRGB reflectance.
    Print,
    /// Weights of three spectra that the surface sends out itself, on a ground of the sRGB reflectance.
    Glow(Box<[Spectrum; 3]>, [f64; 3]),
}

/// Surface with a picture: `uv` places a corner in it (`u` to the right, `w` up), `f(u, w)` gives its three
/// numbers.
pub(super) fn pictured(
    s: Surf,
    uv: impl Fn(usize, V) -> [f64; 2],
    (nu, nw): (usize, usize),
    ink: Ink,
    f: impl Fn(f64, f64) -> [f64; 3] + Sync,
) -> Result<Primitive, String> {
    let uvs =
        s.t.iter()
            .map(|t| {
                t.map(|i| {
                    let [a, b] = uv(i as usize, s.v[i as usize]);
                    [a as f32, (1.0 - b) as f32]
                })
            })
            .collect();
    let texels = (0..nu * nw)
        .into_par_iter()
        .map(|i| {
            let u = ((i % nu) as f64 + 0.5) / nu as f64;
            let w = 1.0 - ((i / nu) as f64 + 0.5) / nw as f64;
            let c = f(u, w).map(|x| x.max(0.0) as f32);
            [c[0], c[1], c[2], 1.0]
        })
        .collect();
    let placement = Placement {
        image: Arc::new(Image::new(nu, nw, texels).ok_or("像の大きさ")?),
        uvs: Arc::new(uvs),
        transform: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        wrap: [Wrap::Clamp; 2],
    };
    s.with(match ink {
        Ink::Print => {
            let basis = std::array::from_fn(|k| rgb::sampled(|l| rgb::basis_at(l)[k]));
            Material::lambertian(flat(1.0)).with_reflectance_map(SpectralMap {
                placement,
                basis: Arc::new(basis),
            })
        }
        Ink::Glow(basis, ground) => Material::lambertian(rgb::reflectance(ground))
            .with_emission(SpectralRadiance::new(1.0))
            .with_emission_map(SpectralMap {
                placement,
                basis: Arc::new(*basis),
            }),
    })
}

/// Rectangle `origin + u eu + w ev` that looks along `eu × ev`, with a picture.
pub(super) fn sheet(
    origin: V,
    (eu, ev): (V, V),
    size: (usize, usize),
    ink: Ink,
    f: impl Fn(f64, f64) -> [f64; 3] + Sync,
) -> Result<Primitive, String> {
    let s = Surf::grid(1, 1, false, |a, b| origin + eu * a + ev * b);
    pictured(s, |i, _| [(i % 2) as f64, (i / 2) as f64], size, ink, f)
}

/// Photographic film or plate on a light box of the luminance `nits`. `density(u, w)` is the blackening:
/// 10^−D of the light goes through. The clear film has the colour `base`.
pub(super) fn film(
    origin: V,
    (eu, ev): (V, V),
    size: (usize, usize),
    (nits, base): (f64, [f64; 3]),
    density: impl Fn(f64, f64) -> f64 + Sync,
) -> Result<Primitive, String> {
    let (box_light, tint) = (white(nits), rgb::reflectance(base));
    let light = rgb::sampled(|l| box_light.eval(l) * tint.eval(l));
    let zero = flat(0.0);
    sheet(
        origin,
        (eu, ev),
        size,
        Ink::Glow(Box::new([light, zero.clone(), zero]), [0.03; 3]),
        |u, w| [10f64.powf(-density(u, w)), 0.0, 0.0],
    )
}

/// Blackening of a film whose grains become developable by one hit, as with X-rays: the share of grains hit is
/// `1 − exp(−x)`.
pub(super) fn one_hit(most: f64, x: f64) -> f64 {
    most * (1.0 - (-x).exp())
}

/// Thin glass: one surface that reflects like its two faces.
pub(super) fn thin_glass() -> Result<Material, String> {
    let glass = library::clear("N-BK7")?;
    Ok(bare(vec![layer(
        move |l| glass.refractive_index(l).unwrap_or(f64::NAN),
        ScalarField::Uniform(1e-3),
    )]))
}

/// Glowing panel of the half width `half` at `at` that looks to `to`, of the luminance `nits`.
pub(super) fn panel(at: V, to: V, half: f64, nits: f64) -> Result<Primitive, String> {
    let n = (to - at).normalized();
    let a = crate::shapes::perpendicular(n) * half;
    let b = n.cross(a);
    Surf::grid(1, 1, false, |u, w| {
        at + a * (2.0 * u - 1.0) + b * (2.0 * w - 1.0)
    })
    .with(matte([0.5; 3]).with_emission_spectrum(white(nits)))
}

/// Bench of a laboratory whose top is at `y = 0`, a painted wall `back` behind it, and a lamp under the ceiling
/// that lights the bench with about `nits`.
pub(super) fn laboratory(back: f64, nits: f64) -> Result<Vec<Primitive>, String> {
    let mut wall = Surf::grid(1, 1, false, |a, b| {
        v(5.0 * (2.0 * a - 1.0), -1.0 + 4.0 * b, -back)
    });
    wall.map(|p| p);
    let floor = Surf::grid(1, 1, false, |a, b| {
        v(5.0 * (2.0 * a - 1.0), -0.9, 4.0 - (4.0 + back) * b)
    });
    Ok(vec![
        Surf::block(v(-1.3, -0.04, -back + 0.05), v(1.3, 0.0, 0.55), 0.003)
            .with(stuff::walnut(0.5, 511)?)?,
        wall.with(stuff::plaster([0.55, 0.56, 0.53], 512)?)?,
        floor.with(matte([0.12, 0.11, 0.1]))?,
        // The panel is 0.8 m wide at 1.9 m: it covers about 0.17 sr·cos, and a white card returns 1/π of it.
        panel(v(-0.6, 1.9, 0.9), v(0.0, 0.0, 0.0), 0.4, 20.0 * nits)?,
    ])
}

/// Round rod between two points.
pub(super) fn rod(a: V, b: V, r: f64) -> Surf {
    let path: Vec<V> = (0..=4)
        .map(|i| a + (b - a) * (f64::from(i) / 4.0))
        .collect();
    Surf::tube(&path, 40, |_| r)
}

/// Body of revolution about the axis from `foot` along `up`; profile of (radius, height).
pub(super) fn turned(foot: V, up: V, profile: &[(f64, f64)], segments: usize) -> Surf {
    let mut s = Surf::lathe(profile, segments);
    let y = up.normalized();
    let x = crate::shapes::perpendicular(y);
    let z = x.cross(y);
    s.map(|p| foot + x * p.x + y * p.y + z * p.z);
    s
}

/// Solid cylinder with small bevels.
pub(super) fn drum(foot: V, up: V, r: f64, h: f64) -> Surf {
    let e = 0.06 * r.min(h);
    turned(
        foot,
        up,
        &[
            (0.0, 0.0),
            (r - e, 0.0),
            (r, e),
            (r, h - e),
            (r - e, h),
            (0.0, h),
        ],
        72,
    )
}

/// Smooth hanging wire or cable through the points.
pub(super) fn cable(points: &[V], r: f64) -> Surf {
    let n = points.len();
    let at = |i: isize| points[i.clamp(0, n as isize - 1) as usize];
    let mut path = Vec::new();
    for i in 0..n as isize - 1 {
        for k in 0..16 {
            // Catmull and Rom's curve.
            let t = f64::from(k) / 16.0;
            let (a, b, c, d) = (at(i - 1), at(i), at(i + 1), at(i + 2));
            path.push(
                (b * 2.0
                    + (c - a) * t
                    + (a * 2.0 - b * 5.0 + c * 4.0 - d) * (t * t)
                    + (b * 3.0 - a - c * 3.0 + d) * (t * t * t))
                    * 0.5,
            );
        }
    }
    path.push(points[n - 1]);
    Surf::tube(&path, 14, |_| r)
}

pub(super) fn plastic(c: [f64; 3], seed: u32) -> Result<Material, String> {
    stuff::glaze(c, 0.2, seed)
}

/// Brass is not in the tables of the repository; gold with a rough face stands for its colour.
pub(super) fn brass(alpha: f64) -> Result<Material, String> {
    metal("Au", alpha)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spectra_hold_what_they_are_given() {
        let w = white(100.0);
        assert!((lumens(|l| w.eval(l)) - 100.0).abs() < 0.5);
        let s = lines(2.0, &[(546.1, 1.0), (435.8, 0.5)]);
        let sum: f64 = (360..=830)
            .map(|nm| s.eval(Length::new(f64::from(nm) * 1e-9)) * 1e-9)
            .sum();
        assert!((sum - 2.0).abs() < 0.02, "{sum}");
    }
}
