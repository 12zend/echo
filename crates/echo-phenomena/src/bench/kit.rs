//! Parts of the optical bench that the experiments share.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::spectral::{Spectrum, cie1931_2deg};
use echo_core::units::{Length, SpectralRadiance};
use echo_light::integrator::texture::{Image, Placement, SpectralMap, Wrap};
use echo_light::integrator::{Material, Primitive};

use crate::shapes::{Surf, V, v};
use crate::surfaces::{matte, metal};
use crate::{flat, rgb};

/// Spectral radiance of daylight-white light (D65) with the luminance `nits` (cd/m²), W m⁻² sr⁻¹ m⁻¹.
pub(crate) fn white(nits: f64) -> Spectrum {
    let y: f64 = (360..=830)
        .map(|nm| {
            let l = Length::new(f64::from(nm) * 1e-9);
            683.0 * rgb::d65(l) * cie1931_2deg().eval(l)[1] * 1e-9
        })
        .sum();
    rgb::sampled(|l| nits * rgb::d65(l) / y)
}

/// Shape of a laser line, normalised to `∫ g dλ = 1` with `λ` in metres. The line is far narrower
/// than the 5 nm grid of the spectra, so it is widened to a Gaussian of `sigma` nm.
pub(crate) fn line(nm: f64, sigma: f64) -> Spectrum {
    let shape = |l: f64| (-0.5 * ((l - nm) / sigma).powi(2)).exp();
    // The sum over the grid that the spectrum interpolates, so the integral is the one rendered.
    let sum: f64 = (0..=470).map(|i| shape(360.0 + f64::from(i))).sum::<f64>() * 1e-9;
    rgb::sampled(|l| shape(l.value() * 1e9) / sum)
}

/// Large panel at the height `y` that looks down, of the luminance `nits`: the dimmed light of a room.
pub(crate) fn ceiling(y: f64, half: f64, nits: f64) -> Result<Primitive, String> {
    let s = Surf::grid(1, 1, false, |a, b| {
        v(half * (2.0 * b - 1.0), y, half * (2.0 * a - 1.0))
    });
    s.with(Material::lambertian(flat(0.8)).with_emission_spectrum(white(nits)))
}

/// Rectangle `origin + u eu + w ev` (`u, w ∈ [0, 1]`) that looks along `eu × ev`, a matte card of
/// the reflectance `albedo` that light of one line falls on with the irradiance `irradiance(u, w)`
/// (W/m²), sampled on `nu × nw` texels. It returns `albedo E / π` as radiance.
pub(crate) fn lit_card(
    origin: V,
    (eu, ev): (V, V),
    (nu, nw): (usize, usize),
    albedo: f64,
    colour: Spectrum,
    irradiance: impl Fn(f64, f64) -> f64 + Sync,
) -> Result<Primitive, String> {
    use rayon::prelude::*;
    let card = Surf::grid(1, 1, false, |a, b| origin + eu * a + ev * b);
    // Vertex `i` of the grid is at `(i % 2, i / 2)`; rows of the image run from the top.
    let uvs: Vec<[[f32; 2]; 3]> = card
        .t
        .iter()
        .map(|t| t.map(|i| [(i % 2) as f32, 1.0 - (i / 2) as f32]))
        .collect();
    let texels: Vec<[f32; 4]> = (0..nu * nw)
        .into_par_iter()
        .map(|i| {
            let (u, w) = (
                ((i % nu) as f64 + 0.5) / nu as f64,
                1.0 - ((i / nu) as f64 + 0.5) / nw as f64,
            );
            [irradiance(u, w).max(0.0) as f32, 0.0, 0.0, 1.0]
        })
        .collect();
    let image = Image::new(nu, nw, texels).ok_or("像の大きさ")?;
    let basis = [
        rgb::sampled(|l| albedo / PI * colour.eval(l)),
        flat(0.0),
        flat(0.0),
    ];
    let map = SpectralMap {
        placement: Placement {
            image: Arc::new(image),
            uvs: Arc::new(uvs),
            transform: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            wrap: [Wrap::Clamp; 2],
        },
        basis: Arc::new(basis),
    };
    card.with(
        Material::lambertian(flat(albedo))
            .with_emission(SpectralRadiance::new(1.0))
            .with_emission_map(map),
    )
}

/// Matte surface with a pattern of linear sRGB reflectances that repeats every `tile` m on the
/// plane `y = top`, over `x ∈ [x0, x1]`, `z ∈ [z0, z1]`.
pub(crate) fn tiled_top(
    (x0, x1, z0, z1): (f64, f64, f64, f64),
    top: f64,
    tile: f64,
    n: usize,
    texel: impl Fn(f64, f64) -> [f64; 3],
) -> Result<Primitive, String> {
    let top_face = Surf::grid(1, 1, false, |a, b| {
        v(x0 + (x1 - x0) * a, top, z1 + (z0 - z1) * b)
    });
    let uvs: Vec<[[f32; 2]; 3]> = top_face
        .t
        .iter()
        .map(|t| {
            t.map(|i| {
                let p = top_face.v[i as usize];
                [(p.x / tile) as f32, (p.z / tile) as f32]
            })
        })
        .collect();
    let texels = (0..n * n)
        .map(|i| {
            let c = texel(
                ((i % n) as f64 + 0.5) / n as f64,
                ((i / n) as f64 + 0.5) / n as f64,
            );
            [c[0] as f32, c[1] as f32, c[2] as f32, 1.0]
        })
        .collect();
    let basis: [Spectrum; 3] = std::array::from_fn(|k| rgb::sampled(|l| rgb::basis_at(l)[k]));
    let map = SpectralMap {
        placement: Placement {
            image: Arc::new(Image::new(n, n, texels).ok_or("像の大きさ")?),
            uvs: Arc::new(uvs),
            transform: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            wrap: [Wrap::Repeat; 2],
        },
        basis: Arc::new(basis),
    };
    top_face.with(Material::lambertian(flat(1.0)).with_reflectance_map(map))
}

/// Optical breadboard whose top is at `y = 0`: black anodised aluminium with M6 holes on a 25 mm
/// grid. The reflectance of black anodising, about 4 %, is not checked (`unverified`).
pub(crate) fn breadboard(x: (f64, f64), z: (f64, f64)) -> Result<Vec<Primitive>, String> {
    let deep = 0.06;
    let body = Surf::block(v(x.0, -deep, z.0), v(x.1, -1e-4, z.1), 0.002);
    let top = tiled_top((x.0, x.1, z.0, z.1), 0.0, 0.025, 64, |a, b| {
        // Hole of 6.6 mm with its chamfer, in the middle of the tile.
        let r = ((a - 0.5).powi(2) + (b - 0.5).powi(2)).sqrt() * 25.0;
        if r < 2.6 {
            [0.004; 3]
        } else if r < 3.4 {
            [0.09; 3]
        } else {
            [0.04, 0.04, 0.043]
        }
    })?;
    Ok(vec![body.with(matte([0.035; 3]))?, top])
}

/// Steel post of 12.7 mm on a round base at `foot`, up to the height `top`.
pub(crate) fn post(foot: V, top: f64) -> Result<Vec<Primitive>, String> {
    let rod = Surf::lathe(
        &[
            (0.0, foot.y + 0.004),
            (0.016, foot.y + 0.004),
            (0.016, foot.y + 0.012),
            (0.00635, foot.y + 0.012),
            (0.00635, top),
            (0.0, top),
        ],
        48,
    );
    let mut rod = rod;
    rod.map(|p| p + v(foot.x, 0.0, foot.z));
    let mut base = Surf::lathe(
        &[
            (0.0, foot.y),
            (0.025, foot.y),
            (0.025, foot.y + 0.004),
            (0.0, foot.y + 0.004),
        ],
        48,
    );
    base.map(|p| p + v(foot.x, 0.0, foot.z));
    Ok(vec![
        rod.with(metal("Fe", 0.08)?)?,
        base.with(matte([0.03; 3]))?,
    ])
}

/// Round rod between `a` and `b`.
pub(crate) fn rod(a: V, b: V, r: f64) -> Surf {
    let n = 8;
    let path: Vec<V> = (0..=n)
        .map(|i| a + (b - a) * (i as f64 / n as f64))
        .collect();
    Surf::tube(&path, 40, |_| r)
}

/// Radix-2 fast Fourier transform in place, `F_k = Σ f_n exp(∓2πi kn/N)`.
pub(crate) fn fft(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n);
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2;
    while len <= n {
        let (s, c) = (sign * 2.0 * PI / len as f64).sin_cos();
        for start in (0..n).step_by(len) {
            let (mut wr, mut wi) = (1.0, 0.0);
            for k in 0..len / 2 {
                let (a, b) = (start + k, start + k + len / 2);
                let (xr, xi) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
                re[b] = re[a] - xr;
                im[b] = im[a] - xi;
                re[a] += xr;
                im[a] += xi;
                (wr, wi) = (wr * c - wi * s, wr * s + wi * c);
            }
        }
        len <<= 1;
    }
}

/// Two-dimensional transform of an `n × n` field, rows first.
pub(crate) fn fft2(re: &mut [f64], im: &mut [f64], n: usize) {
    for r in 0..n {
        fft(
            &mut re[r * n..(r + 1) * n],
            &mut im[r * n..(r + 1) * n],
            false,
        );
    }
    let (mut cr, mut ci) = (vec![0.0; n], vec![0.0; n]);
    for c in 0..n {
        for r in 0..n {
            cr[r] = re[r * n + c];
            ci[r] = im[r * n + c];
        }
        fft(&mut cr, &mut ci, false);
        for r in 0..n {
            re[r * n + c] = cr[r];
            im[r * n + c] = ci[r];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_holds_its_power_and_white_its_luminance() {
        let g = line(650.0, 4.0);
        let sum: f64 = (360..=830)
            .map(|nm| g.eval(Length::new(f64::from(nm) * 1e-9)) * 1e-9)
            .sum();
        assert!((sum - 1.0).abs() < 0.01, "{sum}");
        let w = white(100.0);
        let lum: f64 = (360..=830)
            .map(|nm| {
                let l = Length::new(f64::from(nm) * 1e-9);
                683.0 * w.eval(l) * cie1931_2deg().eval(l)[1] * 1e-9
            })
            .sum();
        assert!((lum / 100.0 - 1.0).abs() < 0.01, "{lum}");
    }

    #[test]
    fn the_transform_matches_the_sum() {
        let n = 16;
        let f: Vec<f64> = (0..n).map(|i| (0.3 * f64::from(i)).sin() + 0.1).collect();
        let (mut re, mut im) = (f.clone(), vec![0.0; n as usize]);
        fft(&mut re, &mut im, false);
        for k in 0..n as usize {
            let (mut sr, mut si) = (0.0, 0.0);
            for (j, x) in f.iter().enumerate() {
                let p = -2.0 * PI * (k * j) as f64 / f64::from(n);
                sr += x * p.cos();
                si += x * p.sin();
            }
            assert!((sr - re[k]).abs() < 1e-9 && (si - im[k]).abs() < 1e-9);
        }
    }
}
