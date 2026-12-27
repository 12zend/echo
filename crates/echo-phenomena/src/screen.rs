//! A monitor that shows a picture: what an instrument has measured or a computer has calculated.
//!
//! Many phenomena cannot be seen with the eye, in this world as in the real one. People see them on the
//! screen of an instrument. The picture is data; only the monitor and its light are part of the scene.
//!
//! Terms: PH-08-057, PH-28-013, PH-20-007

use std::sync::Arc;

use echo_core::spectral::{Spectrum, cie1931_2deg};
use echo_core::units::{Length, SpectralRadiance};
use echo_light::integrator::Material;
use echo_light::integrator::texture::{Image, Placement, SpectralMap, Wrap};

use crate::shapes::{Surf, v};
use crate::surfaces::matte;
use crate::{Parts, rgb};

/// Picture in linear sRGB, 1 is white, rows from the top.
#[derive(Debug, Clone, Copy)]
pub struct Shown<'a> {
    /// Width, px.
    pub width: usize,
    /// Height, px.
    pub height: usize,
    /// Pixels.
    pub pixels: &'a [[f32; 3]],
}

/// Monitor on a foot that stands at the origin and looks along `+z`. `wide` is the width of the lit area
/// (16:10, m), `white` the luminance of white (cd/m²). The picture keeps its shape, with black beside it.
///
/// # Errors
/// Fails for a picture of the wrong size or a monitor without one.
///
/// Terms: PH-08-057, PH-28-013
pub fn monitor(shown: &Shown<'_>, wide: f64, white: f64) -> Result<Parts, String> {
    if shown.width * shown.height == 0 || shown.pixels.len() != shown.width * shown.height {
        return Err("画面の絵の大きさが合わない".into());
    }
    if !(wide > 0.0 && white >= 0.0 && wide.is_finite() && white.is_finite()) {
        return Err("画面の幅と明るさは正の数にする".into());
    }
    let high = 0.625 * wide;
    let lift = 0.12 + 0.02 * wide;
    let bezel = 0.008;
    let deep = 0.022;
    let front = 0.03;
    // The panel leans back a little, as they do on desks.
    let (sin, cos) = 5f64.to_radians().sin_cos();
    let lean = |p: crate::shapes::V| {
        let (y, z) = (p.y - lift, p.z);
        v(p.x, lift + y * cos + z * sin, z * cos - y * sin)
    };
    let mut body = Surf::block(
        v(-0.5 * wide - bezel, lift - bezel, front - deep),
        v(0.5 * wide + bezel, lift + high + bezel, front),
        0.003,
    );
    body.map(lean);
    let mut stand = Surf::block(
        v(-0.03, 0.006, -0.03),
        v(0.03, lift + 0.5 * high, -0.012),
        0.002,
    );
    stand.add(Surf::block(
        v(-0.13, 0.0, -0.10),
        v(0.13, 0.009, 0.09),
        0.002,
    ));

    // Lit area just in front of the body, two triangles.
    let mut lit = Surf::grid(1, 1, false, |a, b| {
        lean(v(wide * (a - 0.5), lift + high * b, front + 2e-4))
    });
    let uvs: Vec<[[f32; 2]; 3]> = lit
        .t
        .iter()
        .map(|t| {
            t.map(|i| {
                // Vertices of the grid: `a` runs first.
                let p = lit.v[i as usize];
                let a = p.x / wide + 0.5;
                let b = if p.y > lift + 0.5 * high { 1.0 } else { 0.0 };
                [a as f32, 1.0 - b as f32]
            })
        })
        .collect();
    let canvas = Arc::new(canvas(shown));
    // Colours of the sRGB primaries under D65, scaled so that white has the luminance `white`.
    let y: f64 = (360..=830)
        .map(|nm| {
            let l = Length::new(f64::from(nm) * 1e-9);
            683.0 * rgb::d65(l) * cie1931_2deg().eval(l)[1] * 1e-9
        })
        .sum();
    let basis: [Spectrum; 3] =
        std::array::from_fn(|k| rgb::sampled(|l| rgb::basis_at(l)[k] * rgb::d65(l)));
    let map = SpectralMap {
        placement: Placement {
            image: canvas,
            uvs: Arc::new(uvs),
            transform: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            wrap: [Wrap::Clamp; 2],
        },
        basis: Arc::new(basis),
    };
    let glow = Material::lambertian(crate::flat(0.02))
        .with_emission(SpectralRadiance::new(white / y))
        .with_emission_map(map);
    let lit = std::mem::take(&mut lit).with(glow)?;
    Ok(vec![
        body.with(matte([0.035; 3]))?,
        stand.with(matte([0.05; 3]))?,
        lit,
    ]
    .into())
}

/// The picture on 1600 × 1000 pixels, as large as it fits, with black beside it.
fn canvas(shown: &Shown<'_>) -> Image {
    let (w, h) = (1600usize, 1000usize);
    let scale = (w as f64 / shown.width as f64).min(h as f64 / shown.height as f64);
    let (left, top) = (
        0.5 * (w as f64 - scale * shown.width as f64),
        0.5 * (h as f64 - scale * shown.height as f64),
    );
    let texels = (0..w * h)
        .map(|i| {
            let x = ((i % w) as f64 + 0.5 - left) / scale;
            let y = ((i / w) as f64 + 0.5 - top) / scale;
            if x < 0.0 || y < 0.0 || x >= shown.width as f64 || y >= shown.height as f64 {
                return [0.0, 0.0, 0.0, 1.0];
            }
            let [r, g, b] = shown.pixels[y as usize * shown.width + x as usize].map(|c| {
                if c.is_finite() {
                    c.clamp(0.0, 1.0)
                } else {
                    0.0
                }
            });
            [r, g, b, 1.0]
        })
        .collect();
    Image::new(w, h, texels).expect("the canvas has its size")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gallery::{Light, View, shoot, stage};
    use crate::library;

    /// White on the screen has the luminance asked for, and the picture stands upright.
    #[test]
    fn the_screen_shows_the_picture_upright() {
        // White above, red below on the left, black on the right.
        let mut pixels = vec![[0.0f32; 3]; 160 * 100];
        for (i, p) in pixels.iter_mut().enumerate() {
            if i / 160 < 50 {
                *p = [1.0; 3];
            } else if i % 160 < 80 {
                *p = [1.0, 0.0, 0.0];
            }
        }
        let shown = Shown {
            width: 160,
            height: 100,
            pixels: &pixels,
        };
        let parts = monitor(&shown, 0.5, 250.0).unwrap();
        let view = View::new([0.0, 0.29, 1.2], [0.0, 0.29, 0.0], 12.0, Light::Void);
        let scene = stage(parts, &view, library::params()).unwrap();
        let shot = shoot(&scene, &view, (24, 18), 64, 1);
        let at = |x: usize, y: usize| shot.xyz[y * 24 + x];
        let white = 683.0 * at(12, 3)[1];
        assert!((white / 250.0 - 1.0).abs() < 0.05, "{white}");
        let red = echo_observer::output::xyz_to_linear_srgb(at(4, 15));
        assert!(red[0] > 20.0 * red[1].abs(), "{red:?}");
        assert!(at(20, 15)[1] < 0.02 * at(12, 3)[1]);
    }
}
