//! What a camera makes of the light on its sensor: stray light in the lens, the colour that counts as
//! white, and the curve from light to print.
//!
//! - Stray light. Dust, coatings and the glass itself throw some of the light of every point over the
//!   whole picture, more of it near by. A share of 0.5 to 3 % is usual for photographic lenses (veiling
//!   glare, ISO 9358). The spread falls as a power of the distance; here equal steps of the radius by 2
//!   carry shares that fall by `√2`.
//! - White. The camera takes the light for that of a black body of the temperature that makes the picture
//!   neutral on the whole, between 2800 K (lamps) and 7500 K (shade), and goes nine tenths of the way.
//! - Curve. Print and screen hold less range than the light. The response of film and of cameras is an
//!   S-shaped curve over the logarithm of the exposure (Hurter & Driffield 1890); here
//!   `y = x^γ / (x^γ + c)`, which prints middle grey a little lighter (`0.21`, a taste of camera makers, not physics) and compresses the lights softly.
//! - Range. A window seen from inside of a room is a hundred times as bright as the walls around it, more
//!   than a print can show. The camera of a phone takes several exposures and joins them (Mertens et al. 2007,
//!   Hasinoff et al. 2016), which comes to an exposure of its own for each part of the picture: the slow
//!   changes of the brightness are compressed, the detail on them is kept (Durand & Dorsey 2002). The slow part
//!   is found by the guided filter (He, Sun & Tang 2010), which keeps the edges of large things.
//!
//! Terms: PH-28-006, PH-28-009, PH-28-013

use rayon::prelude::*;

/// Slope of the curve at middle grey in the double logarithmic plot.
const GAMMA: f64 = 1.38;
/// Middle grey, and what the curve makes of it.
const GREY: (f64, f64) = (0.18, 0.21);

/// Curve of a camera: linear light with white at 1 to linear light of the display.
///
/// Terms: PH-28-013
pub fn curve(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let c = GREY.0.powf(GAMMA) * (1.0 / GREY.1 - 1.0);
    let p = x.powf(GAMMA);
    p / (p + c)
}

/// Half the size in both directions.
fn halved(p: &[[f32; 3]], w: usize, h: usize) -> (Vec<[f32; 3]>, usize, usize) {
    let (a, b) = (w.div_ceil(2), h.div_ceil(2));
    let out = (0..a * b)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (2 * (i % a), 2 * (i / a));
            let mut s = [0.0; 3];
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let q = p[(x + dx).min(w - 1) + w * (y + dy).min(h - 1)];
                (0..3).for_each(|k| s[k] += 0.25 * q[k]);
            }
            s
        })
        .collect();
    (out, a, b)
}

/// Blur with the weights 1 4 6 4 1.
fn blurred(p: &[[f32; 3]], w: usize, h: usize) -> Vec<[f32; 3]> {
    const K: [f32; 5] = [0.0625, 0.25, 0.375, 0.25, 0.0625];
    let pass = |p: &[[f32; 3]], along: bool| -> Vec<[f32; 3]> {
        (0..w * h)
            .into_par_iter()
            .map(|i| {
                let (x, y) = ((i % w) as i64, (i / w) as i64);
                let mut s = [0.0; 3];
                for (j, k) in K.iter().enumerate() {
                    let d = j as i64 - 2;
                    let (a, b) = if along { (x + d, y) } else { (x, y + d) };
                    let q = p
                        [a.clamp(0, w as i64 - 1) as usize + w * b.clamp(0, h as i64 - 1) as usize];
                    (0..3).for_each(|c| s[c] += k * q[c]);
                }
                s
            })
            .collect()
    };
    pass(&pass(p, true), false)
}

/// Adds the stray light of the lens: the share `share` of all light leaves its place.
///
/// Terms: PH-28-006
pub fn glare(p: &[[f32; 3]], (w, h): (usize, usize), share: f64) -> Vec<[f32; 3]> {
    if share <= 0.0 || w < 8 || h < 8 {
        return p.to_vec();
    }
    let mut levels = Vec::new();
    let (mut level, mut a, mut b) = (p.to_vec(), w, h);
    while a > 3 && b > 3 {
        let soft = blurred(&level, a, b);
        let next = halved(&soft, a, b);
        levels.push((soft, a, b));
        (level, a, b) = next;
    }
    let weights: Vec<f32> = (0..levels.len())
        .map(|k| 0.5f32.powf(0.5 * k as f32))
        .collect();
    let all: f32 = weights.iter().sum();
    let share = share as f32;
    p.par_iter()
        .enumerate()
        .map(|(i, own)| {
            let (x, y) = ((i % w) as f32 + 0.5, (i / w) as f32 + 0.5);
            let mut s = own.map(|v| v * (1.0 - share));
            for ((l, a, b), g) in levels.iter().zip(&weights) {
                let (u, v) = (
                    x * *a as f32 / w as f32 - 0.5,
                    y * *b as f32 / h as f32 - 0.5,
                );
                let (u, v) = (u.clamp(0.0, *a as f32 - 1.0), v.clamp(0.0, *b as f32 - 1.0));
                let (i, j) = (u as usize, v as usize);
                let (f, e) = (u - i as f32, v - j as f32);
                let (i1, j1) = ((i + 1).min(a - 1), (j + 1).min(b - 1));
                for k in 0..3 {
                    let top = l[i + a * j][k] * (1.0 - f) + l[i1 + a * j][k] * f;
                    let low = l[i + a * j1][k] * (1.0 - f) + l[i1 + a * j1][k] * f;
                    s[k] += share * g / all * (top * (1.0 - e) + low * e);
                }
            }
            s
        })
        .collect()
}

/// Black body in the CIE 1960 diagram. Krystek (1985), Color Res. Appl. 10, 38.
fn locus(t: f64) -> [f64; 2] {
    [
        (0.860_117_757 + 1.541_182_54e-4 * t + 1.286_412_12e-7 * t * t)
            / (1.0 + 8.424_202_35e-4 * t + 7.081_451_63e-7 * t * t),
        (0.317_398_726 + 4.228_062_45e-5 * t + 4.204_816_91e-8 * t * t)
            / (1.0 - 2.897_418_16e-5 * t + 1.614_560_53e-7 * t * t),
    ]
}

/// Mean over the square of the radius `r` around each pixel, cut off at the border.
fn boxed(p: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    // Rows of the picture and of its transpose in turn.
    let pass = |p: &[f32], w: usize, h: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; w * h];
        out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
            let line = &p[y * w..(y + 1) * w];
            let mut sum = vec![0.0f64; w + 1];
            for (x, v) in line.iter().enumerate() {
                sum[x + 1] = sum[x] + f64::from(*v);
            }
            for (x, o) in row.iter_mut().enumerate() {
                let (a, b) = (x.saturating_sub(r), (x + r + 1).min(w));
                *o = ((sum[b] - sum[a]) / (b - a) as f64) as f32;
            }
        });
        let mut turned = vec![0.0f32; w * h];
        turned.par_chunks_mut(h).enumerate().for_each(|(x, col)| {
            col.iter_mut()
                .enumerate()
                .for_each(|(y, v)| *v = out[x + w * y]);
        });
        turned
    };
    pass(&pass(p, w, h), h, w)
}

/// Compresses the slow changes of the brightness of XYZ pixels: a part that is `n` stops brighter than `grey`
/// (the `Y` that becomes middle grey) ends up `(1 − strength) n` stops brighter. Dark parts are raised by at
/// most 4 stops, as their noise would come up with them.
///
/// Terms: PH-28-013
pub fn compressed(
    p: &[[f32; 3]],
    (w, h): (usize, usize),
    grey: f64,
    strength: f64,
) -> Vec<[f32; 3]> {
    if strength <= 0.0 || !(grey > 0.0 && grey.is_finite()) || w * h == 0 {
        return p.to_vec();
    }
    // Stops above grey. The guide needs no more than the range that a picture can use.
    let stops: Vec<f32> = p
        .par_iter()
        .map(|c| (f64::from(c[1]) / grey).max(1e-6).log2().clamp(-9.0, 9.0) as f32)
        .collect();
    let r = (w.max(h) / 14).max(1);
    // Changes below about a stop count as detail.
    let least = 0.8f32;
    let mean = boxed(&stops, w, h, r);
    let square: Vec<f32> = stops.par_iter().map(|v| v * v).collect();
    let square = boxed(&square, w, h, r);
    let slope: Vec<f32> = square
        .par_iter()
        .zip(&mean)
        .map(|(s, m)| {
            let var = (s - m * m).max(0.0);
            var / (var + least)
        })
        .collect();
    let shift: Vec<f32> = slope
        .par_iter()
        .zip(&mean)
        .map(|(a, m)| m * (1.0 - a))
        .collect();
    let (slope, shift) = (boxed(&slope, w, h, r), boxed(&shift, w, h, r));
    p.par_iter()
        .enumerate()
        .map(|(i, c)| {
            let slow = f64::from(slope[i] * stops[i] + shift[i]);
            let gain = (-strength * slow).min(4.0).exp2() as f32;
            c.map(|v| v * gain)
        })
        .collect()
}

/// Colour temperature (K) that the light of a picture as a whole comes nearest to, from XYZ pixels.
/// Every lit pixel counts with its colour only, and the less, the further that is from the colours of light
/// sources: a red wall or a green meadow says little about the light on it. `None` for a black picture.
///
/// Two things keep it from taking a colour for the light. Neighbours are averaged first, because the grain of
/// a coloured surface looks grey here and there. And the fewer pixels have the colour of a light source, the
/// closer the answer stays to daylight: a picture of nothing but grass does not tell what light it is in.
///
/// Terms: PH-28-009
pub fn temperature(xyz: &[[f32; 3]]) -> Option<f64> {
    let lights: Vec<[f64; 2]> = (0..16)
        .map(|i| locus(1e6 / (90.0 + 18.0 * f64::from(i))))
        .collect();
    let mut sum = [0.0f64; 3];
    let (mut near, mut lit) = (0.0, 0.0);
    for run in xyz.chunks(NEIGHBOURS) {
        let mean = |k: usize| run.iter().map(|p| f64::from(p[k])).sum::<f64>() / run.len() as f64;
        let p = [mean(0), mean(1), mean(2)];
        let y = p[1];
        if y > 0.0 && p.iter().all(|v| v.is_finite()) {
            let [x, z] = [p[0], p[2]];
            let s = x + y + z;
            let d = x + 15.0 * y + 3.0 * z;
            let off = lights
                .iter()
                .map(|l| (4.0 * x / d - l[0]).powi(2) + (6.0 * y / d - l[1]).powi(2))
                .fold(f64::INFINITY, f64::min);
            let like = (-off / 0.01f64.powi(2)).exp();
            near += like;
            lit += 1.0;
            let w = (like + 1e-3) / s;
            (0..3).for_each(|k| sum[k] += w * p[k]);
        }
    }
    let all: f64 = sum.iter().sum();
    if all <= 0.0 {
        return None;
    }
    // McCamy (1992), Color Res. Appl. 17, 142.
    let (x, y) = (sum[0] / all, sum[1] / all);
    let n = (x - 0.3320) / (0.1858 - y);
    let t = 449.0 * n.powi(3) + 3525.0 * n.powi(2) + 6823.3 * n + 5520.33;
    // Between 6500 K and the light of the scene, as cameras do.
    let full = t.clamp(2800.0, 7500.0);
    let share = near / lit;
    let trust = 0.9 * share.powi(2) / (share.powi(2) + ENOUGH.powi(2));
    Some(1.0 / (trust / full + (1.0 - trust) / 6504.0))
}

/// Pixels of a row that [`temperature`] averages.
const NEIGHBOURS: usize = 16;
/// Share of the picture with the colour of a light source at which [`temperature`] goes half of the way.
const ENOUGH: f64 = 0.1;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_curve_keeps_grey_and_never_burns_out() {
        assert!((curve(0.18) - 0.21).abs() < 1e-12);
        assert!(curve(1.0) > 0.65 && curve(1.0) < 0.8);
        assert!(curve(50.0) < 1.0 && curve(4.0) > 0.92);
        assert!(curve(0.01) < 0.008);
    }

    /// Glare moves light and does not make any.
    #[test]
    fn glare_keeps_the_light() {
        let (w, h) = (128, 96);
        let mut p = vec![[0.0f32; 3]; w * h];
        p[64 + w * 48] = [1000.0; 3];
        let g = glare(&p, (w, h), 0.02);
        let sum: f32 = g.iter().map(|c| c[1]).sum();
        assert!((sum / 1000.0 - 1.0).abs() < 0.02, "{sum}");
        assert!(g[64 + w * 48][1] < 990.0);
        assert!(g[70 + w * 48][1] > g[100 + w * 48][1] && g[100 + w * 48][1] > 0.0);
    }

    /// Two halves 8 stops apart come within 4 at half the strength; fine stripes keep their contrast.
    #[test]
    fn the_range_is_compressed_and_detail_is_kept() {
        let (w, h) = (280, 60);
        let p: Vec<[f32; 3]> = (0..w * h)
            .map(|i| {
                let x = i % w;
                let side = if x < w / 2 { 1.0 / 16.0 } else { 16.0 };
                [side * if x % 4 < 2 { 1.0 } else { 1.1 }; 3]
            })
            .collect();
        let c = compressed(&p, (w, h), 1.0, 0.5);
        let at = |x: usize| f64::from(c[x + w * 30][1]);
        let apart = (at(240) / at(40)).log2();
        assert!((3.8..4.6).contains(&apart), "{apart}");
        let stripe = at(42) / at(40);
        assert!((1.08..1.11).contains(&stripe), "{stripe}");
        assert_eq!(compressed(&p, (w, h), 1.0, 0.0), p);
    }

    #[test]
    fn daylight_is_found() {
        let d65 = [[0.9505f32, 1.0, 1.089]; 4];
        assert!((temperature(&d65).unwrap() - 6504.0).abs() < 30.0);
        assert!(temperature(&[[0.0; 3]]).is_none());
        // Mostly red paint in the same light, and a little grey.
        let mut p = vec![[0.4124f32, 0.2126, 0.0193]; 90];
        p.extend([[0.9505f32, 1.0, 1.089]; 10]);
        assert!((temperature(&p).unwrap() - 6504.0).abs() < 400.0);
    }

    /// Grass in daylight, with the coloured grain of a few samples, does not pass for a warm light; a grey
    /// wall under a warm lamp still does.
    #[test]
    fn grass_is_not_a_light() {
        let noise = |i: usize, k: usize| {
            let x = (i * 3 + k) as f32 * 12.9898;
            (x.sin() * 43_758.547).fract().abs() * 0.6 + 0.7
        };
        let picture = |c: [f32; 3]| -> Vec<[f32; 3]> {
            (0..40_000)
                .map(|i| std::array::from_fn(|k| c[k] * noise(i, k)))
                .collect()
        };
        // Linear sRGB (1.06, 1.00, 0.23) in sunlight.
        let t = temperature(&picture([0.8363, 0.9572, 0.3583])).unwrap();
        assert!((1e6 / t - 1e6 / 6504.0).abs() < 25.0, "{t}");
        // The colour of a black body of 3000 K.
        let t = temperature(&picture([1.0806, 1.0, 0.3953])).unwrap();
        assert!((2800.0..3500.0).contains(&t), "{t}");
    }
}
