//! Removes the grain of a picture that was computed from few samples.
//!
//! The mean of a random estimate is right and its scatter is not part of the scene. Neighbouring pixels
//! that see the same surface under the same light differ by that scatter only, so their mean is a better
//! estimate. Which neighbours those are is judged by small patches of the picture, measured in units of its
//! own scatter (non-local means: Buades, Coll & Morel 2005; for path tracing Rousselle, Manzi & Zwicker
//! 2013, *Computer Graphics Forum* 32, 121), and by what the first matte surface behind each pixel is: its
//! colour, its direction and its distance, which are known without scatter. The light is averaged, and the
//! colour of the surface is put back afterwards, so that textures stay sharp.
//!
//! This step is a statistical estimate, not physics: it can blur faint shadows. RAW files never pass
//! through it.
//!
//! Terms: PH-28-004, PH-20-002

use rayon::prelude::*;

/// What a pixel looks at, as means over the pixel.
///
/// Terms: PH-08-007
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Look {
    /// Reflectance in the red, green and blue; 1 for the sky.
    pub albedo: [f32; 3],
    /// Unit normal, zero for the sky.
    pub normal: [f32; 3],
    /// Logarithm of the distance (m).
    pub depth: f32,
}

/// Picture in independent parts of the same expectation.
#[derive(Debug, Clone, Default)]
pub struct Parts {
    /// Pictures, linear RGB in any unit, rows from the top.
    pub pictures: Vec<Vec<[f32; 3]>>,
    /// Number of samples in each.
    pub samples: Vec<u32>,
}

/// Radius of the search window and of the patches, px.
const WINDOW: i32 = 7;
const PATCH: usize = 2;
/// Scatter that counts as the same, in units of the standard deviation.
const LIKENESS: f32 = 0.75;
/// Ratio of the variances up to which a neighbour counts in full.
const CALM: f32 = 12.0;
/// Rows computed at once.
const BAND: usize = 24;

fn luma(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

impl Parts {
    /// Adds a picture of `n` samples to the part with the fewest, `most` parts in all.
    pub fn add(&mut self, picture: &[[f32; 3]], n: u32, most: usize) {
        if self.pictures.len() < most {
            self.pictures.push(picture.to_vec());
            self.samples.push(n);
            return;
        }
        let Some(k) = (0..self.samples.len()).min_by_key(|&k| self.samples[k]) else {
            return;
        };
        let (a, b) = (self.samples[k] as f32, n as f32);
        let t = b / (a + b);
        self.pictures[k]
            .par_iter_mut()
            .zip(picture)
            .for_each(|(x, y)| (0..3).for_each(|c| x[c] += t * (y[c] - x[c])));
        self.samples[k] += n;
    }

    /// Mean and the variance of the mean. A part that is far brighter than all its surroundings in the other
    /// parts holds a stray path of enormous weight; it is cut to what the surroundings allow.
    fn mean(&self, width: usize, height: usize) -> (Vec<[f32; 3]>, Vec<f32>) {
        let total: u32 = self.samples.iter().sum();
        let parts = self.pictures.len();
        (0..width * height)
            .into_par_iter()
            .map_init(Vec::new, |near: &mut Vec<f32>, i| {
                let (x, y) = (i % width, i / width);
                near.clear();
                for b in y.saturating_sub(1)..(y + 2).min(height) {
                    for a in x.saturating_sub(1)..(x + 2).min(width) {
                        near.extend(self.pictures.iter().map(|p| luma(p[a + width * b])));
                    }
                }
                let k = near.len() * 3 / 4;
                let high = *near.select_nth_unstable_by(k, f32::total_cmp).1;
                let limit = if parts > 2 {
                    5.0 * high + 1e-30
                } else {
                    f32::INFINITY
                };
                let cut = |c: [f32; 3]| {
                    let l = luma(c);
                    if l > limit && high > 0.0 {
                        c.map(|v| v * limit / l)
                    } else {
                        c
                    }
                };
                let mut m = [0.0; 3];
                for (p, &n) in self.pictures.iter().zip(&self.samples) {
                    let c = cut(p[i]);
                    (0..3).for_each(|k| m[k] += c[k] * n as f32 / total as f32);
                }
                if parts < 2 {
                    return (m, luma(m).powi(2));
                }
                let l = luma(m);
                let v: f32 = self
                    .pictures
                    .iter()
                    .zip(&self.samples)
                    .map(|(p, &n)| n as f32 * (luma(cut(p[i])) - l).powi(2))
                    .sum();
                (m, v / (total as f32 * (parts - 1) as f32))
            })
            .unzip()
    }
}

/// Mean over the 3 × 3 pixels around each.
fn soft(v: &[f32], width: usize, height: usize) -> Vec<f32> {
    (0..v.len())
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % width, i / width);
            let (mut s, mut n) = (0.0, 0.0);
            for b in y.saturating_sub(1)..(y + 2).min(height) {
                for a in x.saturating_sub(1)..(x + 2).min(width) {
                    s += v[a + width * b];
                    n += 1.0;
                }
            }
            s / n
        })
        .collect()
}

/// Picture without its grain. `strength` 1 is the usual amount, 0 none.
///
/// # Panics
/// Panics when the sizes do not agree.
///
/// Terms: PH-28-004
pub fn denoise(
    (width, height): (usize, usize),
    parts: &Parts,
    looks: &[Look],
    strength: f32,
) -> Vec<[f32; 3]> {
    let n = width * height;
    assert!(looks.len() == n && parts.pictures.iter().all(|p| p.len() == n));
    if parts.pictures.is_empty() {
        return vec![[0.0; 3]; n];
    }
    let (mean, variance) = parts.mean(width, height);
    if strength <= 0.0 {
        return mean;
    }
    // Light without the colour of the surface.
    let base = |i: usize| looks[i].albedo.map(|a| a.max(0.0) + 0.02);
    let light: Vec<[f32; 3]> = (0..n)
        .into_par_iter()
        .map(|i| {
            let a = base(i);
            [0, 1, 2].map(|c| mean[i][c] / a[c])
        })
        .collect();
    let raw: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| variance[i] / luma(base(i)).powi(2))
        .collect();
    let scatter = soft(&raw, width, height);
    // Where all is dark and still, the ratio of two zeros is one.
    let floor = scatter.iter().sum::<f32>() / n as f32 * 1e-9 + 1e-30;
    let scatter: Vec<f32> = scatter.into_iter().map(|v| v + floor).collect();
    let k2 = (LIKENESS * strength).powi(2);
    let mut out = vec![[0.0; 3]; n];
    out.par_chunks_mut(BAND * width)
        .enumerate()
        .for_each(|(b, rows)| {
            let y0 = b * BAND;
            let count = rows.len() / width;
            // Rows of the band with the margin that the patches need.
            let (top, end) = (y0.saturating_sub(PATCH), (y0 + count + PATCH).min(height));
            let mut sum = vec![[0.0f32; 4]; rows.len()];
            let mut most = vec![0.0f32; rows.len()];
            let mut d = vec![0.0f32; (end - top) * width];
            let mut run = vec![0.0f32; (end - top) * width];
            for dy in -WINDOW..=WINDOW {
                for dx in -WINDOW..=WINDOW {
                    let other = |x: usize, y: usize| {
                        let (a, b) = (x as i32 + dx, y as i32 + dy);
                        (a >= 0 && b >= 0 && a < width as i32 && b < height as i32)
                            .then(|| a as usize + width * b as usize)
                    };
                    for y in top..end {
                        for x in 0..width {
                            let p = x + width * y;
                            d[x + width * (y - top)] = match other(x, y) {
                                None => 4.0,
                                Some(q) => {
                                    let (u, v) = (light[p], light[q]);
                                    let (vp, vq) = (scatter[p], scatter[q]);
                                    let diff = (u[0] - v[0]).powi(2)
                                        + (u[1] - v[1]).powi(2)
                                        + (u[2] - v[2]).powi(2);
                                    // The colours scatter together: a third of the sum stands for the brightness.
                                    (diff / 3.0 - (vp + vq.min(vp))) / (1e-12 + k2 * (vp + vq))
                                }
                            };
                        }
                    }
                    // Mean over the patch, along the rows and then across them.
                    for (r, s) in run.chunks_mut(width).zip(d.chunks(width)) {
                        for (x, o) in r.iter_mut().enumerate() {
                            let (a, b) = (x.saturating_sub(PATCH), (x + PATCH + 1).min(width));
                            *o = s[a..b].iter().sum::<f32>() / (b - a) as f32;
                        }
                    }
                    for y in y0..y0 + count {
                        let (a, b) = (y.saturating_sub(PATCH).max(top), (y + PATCH + 1).min(end));
                        for x in 0..width {
                            let Some(q) = other(x, y) else { continue };
                            let p = x + width * y;
                            let patch = (a..b).map(|r| run[x + width * (r - top)]).sum::<f32>()
                                / (b - a) as f32;
                            let (f, g) = (&looks[p], &looks[q]);
                            let gap = |a: [f32; 3], b: [f32; 3]| {
                                (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f32>()
                            };
                            let other = gap(f.normal, g.normal) / 0.08
                                + gap(f.albedo, g.albedo) / 0.03
                                + (f.depth - g.depth).powi(2) / 0.01;
                            // A neighbour that scatters far more than the pixel holds light of its own, such as
                            // a star: it has nothing to tell about this one.
                            let calm = (CALM * scatter[p] / scatter[q].max(1e-30)).min(1.0);
                            let w = (-patch.max(0.0) - other).exp() * calm;
                            if w < 1e-4 {
                                continue;
                            }
                            let i = x + width * (y - y0);
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            most[i] = most[i].max(w);
                            let c = light[q];
                            (0..3).for_each(|k| sum[i][k] += w * c[k]);
                            sum[i][3] += w;
                        }
                    }
                }
            }
            for (i, o) in rows.iter_mut().enumerate() {
                let p = i + width * y0;
                // The pixel itself counts as much as its best neighbour.
                let w = if most[i] > 0.0 { most[i] } else { 1.0 };
                let a = base(p);
                *o = [0, 1, 2].map(|k| (sum[i][k] + w * light[p][k]) / (sum[i][3] + w) * a[k]);
            }
        });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use echo_core::rng::Rng;

    /// Two halves of different brightness on a chequered ground: the grain goes, the edge and the pattern
    /// stay, and the mean does not change.
    #[test]
    fn grain_goes_and_edges_stay() {
        let (w, h) = (64, 48);
        let rng = Rng::new(5, 9);
        let albedo = |i: usize| {
            if (i % w / 4 + i / w / 4) % 2 == 0 {
                0.8
            } else {
                0.2
            }
        };
        let light = |i: usize| if i % w < w / 2 { 1.0 } else { 0.3 };
        let mut parts = Parts::default();
        for s in 0..6u32 {
            let p: Vec<[f32; 3]> = (0..w * h)
                .map(|i| {
                    let u = rng.uniform_f64(i as u32, s, 0) as f32;
                    [light(i) * albedo(i) * (0.2 + 1.6 * u); 3]
                })
                .collect();
            parts.add(&p, 1, 6);
        }
        let looks: Vec<Look> = (0..w * h)
            .map(|i| Look {
                albedo: [albedo(i); 3],
                normal: [0.0, 1.0, 0.0],
                depth: 0.0,
            })
            .collect();
        let error = |p: &[[f32; 3]]| {
            let e: f32 = (0..w * h)
                .map(|i| (p[i][0] - light(i) * albedo(i)).powi(2))
                .sum();
            (e / (w * h) as f32).sqrt()
        };
        let (before, after) = (
            denoise((w, h), &parts, &looks, 0.0),
            denoise((w, h), &parts, &looks, 1.0),
        );
        assert!(
            error(&after) < 0.4 * error(&before),
            "{} {}",
            error(&after),
            error(&before)
        );
        let mean = |p: &[[f32; 3]]| p.iter().map(|c| c[0]).sum::<f32>() / (w * h) as f32;
        assert!((mean(&after) / mean(&before) - 1.0).abs() < 0.03);
    }

    /// One stray path does not leave a bright dot.
    #[test]
    fn stray_paths_are_cut() {
        let (w, h) = (16, 16);
        let mut parts = Parts::default();
        for s in 0..6 {
            let mut p = vec![[1.0f32; 3]; w * h];
            if s == 2 {
                p[100] = [900.0; 3];
            }
            parts.add(&p, 4, 6);
        }
        let out = denoise((w, h), &parts, &vec![Look::default(); w * h], 1.0);
        assert!(out[100][0] < 2.0, "{:?}", out[100]);
    }
}
