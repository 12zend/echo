//! Deterministic stochastic branching of a spark channel.
//!
//! This is a procedural branching model, not a streamer simulation: it draws
//! connected channels between two electrodes with a counter-based RNG so that
//! the same seed gives the same picture on any thread count.
//!
//! Terms: PH-07-051

use echo_core::rng::Rng;

/// One connected spark channel as a polyline in normalised coordinates
/// (`x` across in `[0, 1]`, `y` down in `[0, 1]`).
///
/// Terms: PH-07-051
#[derive(Debug, Clone, PartialEq)]
pub struct SparkBranch {
    /// Vertices `(x, y)` from the upper to the lower electrode or a tip.
    pub points: Vec<(f64, f64)>,
}

fn unit(rng: &Rng, counter: &mut u32, depth: u32) -> f64 {
    let u = rng.uniform_f64(*counter, depth, 7);
    *counter = counter.wrapping_add(1);
    u
}

/// Generates a set of connected spark branches from the upper electrode
/// (`y = 0`) toward the lower electrode (`y = 1`).
///
/// Terms: PH-07-051
pub fn spark_branches(seed: u64, roots: usize, max_steps: usize) -> Vec<SparkBranch> {
    let rng = Rng::new(seed, 17);
    let mut counter = 0u32;
    let mut branches = Vec::new();
    let mut tips: Vec<((f64, f64), f64, usize, f64)> = Vec::new();
    let root_count = roots.max(1);
    for k in 0..root_count {
        let x = if root_count == 1 {
            0.5
        } else {
            0.2 + 0.6 * k as f64 / (root_count - 1) as f64
        };
        tips.push(((x, 0.0), 0.0, 0, 1.0));
    }
    let mut count = 0usize;
    while let Some(((x0, y0), mut angle, depth, scale)) = tips.pop() {
        if count >= max_steps * 4 {
            break;
        }
        count += 1;
        let step = 0.018 * (0.6 + 0.4 * scale);
        let mut points = vec![(x0, y0)];
        let mut x = x0;
        let mut y = y0;
        let budget = if depth == 0 {
            max_steps
        } else {
            (max_steps as f64 * (0.18 + 0.35 * scale)) as usize
        };
        for s in 0..budget {
            let noise = (unit(&rng, &mut counter, depth as u32) - 0.5)
                + (unit(&rng, &mut counter, depth as u32) - 0.5)
                + (unit(&rng, &mut counter, depth as u32) - 0.5);
            angle = 0.72 * angle + 0.55 * noise;
            // Pull slightly toward the vertical so channels make progress.
            angle -= 0.12 * angle.abs() * angle.signum();
            angle = angle.clamp(-1.25, 1.25);
            x += step * angle.sin();
            y += step * angle.cos();
            if x < 0.01 || x > 0.99 {
                x = x.clamp(0.01, 0.99);
                angle = -angle;
            }
            if y > 1.0 {
                y = 1.0;
                points.push((x, y));
                break;
            }
            points.push((x, y));
            if depth < 3 && s > 2 && y < 0.94 {
                let spawn = unit(&rng, &mut counter, depth as u32);
                if spawn < 0.075 * scale {
                    let sign = if unit(&rng, &mut counter, depth as u32) < 0.5 {
                        -1.0
                    } else {
                        1.0
                    };
                    let offset = sign * (0.35 + 0.55 * unit(&rng, &mut counter, depth as u32));
                    tips.push((
                        (x, y),
                        (angle + offset).clamp(-1.3, 1.3),
                        depth + 1,
                        scale * 0.78,
                    ));
                }
            }
            if depth > 0 && s + 1 == budget {
                // Side branches end in a short bright tip.
                points.push((x + 0.004 * angle.sin(), y + 0.004));
            }
        }
        if points.len() >= 2 {
            branches.push(SparkBranch { points });
        }
    }
    branches
}

/// Rasterises branches into a normalised intensity grid of `width x height`
/// pixels (row-major, top row first), adding a small Gaussian channel glow.
///
/// Terms: PH-07-051
pub fn rasterise_branches(
    branches: &[SparkBranch],
    width: usize,
    height: usize,
    glow_sigma_px: f64,
) -> Vec<f64> {
    let mut field = vec![0.0_f64; width * height];
    if width == 0 || height == 0 || glow_sigma_px <= 0.0 {
        return field;
    }
    let sigma2 = glow_sigma_px * glow_sigma_px;
    let add = |field: &mut [f64], px: f64, py: f64, amp: f64| {
        let cx = ((px * (width - 1) as f64).round() as isize).clamp(0, width as isize - 1);
        let cy = ((py * (height - 1) as f64).round() as isize).clamp(0, height as isize - 1);
        let rad = (glow_sigma_px * 3.0).ceil() as isize;
        for dy in -rad..=rad {
            for dx in -rad..=rad {
                let x = cx + dx;
                let y = cy + dy;
                if x < 0 || y < 0 || x >= width as isize || y >= height as isize {
                    continue;
                }
                let d2 = (dx * dx + dy * dy) as f64;
                let w = (-0.5 * d2 / sigma2).exp();
                field[y as usize * width + x as usize] += amp * w;
            }
        }
    };
    for branch in branches {
        for pair in branch.points.windows(2) {
            let (x0, y0) = pair[0];
            let (x1, y1) = pair[1];
            let pieces = 4;
            for k in 0..pieces {
                let t = (k as f64 + 0.5) / pieces as f64;
                let x = x0 + (x1 - x0) * t;
                let y = y0 + (y1 - y0) * t;
                add(&mut field, x, y, 1.0);
            }
        }
        if let Some(&(x, y)) = branch.points.last() {
            add(&mut field, x, y, 0.4);
        }
    }
    field
}
