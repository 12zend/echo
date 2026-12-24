//! Amorphous structures: dense random cluster, Debye scattering and pair correlation
//! (PH-22-015).
//!
//! Terms: PH-22-015

use echo_core::rng::Rng;

use super::{CrystalResult, require_positive};

/// Builds a deterministic dense random cluster by random sequential addition.
///
/// `count` atoms are placed in a cube of side `box_length` (m) with minimum
/// separation `min_distance` (m). Random numbers come from [`Rng`].
///
/// Terms: PH-22-015
pub fn dense_random_cluster(
    count: usize,
    box_length: f64,
    min_distance: f64,
    seed: u64,
) -> CrystalResult<Vec<[f64; 3]>> {
    let l = require_positive(box_length, "box length")?;
    let d = require_positive(min_distance, "minimum distance")?;
    if count == 0 {
        return Ok(Vec::new());
    }
    let rng = Rng::new(seed, 0);
    let mut points: Vec<[f64; 3]> = Vec::with_capacity(count);
    let d2 = d * d;
    let max_trials = count * 4000;
    let mut trial = 0u32;
    while points.len() < count && (trial as usize) < max_trials {
        let x = l * rng.uniform_f64(trial, 0, 0);
        let y = l * rng.uniform_f64(trial, 0, 1);
        let z = l * rng.uniform_f64(trial, 0, 2);
        trial += 1;
        let ok = points.iter().all(|p| {
            let dx = p[0] - x;
            let dy = p[1] - y;
            let dz = p[2] - z;
            dx * dx + dy * dy + dz * dz >= d2
        });
        if ok {
            points.push([x, y, z]);
        }
    }
    if points.len() < count {
        return Err(super::CrystalError(format!(
            "could place only {} of {count} atoms",
            points.len()
        )));
    }
    Ok(points)
}

/// Debye scattering intensity `I(q) = Σ_i Σ_j f² sin(q r_ij) / (q r_ij)`.
///
/// `positions` are in metres and `q` in m⁻¹. The self terms (`i = j`) contribute
/// `N f²`.
///
/// Terms: PH-22-015
pub fn debye_scattering(q: f64, positions: &[[f64; 3]], form_factor: f64) -> CrystalResult<f64> {
    let qv = require_positive(q, "q")?;
    let f = require_positive(form_factor, "form factor")?;
    let n = positions.len();
    let mut sum = 0.0;
    for i in 0..n {
        for j in 0..n {
            if i == j {
                sum += 1.0;
            } else {
                let dx = positions[i][0] - positions[j][0];
                let dy = positions[i][1] - positions[j][1];
                let dz = positions[i][2] - positions[j][2];
                let r = (dx * dx + dy * dy + dz * dz).sqrt();
                let qr = qv * r;
                sum += (qr).sin() / qr;
            }
        }
    }
    Ok(sum * f * f)
}

/// Orientational average of `|Σ_i f exp(i q·(R x_i))|²` over random rotations `R`.
///
/// This is an independent numerical route to the Debye formula.
///
/// Terms: PH-22-015
pub fn orientational_scattering(
    q: f64,
    positions: &[[f64; 3]],
    form_factor: f64,
    orientations: usize,
    seed: u64,
) -> CrystalResult<f64> {
    let qv = require_positive(q, "q")?;
    let f = require_positive(form_factor, "form factor")?;
    if orientations == 0 {
        return Err(super::CrystalError("orientations must be positive".into()));
    }
    let rng = Rng::new(seed, 1);
    let mut total = 0.0;
    for s in 0..orientations {
        let u1 = rng.uniform_f64(s as u32, 0, 0);
        let u2 = rng.uniform_f64(s as u32, 0, 1);
        let u3 = rng.uniform_f64(s as u32, 0, 2);
        // Uniform random rotation via a random unit quaternion (Shoemake).
        let (s1, s2) = ((1.0 - u1).sqrt(), u1.sqrt());
        let (t1, t2) = (core::f64::consts::TAU * u2, core::f64::consts::TAU * u3);
        let (x, y, z, w) = (s1 * t1.sin(), s1 * t1.cos(), s2 * t2.sin(), s2 * t2.cos());
        let r = [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ],
            [
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ],
            [
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ];
        let mut re = 0.0;
        let mut im = 0.0;
        for p in positions {
            let rz = r[2][0] * p[0] + r[2][1] * p[1] + r[2][2] * p[2];
            let phase = qv * rz;
            re += phase.cos();
            im += phase.sin();
        }
        total += (re * re + im * im) * f * f;
    }
    Ok(total / orientations as f64)
}

/// Reduced pair distribution `g(r)` on radial bins from a finite cluster.
///
/// Returns `(r_mid, g)` pairs with `g(r) = (N / (N-1)) * (V / (N 4π r² dr)) * pairs`.
///
/// Terms: PH-22-015
pub fn pair_correlation(
    positions: &[[f64; 3]],
    box_length: f64,
    r_max: f64,
    bins: usize,
) -> CrystalResult<Vec<(f64, f64)>> {
    let l = require_positive(box_length, "box length")?;
    let rmax = require_positive(r_max, "r max")?;
    if bins == 0 {
        return Err(super::CrystalError("bins must be positive".into()));
    }
    let n = positions.len();
    if n < 2 {
        return Ok(Vec::new());
    }
    let dr = rmax / bins as f64;
    let mut counts = vec![0.0; bins];
    for i in 0..n {
        for j in (i + 1)..n {
            let dx = positions[i][0] - positions[j][0];
            let dy = positions[i][1] - positions[j][1];
            let dz = positions[i][2] - positions[j][2];
            let r = (dx * dx + dy * dy + dz * dz).sqrt();
            if r < rmax {
                let b = (r / dr) as usize;
                if b < bins {
                    counts[b] += 2.0;
                }
            }
        }
    }
    let volume = l * l * l;
    let mut out = Vec::with_capacity(bins);
    for (b, c) in counts.iter().enumerate() {
        let r0 = b as f64 * dr;
        let r1 = r0 + dr;
        let r_mid = 0.5 * (r0 + r1);
        let shell = 4.0 * core::f64::consts::PI * r_mid * r_mid * dr;
        let g = (n as f64 / (n as f64 - 1.0)) * (volume / (n as f64 * shell)) * c;
        out.push((r_mid, g));
    }
    Ok(out)
}
