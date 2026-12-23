//! Diffusion-limited aggregation (DLA) and fractal dimension measurement.
//!
//! On a square lattice a seed particle sits at the centre; walkers launched
//! from a circle around the cluster perform isotropic nearest-neighbour random
//! walks and stick on first contact (Witten & Sander 1981, *Phys. Rev. Lett.*
//! 47, 1400; unverified original article). The 2D cluster has fractal
//! dimension `D_f ≈ 1.71` (reference value from the task card, unverified).
//!
//! Terms: PH-19-017

use echo_core::rng::Rng;
use echo_core::units::Dimensionless;

use super::StatisticalError;

/// A 2D lattice DLA cluster.
///
/// Terms: PH-19-017
#[derive(Debug, Clone)]
pub struct DlaCluster {
    /// Side length of the square lattice.
    pub l: usize,
    /// Occupancy grid (`y·l + x`).
    pub occupied: Vec<bool>,
    /// Attached particle coordinates `(x, y)` in lattice units.
    pub positions: Vec<(usize, usize)>,
    /// Coordinates of the seed particle.
    pub center: (usize, usize),
}

/// Grows a 2D DLA cluster of `n_particles` particles (the seed counts as one)
/// on a square lattice using the counter-based RNG.
///
/// Terms: PH-19-017
pub fn dla_2d(n_particles: usize, seed: u64) -> Result<DlaCluster, StatisticalError> {
    if n_particles == 0 {
        return Err(StatisticalError::InvalidSize(
            "n_particles must be positive",
        ));
    }
    // Lattice large enough for the largest launch/kill radius (estimate R ~ n^0.6).
    let l = ((10.0 * (n_particles as f64).powf(0.6)).ceil() as usize)
        .max(64)
        .next_power_of_two();
    let center = (l / 2, l / 2);
    let mut occupied = vec![false; l * l];
    let seed_site = center.1 * l + center.0;
    occupied[seed_site] = true;
    let mut positions = Vec::with_capacity(n_particles);
    positions.push(center);
    let mut r_max = 0.0_f64;
    let rng = Rng::new(seed, 0);
    let margin = 2_isize;
    let upper = l as isize - 1 - margin;

    for particle in 1..n_particles {
        let pixel = particle as u32;
        let mut draw = 0_u32;
        'walker: loop {
            let r_launch = (r_max + 5.0).max(8.0);
            let r_kill = 2.0 * r_launch + 10.0;
            let u_angle = rng.uniform_f64(pixel, draw, 0);
            draw += 1;
            let angle = 2.0 * std::f64::consts::PI * u_angle;
            let mut x = (center.0 as f64 + r_launch * angle.cos()).round() as isize;
            let mut y = (center.1 as f64 + r_launch * angle.sin()).round() as isize;
            if x < margin || x > upper || y < margin || y > upper {
                continue 'walker;
            }
            loop {
                let u = rng.uniform_f64(pixel, draw, 0);
                draw += 1;
                let dir = ((u * 4.0) as u32).min(3);
                let (nx, ny) = match dir {
                    0 => (x + 1, y),
                    1 => (x - 1, y),
                    2 => (x, y + 1),
                    _ => (x, y - 1),
                };
                if nx < margin || nx > upper || ny < margin || ny > upper {
                    continue 'walker;
                }
                let nxu = nx as usize;
                let nyu = ny as usize;
                if occupied[nyu * l + nxu] {
                    // Attach at the current empty site adjacent to the cluster.
                    let xu = x as usize;
                    let yu = y as usize;
                    let idx = yu * l + xu;
                    if !occupied[idx] {
                        occupied[idx] = true;
                        positions.push((xu, yu));
                        let dx = xu as f64 - center.0 as f64;
                        let dy = yu as f64 - center.1 as f64;
                        r_max = r_max.max((dx * dx + dy * dy).sqrt());
                    }
                    break 'walker;
                }
                x = nx;
                y = ny;
                let dx = x as f64 - center.0 as f64;
                let dy = y as f64 - center.1 as f64;
                if (dx * dx + dy * dy).sqrt() > r_kill {
                    continue 'walker;
                }
            }
        }
        debug_assert_eq!(positions.len(), particle + 1);
    }
    Ok(DlaCluster {
        l,
        occupied,
        positions,
        center,
    })
}

/// Least-squares slope of `log(y)` against `log(x)`.
fn log_log_slope(xs: &[f64], ys: &[f64]) -> Result<f64, StatisticalError> {
    if xs.len() != ys.len() || xs.len() < 2 {
        return Err(StatisticalError::InsufficientData(
            "need at least two (x, y) pairs",
        ));
    }
    let n = xs.len() as f64;
    let mut sx = 0.0;
    let mut sy = 0.0;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        if !x.is_finite() || !y.is_finite() || x <= 0.0 || y <= 0.0 {
            return Err(StatisticalError::OutOfRange(
                "log-log fit requires positive values",
            ));
        }
        let lx = x.ln();
        let ly = y.ln();
        sx += lx;
        sy += ly;
        sxx += lx * lx;
        sxy += lx * ly;
    }
    let denom = n * sxx - sx * sx;
    if denom == 0.0 || !denom.is_finite() {
        return Err(StatisticalError::InsufficientData(
            "degenerate x values in log-log fit",
        ));
    }
    Ok((n * sxy - sx * sy) / denom)
}

/// Estimates the fractal dimension from the mass–radius scaling
/// `N(r) ∝ r^{D_f}`, where `N(r)` counts particles within Euclidean distance
/// `r` of the seed, for radii `r_min <= r <= r_max`.
///
/// Terms: PH-19-017
pub fn mass_radius_dimension(
    cluster: &DlaCluster,
    r_min: f64,
    r_max: f64,
) -> Result<Dimensionless, StatisticalError> {
    if !r_min.is_finite() || !r_max.is_finite() || r_min < 1.0 || r_max <= r_min {
        return Err(StatisticalError::OutOfRange("require 1 <= r_min < r_max"));
    }
    let cx = cluster.center.0 as f64;
    let cy = cluster.center.1 as f64;
    let radii: Vec<f64> = cluster
        .positions
        .iter()
        .map(|&(x, y)| {
            let dx = x as f64 - cx;
            let dy = y as f64 - cy;
            (dx * dx + dy * dy).sqrt()
        })
        .collect();
    let mut rs = Vec::new();
    let mut ns = Vec::new();
    let r_hi = ((r_max as usize).min(cluster.l) as f64).max(r_min + 1.0);
    let r_lo = r_min.max(1.0);
    let mut r = r_lo.ceil();
    while r <= r_hi {
        let count = radii.iter().filter(|&&d| d <= r).count() as f64;
        if count > 0.0 {
            rs.push(r);
            ns.push(count);
        }
        r += 1.0;
    }
    let slope = log_log_slope(&rs, &ns)?;
    Ok(Dimensionless::new(slope))
}

/// Estimates the fractal dimension by box counting: counts boxes of size
/// `box_size` containing at least one particle and fits `log N_box` versus
/// `log(1/box_size)`.
///
/// Terms: PH-19-017
pub fn box_counting_dimension(
    cluster: &DlaCluster,
    box_sizes: &[usize],
) -> Result<Dimensionless, StatisticalError> {
    if box_sizes.len() < 2 {
        return Err(StatisticalError::InsufficientData(
            "need at least two box sizes",
        ));
    }
    let l = cluster.l;
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    for &box_size in box_sizes {
        if box_size == 0 {
            return Err(StatisticalError::OutOfRange("box size must be positive"));
        }
        let nx = l.div_ceil(box_size);
        let mut seen = vec![false; nx * nx];
        let mut count = 0usize;
        for &(x, y) in &cluster.positions {
            let bx = x / box_size;
            let by = y / box_size;
            let idx = by * nx + bx;
            if !seen[idx] {
                seen[idx] = true;
                count += 1;
            }
        }
        if count > 0 {
            xs.push(box_size as f64);
            ys.push(count as f64);
        }
    }
    let slope = log_log_slope(&xs, &ys)?;
    Ok(Dimensionless::new(-slope))
}
