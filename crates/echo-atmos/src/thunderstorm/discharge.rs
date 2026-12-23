//! Dielectric-breakdown model (DBM) for a lightning leader channel in 2D.
//!
//! The model follows Niemeyer, Pietronero and Wiesmann (1984): the potential
//! satisfies the Laplace equation with the grown channel at zero potential and
//! the outer boundary at a fixed potential. A perimeter site grows with a
//! probability proportional to `|E|^eta`. `eta = 0` gives the Eden model (a
//! compact cluster); `eta = 1` gives diffusion-limited aggregation-like
//! branching with the published 2D fractal dimension near 1.71.
//!
//! Random numbers come only from `echo_core::rng::Rng` (counter-based), so the
//! tree is a pure function of the seed and stream.
//!
//! Terms: PH-09-025

use echo_core::rng::Rng;
use echo_core::units::Length;

use super::electrostatics::LaplaceGrid2D;
use super::{ElectricPotential, ThunderstormError, finite};

/// Configuration of a 2D dielectric-breakdown growth.
///
/// Terms: PH-09-025
#[derive(Debug, Clone, PartialEq)]
pub struct DbmConfig {
    /// Number of grid nodes in x (at least 5).
    pub nx: usize,
    /// Number of grid nodes in y (at least 5).
    pub ny: usize,
    /// Grid spacing.
    pub spacing: Length,
    /// Field exponent `eta >= 0`.
    pub eta: f64,
    /// Seed for `echo_core::rng::Rng`.
    pub seed: u64,
    /// Stream for `echo_core::rng::Rng`.
    pub stream: u32,
    /// Fixed potential on the outer boundary.
    pub boundary_potential: ElectricPotential,
    /// SOR tolerance in volts.
    pub tolerance: f64,
    /// Maximum SOR sweeps per growth step.
    pub max_sweeps: usize,
    /// SOR relaxation factor in `(0, 2)`.
    pub omega: f64,
}

impl DbmConfig {
    /// Creates a valid configuration; the seed starts at the grid center.
    ///
    /// Terms: PH-09-025
    pub fn new(
        nx: usize,
        ny: usize,
        spacing: Length,
        eta: f64,
        seed: u64,
        stream: u32,
        boundary_potential: ElectricPotential,
    ) -> Result<Self, ThunderstormError> {
        if nx < 5 || ny < 5 {
            return Err(ThunderstormError::Degenerate(
                "DBM grid needs at least 5x5 nodes",
            ));
        }
        let h = finite(spacing.value(), "grid spacing")?;
        if h <= 0.0 {
            return Err(ThunderstormError::InvalidInput(
                "grid spacing must be positive",
            ));
        }
        let eta_v = finite(eta, "eta")?;
        if eta_v < 0.0 {
            return Err(ThunderstormError::InvalidInput("eta must be non-negative"));
        }
        let potential = finite(boundary_potential.value(), "boundary potential")?;
        if potential <= 0.0 {
            return Err(ThunderstormError::InvalidInput(
                "boundary potential must be positive",
            ));
        }
        Ok(Self {
            nx,
            ny,
            spacing,
            eta,
            seed,
            stream,
            boundary_potential,
            tolerance: 1e-6 * potential,
            max_sweeps: 5_000,
            omega: 1.8,
        })
    }
}

/// A grown dielectric-breakdown tree on a rectangular grid.
///
/// Terms: PH-09-025
#[derive(Debug, Clone)]
pub struct DischargeTree {
    nx: usize,
    ny: usize,
    occupied: Vec<bool>,
    sites: Vec<(usize, usize)>,
}

impl DischargeTree {
    /// Grid width in nodes.
    /// Terms: PH-09-025
    pub fn nx(&self) -> usize {
        self.nx
    }

    /// Grid height in nodes.
    /// Terms: PH-09-025
    pub fn ny(&self) -> usize {
        self.ny
    }

    /// Whether a site belongs to the tree.
    /// Terms: PH-09-025
    pub fn is_occupied(&self, i: usize, j: usize) -> bool {
        i < self.nx && j < self.ny && self.occupied[j * self.nx + i]
    }

    /// Tree sites in growth order (the first entry is the seed).
    /// Terms: PH-09-025
    pub fn sites(&self) -> &[(usize, usize)] {
        &self.sites
    }

    /// Radius of gyration of the sites in grid units.
    ///
    /// Terms: PH-09-025
    pub fn radius_of_gyration(&self) -> Result<f64, ThunderstormError> {
        if self.sites.is_empty() {
            return Err(ThunderstormError::Degenerate("empty tree"));
        }
        let n = self.sites.len() as f64;
        let cx = self.sites.iter().map(|s| s.0 as f64).sum::<f64>() / n;
        let cy = self.sites.iter().map(|s| s.1 as f64).sum::<f64>() / n;
        let rg2 = self
            .sites
            .iter()
            .map(|&(x, y)| {
                let dx = x as f64 - cx;
                let dy = y as f64 - cy;
                dx * dx + dy * dy
            })
            .sum::<f64>()
            / n;
        Ok(rg2.sqrt())
    }
}

/// Grows a DBM tree with at most `max_sites` total sites (including the seed).
///
/// The seed is placed at the center of the grid and fixed at zero potential.
/// Growth stops when `max_sites` is reached or when no non-boundary perimeter
/// candidate remains. The grid is solved after every addition with SOR, warm
/// started from the previous potential.
///
/// Terms: PH-09-025
pub fn grow_dbm(config: &DbmConfig, max_sites: usize) -> Result<DischargeTree, ThunderstormError> {
    if max_sites == 0 {
        return Err(ThunderstormError::InvalidInput(
            "max_sites must be positive",
        ));
    }
    let potential = finite(config.boundary_potential.value(), "boundary potential")?;
    if potential <= 0.0 {
        return Err(ThunderstormError::InvalidInput(
            "boundary potential must be positive",
        ));
    }
    finite(config.eta, "eta")?;
    if config.eta < 0.0 {
        return Err(ThunderstormError::InvalidInput("eta must be non-negative"));
    }
    if config.tolerance <= 0.0 || config.max_sweeps == 0 {
        return Err(ThunderstormError::InvalidInput(
            "tolerance and max_sweeps must be positive",
        ));
    }

    let nx = config.nx;
    let ny = config.ny;
    let mut grid = LaplaceGrid2D::new(nx, ny, config.spacing)?;
    grid.set_omega(config.omega)?;

    let bx = ElectricPotential::new(potential);
    for i in 0..nx {
        grid.set_fixed(i, 0, bx)?;
        grid.set_fixed(i, ny - 1, bx)?;
    }
    for j in 0..ny {
        grid.set_fixed(0, j, bx)?;
        grid.set_fixed(nx - 1, j, bx)?;
    }

    let sx = nx / 2;
    let sy = ny / 2;
    let zero = ElectricPotential::new(0.0);
    grid.set_fixed(sx, sy, zero)?;
    let mut occupied = vec![false; nx * ny];
    occupied[sy * nx + sx] = true;
    let mut sites = vec![(sx, sy)];

    let rng = Rng::new(config.seed, config.stream);
    let mut step: u32 = 0;

    while sites.len() < max_sites {
        grid.solve(config.tolerance, config.max_sweeps)?;

        // Collect unoccupied non-boundary sites adjacent to the tree.
        let mut candidates: Vec<(usize, usize)> = Vec::new();
        let mut seen = vec![false; nx * ny];
        for &(x, y) in &sites {
            let neighbors = [
                (x.wrapping_sub(1), y),
                (x + 1, y),
                (x, y.wrapping_sub(1)),
                (x, y + 1),
            ];
            for (cx, cy) in neighbors {
                if cx == 0 || cy == 0 || cx >= nx - 1 || cy >= ny - 1 {
                    continue;
                }
                let idx = cy * nx + cx;
                if occupied[idx] || grid.is_fixed(cx, cy)? || seen[idx] {
                    continue;
                }
                seen[idx] = true;
                candidates.push((cx, cy));
            }
        }
        if candidates.is_empty() {
            break;
        }

        // Growth probability proportional to |E|^eta.
        let mut weights = Vec::with_capacity(candidates.len());
        let mut total = 0.0_f64;
        for &(cx, cy) in &candidates {
            // Field metric at a perimeter site: for the grounded tree electrode
            // the local bond field is the potential difference to the adjacent
            // zero-potential tree divided by the spacing; the spacing is common
            // to all candidates so the potential itself is the weight.
            let e = grid.potential_value(cx, cy)?.max(0.0);
            let w = if config.eta == 0.0 {
                1.0
            } else {
                e.powf(config.eta)
            };
            if !w.is_finite() || w < 0.0 {
                return Err(ThunderstormError::NonFinite("growth weight"));
            }
            total += w;
            weights.push(w);
        }
        if total <= 0.0 || !total.is_finite() {
            return Err(ThunderstormError::Degenerate(
                "no candidate has a positive growth weight",
            ));
        }
        let u = rng.uniform_f64(step, 0, 0) * total;
        let mut cumulative = 0.0_f64;
        let mut chosen = *candidates.last().expect("candidates is non-empty");
        for (idx, &(cx, cy)) in candidates.iter().enumerate() {
            cumulative += weights[idx];
            if u < cumulative {
                chosen = (cx, cy);
                break;
            }
        }
        let (cx, cy) = chosen;
        grid.set_fixed(cx, cy, zero)?;
        occupied[cy * nx + cx] = true;
        sites.push((cx, cy));
        step = step.wrapping_add(1);
    }

    Ok(DischargeTree {
        nx,
        ny,
        occupied,
        sites,
    })
}

/// Box-counting fractal dimension of a site set.
///
/// `box_sizes` are box edge lengths in grid cells; at least two sizes that
/// contain at least one site are required. The dimension is the negative slope
/// of `ln N(s)` against `ln s` fitted by least squares.
///
/// Terms: PH-09-025
pub fn box_counting_dimension(
    sites: &[(usize, usize)],
    box_sizes: &[usize],
) -> Result<f64, ThunderstormError> {
    if sites.is_empty() {
        return Err(ThunderstormError::Degenerate("empty site set"));
    }
    if box_sizes.len() < 2 {
        return Err(ThunderstormError::Degenerate(
            "box counting needs at least two box sizes",
        ));
    }
    let mut points = Vec::new();
    for &s in box_sizes {
        if s == 0 {
            return Err(ThunderstormError::InvalidInput("box size must be positive"));
        }
        let mut boxes: Vec<(usize, usize)> = sites.iter().map(|&(x, y)| (x / s, y / s)).collect();
        boxes.sort_unstable();
        boxes.dedup();
        let count = boxes.len() as f64;
        if count > 0.0 {
            points.push((s as f64, count));
        }
    }
    if points.len() < 2 {
        return Err(ThunderstormError::Degenerate(
            "fewer than two non-empty box sizes",
        ));
    }
    let n = points.len() as f64;
    let mean_x = points.iter().map(|p| p.0.ln()).sum::<f64>() / n;
    let mean_y = points.iter().map(|p| p.1.ln()).sum::<f64>() / n;
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (s, count) in points {
        let dx = s.ln() - mean_x;
        let dy = count.ln() - mean_y;
        num += dx * dy;
        den += dx * dx;
    }
    if den <= 0.0 {
        return Err(ThunderstormError::Degenerate(
            "box sizes do not span a range",
        ));
    }
    Ok(-num / den)
}
