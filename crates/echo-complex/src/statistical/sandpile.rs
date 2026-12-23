//! Bak–Tang–Wiesenfeld (BTW) sandpile model.
//!
//! Each site holds an integer height `z_i`. Adding a grain raises one site;
//! whenever a site reaches `z_c = 4` it topples: `z_i → z_i − 4` and each of
//! its four neighbours receives one grain. Avalanches are relaxed until every
//! site is below `z_c` (Bak, Tang & Wiesenfeld 1987, *Phys. Rev. Lett.* 59,
//! 381; unverified original article).
//!
//! Two boundary conditions are provided: `Open` (grains leaving the lattice
//! are lost, the standard dissipative model) and `Closed` (reflecting; every
//! grain stays on the lattice, so the total grain count is conserved
//! exactly).
//!
//! Terms: PH-19-030

use std::collections::VecDeque;

use echo_core::rng::Rng;

use super::StatisticalError;

/// Threshold height at which a site topples (model constant).
///
/// Terms: PH-19-030
pub const TOPPLE_THRESHOLD: u32 = 4;

/// Boundary condition at the edge of the sandpile.
///
/// Terms: PH-19-030
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Boundary {
    /// Grains moving off the lattice are lost (dissipative).
    Open,
    /// Grains moving off the lattice stay at the toppling site (conserving).
    Closed,
}

/// A two-dimensional BTW sandpile on an `l × l` lattice.
///
/// Terms: PH-19-030
#[derive(Debug, Clone)]
pub struct Sandpile {
    l: usize,
    heights: Vec<u32>,
    boundary: Boundary,
    lost: u64,
    topplings: u64,
}

impl Sandpile {
    /// Creates an empty (`z_i = 0`) sandpile.
    ///
    /// Terms: PH-19-030
    pub fn new(l: usize, boundary: Boundary) -> Result<Self, StatisticalError> {
        if l == 0 {
            return Err(StatisticalError::InvalidSize("l must be positive"));
        }
        Ok(Self {
            l,
            heights: vec![0; l * l],
            boundary,
            lost: 0,
            topplings: 0,
        })
    }

    /// Adds one grain at `(x, y)` and relaxes all topplings.
    ///
    /// Returns the avalanche size (number of topplings performed).
    ///
    /// Terms: PH-19-030
    pub fn add_grain(&mut self, x: usize, y: usize) -> Result<u64, StatisticalError> {
        if x >= self.l || y >= self.l {
            return Err(StatisticalError::OutOfRange("site outside lattice"));
        }
        let idx = y * self.l + x;
        self.heights[idx] += 1;
        let avalanche = self.relax(idx);
        Ok(avalanche)
    }

    /// Relaxes topplings starting from `start` until the configuration is
    /// stable. Returns the number of topplings.
    ///
    /// Terms: PH-19-030
    fn relax(&mut self, start: usize) -> u64 {
        let l = self.l;
        let mut queue: VecDeque<usize> = VecDeque::new();
        if self.heights[start] >= TOPPLE_THRESHOLD {
            queue.push_back(start);
        }
        let mut avalanche = 0_u64;
        while let Some(idx) = queue.pop_front() {
            if self.heights[idx] < TOPPLE_THRESHOLD {
                continue;
            }
            let topples = u64::from(self.heights[idx] / TOPPLE_THRESHOLD);
            let t32 = topples as u32;
            self.heights[idx] -= TOPPLE_THRESHOLD * t32;
            avalanche += topples;
            self.topplings += topples;
            let x = idx % l;
            let y = idx / l;
            let neighbours = [
                if x + 1 < l { Some(idx + 1) } else { None },
                if x > 0 { Some(idx - 1) } else { None },
                if y + 1 < l { Some(idx + l) } else { None },
                if y > 0 { Some(idx - l) } else { None },
            ];
            for nb in neighbours {
                match nb {
                    Some(ni) => {
                        self.heights[ni] += t32;
                        if self.heights[ni] >= TOPPLE_THRESHOLD {
                            queue.push_back(ni);
                        }
                    }
                    None => match self.boundary {
                        Boundary::Open => self.lost += topples,
                        Boundary::Closed => {
                            self.heights[idx] += t32;
                            if self.heights[idx] >= TOPPLE_THRESHOLD {
                                queue.push_back(idx);
                            }
                        }
                    },
                }
            }
        }
        avalanche
    }

    /// Adds `count` grains at pseudo-random sites (uniform) and relaxes after
    /// each addition, returning the avalanche size of each addition.
    ///
    /// Terms: PH-19-030
    pub fn add_random_grains(
        &mut self,
        count: u32,
        seed: u64,
    ) -> Result<Vec<u64>, StatisticalError> {
        let rng = Rng::new(seed, 0);
        let n = self.l * self.l;
        let mut sizes = Vec::with_capacity(count as usize);
        for grain in 0..count {
            let u = rng.uniform_f64(grain, 0, 0);
            let site = ((u * n as f64) as usize).min(n - 1);
            let x = site % self.l;
            let y = site / self.l;
            sizes.push(self.add_grain(x, y)?);
        }
        Ok(sizes)
    }

    /// Lattice heights in row-major order (`y · l + x`).
    ///
    /// Terms: PH-19-030
    pub fn heights(&self) -> &[u32] {
        &self.heights
    }

    /// Side length of the lattice.
    ///
    /// Terms: PH-19-030
    pub fn size(&self) -> usize {
        self.l
    }

    /// Total number of grains currently on the lattice.
    ///
    /// Terms: PH-19-030
    pub fn total_grains(&self) -> u64 {
        self.heights.iter().map(|&h| u64::from(h)).sum()
    }

    /// Total number of grains that left the lattice (open boundary only).
    ///
    /// Terms: PH-19-030
    pub fn lost_grains(&self) -> u64 {
        self.lost
    }

    /// Returns true when every site is strictly below the toppling threshold.
    ///
    /// Terms: PH-19-030
    pub fn is_stable(&self) -> bool {
        self.heights.iter().all(|&h| h < TOPPLE_THRESHOLD)
    }

    /// Cumulative number of topplings performed by this sandpile.
    ///
    /// Terms: PH-19-030
    pub fn total_topplings(&self) -> u64 {
        self.topplings
    }
}
