//! Lattice percolation: Union–Find, bond/site thresholds and clusters.
//!
//! The 2D square-lattice bond percolation threshold is `p_c = 1/2` (Kesten
//! 1980, *Percolation Theory for Mathematicians*; self-duality of the square
//! lattice). The site threshold is `p_c ≈ 0.5927` (Stauffer & Aharony 1994,
//! *Introduction to Percolation Theory*, 2nd ed.). Both values are quoted from
//! the task card; the original sources were not opened here (unverified).
//!
//! Terms: PH-19-013

use echo_core::rng::Rng;
use echo_core::units::Dimensionless;

use super::StatisticalError;

/// Union–Find (disjoint-set) structure with path halving and union by size.
///
/// Terms: PH-19-013
#[derive(Debug, Clone)]
pub struct UnionFind {
    parent: Vec<u32>,
    size: Vec<u32>,
    components: usize,
}

impl UnionFind {
    /// Creates `n` singleton sets.
    ///
    /// Terms: PH-19-013
    pub fn new(n: usize) -> Self {
        Self {
            parent: (0..n as u32).collect(),
            size: vec![1; n],
            components: n,
        }
    }

    /// Returns the representative of `x`, compressing the path.
    ///
    /// Terms: PH-19-013
    pub fn find(&mut self, mut x: u32) -> u32 {
        let mut root = x;
        while self.parent[root as usize] != root {
            root = self.parent[root as usize];
        }
        while self.parent[x as usize] != root {
            let next = self.parent[x as usize];
            self.parent[x as usize] = root;
            x = next;
        }
        root
    }

    /// Merges the sets containing `a` and `b`. Returns `true` if they were
    /// distinct.
    ///
    /// Terms: PH-19-013
    pub fn union(&mut self, a: u32, b: u32) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return false;
        }
        let (big, small) = if self.size[ra as usize] >= self.size[rb as usize] {
            (ra, rb)
        } else {
            (rb, ra)
        };
        self.parent[small as usize] = big;
        self.size[big as usize] += self.size[small as usize];
        self.components -= 1;
        true
    }

    /// Number of remaining components.
    ///
    /// Terms: PH-19-013
    pub fn component_count(&self) -> usize {
        self.components
    }

    /// Returns whether `a` and `b` are in the same component.
    ///
    /// Terms: PH-19-013
    pub fn connected(&mut self, a: u32, b: u32) -> bool {
        self.find(a) == self.find(b)
    }
}

/// Tests left-to-right spanning of one square-lattice bond configuration.
///
/// Edges (bonds) are open independently with probability `p`. Boundary
/// conditions are free (no wrapping): a spanning cluster connects the left
/// column of vertices to the right column through open bonds. `realization`
/// selects the counter-based random stream.
///
/// Terms: PH-19-013
pub fn bond_spanning_2d(
    l: usize,
    p: Dimensionless,
    rng: &Rng,
    realization: u32,
) -> Result<bool, StatisticalError> {
    if l < 2 {
        return Err(StatisticalError::InvalidSize("l must be at least 2"));
    }
    let prob = p.into_scalar();
    if !(0.0..=1.0).contains(&prob) {
        return Err(StatisticalError::OutOfRange("p must be in [0, 1]"));
    }
    let mut uf = UnionFind::new(l * l);
    let total_bonds = 2 * l * (l - 1);
    // Enumerate horizontal bonds first, then vertical bonds.
    let mut bond = 0usize;
    for y in 0..l {
        for x in 0..l - 1 {
            if rng.uniform_f64(bond as u32, realization, 0) < prob {
                uf.union((y * l + x) as u32, (y * l + x + 1) as u32);
            }
            bond += 1;
        }
    }
    for y in 0..l - 1 {
        for x in 0..l {
            if rng.uniform_f64(bond as u32, realization, 0) < prob {
                uf.union((y * l + x) as u32, ((y + 1) * l + x) as u32);
            }
            bond += 1;
        }
    }
    debug_assert_eq!(bond, total_bonds);
    let mut left_roots: Vec<u32> = (0..l).map(|y| uf.find((y * l) as u32)).collect();
    left_roots.sort_unstable();
    left_roots.dedup();
    for y in 0..l {
        let root = uf.find((y * l + l - 1) as u32);
        if left_roots.binary_search(&root).is_ok() {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Estimates the left-to-right spanning probability at occupancy `p` for an
/// `l × l` square bond lattice with free boundaries.
///
/// Terms: PH-19-013
pub fn bond_spanning_probability_2d(
    l: usize,
    p: Dimensionless,
    samples: u32,
    seed: u64,
) -> Result<Dimensionless, StatisticalError> {
    if samples == 0 {
        return Err(StatisticalError::InvalidSize("samples must be positive"));
    }
    let rng = Rng::new(seed, 0);
    let mut hits = 0u32;
    for s in 0..samples {
        if bond_spanning_2d(l, p, &rng, s)? {
            hits += 1;
        }
    }
    Ok(Dimensionless::new(f64::from(hits) / f64::from(samples)))
}

/// Estimates the finite-size bond threshold `p_c(L)` where the spanning
/// probability equals 1/2, by bisection on independent samples.
///
/// Because the square lattice is self-dual, the free-boundary spanning
/// probability at `p = 1/2` approaches 1/2 as `L` grows and `p_c(L)` approaches
/// 1/2 (Kesten 1980, unverified source; finite-size shift of order
/// `L^{-1/ν}` with `ν = 4/3`).
///
/// Terms: PH-19-013
pub fn estimate_bond_threshold_2d(
    l: usize,
    samples: u32,
    seed: u64,
) -> Result<Dimensionless, StatisticalError> {
    if l < 4 {
        return Err(StatisticalError::InvalidSize("l must be at least 4"));
    }
    if samples == 0 {
        return Err(StatisticalError::InvalidSize("samples must be positive"));
    }
    let mut low = 0.0_f64;
    let mut high = 1.0_f64;
    for iteration in 0..14_u32 {
        let mid = 0.5 * (low + high);
        let rng = Rng::new(seed, iteration + 1);
        let mut hits = 0u32;
        for s in 0..samples {
            if bond_spanning_2d(l, Dimensionless::new(mid), &rng, s)? {
                hits += 1;
            }
        }
        let prob = f64::from(hits) / f64::from(samples);
        if prob < 0.5 {
            low = mid;
        } else {
            high = mid;
        }
    }
    Ok(Dimensionless::new(0.5 * (low + high)))
}

/// Result of site-cluster labelling on a 2D square lattice (4-neighbour).
///
/// Terms: PH-19-013
#[derive(Debug, Clone)]
pub struct SiteClusters {
    /// Cluster id per site: 0 for empty sites, 1..=`sizes.len()` for clusters.
    pub labels: Vec<u32>,
    /// Sizes of the occupied clusters, indexed by `cluster_id - 1`.
    pub sizes: Vec<u32>,
}

/// Labels 4-neighbour occupied clusters on an `l × l` square lattice (free
/// boundary) using Union–Find (Hoshen–Kopelman style).
///
/// Terms: PH-19-013
pub fn site_clusters_2d(
    l: usize,
    p: Dimensionless,
    seed: u64,
) -> Result<SiteClusters, StatisticalError> {
    if l == 0 {
        return Err(StatisticalError::InvalidSize("l must be positive"));
    }
    let prob = p.into_scalar();
    if !(0.0..=1.0).contains(&prob) {
        return Err(StatisticalError::OutOfRange("p must be in [0, 1]"));
    }
    let rng = Rng::new(seed, 0);
    let mut occupied = vec![false; l * l];
    for y in 0..l {
        for x in 0..l {
            let i = y * l + x;
            occupied[i] = rng.uniform_f64(i as u32, 0, 0) < prob;
        }
    }
    let mut uf = UnionFind::new(l * l);
    for y in 0..l {
        for x in 0..l {
            let i = y * l + x;
            if !occupied[i] {
                continue;
            }
            if x + 1 < l && occupied[i + 1] {
                uf.union(i as u32, (i + 1) as u32);
            }
            if y + 1 < l && occupied[i + l] {
                uf.union(i as u32, (i + l) as u32);
            }
        }
    }
    let mut id_of_root = vec![0u32; l * l];
    let mut labels = vec![0u32; l * l];
    let mut sizes = Vec::new();
    for i in 0..l * l {
        if !occupied[i] {
            continue;
        }
        let root = uf.find(i as u32) as usize;
        let id = if id_of_root[root] == 0 {
            sizes.push(0u32);
            id_of_root[root] = sizes.len() as u32;
            sizes.len() as u32
        } else {
            id_of_root[root]
        };
        labels[i] = id;
        sizes[(id - 1) as usize] += 1;
    }
    Ok(SiteClusters { labels, sizes })
}
