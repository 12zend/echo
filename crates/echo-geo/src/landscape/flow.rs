//! Flow routing on a grid: pit filling, D8 receivers, drainage area (T-0281).
//!
//! Pits are removed by the Priority-Flood algorithm (Barnes, Lehman & Mulla 2014,
//! Computers & Geosciences 62, 117–127; unverified: text not opened). Filled flats get a
//! minimum rise `EPS_RISE`, so every reached non-outlet node has a neighbour that is strictly
//! lower in the filled surface. Its receiver is the neighbour of steepest descent (D8: 8
//! neighbours, diagonal distance `√2 · cell`). Nodes that cannot reach any outlet are sinks
//! (receiver = self). Donors are processed before receivers in the descending-filled order.
//!
//! Terms: PH-13-013, PH-13-014

use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// Minimum rise (m) imposed between neighbours on filled flats.
const EPS_RISE: f64 = 1e-9;

/// D8 neighbour offsets. The fixed order decides ties in the steepest descent.
const NEIGHBOURS: [(isize, isize); 8] = [
    (-1, -1),
    (0, -1),
    (1, -1),
    (-1, 0),
    (1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
];

/// Flow network of one grid state (see the module documentation for the definitions).
///
/// Terms: PH-13-013, PH-13-014
#[derive(Clone, Debug)]
pub struct Network {
    /// Receiver of each node (`receiver[k] == k` for outlets and sinks).
    pub receiver: Vec<usize>,
    /// Distance from each node to its receiver (m). Zero for outlets and sinks.
    pub dist: Vec<f64>,
    /// Nodes in order of decreasing filled elevation: every donor precedes its receiver.
    pub descending: Vec<usize>,
    /// Drainage area of each node (m²), including the node's own cell.
    pub area: Vec<f64>,
}

/// Min-heap entry ordered by level, then by index (deterministic ties).
#[derive(PartialEq)]
struct Open {
    level: f64,
    node: usize,
}

impl Eq for Open {}

impl PartialOrd for Open {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Open {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .level
            .total_cmp(&self.level)
            .then_with(|| other.node.cmp(&self.node))
    }
}

/// Routes the flow of the surface `z` (m) on an `nx × ny` grid of cell size `cell` (m).
///
/// Terms: PH-13-013, PH-13-014
#[must_use]
pub fn route(z: &[f64], nx: usize, ny: usize, cell: f64, outlet: &[bool]) -> Network {
    let n = nx * ny;
    let mut filled = z.to_vec();
    let mut open = vec![false; n];
    let mut heap = BinaryHeap::new();
    for k in 0..n {
        if outlet[k] {
            open[k] = true;
            heap.push(Open {
                level: z[k],
                node: k,
            });
        }
    }
    while let Some(Open { level, node }) = heap.pop() {
        for (nb, _) in neighbours(node, nx, ny) {
            if open[nb] {
                continue;
            }
            open[nb] = true;
            let f = z[nb].max(level + EPS_RISE);
            filled[nb] = f;
            heap.push(Open { level: f, node: nb });
        }
    }

    let mut receiver = (0..n).collect::<Vec<usize>>();
    let mut dist = vec![0.0; n];
    for k in 0..n {
        if !open[k] || outlet[k] {
            continue;
        }
        let mut best: Option<(f64, usize, f64)> = None;
        for (nb, diagonal) in neighbours(k, nx, ny) {
            let d = if diagonal {
                cell * std::f64::consts::SQRT_2
            } else {
                cell
            };
            let slope = (filled[k] - filled[nb]) / d;
            if best.is_none_or(|(s, _, _)| slope > s) {
                best = Some((slope, nb, d));
            }
        }
        if let Some((slope, nb, d)) = best {
            if slope > 0.0 {
                receiver[k] = nb;
                dist[k] = d;
            }
        }
    }

    let mut descending: Vec<usize> = (0..n).collect();
    descending.sort_by(|&a, &b| filled[b].total_cmp(&filled[a]).then(a.cmp(&b)));

    let mut area = vec![cell * cell; n];
    for &k in &descending {
        let r = receiver[k];
        if r != k {
            let a = area[k];
            area[r] += a;
        }
    }

    Network {
        receiver,
        dist,
        descending,
        area,
    }
}

/// The in-grid D8 neighbours of node `k`, each with a flag telling whether it is diagonal.
fn neighbours(k: usize, nx: usize, ny: usize) -> impl Iterator<Item = (usize, bool)> {
    let i = (k % nx) as isize;
    let j = (k / nx) as isize;
    NEIGHBOURS.iter().filter_map(move |&(di, dj)| {
        let (ni, nj) = (i + di, j + dj);
        if ni < 0 || nj < 0 || ni >= nx as isize || nj >= ny as isize {
            return None;
        }
        let nb = nj as usize * nx + ni as usize;
        Some((nb, di != 0 && dj != 0))
    })
}
