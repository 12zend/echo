//! Bounding volume hierarchy over triangles, built with the surface area heuristic.
//!
//! Build: binned SAH (Wald 2007, "On fast construction of SAH-based bounding volume
//! hierarchies", IEEE/EG RT 2007) with 12 bins per axis. Splits continue until a node holds at
//! most [`MAX_LEAF`] triangles; a node whose centroids coincide is split at the median index.
//!
//! Boxes are padded by a relative `1e-12` so that rounding in the slab test never rejects a box
//! that contains a triangle hit (the triangle test itself stays exact).
//!
//! Terms: PH-08-002

use echo_core::math::Vec3;

use super::mesh::{Best, RaySetup, TriangleMesh, hit_triangle};

const BINS: usize = 12;
const MAX_LEAF: usize = 4;
const PAD_RELATIVE: f64 = 1e-12;

/// Axis-aligned box in metres.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Aabb {
    lo: [f64; 3],
    hi: [f64; 3],
}

impl Aabb {
    const EMPTY: Self = Self {
        lo: [f64::INFINITY; 3],
        hi: [f64::NEG_INFINITY; 3],
    };

    fn grow(&mut self, p: Vec3<f64>) {
        for (k, c) in [p.x, p.y, p.z].into_iter().enumerate() {
            self.lo[k] = self.lo[k].min(c);
            self.hi[k] = self.hi[k].max(c);
        }
    }

    fn union(self, o: Self) -> Self {
        Self {
            lo: [0, 1, 2].map(|k| self.lo[k].min(o.lo[k])),
            hi: [0, 1, 2].map(|k| self.hi[k].max(o.hi[k])),
        }
    }

    fn surface_area(&self) -> f64 {
        let d = [0, 1, 2].map(|k| (self.hi[k] - self.lo[k]).max(0.0));
        2.0 * (d[0] * d[1] + d[1] * d[2] + d[2] * d[0])
    }

    fn padded(mut self) -> Self {
        for k in 0..3 {
            let scale = self.lo[k].abs().max(self.hi[k].abs()).max(1.0);
            let pad = PAD_RELATIVE * scale;
            self.lo[k] -= pad;
            self.hi[k] += pad;
        }
        self
    }

    /// Slab test over `[t0, t1]`. Returns the entry distance `t0` if the ray overlaps.
    #[inline]
    fn overlaps_ray_t(&self, s: &RaySetup, t1: f64) -> Option<f64> {
        let mut t0 = s.t_min;
        let mut t1 = t1;
        for k in 0..3 {
            if s.dir[k] == 0.0 {
                if s.origin[k] < self.lo[k] || s.origin[k] > self.hi[k] {
                    return None;
                }
                continue;
            }
            let mut a = (self.lo[k] - s.origin[k]) * s.inv_dir[k];
            let mut b = (self.hi[k] - s.origin[k]) * s.inv_dir[k];
            if a > b {
                core::mem::swap(&mut a, &mut b);
            }
            if a > t0 {
                t0 = a;
            }
            if b < t1 {
                t1 = b;
            }
            if t0 > t1 {
                return None;
            }
        }
        Some(t0)
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Node {
    Leaf {
        bounds: Aabb,
        first: u32,
        count: u32,
    },
    Inner {
        bounds: Aabb,
        /// Index of the second child; the first child is always the next node.
        second: u32,
    },
}

impl Node {
    #[inline]
    fn bounds(&self) -> &Aabb {
        match self {
            Node::Leaf { bounds, .. } | Node::Inner { bounds, .. } => bounds,
        }
    }
}

/// Bounding volume hierarchy over the triangles of one mesh.
///
/// Terms: PH-08-002
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Bvh {
    nodes: Vec<Node>,
    /// Triangle corners and original indices stored contiguously in leaf order.
    leaf_tris: Vec<([Vec3<f64>; 3], u32)>,
}

/// Per-triangle build data.
#[derive(Clone, Copy)]
struct Prim {
    index: u32,
    corners: [Vec3<f64>; 3],
    bounds: Aabb,
    centroid: [f64; 3],
}

impl Bvh {
    /// Builds the hierarchy over triangles given by their corners.
    pub(crate) fn build(corners: &[[Vec3<f64>; 3]]) -> Self {
        let mut prims: Vec<Prim> = corners
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let mut b = Aabb::EMPTY;
                for p in c {
                    b.grow(*p);
                }
                let b = b.padded();
                Prim {
                    index: i as u32,
                    corners: *c,
                    bounds: b,
                    centroid: [0, 1, 2].map(|k| 0.5 * (b.lo[k] + b.hi[k])),
                }
            })
            .collect();
        let mut bvh = Bvh {
            nodes: Vec::with_capacity(prims.len().saturating_mul(2)),
            leaf_tris: Vec::with_capacity(prims.len()),
        };
        if !prims.is_empty() {
            bvh.build_range(&mut prims);
        }
        bvh
    }

    /// Root bounding box, or `None` when empty.
    #[inline]
    pub(crate) fn bounds(&self) -> Option<([f64; 3], [f64; 3])> {
        self.nodes.first().map(|n| {
            let b = n.bounds();
            (b.lo, b.hi)
        })
    }

    fn build_range(&mut self, prims: &mut [Prim]) {
        let bounds = prims.iter().fold(Aabb::EMPTY, |acc, p| acc.union(p.bounds));
        let node_index = self.nodes.len();
        if prims.len() <= MAX_LEAF {
            self.push_leaf(bounds, prims);
            return;
        }
        let cb = prims.iter().fold(Aabb::EMPTY, |mut acc, p| {
            acc.grow(Vec3::new(p.centroid[0], p.centroid[1], p.centroid[2]));
            acc
        });
        let mut best_split: Option<(f64, usize, usize)> = None;
        for axis in 0..3 {
            let extent = cb.hi[axis] - cb.lo[axis];
            if extent <= 0.0 {
                continue;
            }
            if let Some((cost, split_bin)) = sah_best_bin(prims, axis, &cb) {
                if best_split.is_none_or(|(c, _, _)| cost < c) {
                    best_split = Some((cost, axis, split_bin));
                }
            }
        }
        let mid = match best_split
            .and_then(|(_, axis, split_bin)| partition_by_bin(prims, axis, &cb, split_bin))
        {
            Some(m) => m,
            None => {
                // Coincident centroids, or the SAH could not separate them: median split.
                let axis = (0..3)
                    .max_by(|&a, &b| (cb.hi[a] - cb.lo[a]).total_cmp(&(cb.hi[b] - cb.lo[b])))
                    .unwrap_or(0);
                prims.sort_by(|a, b| a.centroid[axis].total_cmp(&b.centroid[axis]));
                prims.len() / 2
            }
        };
        self.nodes.push(Node::Inner { bounds, second: 0 });
        let (left, right) = prims.split_at_mut(mid);
        self.build_range(left);
        let second = self.nodes.len() as u32;
        self.build_range(right);
        if let Node::Inner { second: s, .. } = &mut self.nodes[node_index] {
            *s = second;
        }
    }

    fn push_leaf(&mut self, bounds: Aabb, prims: &[Prim]) {
        let first = self.leaf_tris.len() as u32;
        self.leaf_tris
            .extend(prims.iter().map(|p| (p.corners, p.index)));
        self.nodes.push(Node::Leaf {
            bounds,
            first,
            count: prims.len() as u32,
        });
    }

    /// Visits nodes near-first and updates `best` with the nearest triangle hit.
    pub(crate) fn traverse(&self, s: &RaySetup, _mesh: &TriangleMesh, best: &mut Best) {
        let Some(root) = self.nodes.first() else {
            return;
        };
        if root.bounds().overlaps_ray_t(s, best.t).is_none() {
            return;
        }
        let mut stack = [(0u32, 0.0f64); 64];
        let mut sp = 0usize;
        let mut overflow: Vec<(u32, f64)> = Vec::new();
        let mut current = 0u32;
        loop {
            match &self.nodes[current as usize] {
                Node::Leaf { first, count, .. } => {
                    let start = *first as usize;
                    let end = start + *count as usize;
                    for &(corners, tri) in &self.leaf_tris[start..end] {
                        if let Some((t, bary)) = hit_triangle(s, &corners, best.t) {
                            best.offer(t, tri, bary);
                        }
                    }
                    loop {
                        let popped = if let Some(entry) = overflow.pop() {
                            Some(entry)
                        } else if sp > 0 {
                            sp -= 1;
                            Some(stack[sp])
                        } else {
                            None
                        };
                        match popped {
                            Some((next, t_near)) if t_near <= best.t => {
                                current = next;
                                break;
                            }
                            Some(_) => continue,
                            None => return,
                        }
                    }
                }
                Node::Inner { second, .. } => {
                    let first_child = current + 1;
                    let second_child = *second;
                    let t1 = self.nodes[first_child as usize]
                        .bounds()
                        .overlaps_ray_t(s, best.t);
                    let t2 = self.nodes[second_child as usize]
                        .bounds()
                        .overlaps_ray_t(s, best.t);
                    match (t1, t2) {
                        (Some(d1), Some(d2)) => {
                            let (near, far, t_far) = if d1 <= d2 {
                                (first_child, second_child, d2)
                            } else {
                                (second_child, first_child, d1)
                            };
                            if sp < stack.len() {
                                stack[sp] = (far, t_far);
                                sp += 1;
                            } else {
                                overflow.push((far, t_far));
                            }
                            current = near;
                        }
                        (Some(_), None) => current = first_child,
                        (None, Some(_)) => current = second_child,
                        (None, None) => loop {
                            let popped = if let Some(entry) = overflow.pop() {
                                Some(entry)
                            } else if sp > 0 {
                                sp -= 1;
                                Some(stack[sp])
                            } else {
                                None
                            };
                            match popped {
                                Some((next, t_near)) if t_near <= best.t => {
                                    current = next;
                                    break;
                                }
                                Some(_) => continue,
                                None => return,
                            }
                        },
                    }
                }
            }
        }
    }
}

/// Evaluates the binned SAH cost on `axis` in `O(BINS)` using prefix/suffix sweeps.
fn sah_best_bin(prims: &[Prim], axis: usize, cb: &Aabb) -> Option<(f64, usize)> {
    let lo = cb.lo[axis];
    let scale = BINS as f64 / (cb.hi[axis] - lo);
    let bin_of = |p: &Prim| (((p.centroid[axis] - lo) * scale) as usize).min(BINS - 1);

    let mut counts = [0usize; BINS];
    let mut bounds = [Aabb::EMPTY; BINS];
    for p in prims {
        let b = bin_of(p);
        counts[b] += 1;
        bounds[b] = bounds[b].union(p.bounds);
    }

    let mut left_area = [0.0f64; BINS - 1];
    let mut left_count = [0usize; BINS - 1];
    let (mut bl, mut nl) = (Aabb::EMPTY, 0usize);
    for i in 0..BINS - 1 {
        bl = bl.union(bounds[i]);
        nl += counts[i];
        left_area[i] = bl.surface_area();
        left_count[i] = nl;
    }

    let (mut br, mut nr) = (Aabb::EMPTY, 0usize);
    let mut best: Option<(f64, usize)> = None;
    for i in (0..BINS - 1).rev() {
        br = br.union(bounds[i + 1]);
        nr += counts[i + 1];
        let nl = left_count[i];
        if nl == 0 || nr == 0 {
            continue;
        }
        let cost = left_area[i] * nl as f64 + br.surface_area() * nr as f64;
        if best.is_none_or(|(c, _)| cost < c) {
            best = Some((cost, i));
        }
    }
    best
}

/// In-place partition of `prims` placing bins `<= split_bin` first.
fn partition_by_bin(prims: &mut [Prim], axis: usize, cb: &Aabb, split_bin: usize) -> Option<usize> {
    let lo = cb.lo[axis];
    let scale = BINS as f64 / (cb.hi[axis] - lo);
    let bin_of = |p: &Prim| (((p.centroid[axis] - lo) * scale) as usize).min(BINS - 1);
    let mut mid = 0;
    for i in 0..prims.len() {
        if bin_of(&prims[i]) <= split_bin {
            prims.swap(i, mid);
            mid += 1;
        }
    }
    (mid > 0 && mid < prims.len()).then_some(mid)
}
