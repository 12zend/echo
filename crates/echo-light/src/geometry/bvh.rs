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

    /// Slab test over `[t0, t1]`. Inclusive at both ends.
    fn overlaps_ray(&self, s: &RaySetup, t1: f64) -> bool {
        let mut t0 = s.t_min;
        let mut t1 = t1;
        for k in 0..3 {
            if s.dir[k] == 0.0 {
                if s.origin[k] < self.lo[k] || s.origin[k] > self.hi[k] {
                    return false;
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
                return false;
            }
        }
        true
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
        axis: u8,
    },
}

/// Bounding volume hierarchy over the triangles of one mesh.
///
/// Terms: PH-08-002
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Bvh {
    nodes: Vec<Node>,
    /// Triangle indices in leaf order.
    order: Vec<u32>,
}

/// Per-triangle build data.
#[derive(Clone, Copy)]
struct Prim {
    index: u32,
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
                    bounds: b,
                    centroid: [0, 1, 2].map(|k| 0.5 * (b.lo[k] + b.hi[k])),
                }
            })
            .collect();
        let mut bvh = Bvh {
            nodes: Vec::new(),
            order: Vec::with_capacity(prims.len()),
        };
        if !prims.is_empty() {
            bvh.build_range(&mut prims);
        }
        bvh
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
        let axis = (0..3)
            .max_by(|&a, &b| (cb.hi[a] - cb.lo[a]).total_cmp(&(cb.hi[b] - cb.lo[b])))
            .unwrap_or(0);
        let extent = cb.hi[axis] - cb.lo[axis];
        let mid = match (extent > 0.0)
            .then(|| sah_split(prims, axis, &cb))
            .flatten()
        {
            Some(m) => m,
            None => {
                // Coincident centroids, or the SAH could not separate them: median split.
                prims.sort_by(|a, b| a.centroid[axis].total_cmp(&b.centroid[axis]));
                prims.len() / 2
            }
        };
        self.nodes.push(Node::Inner {
            bounds,
            second: 0,
            axis: axis as u8,
        });
        let (left, right) = prims.split_at_mut(mid);
        self.build_range(left);
        let second = self.nodes.len() as u32;
        self.build_range(right);
        if let Node::Inner { second: s, .. } = &mut self.nodes[node_index] {
            *s = second;
        }
    }

    fn push_leaf(&mut self, bounds: Aabb, prims: &[Prim]) {
        let first = self.order.len() as u32;
        self.order.extend(prims.iter().map(|p| p.index));
        self.nodes.push(Node::Leaf {
            bounds,
            first,
            count: prims.len() as u32,
        });
    }

    /// Visits nodes near-first and updates `best` with the nearest triangle hit.
    pub(crate) fn traverse(&self, s: &RaySetup, mesh: &TriangleMesh, best: &mut Best) {
        let limit = best.t;
        self.visit(s, limit, |tri, _| {
            let [a, b, c] = mesh.triangles[tri as usize];
            let corners = [
                mesh.vertices[a as usize],
                mesh.vertices[b as usize],
                mesh.vertices[c as usize],
            ];
            let (t, bary) = hit_triangle(s, &corners, best.t)?;
            best.offer(t, tri, bary);
            Some(best.t)
        });
    }

    /// Visits nodes near-first. `meet(item, limit)` tests an item and returns the new limit of the ray
    /// parameter when it was hit.
    pub(crate) fn visit(
        &self,
        s: &RaySetup,
        mut limit: f64,
        mut meet: impl FnMut(u32, f64) -> Option<f64>,
    ) {
        if self.nodes.is_empty() {
            return;
        }
        let mut stack = Stack::default();
        let mut current = 0u32;
        loop {
            match &self.nodes[current as usize] {
                Node::Leaf {
                    bounds,
                    first,
                    count,
                } => {
                    if bounds.overlaps_ray(s, limit) {
                        for &item in &self.order[*first as usize..(*first + *count) as usize] {
                            if let Some(t) = meet(item, limit) {
                                limit = t;
                            }
                        }
                    }
                    match stack.pop() {
                        Some(next) => current = next,
                        None => return,
                    }
                }
                Node::Inner {
                    bounds,
                    second,
                    axis,
                } => {
                    if !bounds.overlaps_ray(s, limit) {
                        match stack.pop() {
                            Some(next) => current = next,
                            None => return,
                        }
                        continue;
                    }
                    // Visit the child on the near side of the split first.
                    let first_child = current + 1;
                    if s.dir[*axis as usize] < 0.0 {
                        stack.push(first_child);
                        current = *second;
                    } else {
                        stack.push(*second);
                        current = first_child;
                    }
                }
            }
        }
    }
}

/// Nodes still to visit. The first ones need no allocation.
struct Stack {
    near: [u32; 48],
    len: usize,
    more: Vec<u32>,
}

impl Default for Stack {
    fn default() -> Self {
        Self {
            near: [0; 48],
            len: 0,
            more: Vec::new(),
        }
    }
}

impl Stack {
    fn push(&mut self, n: u32) {
        if self.len < self.near.len() {
            self.near[self.len] = n;
            self.len += 1;
        } else {
            self.more.push(n);
        }
    }

    fn pop(&mut self) -> Option<u32> {
        if let Some(n) = self.more.pop() {
            return Some(n);
        }
        self.len = self.len.checked_sub(1)?;
        Some(self.near[self.len])
    }
}

/// Binned SAH split of `prims` along `axis`. Returns the partition index after the in-place
/// partition, or `None` when no bin boundary separates the centroids.
fn sah_split(prims: &mut [Prim], axis: usize, cb: &Aabb) -> Option<usize> {
    let lo = cb.lo[axis];
    let scale = BINS as f64 / (cb.hi[axis] - lo);
    let bin_of = |p: &Prim| (((p.centroid[axis] - lo) * scale) as usize).min(BINS - 1);

    let mut counts = [0usize; BINS];
    let mut bounds = [Aabb::EMPTY; BINS];
    for p in prims.iter() {
        let b = bin_of(p);
        counts[b] += 1;
        bounds[b] = bounds[b].union(p.bounds);
    }

    // Cost of splitting after bin `i` (bins 0..=i left, the rest right), up to a constant.
    let mut best: Option<(f64, usize)> = None;
    for i in 0..BINS - 1 {
        let (mut bl, mut nl) = (Aabb::EMPTY, 0usize);
        for j in 0..=i {
            bl = bl.union(bounds[j]);
            nl += counts[j];
        }
        let (mut br, mut nr) = (Aabb::EMPTY, 0usize);
        for j in i + 1..BINS {
            br = br.union(bounds[j]);
            nr += counts[j];
        }
        if nl == 0 || nr == 0 {
            continue;
        }
        let cost = bl.surface_area() * nl as f64 + br.surface_area() * nr as f64;
        if best.is_none_or(|(c, _)| cost < c) {
            best = Some((cost, i));
        }
    }
    let (_, split_bin) = best?;
    // In-place partition: bins up to `split_bin` first.
    let mut mid = 0;
    for i in 0..prims.len() {
        if bin_of(&prims[i]) <= split_bin {
            prims.swap(i, mid);
            mid += 1;
        }
    }
    (mid > 0 && mid < prims.len()).then_some(mid)
}
