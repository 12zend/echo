//! Bounding volume hierarchy over triangles, built with the surface area heuristic.
//!
//! Build: binned SAH (Wald 2007, "On fast construction of SAH-based bounding volume
//! hierarchies", IEEE/EG RT 2007) with 12 bins per axis. Splits continue until a node holds at
//! most [`MAX_LEAF`] triangles; a node whose centroids coincide is split at the median index.
//!
//! The binary tree is then folded into nodes of four children (Dammertz, Hanika & Keller 2008,
//! "Shallow bounding volume hierarchies for fast SIMD ray tracing of incoherent rays", CGF 27(4)).
//! Their boxes are in single precision, rounded outward, and the slab test leans to the side of a hit
//! at every rounding. It only decides which triangles are looked at; the triangle test itself is in
//! double precision, so the answers are those of testing every triangle.
//!
//! Terms: PH-08-002

use echo_core::math::Vec3;

use super::mesh::RaySetup;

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
}

/// Node of the binary tree while it is built.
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
    fn bounds(&self) -> &Aabb {
        match self {
            Self::Leaf { bounds, .. } | Self::Inner { bounds, .. } => bounds,
        }
    }
}

/// The next single above or below `r`, which is a number (as `f32::next_up`, which needs Rust 1.86).
fn step(r: f32, up: bool) -> f32 {
    if r == 0.0 {
        let tiny = f32::from_bits(1);
        return if up { tiny } else { -tiny };
    }
    let bits = r.to_bits();
    f32::from_bits(if (r > 0.0) == up { bits + 1 } else { bits - 1 })
}

/// Largest single at or below `v`.
fn below(v: f64) -> f32 {
    let r = v as f32;
    if f64::from(r) > v { step(r, false) } else { r }
}

/// Smallest single at or above `v`.
fn above(v: f64) -> f32 {
    let r = v as f32;
    if f64::from(r) < v { step(r, true) } else { r }
}

/// Four children: their boxes by axis, and where they are.
#[derive(Debug, Clone, PartialEq)]
struct Wide {
    lo: [[f32; 4]; 3],
    hi: [[f32; 4]; 3],
    /// Index of the inner node, or the first item of a leaf.
    at: [u32; 4],
    /// Items of a leaf, 0 for an inner node.
    count: [u32; 4],
}

impl Wide {
    /// Without children: boxes that no ray meets.
    const EMPTY: Self = Self {
        lo: [[f32::INFINITY; 4]; 3],
        hi: [[f32::NEG_INFINITY; 4]; 3],
        at: [0; 4],
        count: [0; 4],
    };
}

/// A ray for the slab test in single precision.
struct Slabs {
    /// Origin rounded up and down.
    up: [f32; 3],
    down: [f32; 3],
    inv: [f32; 3],
    negative: [bool; 3],
    t_min: f32,
}

/// More than the relative rounding of the subtraction, the inverse and the product together.
const SLACK: f32 = 5e-7;

impl Slabs {
    fn new(s: &RaySetup) -> Self {
        Self {
            up: s.origin.map(above),
            down: s.origin.map(below),
            inv: s.inv_dir.map(|v| v as f32),
            negative: s.inv_dir.map(f64::is_sign_negative),
            t_min: below(s.t_min),
        }
    }

    /// Entry into each of the four boxes, and whether the ray meets it before `limit`.
    #[inline(always)]
    fn meet(&self, n: &Wide, limit: f32) -> ([f32; 4], [bool; 4]) {
        let mut near = [self.t_min; 4];
        let mut far = [limit; 4];
        for k in 0..3 {
            let (inv, up, down) = (self.inv[k], self.up[k], self.down[k]);
            let mut a = [0.0f32; 4];
            let mut b = [0.0f32; 4];
            for i in 0..4 {
                a[i] = (n.lo[k][i] - up) * inv;
                b[i] = (n.hi[k][i] - down) * inv;
            }
            if self.negative[k] {
                core::mem::swap(&mut a, &mut b);
            }
            for i in 0..4 {
                // A NaN (a ray along the face it starts on) leaves the interval as it is.
                let (a, b) = (a[i] * (1.0 - SLACK), b[i] * (1.0 + SLACK));
                near[i] = if a > near[i] { a } else { near[i] };
                far[i] = if b < far[i] { b } else { far[i] };
            }
        }
        let mut met = [false; 4];
        for i in 0..4 {
            met[i] = near[i] <= far[i];
        }
        (near, met)
    }
}

/// Bounding volume hierarchy over the triangles of one mesh.
///
/// Terms: PH-08-002
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Bvh {
    nodes: Vec<Wide>,
    /// Triangle indices in leaf order.
    order: Vec<u32>,
}

/// The binary tree.
struct Build {
    nodes: Vec<Node>,
    order: Vec<u32>,
    /// Items in a leaf at most.
    most: usize,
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
        Self::with_leaves(corners, MAX_LEAF)
    }

    /// The same with a box of its own around every item, for items that take long to test.
    pub(crate) fn single(corners: &[[Vec3<f64>; 3]]) -> Self {
        Self::with_leaves(corners, 1)
    }

    fn with_leaves(corners: &[[Vec3<f64>; 3]], most: usize) -> Self {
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
        let mut tree = Build {
            nodes: Vec::new(),
            order: Vec::with_capacity(prims.len()),
            most,
        };
        let mut nodes = Vec::new();
        if !prims.is_empty() {
            tree.build_range(&mut prims);
            fold(&tree.nodes, 0, &mut nodes);
        }
        Bvh {
            nodes,
            order: tree.order,
        }
    }

    /// Items in the order of the leaves.
    pub(crate) fn order(&self) -> &[u32] {
        &self.order
    }

    /// Visits nodes near-first. `meet(k, limit)` tests the item `order()[k]` and returns the new limit of
    /// the ray parameter when it was hit.
    pub(crate) fn visit(
        &self,
        s: &RaySetup,
        mut limit: f64,
        mut meet: impl FnMut(usize, f64) -> Option<f64>,
    ) {
        if self.nodes.is_empty() {
            return;
        }
        let ray = Slabs::new(s);
        let mut reach = above(limit);
        let mut stack = Stack::default();
        let mut next = Some(Entry {
            at: 0,
            count: 0,
            near: f32::NEG_INFINITY,
        });
        while let Some(e) = next {
            if e.near > reach {
                next = stack.pop();
                continue;
            }
            if e.count > 0 {
                for k in e.at..e.at + e.count {
                    if let Some(t) = meet(k as usize, limit) {
                        limit = t;
                        reach = above(t);
                    }
                }
                next = stack.pop();
                continue;
            }
            let node = &self.nodes[e.at as usize];
            let (near, met) = ray.meet(node, reach);
            // The nearest child is next; the others wait, the farthest at the bottom.
            let mut found = [Entry::default(); 4];
            let mut n = 0;
            for i in 0..4 {
                // A place without a child has the mark of the root. A ray that is not a number meets every
                // box, and would go round for ever.
                if met[i] && (node.at[i], node.count[i]) != (0, 0) {
                    let e = Entry {
                        at: node.at[i],
                        count: node.count[i],
                        near: near[i],
                    };
                    let mut j = n;
                    while j > 0 && found[j - 1].near < e.near {
                        found[j] = found[j - 1];
                        j -= 1;
                    }
                    found[j] = e;
                    n += 1;
                }
            }
            if n == 0 {
                next = stack.pop();
                continue;
            }
            for e in &found[..n - 1] {
                stack.push(*e);
            }
            next = Some(found[n - 1]);
        }
    }
}

/// Folds the binary node `from` into a node of up to four children, and its children after it. Returns the
/// index.
fn fold(tree: &[Node], from: usize, out: &mut Vec<Wide>) -> u32 {
    let index = out.len();
    out.push(Wide::EMPTY);
    let mut parts = vec![from];
    // The largest inner node is opened until there are four parts.
    while parts.len() < 4 {
        let Some(k) = (0..parts.len())
            .filter(|&k| matches!(tree[parts[k]], Node::Inner { .. }))
            .max_by(|&a, &b| {
                let area = |k: usize| tree[parts[k]].bounds().surface_area();
                area(a).total_cmp(&area(b))
            })
        else {
            break;
        };
        let at = parts[k];
        if let Node::Inner { second, .. } = &tree[at] {
            parts[k] = at + 1;
            parts.insert(k + 1, *second as usize);
        }
    }
    for (i, part) in parts.into_iter().enumerate() {
        let b = *tree[part].bounds();
        let (at, count) = match &tree[part] {
            Node::Leaf { first, count, .. } => (*first, *count),
            Node::Inner { .. } => (fold(tree, part, out), 0),
        };
        let n = &mut out[index];
        for k in 0..3 {
            n.lo[k][i] = below(b.lo[k]);
            n.hi[k][i] = above(b.hi[k]);
        }
        (n.at[i], n.count[i]) = (at, count);
    }
    index as u32
}

impl Build {
    fn build_range(&mut self, prims: &mut [Prim]) {
        let bounds = prims.iter().fold(Aabb::EMPTY, |acc, p| acc.union(p.bounds));
        let node_index = self.nodes.len();
        if prims.len() <= self.most {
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
        let first = self.order.len() as u32;
        self.order.extend(prims.iter().map(|p| p.index));
        self.nodes.push(Node::Leaf {
            bounds,
            first,
            count: prims.len() as u32,
        });
    }
}

/// Node or leaf still to visit, and the entry of the ray into its box.
#[derive(Debug, Clone, Copy, Default)]
struct Entry {
    at: u32,
    count: u32,
    near: f32,
}

/// Nodes still to visit. The first ones need no allocation.
#[derive(Default)]
struct Stack {
    near: [Entry; 24],
    len: usize,
    more: Vec<Entry>,
}

impl Stack {
    fn push(&mut self, n: Entry) {
        if self.len < self.near.len() {
            self.near[self.len] = n;
            self.len += 1;
        } else {
            self.more.push(n);
        }
    }

    fn pop(&mut self) -> Option<Entry> {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Boxes in single precision hold those in double precision, by one step at most.
    #[test]
    fn singles_enclose() {
        for v in [
            0.0,
            0.1,
            -0.1,
            1e-50,
            -1e-50,
            1.0 / 3.0,
            1e39,
            -1e39,
            16_777_217.0,
            -7.0,
        ] {
            let (a, b) = (below(v), above(v));
            assert!(f64::from(a) <= v && v <= f64::from(b), "{v} {a} {b}");
            assert!(a == b || step(a, true) == b, "{v} {a} {b}");
            assert!(step(step(a, true), false) == a || a == f32::MAX, "{v}");
        }
    }
}
