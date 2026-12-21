//! Hierarchical coordinate frames (`docs/01_architecture.md` §2.2).
//!
//! Each frame stores its transform relative to its parent in `f64`. Compositions are
//! computed through the lowest common ancestor of the two frames, never through the
//! root, so that large offsets (e.g. 1 AU) are not subtracted from each other in
//! low precision. Use [`CameraRelative`] to obtain `f32` coordinates for rendering.

mod camera;

pub use camera::CameraRelative;

use crate::math::RigidTransform;

/// Handle to a frame inside a [`FrameTree`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FrameId(usize);

impl FrameId {
    /// Index of this frame in its tree (creation order; the root is 0).
    pub fn index(self) -> usize {
        self.0
    }
}

#[derive(Debug, Clone)]
struct Frame {
    name: String,
    parent: Option<FrameId>,
    /// Maps coordinates of this frame into coordinates of `parent`.
    parent_from_frame: RigidTransform<f64>,
}

/// A tree of coordinate frames rooted at one frame.
///
/// Terms: PH-01-002, PH-30-036
#[derive(Debug, Clone)]
pub struct FrameTree {
    frames: Vec<Frame>,
}

impl FrameTree {
    /// Creates a tree containing only the root frame.
    pub fn new(root_name: &str) -> Self {
        Self {
            frames: vec![Frame {
                name: root_name.to_owned(),
                parent: None,
                parent_from_frame: RigidTransform::identity(),
            }],
        }
    }

    /// The root frame.
    pub fn root(&self) -> FrameId {
        FrameId(0)
    }

    /// Adds a frame under `parent`. `parent_from_frame` maps this frame's coordinates
    /// into the parent's coordinates. Positions are metres (SI), in `f64`.
    ///
    /// # Panics
    /// Panics if `parent` does not belong to this tree.
    pub fn add_frame(
        &mut self,
        name: &str,
        parent: FrameId,
        parent_from_frame: RigidTransform<f64>,
    ) -> FrameId {
        assert!(
            parent.0 < self.frames.len(),
            "parent frame not in this tree"
        );
        self.frames.push(Frame {
            name: name.to_owned(),
            parent: Some(parent),
            parent_from_frame,
        });
        FrameId(self.frames.len() - 1)
    }

    /// Name of a frame.
    pub fn name(&self, frame: FrameId) -> &str {
        &self.frames[frame.0].name
    }

    /// Parent of a frame (`None` for the root).
    pub fn parent(&self, frame: FrameId) -> Option<FrameId> {
        self.frames[frame.0].parent
    }

    /// Transform mapping `frame` coordinates into root (world) coordinates.
    pub fn world_from(&self, frame: FrameId) -> RigidTransform<f64> {
        self.to_ancestor(frame, self.root())
    }

    /// Transform mapping coordinates of `from` into coordinates of `to`
    /// (i.e. `to_from_from`). The composition runs only up to the lowest common
    /// ancestor, so the root is not involved.
    pub fn relative(&self, from: FrameId, to: FrameId) -> RigidTransform<f64> {
        let lca = self.lowest_common_ancestor(from, to);
        let lca_from_from = self.to_ancestor(from, lca);
        let lca_from_to = self.to_ancestor(to, lca);
        lca_from_to.inverse() * lca_from_from
    }

    /// Transform mapping `frame` coordinates into coordinates of `ancestor`.
    /// `ancestor` must lie on the path from `frame` to the root.
    fn to_ancestor(&self, frame: FrameId, ancestor: FrameId) -> RigidTransform<f64> {
        let mut acc = RigidTransform::identity();
        let mut cur = frame;
        while cur != ancestor {
            let f = &self.frames[cur.0];
            acc = f.parent_from_frame * acc;
            cur = f.parent.expect("ancestor must lie on the path to the root");
        }
        acc
    }

    fn path_to_root(&self, frame: FrameId) -> Vec<FrameId> {
        let mut path = vec![frame];
        let mut cur = frame;
        while let Some(p) = self.parent(cur) {
            path.push(p);
            cur = p;
        }
        path
    }

    fn lowest_common_ancestor(&self, a: FrameId, b: FrameId) -> FrameId {
        let path_a = self.path_to_root(a);
        let mut cur = Some(b);
        while let Some(c) = cur {
            if path_a.contains(&c) {
                return c;
            }
            cur = self.parent(c);
        }
        // every frame shares the root, so this is unreachable for frames of one tree
        self.root()
    }
}
