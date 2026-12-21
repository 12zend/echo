use super::{FrameId, FrameTree};
use crate::math::Vec3;

/// Converts points from any frame into the coordinates of a camera frame.
///
/// The camera frame is the origin of rendering: coordinates are first made
/// camera-relative in `f64` (through the common ancestor), and only then narrowed to
/// `f32`. Narrowing world coordinates directly would lose the sub-metre part at 1 AU
/// (f32 ulp there is about 16 km).
///
/// Terms: PH-30-036
pub struct CameraRelative<'a> {
    tree: &'a FrameTree,
    camera: FrameId,
}

impl<'a> CameraRelative<'a> {
    /// Creates a converter for the given camera frame.
    pub fn new(tree: &'a FrameTree, camera: FrameId) -> Self {
        Self { tree, camera }
    }

    /// The camera frame.
    pub fn camera(&self) -> FrameId {
        self.camera
    }

    /// Point given in `frame` coordinates, expressed in camera coordinates (`f64`).
    /// Positions are metres (SI); T-0003 will replace the `_m` suffix with `Length`.
    pub fn to_camera_f64(&self, frame: FrameId, point_in_frame_m: Vec3<f64>) -> Vec3<f64> {
        self.tree
            .relative(frame, self.camera)
            .apply_point(point_in_frame_m)
    }

    /// Point given in `frame` coordinates, expressed in camera coordinates and narrowed
    /// to `f32` for rendering or GPU use. Positions are metres (SI). The conversion is
    /// done in `f64` first, so the error is that of `f32` rounding of the camera-relative
    /// value only.
    pub fn to_camera_relative_f32(&self, frame: FrameId, point_in_frame_m: Vec3<f64>) -> Vec3<f32> {
        self.to_camera_f64(frame, point_in_frame_m).cast::<f32>()
    }
}
