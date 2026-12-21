//! Flat list of shapes with linear nearest-hit search (BVH is a later task).

use super::ray::{Hit, Ray};
use super::shape::Shape;

/// A collection of shapes queried by linear search.
///
/// Terms: PH-08-002
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Scene {
    shapes: Vec<Shape>,
}

impl Scene {
    /// Creates an empty scene.
    ///
    /// Terms: PH-08-002
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a shape.
    ///
    /// Terms: PH-08-002
    pub fn push(&mut self, shape: Shape) {
        self.shapes.push(shape);
    }

    /// Number of shapes.
    ///
    /// Terms: PH-08-002
    pub fn len(&self) -> usize {
        self.shapes.len()
    }

    /// `true` when the scene has no shapes.
    ///
    /// Terms: PH-08-002
    pub fn is_empty(&self) -> bool {
        self.shapes.is_empty()
    }

    /// Nearest hit over all shapes within the ray interval.
    ///
    /// Each candidate shortens `t_max` so later shapes only win with a strictly nearer hit.
    ///
    /// Terms: PH-08-002
    pub fn intersect(&self, ray: &Ray) -> Option<Hit> {
        let mut query = *ray;
        let mut best: Option<Hit> = None;
        for shape in &self.shapes {
            if let Some(hit) = shape.intersect(&query) {
                query.t_max = hit.t;
                best = Some(hit);
            }
        }
        best
    }
}
