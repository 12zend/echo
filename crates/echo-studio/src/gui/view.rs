//! Camera moves, projection to the window, picking and the placement tools.

use eframe::egui::{Pos2, Rect, Vec2, pos2, vec2};
use glam::{DQuat, DVec3};

use crate::doc::{Camera, Document, ObjectKind, Transform};
use crate::phenomena;
use crate::render::build::lamp_mesh;

/// Points `c` at a box from its current side, far enough to see all of it. `aspect` is width over
/// height.
pub fn frame_box(c: &mut Camera, [lo, hi]: [DVec3; 2], aspect: f64) {
    let center = (lo + hi) * 0.5;
    let radius = ((hi - lo).length() * 0.5).max(1e-4);
    let back = (c.eye - c.target).normalize_or(DVec3::new(0.55, 0.35, 0.75).normalize());
    let half_w = (c.sensor_mm / (2.0 * c.focal_mm)).atan();
    let half_h = (c.sensor_mm / aspect.max(0.1) / (2.0 * c.focal_mm)).atan();
    c.target = center;
    c.eye = center + back * (radius * 1.05 / half_w.min(half_h).sin());
}

/// Points the document's camera at an object.
pub fn frame(doc: &mut Document, id: u64) {
    if let Some(b) = doc.object(id).and_then(|o| doc.world_bounds(o)) {
        let aspect = f64::from(doc.render.width) / f64::from(doc.render.height);
        frame_box(&mut doc.camera, b, aspect);
    }
}

/// Turns the camera around its target.
pub fn orbit(c: &mut Camera, d: Vec2) {
    let v = c.eye - c.target;
    let r = v.length().max(1e-6);
    let yaw = v.x.atan2(v.z) - f64::from(d.x) * 0.008;
    let limit = 89.5_f64.to_radians();
    let pitch = ((v.y / r).clamp(-1.0, 1.0).asin() + f64::from(d.y) * 0.008).clamp(-limit, limit);
    c.eye = c.target
        + DVec3::new(
            pitch.cos() * yaw.sin(),
            pitch.sin(),
            pitch.cos() * yaw.cos(),
        ) * r;
}

/// Moves the camera sideways so that the target follows the pointer.
pub fn pan(c: &mut Camera, d: Vec2, width: f32) {
    let k = c.eye.distance(c.target) * c.sensor_mm / c.focal_mm / f64::from(width.max(1.0));
    let a = c.axes();
    let m = (a.x_axis * f64::from(-d.x) + a.y_axis * f64::from(d.y)) * k;
    c.eye += m;
    c.target += m;
}

/// Moves the camera towards its target by the factor `k`.
pub fn dolly(c: &mut Camera, k: f64) {
    let r = (c.eye.distance(c.target) * k).clamp(1e-3, 1e7);
    c.eye = c.target + (c.eye - c.target).normalize_or(DVec3::Z) * r;
}

/// Mapping between the world and the picture rectangle.
#[derive(Clone, Copy)]
pub struct Lens {
    /// Picture on the screen.
    pub rect: Rect,
    eye: DVec3,
    axes: glam::DMat3,
    /// Half width at unit distance.
    half: f64,
}

impl Lens {
    /// Mapping of `c` onto `rect`.
    pub fn new(c: &Camera, rect: Rect) -> Self {
        let f = c.focal_mm * 1e-3;
        let s = c.focus_distance();
        Self {
            rect,
            eye: c.eye,
            axes: c.axes(),
            half: c.sensor_mm * 0.5e-3 * (s - f) / (f * s),
        }
    }

    fn scale(&self) -> f64 {
        f64::from(self.rect.width()) * 0.5 / self.half
    }

    /// Screen position of a point in front of the camera.
    pub fn project(&self, p: DVec3) -> Option<Pos2> {
        let v = self.axes.transpose() * (p - self.eye);
        (v.z > 1e-6).then(|| {
            self.rect.center()
                + vec2(
                    (v.x / v.z * self.scale()) as f32,
                    (-v.y / v.z * self.scale()) as f32,
                )
        })
    }

    /// Ray through a screen position.
    pub fn ray(&self, p: Pos2) -> (DVec3, DVec3) {
        let d = p - self.rect.center();
        let k = 1.0 / self.scale();
        let v = DVec3::new(f64::from(d.x) * k, f64::from(-d.y) * k, 1.0);
        (self.eye, (self.axes * v).normalize())
    }

    /// World length of one screen point at `p`.
    pub fn unit(&self, p: DVec3) -> f64 {
        ((p - self.eye).dot(self.axes.z_axis)).max(1e-6) / self.scale()
    }

    /// Where the pointer meets the ground, not farther than `limit`.
    pub fn ground(&self, p: Pos2, limit: f64) -> Option<DVec3> {
        let (o, d) = self.ray(p);
        let t = -o.y / d.y;
        (t > 0.0 && t < limit).then(|| o + d * t)
    }
}

/// Ray through a point of a picture of the given size.
#[cfg(test)]
pub(crate) fn center_ray(c: &Camera, x: f32, y: f32, w: f32, h: f32) -> (DVec3, DVec3) {
    Lens::new(c, Rect::from_min_size(Pos2::ZERO, vec2(w, h))).ray(pos2(x, y))
}

/// Nearest visible object under the pointer, with the hit point.
pub fn pick(doc: &Document, lens: &Lens, p: Pos2) -> Option<(u64, DVec3)> {
    let (o, d) = lens.ray(p);
    let mut best: Option<(f64, u64)> = None;
    for ob in doc.objects.iter().filter(|o| o.visible) {
        let inv = ob.transform.affine().inverse();
        let (lo, ld) = (inv.transform_point3(o), inv.transform_vector3(d));
        let Some([a, b]) = doc.local_bounds(ob) else {
            continue;
        };
        // Slab test; `t` is the same in both frames.
        let (t1, t2) = ((a - lo) / ld, (b - lo) / ld);
        if t1.min(t2).max_element() > t1.max(t2).min_element() + 1e-9 {
            continue;
        }
        let (lamp, entry);
        let meshes: Vec<&crate::doc::MeshData> = match &ob.kind {
            ObjectKind::Model(parts) => parts.iter().map(|p| &*doc.meshes[p.mesh]).collect(),
            ObjectKind::Lamp(l) => {
                lamp = lamp_mesh(l.shape);
                vec![&lamp]
            }
            ObjectKind::Phenomenon(u) => {
                let at = phenomena::placement(&ob.transform);
                match phenomena::peek(ob.id, u, doc.air().as_ref(), &at, &doc.world.changes) {
                    Some(Ok(b)) => {
                        entry = b;
                        entry.pieces.iter().map(|p| &*p.mesh).collect()
                    }
                    _ => Vec::new(),
                }
            }
        };
        for m in meshes {
            for t in &m.triangles {
                let [a, b, c] = t.map(|i| glam::Vec3::from(m.positions[i as usize]).as_dvec3());
                let (e1, e2) = (b - a, c - a);
                let h = ld.cross(e2);
                let det = e1.dot(h);
                if det == 0.0 {
                    continue;
                }
                let s = (lo - a) / det;
                let u = s.dot(h);
                let q = s.cross(e1);
                let v = ld.dot(q);
                let t = e2.dot(q);
                if u >= 0.0 && v >= 0.0 && u + v <= 1.0 && t > 0.0 && best.is_none_or(|b| t < b.0) {
                    best = Some((t, ob.id));
                }
            }
        }
    }
    best.map(|(t, id)| (id, o + d * t))
}

/// Placement tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tool {
    /// Move.
    Move,
    /// Rotate.
    Rotate,
    /// Scale.
    Scale,
}

/// A running move, rotation or scaling.
#[derive(Debug, Clone, Copy)]
pub struct Action {
    /// Tool.
    pub tool: Tool,
    /// World axis (own axis for scaling), or free.
    pub axis: Option<usize>,
    /// Object.
    pub id: u64,
    /// Placement at the start.
    pub start: Transform,
    /// Pointer at the start.
    pub from: Pos2,
    /// Ends when the button is released (a dragged handle), instead of with a click.
    pub drag: bool,
}

/// Unit vector of an axis.
pub fn axis(i: usize) -> DVec3 {
    DVec3::from_array(std::array::from_fn(|k| f64::from(u8::from(k == i))))
}

impl Action {
    /// Placement for the pointer at `to`. `snap` rounds to 0.1 m, 15° or 0.1.
    pub fn apply(&self, lens: &Lens, to: Pos2, snap: bool) -> Transform {
        let mut t = self.start;
        let pivot = t.position;
        let round = |x: f64, step: f64| if snap { (x / step).round() * step } else { x };
        let Some(center) = lens.project(pivot) else {
            return t;
        };
        match self.tool {
            Tool::Move => {
                let d = match self.axis {
                    None => {
                        // In the plane through the pivot that faces the camera.
                        let n = lens.axes.z_axis;
                        let hit = |p| {
                            let (o, d) = lens.ray(p);
                            o + d * ((pivot - o).dot(n) / d.dot(n))
                        };
                        hit(to) - hit(self.from)
                    }
                    Some(i) => {
                        let a = axis(i);
                        // Closest point of the axis to the pointer's ray.
                        let along = |p| {
                            let (o, d) = lens.ray(p);
                            let w = pivot - o;
                            let b = a.dot(d);
                            let det = 1.0 - b * b;
                            (det > 1e-4).then(|| (b * d.dot(w) - a.dot(w)) / det)
                        };
                        match (along(to), along(self.from)) {
                            (Some(x), Some(y)) => a * (x - y),
                            _ => DVec3::ZERO,
                        }
                    }
                };
                t.position = pivot + d.map(|x| round(x, 0.1));
            }
            Tool::Rotate => {
                let angle = |p: Pos2| {
                    let v = p - center;
                    f64::from(-v.y).atan2(f64::from(v.x))
                };
                let view = (lens.eye - pivot).normalize_or(DVec3::Z);
                let (a, sign) = match self.axis {
                    None => (view, 1.0),
                    Some(i) => (axis(i), if axis(i).dot(view) >= 0.0 { 1.0 } else { -1.0 }),
                };
                let d = (angle(to) - angle(self.from)) * sign;
                let d = round(d.to_degrees(), 15.0).to_radians();
                t.set_rotation(DQuat::from_axis_angle(a, d) * self.start.rotation());
            }
            Tool::Scale => {
                // A handle is pulled along its axis on the screen; otherwise the distance counts.
                let k = match self.axis.and_then(|i| {
                    let tip =
                        lens.project(pivot + t.rotation() * axis(i) * lens.unit(pivot) * 80.0)?;
                    Some((tip - center).normalized())
                }) {
                    Some(dir) if self.drag => 1.0 + f64::from((to - self.from).dot(dir)) / 80.0,
                    _ => f64::from((to - center).length() / (self.from - center).length().max(8.0)),
                };
                let k = round(k, 0.1).max(1e-3);
                match self.axis {
                    None => t.scale *= k,
                    Some(i) => t.scale[i] *= k,
                }
            }
        }
        t
    }
}

/// Largest rectangle of the given aspect inside `outer`.
pub fn letterbox(outer: Rect, aspect: f32) -> Rect {
    let mut size = outer.size();
    if size.x > size.y * aspect {
        size.x = size.y * aspect;
    } else {
        size.y = size.x / aspect;
    }
    let min = outer.center() - size * 0.5;
    Rect::from_min_size(pos2(min.x.round(), min.y.round()), size.round())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lens() -> (Camera, Lens) {
        let c = Document::default().camera;
        let r = Rect::from_min_size(pos2(10.0, 20.0), vec2(1280.0, 720.0));
        (c, Lens::new(&c, r))
    }

    #[test]
    fn projection_ray_and_rasterizer_agree() {
        let (c, l) = lens();
        let p = pos2(10.0 + 300.0, 20.0 + 500.0);
        let (o, d) = l.ray(p);
        let q = l.project(o + d * 3.0).unwrap();
        assert!((q - p).length() < 0.01);
        // The rasterizer's matrix.
        let clip = super::super::gpu::projection(&c, 1280.0 / 720.0, 0.01);
        let v = clip * (d * 3.0).as_vec3().extend(1.0);
        let x = (v.x / v.w * 0.5 + 0.5) * 1280.0;
        let y = (0.5 - v.y / v.w * 0.5) * 720.0;
        assert!(
            (x - 300.0).abs() < 0.05 && (y - 500.0).abs() < 0.05,
            "{x} {y}"
        );
    }

    #[test]
    fn dragging_an_axis_follows_the_pointer() {
        let (_, l) = lens();
        let start = Transform::default();
        for i in 0..3 {
            let goal = axis(i) * 0.7;
            let a = Action {
                tool: Tool::Move,
                axis: Some(i),
                id: 1,
                start,
                from: l.project(DVec3::ZERO).unwrap(),
                drag: true,
            };
            let t = a.apply(&l, l.project(goal).unwrap(), false);
            assert!((t.position - goal).length() < 1e-3, "{}", t.position);
        }
    }

    #[test]
    fn orbit_keeps_the_distance_and_rotation_round_trips() {
        let (mut c, _) = lens();
        let r = c.eye.distance(c.target);
        orbit(&mut c, vec2(120.0, 900.0));
        assert!((c.eye.distance(c.target) - r).abs() < 1e-9);
        let mut t = Transform {
            rotation_deg: DVec3::new(20.0, -35.0, 140.0),
            ..Transform::default()
        };
        let q = t.rotation();
        t.set_rotation(q);
        assert!(t.rotation().angle_between(q) < 1e-7);
    }
}
