//! Phenomenon labs of contact, friction, rolling, stability, spin, tipping, jumping,
//! bouncing and whipping (T-0337, ADR-0008).
//!
//! Every lab is the smallest runnable scene of its terms: it reads the counterfactual
//! parameters, runs a reference model of [`crate::contact_motion`], returns a camera
//! image (or a diagnostic false-colour image) and curves, and compares the model with
//! values derived independently (energy/momentum invariants, closed-form limits, a
//! refined numerical solution or an analytic linearization).
//!
//! Terms: PH-03-023, PH-03-024, PH-03-027, PH-03-036, PH-03-051, PH-03-053, PH-03-054,
//! PH-03-056, PH-03-058, PH-03-059

use echo_core::units::{
    Acceleration, Density, Dimensionless, Length, Mass, Pressure, Time, Velocity,
};
use echo_lab::color::xyz_of;
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::contact_motion::AngularFrequency;
use crate::contact_motion::AngularVelocity;
use crate::contact_motion::DampingCoefficient;
use crate::contact_motion::MomentOfInertia;
use crate::contact_motion::SpringStiffness;
use crate::contact_motion::Torque;
use crate::contact_motion::bounce::{
    BASE_RESTITUTION, ImpactBody, ImpactState, SOLID_SPHERE_KAPPA, impact_solid_sphere,
    simulate_bounce_sequence,
};
use crate::contact_motion::contact::{HertzContact, simulate_hertz_bounce};
use crate::contact_motion::friction::{
    BASE_KINETIC_FRICTION, BASE_STATIC_FRICTION, simulate_incline, simulate_slide, starts_to_slide,
};
use crate::contact_motion::inertia::{simulate_euler_top, simulate_variable_inertia};
use crate::contact_motion::jump::{
    BASE_LEG_DAMPING, BASE_LEG_STIFFNESS, simulate_landing, simulate_projectile,
};
use crate::contact_motion::rolling::{
    ROLLING_RESISTANCE_RATIO, SOLID_SPHERE_INERTIA_FACTOR, simulate_rolling,
};
use crate::contact_motion::stability::simulate_pendulum;
use crate::contact_motion::tipping::{TippingBox, simulate_tip};
use crate::contact_motion::whip::{
    BASE_WHIP_DENSITY, BASE_WHIP_YOUNGS_MODULUS, WhipConfig, simulate_whip,
};

// ---------------------------------------------------------------------------
// Colour palette from CIE 1931 via echo_lab::color::xyz_of
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum Mat {
    Sky,
    Floor,
    Wood,
    Leather,
    Steel,
    Gold,
    Blue,
    Red,
    Dark,
    White,
}

const MATS: [Mat; 10] = [
    Mat::Sky,
    Mat::Floor,
    Mat::Wood,
    Mat::Leather,
    Mat::Steel,
    Mat::Gold,
    Mat::Blue,
    Mat::Red,
    Mat::Dark,
    Mat::White,
];

fn reflectance(mat: Mat, nm: f64) -> f64 {
    let t = ((nm - 360.0) / 470.0).clamp(0.0, 1.0);
    match mat {
        Mat::Sky => 0.50 + 0.30 * (1.0 - t),
        Mat::Floor => 0.42,
        Mat::Wood => 0.12 + 0.40 * t,
        Mat::Leather => 0.08 + 0.28 * t + 0.12 * t * t,
        Mat::Steel => 0.55,
        Mat::Gold => 0.12 + 0.68 * t * t.sqrt(),
        Mat::Blue => 0.10 + 0.45 * (1.0 - t),
        Mat::Red => 0.12 + 0.55 * t,
        Mat::Dark => 0.04,
        Mat::White => 0.80,
    }
}

struct Palette {
    white_y: f64,
    xyz: [[f64; 3]; 10],
}

impl Palette {
    fn new() -> Self {
        let white = xyz_of(|_| 1.0);
        let xyz = core::array::from_fn(|i| xyz_of(|nm| reflectance(MATS[i], nm)));
        Self {
            white_y: white[1],
            xyz,
        }
    }

    fn get(&self, mat: Mat) -> [f64; 3] {
        self.xyz[mat as usize]
    }

    fn scale_xyz(c: [f64; 3], k: f64) -> [f64; 3] {
        [c[0] * k, c[1] * k, c[2] * k]
    }
}

#[derive(Clone, Copy)]
enum Shape {
    Disc {
        x: f64,
        z: f64,
        r: f64,
        mat: Mat,
        alpha: f64,
    },
    Rect {
        x: f64,
        z: f64,
        w: f64,
        h: f64,
        angle: f64,
        mat: Mat,
        alpha: f64,
    },
    Segment {
        x0: f64,
        z0: f64,
        x1: f64,
        z1: f64,
        width: f64,
        mat: Mat,
        alpha: f64,
    },
}

struct Camera2D {
    width: usize,
    height: usize,
    x_min: f64,
    x_max: f64,
    z_min: f64,
    z_max: f64,
}

impl Camera2D {
    fn fit(x_min: f64, x_max: f64, z_min: f64, z_max: f64, width: usize, height: usize) -> Self {
        let mut x0 = x_min.min(x_max - 1e-6);
        let mut x1 = x_max.max(x0 + 1e-6);
        let mut z0 = z_min.min(z_max - 1e-6);
        let mut z1 = z_max.max(z0 + 1e-6);
        let aspect = width as f64 / height as f64;
        let wx = x1 - x0;
        let wz = z1 - z0;
        if wx / wz < aspect {
            let new_wx = wz * aspect;
            let mid = 0.5 * (x0 + x1);
            x0 = mid - 0.5 * new_wx;
            x1 = mid + 0.5 * new_wx;
        } else {
            let new_wz = wx / aspect;
            let mid = 0.5 * (z0 + z1);
            z0 = mid - 0.5 * new_wz;
            z1 = mid + 0.5 * new_wz;
        }
        Self {
            width,
            height,
            x_min: x0,
            x_max: x1,
            z_min: z0,
            z_max: z1,
        }
    }

    fn to_col(&self, x: f64) -> f64 {
        (x - self.x_min) / (self.x_max - self.x_min) * self.width as f64
    }

    fn to_row(&self, z: f64) -> f64 {
        (self.z_max - z) / (self.z_max - self.z_min) * self.height as f64
    }

    fn col_bounds(&self, x0: f64, x1: f64) -> Option<(usize, usize)> {
        let c0 = self.to_col(x0).floor().max(0.0);
        let c1 = self.to_col(x1).ceil().min(self.width as f64);
        if c1 <= 0.0 || c0 >= self.width as f64 || c1 <= c0 {
            return None;
        }
        Some((c0 as usize, c1 as usize))
    }

    fn row_bounds(&self, z0: f64, z1: f64) -> Option<(usize, usize)> {
        let r0 = self.to_row(z1).floor().max(0.0);
        let r1 = self.to_row(z0).ceil().min(self.height as f64);
        if r1 <= 0.0 || r0 >= self.height as f64 || r1 <= r0 {
            return None;
        }
        Some((r0 as usize, r1 as usize))
    }

    fn render(
        &self,
        name: &str,
        caption: &str,
        palette: &Palette,
        shapes: &[Shape],
    ) -> Result<LabImage, LabError> {
        let mut xyz = vec![[0.0_f64; 3]; self.width * self.height];
        let sky = palette.get(Mat::Sky);
        let floor = palette.get(Mat::Floor);
        for row in 0..self.height {
            let z =
                self.z_max - (row as f64 + 0.5) / self.height as f64 * (self.z_max - self.z_min);
            for col in 0..self.width {
                let x =
                    self.x_min + (col as f64 + 0.5) / self.width as f64 * (self.x_max - self.x_min);
                let c = if z <= 0.0 {
                    let ix = (x * 3.0).floor() as i64;
                    let iz = (z * 3.0).floor() as i64;
                    let k = if (ix + iz) & 1 == 0 { 0.95 } else { 0.78 };
                    Palette::scale_xyz(floor, k)
                } else {
                    let t = ((z - self.z_min) / (self.z_max - self.z_min)).clamp(0.0, 1.0);
                    Palette::scale_xyz(sky, 0.75 + 0.45 * t)
                };
                xyz[row * self.width + col] = c;
            }
        }
        let light = [-0.45_f64, 0.55, 0.70];
        let light_norm = (light[0] * light[0] + light[1] * light[1] + light[2] * light[2]).sqrt();
        let light = [
            light[0] / light_norm,
            light[1] / light_norm,
            light[2] / light_norm,
        ];
        for shape in shapes {
            match *shape {
                Shape::Disc {
                    x: cx,
                    z: cz,
                    r,
                    mat,
                    alpha,
                } => {
                    if r <= 0.0 || !(r.is_finite() && cx.is_finite() && cz.is_finite()) {
                        continue;
                    }
                    let (Some((c0, c1)), Some((r0, r1))) = (
                        self.col_bounds(cx - r, cx + r),
                        self.row_bounds(cz - r, cz + r),
                    ) else {
                        continue;
                    };
                    let base = palette.get(mat);
                    for row in r0..r1 {
                        let z = self.z_max
                            - (row as f64 + 0.5) / self.height as f64 * (self.z_max - self.z_min);
                        for col in c0..c1 {
                            let x = self.x_min
                                + (col as f64 + 0.5) / self.width as f64
                                    * (self.x_max - self.x_min);
                            let dx = (x - cx) / r;
                            let dz = (z - cz) / r;
                            let q = dx * dx + dz * dz;
                            if q > 1.0 {
                                continue;
                            }
                            let ny = (1.0 - q).max(0.0).sqrt();
                            let diff = (dx * light[0] + ny * light[1] + dz * light[2]).max(0.0);
                            let shade = 0.22 + 0.78 * diff;
                            let c = Palette::scale_xyz(base, shade);
                            let idx = row * self.width + col;
                            for k in 0..3 {
                                xyz[idx][k] = xyz[idx][k] * (1.0 - alpha) + c[k] * alpha;
                            }
                        }
                    }
                }
                Shape::Rect {
                    x: cx,
                    z: cz,
                    w,
                    h,
                    angle,
                    mat,
                    alpha,
                } => {
                    if !(w > 0.0
                        && h > 0.0
                        && cx.is_finite()
                        && cz.is_finite()
                        && angle.is_finite())
                    {
                        continue;
                    }
                    let rad = 0.5 * (w * w + h * h).sqrt();
                    let (Some((c0, c1)), Some((r0, r1))) = (
                        self.col_bounds(cx - rad, cx + rad),
                        self.row_bounds(cz - rad, cz + rad),
                    ) else {
                        continue;
                    };
                    let (s, c) = angle.sin_cos();
                    let base = palette.get(mat);
                    for row in r0..r1 {
                        let z = self.z_max
                            - (row as f64 + 0.5) / self.height as f64 * (self.z_max - self.z_min);
                        for col in c0..c1 {
                            let x = self.x_min
                                + (col as f64 + 0.5) / self.width as f64
                                    * (self.x_max - self.x_min);
                            let dx = x - cx;
                            let dz = z - cz;
                            let lx = dx * c + dz * s;
                            let lz = -dx * s + dz * c;
                            if lx.abs() > 0.5 * w || lz.abs() > 0.5 * h {
                                continue;
                            }
                            let tx = 0.5 - lx / w;
                            let tz = 0.5 - lz / h;
                            let shade = 0.55 + 0.35 * (0.5 * tx + 0.5 * tz);
                            let c = Palette::scale_xyz(base, shade);
                            let idx = row * self.width + col;
                            for k in 0..3 {
                                xyz[idx][k] = xyz[idx][k] * (1.0 - alpha) + c[k] * alpha;
                            }
                        }
                    }
                }
                Shape::Segment {
                    x0,
                    z0,
                    x1,
                    z1,
                    width,
                    mat,
                    alpha,
                } => {
                    if !(width > 0.0
                        && x0.is_finite()
                        && z0.is_finite()
                        && x1.is_finite()
                        && z1.is_finite())
                    {
                        continue;
                    }
                    let pad = 0.5 * width;
                    let (Some((c0, c1)), Some((r0, r1))) = (
                        self.col_bounds(x0.min(x1) - pad, x0.max(x1) + pad),
                        self.row_bounds(z0.min(z1) - pad, z0.max(z1) + pad),
                    ) else {
                        continue;
                    };
                    let vx = x1 - x0;
                    let vz = z1 - z0;
                    let len2 = vx * vx + vz * vz;
                    let base = palette.get(mat);
                    let colc = Palette::scale_xyz(base, 0.70);
                    for row in r0..r1 {
                        let z = self.z_max
                            - (row as f64 + 0.5) / self.height as f64 * (self.z_max - self.z_min);
                        for col in c0..c1 {
                            let x = self.x_min
                                + (col as f64 + 0.5) / self.width as f64
                                    * (self.x_max - self.x_min);
                            let t = if len2 > 0.0 {
                                let dot = ((x - x0) * vx + (z - z0) * vz) / len2;
                                dot.clamp(0.0, 1.0)
                            } else {
                                0.0
                            };
                            let px = x0 + t * vx;
                            let pz = z0 + t * vz;
                            let dist = ((x - px).powi(2) + (z - pz).powi(2)).sqrt();
                            if dist > 0.5 * width {
                                continue;
                            }
                            let idx = row * self.width + col;
                            for k in 0..3 {
                                xyz[idx][k] = xyz[idx][k] * (1.0 - alpha) + colc[k] * alpha;
                            }
                        }
                    }
                }
            }
        }
        LabImage::from_xyz_lit(
            name,
            caption,
            self.width,
            self.height,
            &xyz,
            palette.white_y,
            echo_lab::color::equal_energy(),
        )
    }
}

fn add_spoke(shapes: &mut Vec<Shape>, x: f64, z: f64, r: f64, angle: f64, mat: Mat) {
    let r2 = 0.85 * r;
    shapes.push(Shape::Segment {
        x0: x,
        z0: z,
        x1: x + r2 * angle.cos(),
        z1: z + r2 * angle.sin(),
        width: (0.12 * r).max(0.002),
        mat,
        alpha: 0.95,
    });
}

fn downsample<T: Clone>(items: &[T], max: usize) -> Vec<T> {
    if items.len() <= max || max < 2 {
        return items.to_vec();
    }
    let step = (items.len() - 1) as f64 / (max - 1) as f64;
    (0..max)
        .map(|i| items[(i as f64 * step).round() as usize].clone())
        .collect()
}

// ---------------------------------------------------------------------------
// PH-03-023: Hertz contact force
// ---------------------------------------------------------------------------

fn contact_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-03-023"];
    let scale = p.get_f64("mech.contact.stiffness.scale")?;
    let radius = Length::new(0.01);
    let e_star = Pressure::new(1.0e11 * scale);
    let contact = HertzContact::new(radius, e_star).map_err(lab_err)?;
    let mass = Mass::new(0.1);
    let v_in = Velocity::new(1.0);
    let tr = simulate_hertz_bounce(mass, v_in, contact).map_err(lab_err)?;

    let k = contact.stiffness();
    let delta_expected = (5.0 * mass.value() * v_in.value() * v_in.value() / (4.0 * k)).powf(0.4);
    let impulse_expected = 2.0 * mass.value() * v_in.value();
    let p_max = contact.max_pressure(tr.max_force).map_err(lab_err)?.value();

    let checks = vec![
        Check::relative(
            "maximum penetration (m)",
            TERMS,
            (
                Evidence::Analytic,
                "energy balance 1/2 m v^2 = (2/5) k delta^(5/2), k = (4/3) E* sqrt(R)",
            ),
            tr.max_penetration.value(),
            delta_expected,
            1e-5,
        ),
        Check::relative(
            "normal impulse (N s)",
            TERMS,
            (
                Evidence::Invariant,
                "normal momentum change of an elastic bounce: J = 2 m v",
            ),
            tr.impulse.value(),
            impulse_expected,
            5e-5,
        ),
        Check::relative(
            "outgoing speed (m s^-1)",
            TERMS,
            (
                Evidence::Analytic,
                "elastic energy conservation: v_out = v_in",
            ),
            tr.outgoing_speed.value(),
            v_in.value(),
            1e-5,
        ),
    ];

    let pts = downsample(&tr.points, 240);
    let series = vec![
        Series::new(
            "penetration_time",
            "time (s)",
            "penetration (m)",
            pts.iter()
                .map(|q| (q.time.value(), q.penetration.value()))
                .collect(),
        ),
        Series::new(
            "force_time",
            "time (s)",
            "normal force (N)",
            pts.iter()
                .map(|q| (q.time.value(), q.force.value()))
                .collect(),
        ),
        Series::new(
            "force_penetration",
            "penetration (m)",
            "normal force (N)",
            downsample(&tr.points, 120)
                .iter()
                .map(|q| (q.penetration.value(), q.force.value()))
                .collect(),
        ),
    ];

    // Camera view of the sphere just beginning and at maximum compression.
    let palette = Palette::new();
    let camera = Camera2D::fit(-0.04, 0.04, -0.01, 0.045, 128, 128);
    let mut shapes = Vec::new();
    let r = radius.value();
    let z_start = r + 0.02;
    shapes.push(Shape::Disc {
        x: -0.01,
        z: z_start,
        r,
        mat: Mat::Steel,
        alpha: 0.35,
    });
    add_spoke(&mut shapes, -0.01, z_start, r, 0.0, Mat::Dark);
    let z_hit = r - tr.max_penetration.value();
    shapes.push(Shape::Disc {
        x: 0.01,
        z: z_hit,
        r,
        mat: Mat::Steel,
        alpha: 0.95,
    });
    add_spoke(&mut shapes, 0.01, z_hit, r, 0.8, Mat::Dark);
    let img = camera
        .render(
            "contact_bounce",
            "弾性球と平面の接触（左：接触前、右：最大圧縮）。等エネルギー白色光、線形 sRGB",
            &palette,
            &shapes,
        )
        .map_err(lab_err)?;

    // Diagnostic false-colour of the Hertz normal pressure over the contact patch.
    let n = 80usize;
    let a = tr.max_contact_radius.value();
    let mut field = vec![0.0_f64; n * n];
    for row in 0..n {
        let y = 1.0 - 2.0 * (row as f64 + 0.5) / n as f64;
        for col in 0..n {
            let x = -1.0 + 2.0 * (col as f64 + 0.5) / n as f64;
            let q = x * x + y * y;
            if q <= 1.0 {
                field[row * n + col] = p_max * (1.0 - q).sqrt();
            }
        }
    }
    let diag = LabImage::false_color(
        "contact_pressure",
        format!("接触面の法線圧力 p (Pa)、0–{p_max:.3e} Pa、半径 a = {a:.3e} m の Hertz 分布"),
        n,
        n,
        &field,
        (0.0, p_max),
    )
    .map_err(lab_err)?;

    let mut out = LabOutput {
        images: vec![img, diag],
        series,
        checks,
        ..LabOutput::default()
    };
    out.warnings.push(format!(
        "使用した有効弾性率 E* = {:.3e} Pa と半径 {:.3} m は実験室の想定値（未照合）",
        e_star.value(),
        radius.value()
    ));
    Ok(out)
}

// ---------------------------------------------------------------------------
// PH-03-024 + PH-03-056: friction and sliding
// ---------------------------------------------------------------------------

fn friction_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T_FRICTION: &[&str] = &["PH-03-024"];
    const T_SLIDE: &[&str] = &["PH-03-056"];
    let static_scale = p.get_f64("mech.friction.static.scale")?;
    let kinetic_scale = p.get_f64("mech.friction.kinetic.scale")?;
    let gravity = p.get::<Acceleration>("env.planet.surface_gravity")?;
    let mu_s = BASE_STATIC_FRICTION * static_scale;
    let mu_k = BASE_KINETIC_FRICTION * kinetic_scale;

    let mass = Mass::new(1.0);
    let v0 = Velocity::new(2.0);
    let slide = simulate_slide(mass, v0, mu_k, gravity).map_err(lab_err)?;
    let slide_expected = v0.value().powi(2) / (2.0 * mu_k * gravity.value());
    let ke = 0.5 * mass.value() * v0.value().powi(2);

    let theta = Dimensionless::new(0.55);
    let duration = Time::new(0.3);
    let incline = simulate_incline(theta, mu_s, mu_k, gravity, duration, 3000).map_err(lab_err)?;
    let a_expected = gravity.value() * (theta.value().sin() - mu_k * theta.value().cos());
    let a_measured = if incline.slides {
        let first = incline.points[0];
        let last = *incline
            .points
            .last()
            .ok_or_else(|| LabError("no incline points".into()))?;
        (last.speed.value() - first.speed.value()) / (last.time.value() - first.time.value())
    } else {
        0.0
    };
    // Bisection on the model's static decision finds the threshold angle.
    let mut lo = 0.0_f64;
    let mut hi = 1.5_f64;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let slides =
            starts_to_slide(Dimensionless::new(mid), mu_s, mu_k, gravity).map_err(lab_err)?;
        if slides {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let threshold_measured = 0.5 * (lo + hi);
    let threshold_expected = mu_s.atan();

    let mut checks = vec![Check::absolute(
        "static threshold angle (rad)",
        T_FRICTION,
        (
            Evidence::Analytic,
            "tan(theta_s) = mu_s from force balance along and normal to the slope",
        ),
        threshold_measured,
        threshold_expected,
        1e-9,
    )];
    if incline.slides {
        checks.push(Check::relative(
            "sliding acceleration on the incline (m s^-2)",
            T_FRICTION,
            (Evidence::Analytic, "a = g (sin theta - mu_k cos theta)"),
            a_measured,
            a_expected,
            1e-9,
        ));
    }
    checks.push(Check::relative(
        "sliding stop distance (m)",
        T_SLIDE,
        (Evidence::Analytic, "d = v0^2 / (2 mu_k g)"),
        slide.stop_distance.value(),
        slide_expected,
        1e-7,
    ));
    checks.push(Check::relative(
        "friction work (J)",
        T_SLIDE,
        (Evidence::Invariant, "work-energy: mu_k m g d = 1/2 m v0^2"),
        slide.friction_work.value(),
        ke,
        1e-7,
    ));

    let slide_pts = downsample(&slide.points, 200);
    let inc_pts = downsample(&incline.points, 200);
    let series = vec![
        Series::new(
            "slide_speed",
            "time (s)",
            "speed (m s^-1)",
            slide_pts
                .iter()
                .map(|q| (q.time.value(), q.speed.value()))
                .collect(),
        ),
        Series::new(
            "slide_position",
            "time (s)",
            "position (m)",
            slide_pts
                .iter()
                .map(|q| (q.time.value(), q.position.value()))
                .collect(),
        ),
        Series::new(
            "incline_position",
            "time (s)",
            "distance (m)",
            inc_pts
                .iter()
                .map(|q| (q.time.value(), q.position.value()))
                .collect(),
        ),
    ];

    let palette = Palette::new();
    let dist = slide.stop_distance.value();
    let frame_xmax = (dist.max(0.5) * 1.15).max(0.6);
    let camera = Camera2D::fit(-0.1, frame_xmax, -0.05, 0.35, 160, 100);
    let mut shapes = Vec::new();
    let w = 0.12;
    let h = 0.08;
    let trail = downsample(&slide.points, 12);
    for (i, pt) in trail.iter().enumerate() {
        let alpha = if i + 1 == trail.len() { 0.95 } else { 0.30 };
        shapes.push(Shape::Rect {
            x: pt.position.value(),
            z: h / 2.0,
            w,
            h,
            angle: 0.0,
            mat: Mat::Wood,
            alpha,
        });
    }
    let img = camera
        .render(
            "friction_slide",
            "平面上を滑って止まる直方体（多重露光の痕跡）。等エネルギー白色光、線形 sRGB",
            &palette,
            &shapes,
        )
        .map_err(lab_err)?;

    let mut out = LabOutput {
        images: vec![img],
        series,
        checks,
        ..LabOutput::default()
    };
    if mu_k > mu_s {
        out.warnings.push(format!(
            "mu_k = {mu_k:.4} > mu_s = {mu_s:.4}: Coulomb モデルの前提 (mu_k <= mu_s) を外れている"
        ));
    }
    out.warnings
        .push("mu_s = 0.60 と mu_k = 0.30 は乾燥接触の代表値（未照合）".to_string());
    Ok(out)
}

// ---------------------------------------------------------------------------
// PH-03-027: rolling resistance
// ---------------------------------------------------------------------------

fn rolling_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-03-027"];
    let scale = p.get_f64("mech.rolling.resistance.scale")?;
    let gravity = p.get::<Acceleration>("env.planet.surface_gravity")?;
    let mass = Mass::new(0.2);
    let radius = Length::new(0.05);
    let v0 = Velocity::new(0.2);
    let ratio = ROLLING_RESISTANCE_RATIO * scale;
    let delta = Length::new(ratio * radius.value());
    let tr = simulate_rolling(
        mass,
        radius,
        SOLID_SPHERE_INERTIA_FACTOR,
        v0,
        gravity,
        delta,
    )
    .map_err(lab_err)?;

    let expected = (1.0 + SOLID_SPHERE_INERTIA_FACTOR) * v0.value().powi(2) * radius.value()
        / (2.0 * delta.value() * gravity.value());
    let expected_energy = tr.initial_energy.value();

    let checks = vec![
        Check::relative(
            "stop distance (m)",
            TERMS,
            (
                Evidence::Analytic,
                "d = (1 + kappa) v0^2 R / (2 delta g), kappa = 2/5",
            ),
            tr.stop_distance.value(),
            expected,
            1e-7,
        ),
        Check::relative(
            "dissipated energy (J)",
            TERMS,
            (
                Evidence::Invariant,
                "energy balance: M_r theta = delta m g d / R = 1/2 m (1+kappa) v0^2",
            ),
            tr.dissipated_energy.value(),
            expected_energy,
            1e-7,
        ),
        Check::absolute(
            "max rolling slip residual |v - R omega| (m s^-1)",
            TERMS,
            (
                Evidence::Invariant,
                "rolling without slipping: v = R omega at every step",
            ),
            tr.max_slip_residual.value(),
            0.0,
            1e-12,
        ),
    ];

    let pts = downsample(&tr.points, 220);
    let series = vec![
        Series::new(
            "position",
            "time (s)",
            "position (m)",
            pts.iter()
                .map(|q| (q.time.value(), q.position.value()))
                .collect(),
        ),
        Series::new(
            "speed",
            "time (s)",
            "speed (m s^-1)",
            pts.iter()
                .map(|q| (q.time.value(), q.speed.value()))
                .collect(),
        ),
        Series::new(
            "roll_angle",
            "time (s)",
            "roll angle (rad)",
            pts.iter().map(|q| (q.time.value(), q.roll_angle)).collect(),
        ),
    ];

    let palette = Palette::new();
    let r = radius.value();
    let dist = tr.stop_distance.value();
    let frame_xmax = (dist.max(0.4) * 1.15).max(0.5);
    let camera = Camera2D::fit(-0.15, frame_xmax, -0.05, 0.35, 180, 90);
    let mut shapes = Vec::new();
    let trail = downsample(&tr.points, 10);
    for (i, pt) in trail.iter().enumerate() {
        let x = pt.position.value();
        let alpha = if i + 1 == trail.len() { 0.95 } else { 0.28 };
        shapes.push(Shape::Disc {
            x,
            z: r,
            r,
            mat: Mat::Steel,
            alpha,
        });
        add_spoke(&mut shapes, x, r, r, -pt.roll_angle, Mat::Dark);
    }
    let img = camera
        .render(
            "rolling_sphere",
            "転がり抵抗で減速する球（多重露光の痕跡と回転の印）。等エネルギー白色光、線形 sRGB",
            &palette,
            &shapes,
        )
        .map_err(lab_err)?;

    let mut out = LabOutput {
        images: vec![img],
        series,
        checks,
        ..LabOutput::default()
    };
    out.warnings
        .push("転がり抵抗比 C_rr = delta/R = 0.002 は硬い球と平面の代表値（未照合）".to_string());
    Ok(out)
}

// ---------------------------------------------------------------------------
// PH-03-036: mechanical stability
// ---------------------------------------------------------------------------

fn exact_pendulum_period(theta0: f64, length: f64, gravity: f64) -> f64 {
    let mut a = 1.0_f64;
    let mut b = (0.5 * theta0).cos();
    for _ in 0..10 {
        let next_a = 0.5 * (a + b);
        let next_b = (a * b).sqrt();
        a = next_a;
        b = next_b;
    }
    let k = core::f64::consts::PI / (2.0 * a);
    4.0 * (length / gravity).sqrt() * k
}

fn stability_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-03-036"];
    let gravity = p.get::<Acceleration>("env.planet.surface_gravity")?;
    let length = 1.0_f64;
    let mass = 1.0_f64;
    let g = gravity.value();
    let lambda = (g / length).sqrt();

    // Stable equilibrium around theta = 0.
    let theta0 = 0.2_f64;
    let t_exact = exact_pendulum_period(theta0, length, g);
    let stable_duration = 4.0 * t_exact;
    let stable = simulate_pendulum(
        Length::new(length),
        gravity,
        Mass::new(mass),
        Dimensionless::new(theta0),
        AngularVelocity::new(0.0),
        Time::new(stable_duration),
        16000,
    )
    .map_err(lab_err)?;
    let mut crossings = Vec::new();
    for w in stable.points.windows(2) {
        let (a, b) = (w[0], w[1]);
        if a.theta.value() < 0.0 && b.theta.value() >= 0.0 {
            let frac = -a.theta.value() / (b.theta.value() - a.theta.value());
            crossings.push(a.time.value() + frac * (b.time.value() - a.time.value()));
        }
    }
    if crossings.len() < 4 {
        return Err(LabError(
            "not enough zero crossings in stable pendulum".into(),
        ));
    }
    let period = (crossings[3] - crossings[0]) / 3.0;

    // Unstable equilibrium around theta = pi: measure growth from 0.01 to 0.03 rad.
    let delta0 = 0.01_f64;
    let target = 0.03_f64;
    let unstable_duration = 3.0 / lambda;
    let unstable = simulate_pendulum(
        Length::new(length),
        gravity,
        Mass::new(mass),
        Dimensionless::new(core::f64::consts::PI + delta0),
        AngularVelocity::new(0.0),
        Time::new(unstable_duration),
        8000,
    )
    .map_err(lab_err)?;
    let mut hit_time = None;
    for w in unstable.points.windows(2) {
        let (a, b) = (w[0], w[1]);
        let da = (a.theta.value() - core::f64::consts::PI).abs();
        let db = (b.theta.value() - core::f64::consts::PI).abs();
        if da < target && db >= target {
            let frac = (target - da) / (db - da);
            hit_time = Some(a.time.value() + frac * (b.time.value() - a.time.value()));
            break;
        }
    }
    let t_hit = hit_time.ok_or_else(|| LabError("unstable pendulum did not grow".into()))?;
    let expected_hit = (target / delta0).acosh() / lambda;

    let checks = vec![
        Check::relative(
            "stable period at theta0 = 0.2 rad (s)",
            TERMS,
            (
                Evidence::Analytic,
                "nonlinear pendulum period 4 sqrt(L/g) K(k), k = sin(theta0/2), AGM evaluation",
            ),
            period,
            t_exact,
            1e-4,
        ),
        Check::absolute(
            "stable energy drift (relative)",
            TERMS,
            (
                Evidence::Invariant,
                "velocity Verlet on a conservative pendulum: E = 1/2 m L^2 w^2 + m g L (1-cos theta)",
            ),
            stable.max_energy_drift,
            0.0,
            2e-6,
        ),
        Check::relative(
            "time to grow from 0.01 to 0.03 rad at theta = pi (s)",
            TERMS,
            (
                Evidence::Analytic,
                "linearization at theta = pi: delta'' = (g/L) delta, delta(t) = delta0 cosh(sqrt(g/L) t)",
            ),
            t_hit,
            expected_hit,
            2e-3,
        ),
    ];

    let stable_pts = downsample(&stable.points, 220);
    let unstable_pts = downsample(&unstable.points, 220);
    let series = vec![
        Series::new(
            "stable_angle",
            "time (s)",
            "theta (rad)",
            stable_pts
                .iter()
                .map(|q| (q.time.value(), q.theta.value()))
                .collect(),
        ),
        Series::new(
            "inverted_deviation",
            "time (s)",
            "theta - pi (rad)",
            unstable_pts
                .iter()
                .map(|q| (q.time.value(), q.theta.value() - core::f64::consts::PI))
                .collect(),
        ),
    ];

    let palette = Palette::new();
    let camera = Camera2D::fit(-1.5, 1.5, -0.1, 2.3, 160, 128);
    let mut shapes = Vec::new();
    // Support line.
    shapes.push(Shape::Segment {
        x0: -1.3,
        z0: 1.15,
        x1: 1.3,
        z1: 1.15,
        width: 0.035,
        mat: Mat::Dark,
        alpha: 0.9,
    });
    let pivot_l = (-0.6_f64, 1.1_f64);
    let pivot_r = (0.6_f64, 1.1_f64);
    let stable_draw = downsample(&stable.points, 9);
    for (i, q) in stable_draw.iter().enumerate() {
        let th = q.theta.value();
        let x = pivot_l.0 + length * th.sin();
        let z = pivot_l.1 - length * th.cos();
        let alpha = if i + 1 == stable_draw.len() {
            0.95
        } else {
            0.30
        };
        shapes.push(Shape::Segment {
            x0: pivot_l.0,
            z0: pivot_l.1,
            x1: x,
            z1: z,
            width: 0.022,
            mat: Mat::Wood,
            alpha,
        });
        shapes.push(Shape::Disc {
            x,
            z,
            r: 0.075,
            mat: Mat::Gold,
            alpha,
        });
    }
    let unstable_draw = downsample(&unstable.points, 9);
    for (i, q) in unstable_draw.iter().enumerate() {
        let th = q.theta.value();
        let x = pivot_r.0 + length * th.sin();
        let z = pivot_r.1 - length * th.cos();
        let alpha = if i + 1 == unstable_draw.len() {
            0.95
        } else {
            0.30
        };
        shapes.push(Shape::Segment {
            x0: pivot_r.0,
            z0: pivot_r.1,
            x1: x,
            z1: z,
            width: 0.022,
            mat: Mat::Steel,
            alpha,
        });
        shapes.push(Shape::Disc {
            x,
            z,
            r: 0.075,
            mat: Mat::Blue,
            alpha,
        });
    }
    let img = camera
        .render(
            "pendulum_stability",
            "左：安定な振り子（振動）、右：不安定な逆振り子（転落）。等エネルギー白色光、線形 sRGB",
            &palette,
            &shapes,
        )
        .map_err(lab_err)?;

    Ok(LabOutput {
        images: vec![img],
        series,
        checks,
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-03-051: angular momentum with changing inertia
// ---------------------------------------------------------------------------

fn inertia_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-03-051"];
    let inertia_scale = p.get_f64("mech.body.inertia.scale")?;
    let torque_scale = p.get_f64("mech.external_torque.scale")?;
    let base_i1 = 4.0;
    let base_i2 = 1.0;
    let i1 = MomentOfInertia::new(base_i1 * inertia_scale);
    let i2 = MomentOfInertia::new(base_i2 * inertia_scale);
    let omega0 = AngularVelocity::new(2.0);
    let transition = Time::new(0.5);
    let tau_ref = base_i2 * omega0.value() / transition.value();
    let tau_ext = Torque::new(torque_scale * tau_ref);
    let tr =
        simulate_variable_inertia(i1, i2, omega0, transition, tau_ext, 4000).map_err(lab_err)?;
    let expected_final = omega0.value() * i1.value() / i2.value();

    let top_inertia = [
        MomentOfInertia::new(1.0 * inertia_scale),
        MomentOfInertia::new(2.0 * inertia_scale),
        MomentOfInertia::new(3.0 * inertia_scale),
    ];
    let top_w0 = [
        AngularVelocity::new(1.0),
        AngularVelocity::new(0.5),
        AngularVelocity::new(0.2),
    ];
    let top = simulate_euler_top(top_inertia, top_w0, Time::new(2.0), 1000).map_err(lab_err)?;

    let checks = vec![
        Check::relative(
            "final angular speed omega(I2) (rad s^-1)",
            TERMS,
            (
                Evidence::Analytic,
                "L = I omega conserved with zero torque: omega2 = omega1 I1 / I2",
            ),
            tr.final_omega.value(),
            expected_final,
            1e-8,
        ),
        Check::absolute(
            "max relative angular-momentum drift (free spin)",
            TERMS,
            (
                Evidence::Invariant,
                "d(I omega)/dt = 0 with tau_ext = 0; L computed as I(t) omega(t)",
            ),
            tr.max_angular_momentum_drift,
            0.0,
            1e-9,
        ),
        Check::absolute(
            "Euler top max relative |L| drift",
            TERMS,
            (
                Evidence::Invariant,
                "torque-free Euler equations conserve |L|; implicit midpoint",
            ),
            top.max_angular_momentum_drift,
            0.0,
            1e-9,
        ),
        Check::absolute(
            "Euler top max relative kinetic-energy drift",
            TERMS,
            (
                Evidence::Invariant,
                "torque-free Euler equations conserve 1/2 omega . (I omega)",
            ),
            top.max_energy_drift,
            0.0,
            1e-9,
        ),
    ];
    let pts = downsample(&tr.points, 220);
    let series = vec![
        Series::new(
            "omega",
            "time (s)",
            "angular velocity (rad s^-1)",
            pts.iter()
                .map(|q| (q.time.value(), q.omega.value()))
                .collect(),
        ),
        Series::new(
            "angular_momentum",
            "time (s)",
            "angular momentum (kg m^2 s^-1)",
            pts.iter()
                .map(|q| (q.time.value(), q.angular_momentum.value()))
                .collect(),
        ),
        Series::new(
            "kinetic_energy",
            "time (s)",
            "rotational kinetic energy (J)",
            pts.iter()
                .map(|q| (q.time.value(), q.kinetic_energy.value()))
                .collect(),
        ),
    ];

    // Determine orientation by integrating omega along the trajectory.
    let mut angles = Vec::with_capacity(tr.points.len());
    let mut angle = 0.0_f64;
    for (idx, q) in tr.points.iter().enumerate() {
        if idx > 0 {
            let prev = tr.points[idx - 1];
            let dt = q.time.value() - prev.time.value();
            angle += 0.5 * (prev.omega.value() + q.omega.value()) * dt;
        }
        angles.push(angle);
    }
    let max_i = i1.value();
    let max_arm = (max_i / 4.0).sqrt().max(0.2) * 1.25;
    let palette = Palette::new();
    let camera = Camera2D::fit(
        -max_arm - 0.3,
        max_arm + 0.3,
        -max_arm - 0.3,
        max_arm + 0.3,
        144,
        128,
    );
    let mut shapes = Vec::new();
    // Draw ghost poses at several times of the transition.
    let n_draw = 9usize;
    for k in 0..n_draw {
        let idx = (k * (tr.points.len() - 1)) / (n_draw - 1);
        let q = tr.points[idx];
        let arm = (q.inertia.value() / 4.0).sqrt().max(0.15) * 1.0;
        let a = angles[idx];
        let (s, c) = a.sin_cos();
        let x0 = -arm * c;
        let z0 = -arm * s;
        let x1 = arm * c;
        let z1 = arm * s;
        let alpha = if k + 1 == n_draw { 0.95 } else { 0.28 };
        shapes.push(Shape::Segment {
            x0,
            z0,
            x1,
            z1,
            width: 0.045,
            mat: Mat::Steel,
            alpha,
        });
        shapes.push(Shape::Disc {
            x: x0,
            z: z0,
            r: 0.075,
            mat: Mat::Gold,
            alpha,
        });
        shapes.push(Shape::Disc {
            x: x1,
            z: z1,
            r: 0.075,
            mat: Mat::Gold,
            alpha,
        });
    }
    shapes.push(Shape::Disc {
        x: 0.0,
        z: 0.0,
        r: 0.04,
        mat: Mat::Dark,
        alpha: 0.9,
    });
    let img = camera
        .render(
            "spinning_inertia",
            "腕を縮める回転体（多重露光、角速度の増加と回転角）。等エネルギー白色光、線形 sRGB",
            &palette,
            &shapes,
        )
        .map_err(lab_err)?;

    let mut out = LabOutput {
        images: vec![img],
        series,
        checks,
        ..LabOutput::default()
    };
    if torque_scale != 0.0 {
        out.warnings.push(
            "外力モーメントあり（mech.external_torque.scale != 0）: 角運動量は保存されない"
                .to_string(),
        );
    }
    out.warnings
        .push("初期・最終慣性 I1=4, I2=1 kg m^2 と遷移時間 0.5 s は実験室の想定シーン".to_string());
    Ok(out)
}

// ---------------------------------------------------------------------------
// PH-03-053: tipping
// ---------------------------------------------------------------------------

fn tipping_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-03-053"];
    let com_scale = p.get_f64("mech.body.com_height_scale")?;
    let gravity = p.get::<Acceleration>("env.planet.surface_gravity")?;
    let width = 0.3;
    let height = 0.4;
    let mass = 2.0;
    let hc = 0.5 * height * com_scale;
    let body = TippingBox::new(
        Length::new(width),
        Length::new(height),
        Mass::new(mass),
        Length::new(hc),
    )
    .map_err(lab_err)?;
    let critical = body.critical_incline_angle(gravity).map_err(lab_err)?;
    let expected_critical = (width / (2.0 * hc)).atan();
    let phi0 = Dimensionless::new(critical.value() + 0.02);
    let trail = simulate_tip(
        &body,
        gravity,
        phi0,
        AngularVelocity::new(0.0),
        Dimensionless::new(core::f64::consts::FRAC_PI_2),
    )
    .map_err(lab_err)?;

    let checks = vec![
        Check::absolute(
            "critical tipping angle (rad)",
            TERMS,
            (
                Evidence::Analytic,
                "tan(theta_tip) = b / (2 h_c) from the gravity line through the lower edge",
            ),
            critical.value(),
            expected_critical,
            1e-9,
        ),
        Check::absolute(
            "relative energy drift during tip fall",
            TERMS,
            (
                Evidence::Invariant,
                "energy 1/2 I_p phi'^2 + m g z_c(phi); RK4 without friction",
            ),
            trail.max_energy_drift,
            0.0,
            1e-7,
        ),
    ];

    let pts = downsample(&trail.points, 220);
    let series = vec![
        Series::new(
            "tip_angle",
            "time (s)",
            "phi (rad)",
            pts.iter()
                .map(|q| (q.time.value(), q.phi.value()))
                .collect(),
        ),
        Series::new(
            "tip_angular_velocity",
            "time (s)",
            "phi_dot (rad s^-1)",
            pts.iter()
                .map(|q| (q.time.value(), q.phi_dot.value()))
                .collect(),
        ),
    ];

    let palette = Palette::new();
    let camera = Camera2D::fit(-width - 0.15, height + 0.15, -0.05, height + 0.15, 160, 112);
    let mut shapes = Vec::new();
    let draw_pts = downsample(&trail.points, 10);
    for (i, q) in draw_pts.iter().enumerate() {
        let phi = q.phi.value();
        let (s, c) = phi.sin_cos();
        let x0 = -0.5 * width;
        let z0 = 0.5 * height;
        // Rotate the upright box centre clockwise by phi about the lower right corner.
        let x = x0 * c + z0 * s;
        let z = -x0 * s + z0 * c;
        let alpha = if i + 1 == draw_pts.len() { 0.95 } else { 0.28 };
        shapes.push(Shape::Rect {
            x,
            z,
            w: width,
            h: height,
            angle: -phi,
            mat: Mat::Wood,
            alpha,
        });
    }
    let img = camera
        .render(
            "tipping_box",
            "支点のまわりに倒れる直方体（多重露光、時計回りの傾き）。等エネルギー白色光、線形 sRGB",
            &palette,
            &shapes,
        )
        .map_err(lab_err)?;

    Ok(LabOutput {
        images: vec![img],
        series,
        checks,
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-03-054: jump and spring-damper landing
// ---------------------------------------------------------------------------

fn analytic_landing_peak(
    mass: f64,
    gravity: f64,
    stiffness: f64,
    damping: f64,
    impact_speed: f64,
) -> (f64, f64) {
    let gamma = damping / (2.0 * mass);
    let w0 = (stiffness / mass).sqrt();
    let wd = (w0 * w0 - gamma * gamma).sqrt();
    let u0 = mass * gravity / stiffness;
    let udot0 = -impact_speed;
    let a = u0;
    let b = (udot0 + gamma * a) / wd;
    let cc = -gamma * a + b * wd;
    let dd = -gamma * b - a * wd;
    let mut theta = (-cc).atan2(dd);
    if theta <= 0.0 {
        theta += core::f64::consts::PI;
    }
    let t_peak = theta / wd;
    let u_peak = (-gamma * t_peak).exp() * (a * theta.cos() + b * theta.sin());
    (t_peak, u0 - u_peak)
}

fn jump_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-03-054"];
    let k_scale = p.get_f64("mech.leg.stiffness_scale")?;
    let c_scale = p.get_f64("mech.leg.damping_scale")?;
    let gravity = p.get::<Acceleration>("env.planet.surface_gravity")?;
    let g = gravity.value();
    let mass = Mass::new(70.0);
    let m = mass.value();
    let speed = Velocity::new(2.0);
    let angle = Dimensionless::new(0.6);
    let proj = simulate_projectile(speed, angle, gravity).map_err(lab_err)?;

    let expected_time = 2.0 * speed.value() * angle.value().sin() / g;
    let expected_apex = (speed.value() * angle.value().sin()).powi(2) / (2.0 * g);
    let expected_range = speed.value().powi(2) * (2.0 * angle.value()).sin() / g;

    let l0 = 1.0_f64;
    let k = BASE_LEG_STIFFNESS * k_scale;
    let c = BASE_LEG_DAMPING * c_scale;
    let impact_speed = speed.value() * angle.value().sin();
    let landing = simulate_landing(
        mass,
        gravity,
        Length::new(l0),
        SpringStiffness::new(k),
        DampingCoefficient::new(c),
        Velocity::new(impact_speed),
    )
    .map_err(lab_err)?;
    let (peak_t, peak_comp) = analytic_landing_peak(m, g, k, c, impact_speed);

    let checks = vec![
        Check::relative(
            "projectile flight time (s)",
            TERMS,
            (Evidence::Analytic, "z'' = -g: t_f = 2 v0 sin(theta) / g"),
            proj.flight_time.value(),
            expected_time,
            1e-5,
        ),
        Check::relative(
            "projectile apex (m)",
            TERMS,
            (
                Evidence::Analytic,
                "z'' = -g: h = v0^2 sin^2(theta) / (2 g)",
            ),
            proj.apex.value(),
            expected_apex,
            5e-5,
        ),
        Check::relative(
            "projectile range (m)",
            TERMS,
            (Evidence::Analytic, "z'' = -g: R = v0^2 sin(2 theta) / g"),
            proj.range.value(),
            expected_range,
            1e-5,
        ),
        Check::relative(
            "landing time of peak compression (s)",
            TERMS,
            (
                Evidence::Analytic,
                "damped oscillator about z_eq = l0 - m g/k: u'' + 2 gamma u' + omega0^2 u = 0",
            ),
            landing.time_of_max_compression.value(),
            peak_t,
            1e-5,
        ),
        Check::relative(
            "landing peak compression (m)",
            TERMS,
            (
                Evidence::Analytic,
                "underdamped solution u(t) = exp(-gamma t)(A cos wd t + B sin wd t)",
            ),
            landing.max_compression.value(),
            peak_comp,
            1e-5,
        ),
    ];

    let proj_pts = downsample(&proj.points, 220);
    let land_pts = downsample(&landing.points, 220);
    let series = vec![
        Series::new(
            "projectile_path",
            "x (m)",
            "z (m)",
            proj_pts
                .iter()
                .map(|q| (q.x.value(), q.z.value()))
                .collect(),
        ),
        Series::new(
            "landing_height",
            "time (s)",
            "z (m)",
            land_pts
                .iter()
                .map(|q| (q.time.value(), q.height.value()))
                .collect(),
        ),
        Series::new(
            "landing_force",
            "time (s)",
            "leg force (N)",
            land_pts
                .iter()
                .map(|q| (q.time.value(), q.leg_force.value()))
                .collect(),
        ),
    ];

    let palette = Palette::new();
    // Camera 1: projectile arc.
    let xs: Vec<f64> = proj.points.iter().map(|q| q.x.value()).collect();
    let zs: Vec<f64> = proj.points.iter().map(|q| q.z.value()).collect();
    let xmin = xs.iter().copied().fold(0.0_f64, f64::min);
    let xmax = xs.iter().copied().fold(0.0_f64, f64::max);
    let zmax = zs.iter().copied().fold(0.0_f64, f64::max);
    let cam_proj = Camera2D::fit(
        xmin - 0.08,
        xmax + 0.08,
        -0.03,
        zmax.max(0.05) * 1.4,
        160,
        96,
    );
    let mut shapes = Vec::new();
    let trail = downsample(&proj.points, 24);
    let ball_r = (0.025_f64).max(zmax * 0.12);
    for (i, q) in trail.iter().enumerate() {
        let alpha = if i + 1 == trail.len() { 0.95 } else { 0.30 };
        shapes.push(Shape::Disc {
            x: q.x.value(),
            z: q.z.value() + ball_r,
            r: ball_r,
            mat: Mat::Wood,
            alpha,
        });
    }
    let img_proj = cam_proj
        .render(
            "jump_projectile",
            "跳躍の放物線（多重露光）。等エネルギー白色光、線形 sRGB",
            &palette,
            &shapes,
        )
        .map_err(lab_err)?;

    // Camera 2: leg compression at landing.
    let z_top = land_pts
        .iter()
        .map(|q| q.height.value())
        .fold(0.0_f64, f64::max);
    let z_low = land_pts
        .iter()
        .map(|q| q.height.value())
        .fold(f64::INFINITY, f64::min);
    let cam_land = Camera2D::fit(-0.3, 0.3, -0.05, (z_top + 0.12).max(0.3), 112, 128);
    let mut shapes_land = Vec::new();
    let max_idx = land_pts
        .iter()
        .enumerate()
        .min_by(|a, b| {
            a.1.height
                .value()
                .partial_cmp(&b.1.height.value())
                .unwrap_or(core::cmp::Ordering::Equal)
        })
        .map(|(i, _)| i)
        .unwrap_or(0);
    let max_h = land_pts[max_idx].height.value();
    // Spring zig-zag from foot (0,0) to the body at maximum compression.
    let coils = 6usize;
    let mut prev = (0.0_f64, 0.0_f64);
    for j in 1..=coils {
        let s = j as f64 / coils as f64;
        let x = if j == coils {
            0.0
        } else if j % 2 == 0 {
            0.06
        } else {
            -0.06
        };
        let z = s * max_h;
        shapes_land.push(Shape::Segment {
            x0: prev.0,
            z0: prev.1,
            x1: x,
            z1: z,
            width: 0.018,
            mat: Mat::Steel,
            alpha: 0.9,
        });
        prev = (x, z);
    }
    shapes_land.push(Shape::Disc {
        x: 0.0,
        z: z_low + 0.08,
        r: 0.08,
        mat: Mat::Blue,
        alpha: 0.30,
    });
    shapes_land.push(Shape::Disc {
        x: 0.0,
        z: max_h + 0.08,
        r: 0.08,
        mat: Mat::Blue,
        alpha: 0.95,
    });
    let img_land = cam_land
        .render(
            "landing_leg",
            "着地時のばね脚下の最大圧縮（薄い球は接地時）。等エネルギー白色光、線形 sRGB",
            &palette,
            &shapes_land,
        )
        .map_err(lab_err)?;

    let mut out = LabOutput {
        images: vec![img_proj, img_land],
        series,
        checks,
        ..LabOutput::default()
    };
    out.warnings.push(
        "脚のばね定数 1.5e4 N m^-1 と減衰 3.0e2 N s m^-1 は代表的な桁の想定値（未照合）"
            .to_string(),
    );
    Ok(out)
}

// ---------------------------------------------------------------------------
// PH-03-058: bounce with spin
// ---------------------------------------------------------------------------

fn bounce_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-03-058"];
    let friction_scale = p.get_f64("mech.friction.kinetic.scale")?;
    let restitution_scale = p.get_f64("mech.contact.restitution.scale")?;
    let gravity = p.get::<Acceleration>("env.planet.surface_gravity")?;
    let mu = BASE_KINETIC_FRICTION * friction_scale;
    let e = BASE_RESTITUTION * restitution_scale;
    let body = ImpactBody {
        mass: Mass::new(0.2),
        radius: Length::new(0.02),
        inertia_factor: SOLID_SPHERE_KAPPA,
        restitution: e,
        friction: mu,
    };
    let sliding_in = ImpactState {
        tangential_velocity: Velocity::new(4.0),
        normal_velocity: Velocity::new(-2.0),
        angular_velocity: AngularVelocity::new(0.0),
    };
    let sticking_in = ImpactState {
        tangential_velocity: Velocity::new(2.0),
        normal_velocity: Velocity::new(-2.0),
        angular_velocity: AngularVelocity::new(0.0),
    };
    let sliding = impact_solid_sphere(&body, sliding_in).map_err(lab_err)?;
    let sticking = impact_solid_sphere(&body, sticking_in).map_err(lab_err)?;

    let u_after_stick = sticking.post.tangential_velocity.value()
        - body.radius.value() * sticking.post.angular_velocity.value();
    let cone_ratio = sliding.tangential_impulse.value().abs() / sliding.normal_impulse.value();
    let vn_ratio = sliding.post.normal_velocity.value() / (-sliding_in.normal_velocity.value());

    let checks = vec![
        Check::relative(
            "angular momentum about contact point (sliding, after/before)",
            TERMS,
            (
                Evidence::Invariant,
                "impulses act at the contact point: L_c = m R v_x + I omega is conserved",
            ),
            sliding.angular_momentum_after.value(),
            sliding.angular_momentum_before.value(),
            1e-12,
        ),
        Check::relative(
            "angular momentum about contact point (sticking, after/before)",
            TERMS,
            (
                Evidence::Invariant,
                "impulses act at the contact point: L_c = m R v_x + I omega is conserved",
            ),
            sticking.angular_momentum_after.value(),
            sticking.angular_momentum_before.value(),
            1e-12,
        ),
        Check::relative(
            "sliding impulse ratio |J_t|/J_n",
            TERMS,
            (
                Evidence::Analytic,
                "Coulomb friction cone while sliding: |J_t| = mu J_n",
            ),
            cone_ratio,
            mu,
            1e-12,
        ),
        Check::relative(
            "normal restitution v_z'/|v_z|",
            TERMS,
            (Evidence::Analytic, "Newton restitution law: v_z' = e |v_z|"),
            vn_ratio,
            e,
            1e-12,
        ),
        Check::absolute(
            "sticking contact slip speed after impact (m s^-1)",
            TERMS,
            (
                Evidence::Analytic,
                "sticking branch: u' = v_x' - R omega' = 0",
            ),
            u_after_stick,
            0.0,
            1e-12,
        ),
    ];

    let seq_slide = simulate_bounce_sequence(sliding_in, &body, gravity, 5).map_err(lab_err)?;
    let seq_stick = simulate_bounce_sequence(sticking_in, &body, gravity, 5).map_err(lab_err)?;
    let series = vec![
        Series::new(
            "sliding_omega_per_bounce",
            "bounce",
            "angular velocity after impact (rad s^-1)",
            seq_slide
                .impacts
                .iter()
                .enumerate()
                .map(|(i, r)| ((i + 1) as f64, r.post.angular_velocity.value()))
                .collect(),
        ),
        Series::new(
            "sticking_omega_per_bounce",
            "bounce",
            "angular velocity after impact (rad s^-1)",
            seq_stick
                .impacts
                .iter()
                .enumerate()
                .map(|(i, r)| ((i + 1) as f64, r.post.angular_velocity.value()))
                .collect(),
        ),
        Series::new(
            "sliding_path",
            "x (m)",
            "z (m)",
            downsample(&seq_slide.points, 160)
                .iter()
                .map(|q| (q.x.value(), q.z.value()))
                .collect(),
        ),
    ];

    let palette = Palette::new();
    // Draw the first flight of the sliding case with a rotating marker.
    let first_n = (seq_slide.points.len()).min(32);
    let pts: Vec<_> = seq_slide.points[..first_n].to_vec();
    let xmax = pts.iter().map(|q| q.x.value()).fold(0.0_f64, f64::max);
    let zmax = pts.iter().map(|q| q.z.value()).fold(0.0_f64, f64::max);
    let r = body.radius.value();
    let cam = Camera2D::fit(-0.08, xmax + 0.12, -0.02, zmax + r + 0.04, 160, 96);
    let mut shapes = Vec::new();
    let omega = seq_slide.impacts[0].post.angular_velocity.value();
    let draw = downsample(&pts, 10);
    for (i, q) in draw.iter().enumerate() {
        let alpha = if i + 1 == draw.len() { 0.95 } else { 0.32 };
        shapes.push(Shape::Disc {
            x: q.x.value(),
            z: q.z.value() + r,
            r,
            mat: Mat::Red,
            alpha,
        });
        add_spoke(
            &mut shapes,
            q.x.value(),
            q.z.value() + r,
            r,
            omega * q.time.value(),
            Mat::Dark,
        );
    }
    let img = cam
        .render(
            "bounce_spin",
            "斜め衝突後に回転しながら跳ねる球（最初の跳ね返りの多重露光と回転の印）。等エネルギー白色光、線形 sRGB",
            &palette,
            &shapes,
        )
        .map_err(lab_err)?;

    Ok(LabOutput {
        images: vec![img],
        series,
        checks,
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-03-059: whip
// ---------------------------------------------------------------------------

fn whip_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-03-059"];
    let taper_scale = p.get_f64("mech.whip.taper_scale")?;
    let stiffness_scale = p.get_f64("mech.whip.stiffness_scale")?;
    let omega = 12.0_f64;
    let cfg = WhipConfig {
        length: Length::new(0.8),
        root_radius: Length::new(0.005),
        taper_fraction: Dimensionless::new(0.6 * taper_scale),
        density: Density::new(BASE_WHIP_DENSITY),
        youngs_modulus: Pressure::new(BASE_WHIP_YOUNGS_MODULUS * stiffness_scale),
        beads: 13,
        drive_amplitude: Dimensionless::new(0.35),
        drive_frequency: AngularFrequency::new(omega),
        drive_time: Time::new(core::f64::consts::TAU / omega),
        free_time: Time::new(0.25),
    };
    let res = simulate_whip(&cfg, 1).map_err(lab_err)?;
    let refined = simulate_whip(&cfg, 2).map_err(lab_err)?;
    let checks = vec![
        Check::absolute(
            "free-phase relative energy drift",
            TERMS,
            (
                Evidence::Invariant,
                "no damping and no drive after release: kinetic + axial + bending energy is constant",
            ),
            res.max_energy_drift_free,
            0.0,
            1e-6,
        ),
        Check::relative(
            "max tip speed, refinement factor 2 (m s^-1)",
            TERMS,
            (
                Evidence::Convergence,
                "velocity Verlet with time step halved (manufacturing refinement)",
            ),
            res.max_tip_speed.value(),
            refined.max_tip_speed.value(),
            1e-5,
        ),
    ];

    let pts = downsample(&res.samples, 240);
    let series = vec![
        Series::new(
            "tip_speed",
            "time (s)",
            "speed (m s^-1)",
            pts.iter()
                .map(|q| (q.time.value(), q.tip_speed.value()))
                .collect(),
        ),
        Series::new(
            "rigid_root_speed",
            "time (s)",
            "rigid driven tip speed (m s^-1)",
            pts.iter()
                .map(|q| (q.time.value(), q.rigid_root_speed.value()))
                .collect(),
        ),
    ];

    let palette = Palette::new();
    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    let mut zmin = f64::INFINITY;
    let mut zmax = f64::NEG_INFINITY;
    for snap in &res.snapshots {
        for &(x, z) in &snap.nodes {
            xmin = xmin.min(x.value());
            xmax = xmax.max(x.value());
            zmin = zmin.min(z.value());
            zmax = zmax.max(z.value());
        }
    }
    if !xmin.is_finite() {
        xmin = -0.1;
        xmax = 1.0;
        zmin = -0.1;
        zmax = 0.1;
    }
    let pad = 0.08_f64.max(0.1 * (xmax - xmin).max(zmax - zmin));
    let cam = Camera2D::fit(xmin - pad, xmax + pad, zmin - pad, zmax + pad, 160, 112);
    let mut shapes = Vec::new();
    let draw_snaps = downsample(&res.snapshots, 12);
    for (k, snap) in draw_snaps.iter().enumerate() {
        let alpha = if k + 1 == draw_snaps.len() {
            0.95
        } else {
            0.25
        };
        for pair in snap.nodes.windows(2) {
            shapes.push(Shape::Segment {
                x0: pair[0].0.value(),
                z0: pair[0].1.value(),
                x1: pair[1].0.value(),
                z1: pair[1].1.value(),
                width: 0.013,
                mat: Mat::Leather,
                alpha,
            });
        }
        if let Some(&(x, z)) = snap.nodes.last() {
            shapes.push(Shape::Disc {
                x: x.value(),
                z: z.value(),
                r: 0.028,
                mat: Mat::Red,
                alpha,
            });
        }
    }
    shapes.push(Shape::Disc {
        x: 0.0,
        z: 0.0,
        r: 0.03,
        mat: Mat::Dark,
        alpha: 0.95,
    });
    let img = cam
        .render(
            "whip_shapes",
            "根元を駆動した先細りのむちの形状（多重露光、先端は赤）。等エネルギー白色光、線形 sRGB",
            &palette,
            &shapes,
        )
        .map_err(lab_err)?;

    let mut out = LabOutput {
        images: vec![img],
        series,
        checks,
        ..LabOutput::default()
    };
    out.warnings.push(
        "鞭の材料値（E = 1.0e7 Pa, rho = 1200 kg m^-3, 根元半径 5 mm）と駆動は実験室の想定（未照合）"
            .to_string(),
    );
    Ok(out)
}

/// Labs of this module.
///
/// Terms: PH-03-023, PH-03-024, PH-03-027, PH-03-036, PH-03-051, PH-03-053, PH-03-054,
/// PH-03-056, PH-03-058, PH-03-059
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "mech.contact_hertz",
            title: "弾性球と平面の Hertz 接触",
            terms: &["PH-03-023"],
            params: &["mech.contact.stiffness.scale"],
            run: contact_lab,
        },
        Lab {
            id: "mech.friction_slide",
            title: "摩擦と平面上のすべり",
            terms: &["PH-03-024", "PH-03-056"],
            params: &[
                "mech.friction.static.scale",
                "mech.friction.kinetic.scale",
                "env.planet.surface_gravity",
            ],
            run: friction_lab,
        },
        Lab {
            id: "mech.rolling_resistance",
            title: "転がり抵抗で止まる球",
            terms: &["PH-03-027"],
            params: &[
                "mech.rolling.resistance.scale",
                "env.planet.surface_gravity",
            ],
            run: rolling_lab,
        },
        Lab {
            id: "mech.pendulum_stability",
            title: "振り子の安定・不安定平衡",
            terms: &["PH-03-036"],
            params: &["env.planet.surface_gravity"],
            run: stability_lab,
        },
        Lab {
            id: "mech.angular_momentum_spin",
            title: "慣性の変化と角運動量保存",
            terms: &["PH-03-051"],
            params: &["mech.body.inertia.scale", "mech.external_torque.scale"],
            run: inertia_lab,
        },
        Lab {
            id: "mech.tipping_box",
            title: "直方体の転倒",
            terms: &["PH-03-053"],
            params: &["mech.body.com_height_scale", "env.planet.surface_gravity"],
            run: tipping_lab,
        },
        Lab {
            id: "mech.jump_landing",
            title: "跳躍と着地のばね脚",
            terms: &["PH-03-054"],
            params: &[
                "mech.leg.stiffness_scale",
                "mech.leg.damping_scale",
                "env.planet.surface_gravity",
            ],
            run: jump_lab,
        },
        Lab {
            id: "mech.bounce_spin",
            title: "斜め衝突で回転が生じる球",
            terms: &["PH-03-058"],
            params: &[
                "mech.friction.kinetic.scale",
                "mech.contact.restitution.scale",
                "env.planet.surface_gravity",
            ],
            run: bounce_lab,
        },
        Lab {
            id: "mech.whip_taper",
            title: "先細りのむちの波と先端速度",
            terms: &["PH-03-059"],
            params: &["mech.whip.taper_scale", "mech.whip.stiffness_scale"],
            run: whip_lab,
        },
    ]
}
