//! Caustic split in a room with a window, where objects lie outside the bounding sphere of the
//! light tracer (T-0071, item 1).
//!
//! The bounding sphere of the light tracer is the sphere around the glass only, so the ceiling of
//! the room lies on the Sun side of the emission disk. Emission points whose Sun ray is blocked by
//! the ceiling must be dropped, as the path tracer's escape of the same class is blocked. Without
//! the check the light tracer would add the caustic of those points and the split would be biased.
//!
//! Test: the image of the unidirectional path tracer and the image of the split (path tracer
//! discarding `E D S⁺ L`, plus the light tracer) agree region by region within 5σ.
//!
//! Terms: PH-08-051, PH-08-085, PH-08-087, PH-08-001

use std::path::Path;

use echo_core::math::Vec3;
use echo_core::spectral::Spectrum;
use echo_core::units::{Length, SpectralRadiance};
use echo_light::geometry::{Mesh, Plane, Shape, Sphere, TriangleMesh};
use echo_light::integrator::light::{CameraConnector, LightConfig, Sensor, render_light};
use echo_light::integrator::{
    Camera, Material, PathConfig, Portal, Primitive, Scene, SpectralSurface, SunDisk, render,
};
use echo_optmat::dispersion::Glass;
use echo_optmat::emission::planck::PlanckConstants;
use echo_optmat::emission::sun::SunModel;

const SIGMA_LIMIT: f64 = 5.0;

fn params() -> &'static echo_params::ParamSet {
    static PARAMS: std::sync::OnceLock<echo_params::ParamSet> = std::sync::OnceLock::new();
    PARAMS.get_or_init(|| {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../params");
        echo_params::Registry::load_dir(dir)
            .expect("load params")
            .with_overrides(&echo_params::Overrides::new())
            .expect("default param set")
    })
}

fn constants() -> PlanckConstants {
    static C: std::sync::OnceLock<PlanckConstants> = std::sync::OnceLock::new();
    *C.get_or_init(|| PlanckConstants::from_params(params()).expect("planck constants"))
}

fn sun_model() -> SunModel {
    static S: std::sync::OnceLock<SunModel> = std::sync::OnceLock::new();
    *S.get_or_init(|| SunModel::from_params(params()).expect("sun model"))
}

fn v(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

fn flat(value: f64) -> Spectrum {
    let pts: Vec<(Length, f64)> = [360.0, 830.0]
        .iter()
        .map(|&nm| (Length::new(nm * 1e-9), value))
        .collect();
    Spectrum::new(&pts).expect("flat spectrum")
}

/// Constant-index glass `n = 1.5` (no dispersion).
fn constant_glass(n: f64) -> Glass {
    let b1 = n * n - 1.0;
    let text = format!(
        "name = \"const\"\n[sellmeier]\nB = [{b1}, 0.0, 0.0]\nC_um2 = [0.0, 0.0, 0.0]\nvalid_range_um = [0.3, 2.0]\n"
    );
    Glass::from_toml_str(&text).expect("constant glass")
}

/// Pinhole with the conventions of [`Camera::look_at`], as a connector for the light tracer.
struct Pinhole {
    eye: Vec3<f64>,
    forward: Vec3<f64>,
    right: Vec3<f64>,
    up: Vec3<f64>,
    tan_half: f64,
    aspect: f64,
    width: f64,
    height: f64,
}

impl Pinhole {
    fn new(eye: Vec3<f64>, target: Vec3<f64>, vfov: f64, (w, h): (usize, usize)) -> Self {
        let forward = (target - eye).normalized();
        let right = forward.cross(v(0.0, 1.0, 0.0)).normalized();
        let up = right.cross(forward);
        Self {
            eye,
            forward,
            right,
            up,
            tan_half: (0.5 * vfov).tan(),
            aspect: w as f64 / h as f64,
            width: w as f64,
            height: h as f64,
        }
    }
}

impl CameraConnector for Pinhole {
    fn eye(&self, _u: [f64; 2]) -> Vec3<f64> {
        self.eye
    }

    fn sensor(&self, eye: Vec3<f64>, point: Vec3<f64>) -> Option<Sensor> {
        let w = point - eye;
        let depth = w.dot(self.forward);
        if depth <= 0.0 {
            return None;
        }
        let q = w * (1.0 / depth) - self.forward;
        let s = q.dot(self.right);
        let t = q.dot(self.up);
        let x = (s / (self.tan_half * self.aspect) + 1.0) * self.width / 2.0;
        let y = (1.0 - t / self.tan_half) * self.height / 2.0;
        let norm_sq = 1.0 + s * s + t * t;
        let plane_area =
            4.0 * self.tan_half * self.tan_half * self.aspect / (self.width * self.height);
        Some(Sensor {
            x,
            y,
            inv_jacobian: norm_sq.powf(1.5) / plane_area,
        })
    }
}

/// Room half-width, ceiling height and window half-width, in metres.
const W: f64 = 1.5;
const H: f64 = 2.0;
const HALF: f64 = 0.5;

/// Black walls and ceiling around the window, as triangle meshes (the window is a hole).
fn room_mesh() -> TriangleMesh {
    let quads = [
        // Ceiling around the window.
        [v(-W, H, HALF), v(W, H, HALF), v(W, H, W), v(-W, H, W)],
        [v(-W, H, -W), v(W, H, -W), v(W, H, -HALF), v(-W, H, -HALF)],
        [
            v(-W, H, -HALF),
            v(-HALF, H, -HALF),
            v(-HALF, H, HALF),
            v(-W, H, HALF),
        ],
        [
            v(HALF, H, -HALF),
            v(W, H, -HALF),
            v(W, H, HALF),
            v(HALF, H, HALF),
        ],
        // Walls from the floor up to the ceiling.
        [v(W, 0.0, -W), v(W, 0.0, W), v(W, H, W), v(W, H, -W)],
        [v(-W, 0.0, -W), v(-W, 0.0, W), v(-W, H, W), v(-W, H, -W)],
        [v(-W, 0.0, W), v(W, 0.0, W), v(W, H, W), v(-W, H, W)],
        [v(-W, 0.0, -W), v(W, 0.0, -W), v(W, H, -W), v(-W, H, -W)],
    ];
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for quad in quads {
        let base = vertices.len() as u32;
        vertices.extend_from_slice(&quad);
        triangles.push([base, base + 1, base + 2]);
        triangles.push([base, base + 2, base + 3]);
    }
    TriangleMesh::new(vertices, triangles).expect("room mesh")
}

/// The room: black walls and ceiling with a window, a Lambertian floor, and a glass sphere on it.
fn room_scene(alpha: f64, sun_dir: Vec3<f64>) -> Scene {
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.push(Primitive::new(
        Mesh::new(room_mesh()),
        Material::lambertian(flat(0.0)),
    ));
    scene.push(Primitive::new(
        Shape::Plane(Plane::new(v(0.0, 0.0, 0.0), v(0.0, 1.0, 0.0))),
        Material::lambertian(flat(0.5)),
    ));
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(v(0.0, 0.25, 0.0), 0.25)),
        Material::surface(SpectralSurface::dielectric(constant_glass(1.5), 0.0).expect("range")),
    ));
    scene.add_portal(Portal::new(
        v(-HALF, H, -HALF),
        v(2.0 * HALF, 0.0, 0.0),
        v(0.0, 0.0, 2.0 * HALF),
    ));
    scene.set_sun(SunDisk::new(sun_model(), constants(), sun_dir, alpha));
    scene
}

/// Bounding sphere of the light tracer: around the glass only, so the ceiling lies outside it.
fn light_config() -> LightConfig {
    LightConfig {
        center: v(0.0, 0.25, 0.0),
        radius: 0.3,
        max_depth: 64,
    }
}

/// Mean over the channels of a pixel.
fn pixel_mean(p: &[SpectralRadiance; 4]) -> f64 {
    p.iter().map(|l| l.value()).sum::<f64>() / 4.0
}

/// Mean and standard error over seeds.
fn mean_and_error(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

/// Mean over the pixels of block (`bx`, `by`) of an `n x n` grid laid over a `w x h` image.
fn block_mean(img: &[f64], (w, h): (usize, usize), n: usize, bx: usize, by: usize) -> f64 {
    let (x0, x1) = (bx * w / n, (bx + 1) * w / n);
    let (y0, y1) = (by * h / n, (by + 1) * h / n);
    let mut sum = 0.0;
    let mut count = 0.0;
    for y in y0..y1 {
        for x in x0..x1 {
            sum += img[y * w + x];
            count += 1.0;
        }
    }
    sum / count
}

/// The unidirectional image and the split image agree block by block within 5σ, and the light
/// tracer contributes a visible share of some block.
///
/// Terms: PH-08-051, PH-08-087
#[test]
fn split_matches_unidirectional_in_a_room_with_a_window() {
    const GRID: usize = 4;
    const SEEDS: u64 = 8;
    let alpha = 0.2;
    let sun_dir = v(0.35, 1.0, 0.2).normalized();
    let size = (24, 24);
    let spp = 1024;
    let scene = room_scene(alpha, sun_dir);
    let target = v(-0.3, 0.1, -0.2);
    let eye = v(0.9, 1.6, 1.2);
    let camera = Camera::look_at(eye, target, v(0.0, 1.0, 0.0), 0.8);
    let connector = Pinhole::new(eye, target, 0.8, size);

    let uni_cfg = PathConfig::default();
    let split_cfg = PathConfig {
        light_split: true,
        ..PathConfig::default()
    };

    let blocks = GRID * GRID;
    let mut uni = vec![Vec::new(); blocks];
    let mut split = vec![Vec::new(); blocks];
    let mut light_only = vec![Vec::new(); blocks];
    for seed in 0..SEEDS {
        let u = render(&scene, &camera, size, spp, 300 + seed, 4, &uni_cfg);
        let p = render(&scene, &camera, size, spp, 300 + seed, 4, &split_cfg);
        let l = render_light(
            &scene,
            &connector,
            size,
            spp * size.0 as u32 * size.1 as u32,
            400 + seed,
            &light_config(),
        );
        let u_img: Vec<f64> = u.iter().map(pixel_mean).collect();
        let s_img: Vec<f64> = p
            .iter()
            .zip(&l)
            .map(|(a, b)| pixel_mean(a) + pixel_mean(b))
            .collect();
        let l_img: Vec<f64> = l.iter().map(pixel_mean).collect();
        for b in 0..blocks {
            let (bx, by) = (b % GRID, b / GRID);
            uni[b].push(block_mean(&u_img, size, GRID, bx, by));
            split[b].push(block_mean(&s_img, size, GRID, bx, by));
            light_only[b].push(block_mean(&l_img, size, GRID, bx, by));
        }
    }

    let mut max_share = 0.0_f64;
    for b in 0..blocks {
        let (mu, eu) = mean_and_error(&uni[b]);
        let (ms, es) = mean_and_error(&split[b]);
        let (ml, _) = mean_and_error(&light_only[b]);
        let sigma = (eu * eu + es * es).sqrt();
        max_share = max_share.max(ml / mu);
        eprintln!(
            "block {b:2}: unidirectional {mu:.5e} ± {eu:.1e} (rel {:.2e}), split {ms:.5e} ± {es:.1e}, \
             |diff|/σ = {:.2}, light share {:.4}",
            eu / mu,
            (mu - ms).abs() / sigma,
            ml / mu
        );
        assert!(
            (mu - ms).abs() <= SIGMA_LIMIT * sigma,
            "block {b}: |{mu} - {ms}| exceeds {SIGMA_LIMIT} σ = {}",
            SIGMA_LIMIT * sigma
        );
    }
    eprintln!("largest light-tracer share of a block: {max_share:.4}");
    assert!(
        max_share > 0.005,
        "light tracer share {max_share} is too small for the test to be sensitive"
    );
}

/// A pane of glass between the Sun and the emission disk would lose its light in both halves of
/// the split, so it is refused.
#[test]
#[should_panic(expected = "specular object lies on the Sun side")]
fn specular_object_on_the_sun_side_is_refused() {
    use echo_light::geometry::{Annulus, Shape, Sphere};
    use echo_light::integrator::light::{CameraConnector, LightConfig, Sensor, render_light};
    struct Eye;
    impl CameraConnector for Eye {
        fn eye(&self, _: [f64; 2]) -> Vec3<f64> {
            Vec3::new(0.0, 0.0, 9.0)
        }
        fn sensor(&self, _: Vec3<f64>, _: Vec3<f64>) -> Option<Sensor> {
            None
        }
    }
    let glass = || {
        let text = "name = \"n\"\n[sellmeier]\nB = [1.25, 0.0, 0.0]\nC_um2 = [0.0, 0.0, 0.0]\nvalid_range_um = [0.3, 2.0]\n";
        let glass = echo_optmat::dispersion::Glass::from_toml_str(text).expect("glass");
        Material::surface(SpectralSurface::dielectric(glass, 0.0).expect("range"))
    };
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    let (up, zero) = (Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 0.0, 0.0));
    scene.push(Primitive::new(
        Shape::Sphere(Sphere::new(zero, 1.0)),
        glass(),
    ));
    scene.push(Primitive::new(
        Shape::Annulus(Annulus::new(up * 5.0, up, 0.0, 10.0)),
        glass(),
    ));
    scene.set_sun(SunDisk::new(sun_model(), constants(), up, 0.005));
    let config = LightConfig {
        center: zero,
        radius: 1.0,
        max_depth: 8,
    };
    render_light(&scene, &Eye, (2, 2), 16, 1, &config);
}
