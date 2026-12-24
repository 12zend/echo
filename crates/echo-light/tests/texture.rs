//! Images on meshes (T-0300): closed forms, and agreement of the integrators with each other.
//!
//! Terms: PH-08-002, PH-08-007, PH-08-051, PH-08-085

use std::sync::Arc;

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::spectral::{SampledWavelengths, Spectrum};
use echo_core::units::{Length, SpectralRadiance};
use echo_light::geometry::{Mesh, Ray, TriangleMesh};
use echo_light::integrator::polarized::trace_path_polarized;
use echo_light::integrator::texture::{Image, Mask, Placement, SpectralMap, Wrap};
use echo_light::integrator::{Material, PathConfig, Primitive, Scene, trace_path};

fn v(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

fn ramp(a: f64, b: f64) -> Spectrum {
    Spectrum::new(&[(Length::new(360e-9), a), (Length::new(830e-9), b)]).unwrap()
}

/// Unit square in `z = 0` facing `+z`, `uv = (x, 1 − y)`: the image upright.
type Uvs = Arc<Vec<[[f32; 2]; 3]>>;

fn square() -> (Arc<Mesh>, Uvs) {
    let p = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
    let t = vec![[0, 1, 2], [0, 2, 3]];
    let uv = |i: u32| [p[i as usize].0 as f32, 1.0 - p[i as usize].1 as f32];
    let uvs = t.iter().map(|t: &[u32; 3]| t.map(uv)).collect();
    let m = TriangleMesh::new(p.iter().map(|&(x, y)| v(x, y, 0.0)).collect(), t).unwrap();
    (Arc::new(Mesh::new(m)), Arc::new(uvs))
}

/// Four texels: red-like, green-like / blue-like (half), transparent white.
fn placement(uvs: Arc<Vec<[[f32; 2]; 3]>>) -> Placement {
    let texels = vec![
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 0.5, 1.0],
        [1.0, 1.0, 1.0, 0.0],
    ];
    Placement {
        image: Arc::new(Image::new(2, 2, texels).unwrap()),
        uvs,
        transform: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        wrap: [Wrap::Repeat; 2],
    }
}

fn basis() -> Arc<[Spectrum; 3]> {
    Arc::new([ramp(0.1, 0.6), ramp(0.2, 0.2), ramp(0.7, 0.2)])
}

fn primitive(material: Material) -> Primitive {
    let (mesh, _) = square();
    let mut p = Primitive::new(Mesh::new(mesh.mesh().clone()), material);
    p.shape = echo_light::integrator::PrimitiveShape::Mesh(mesh);
    p
}

/// Texel centres of the four quarters: `(x, y)` and the component values.
const CENTRES: [(f64, f64, [f64; 3]); 3] = [
    (0.25, 0.75, [1.0, 0.0, 0.0]),
    (0.75, 0.75, [0.0, 1.0, 0.0]),
    (0.25, 0.25, [0.0, 0.0, 0.5]),
];

/// Under a uniform sky of radiance 1 a flat Lambertian surface returns its reflectance, at every
/// wavelength, in the scalar and in the polarized tracer.
#[test]
fn reflectance_is_the_image_times_the_albedo() {
    let (_, uvs) = square();
    let map = SpectralMap {
        placement: placement(uvs),
        basis: basis(),
    };
    let mut scene = Scene::new(SpectralRadiance::new(1.0));
    scene.push(primitive(
        Material::lambertian(ramp(0.8, 0.8)).with_reflectance_map(map),
    ));
    let rng = Rng::new(1, 1);
    let waves = SampledWavelengths::<4>::sample_hero(0.3);
    let config = PathConfig {
        rr_start_depth: 99,
        ..PathConfig::default()
    };
    for (x, y, c) in CENTRES {
        // From the front and from behind.
        for z in [1.0, -1.0] {
            let ray = Ray::new(v(x + 0.3, y, z), v(-0.3, 0.0, -z));
            let l = trace_path(&scene, ray, &waves, &rng, 0, 0, &config);
            let p =
                trace_path_polarized(&scene, ray, &waves, &rng, 0, 0, &config, v(0.0, 1.0, 0.0));
            for (i, lambda) in waves.wavelengths().into_iter().enumerate() {
                let want: f64 = 0.8 * (0..3).map(|k| c[k] * basis()[k].eval(lambda)).sum::<f64>();
                assert!(
                    (l[i].value() - want).abs() < 1e-6,
                    "{} {want}",
                    l[i].value()
                );
                assert!((p[i].s[0] - want).abs() < 1e-6, "{} {want}", p[i].s[0]);
            }
        }
    }
}

#[test]
fn emission_is_scaled_by_the_image() {
    let (_, uvs) = square();
    let map = SpectralMap {
        placement: placement(uvs),
        basis: basis(),
    };
    let mut scene = Scene::new(SpectralRadiance::new(0.0));
    scene.push(primitive(
        Material::lambertian(ramp(0.0, 0.0))
            .with_emission(SpectralRadiance::new(3.0))
            .with_emission_map(map),
    ));
    let waves = SampledWavelengths::<4>::sample_hero(0.7);
    for (x, y, c) in CENTRES {
        let ray = Ray::new(v(x, y, 1.0), v(0.0, 0.0, -1.0));
        let l = trace_path(
            &scene,
            ray,
            &waves,
            &Rng::new(1, 1),
            0,
            0,
            &PathConfig::default(),
        );
        for (i, lambda) in waves.wavelengths().into_iter().enumerate() {
            let want: f64 = 3.0 * (0..3).map(|k| c[k] * basis()[k].eval(lambda)).sum::<f64>();
            assert!((l[i].value() - want).abs() < 1e-6);
        }
    }
}

/// The masked quarter is open: the ray sees what lies behind it.
#[test]
fn a_mask_removes_the_surface() {
    let (_, uvs) = square();
    let mask = Mask {
        placement: placement(uvs),
        channel: 3,
        min: 0.5,
        max: f64::INFINITY,
    };
    let mut scene = Scene::new(SpectralRadiance::new(1.0));
    scene.push(primitive(Material::lambertian(ramp(0.0, 0.0))).masked(mask));
    let hit = |x, y| {
        scene
            .intersect(&Ray::new(v(x, y, 1.0), v(0.0, 0.0, -1.0)))
            .is_some()
    };
    assert!(hit(0.25, 0.75) && hit(0.75, 0.75) && hit(0.25, 0.25));
    assert!(!hit(0.75, 0.25));
}

/// Scaling every texel, or the albedo, is the same thing: the light tracer and the path tracer treat
/// the image alike.
#[test]
fn light_tracer_sees_the_image() {
    use echo_light::integrator::light::{CameraConnector, LightConfig, Sensor, trace_light_sample};
    use echo_light::integrator::{SpectralSurface, SunDisk};
    use echo_optmat::dispersion::Glass;
    use echo_optmat::emission::{planck::PlanckConstants, sun::SunModel};
    use echo_params::{Overrides, Registry};

    struct Above;
    impl CameraConnector for Above {
        fn eye(&self, _: [f64; 2]) -> Vec3<f64> {
            v(3.0, 0.5, 2.0)
        }
        fn sensor(&self, _: Vec3<f64>, _: Vec3<f64>) -> Option<Sensor> {
            Some(Sensor {
                x: 0.0,
                y: 0.0,
                inv_jacobian: 1.0,
            })
        }
    }
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../params");
    let params = Registry::load_dir(&dir)
        .unwrap()
        .with_overrides(&Overrides::new())
        .unwrap();
    let sun = SunDisk::new(
        SunModel::from_params(&params).unwrap(),
        PlanckConstants::from_params(&params).unwrap(),
        v(0.0, 0.0, 1.0),
        0.005,
    );
    let sum = |scale: f32, albedo: f64| {
        let (_, uvs) = square();
        let mut placement = placement(uvs);
        placement.image = Arc::new(Image::new(1, 1, vec![[scale; 4]]).unwrap());
        let flat = Arc::new([ramp(0.3, 0.3), ramp(0.3, 0.3), ramp(0.4, 0.4)]);
        let mut scene = Scene::new(SpectralRadiance::new(0.0));
        scene.set_sun(sun.clone());
        scene.push(primitive(
            Material::lambertian(ramp(albedo, albedo)).with_reflectance_map(SpectralMap {
                placement,
                basis: flat,
            }),
        ));
        let glass = Glass::from_function("constant", [0.3, 0.9], |_| 1.5);
        scene.push(Primitive::new(
            echo_light::geometry::Shape::Sphere(echo_light::geometry::Sphere::new(
                v(0.5, 0.5, 0.4),
                0.2,
            )),
            Material::surface(SpectralSurface::dielectric(glass, 0.0).unwrap()),
        ));
        let config = LightConfig {
            center: v(0.5, 0.5, 0.4),
            radius: 0.2,
            max_depth: 32,
        };
        (0..4000)
            .filter_map(|i| trace_light_sample(&scene, &Above, &config, 5, i))
            .map(|s| s.deposit.iter().sum::<f64>())
            .sum::<f64>()
    };
    let (a, b) = (sum(0.25, 0.8), sum(1.0, 0.2));
    assert!(a > 0.0);
    assert!((a / b - 1.0).abs() < 1e-5, "{a} {b}");
}
