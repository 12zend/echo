//! A scene goes to OpenUSD and back without a change, and edits made there arrive.
//!
//! Terms: PH-28-001, PH-28-004

use std::path::PathBuf;

use echo_cli::config::SceneFile;
use echo_cli::usd;
use echo_scene::usd::{Layer, Value};

fn scene(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../scenes")
        .join(name);
    std::fs::read_to_string(path).unwrap()
}

/// Numbers may move in the last digits, through sines and square roots.
fn close(a: &toml::Value, b: &toml::Value, at: &str) {
    use toml::Value as V;
    match (a, b) {
        (V::Table(a), V::Table(b)) => {
            let keys: std::collections::BTreeSet<_> = a.keys().chain(b.keys()).collect();
            for k in keys {
                let (Some(x), Some(y)) = (a.get(k), b.get(k)) else {
                    panic!("{at}.{k} is only on one side");
                };
                close(x, y, &format!("{at}.{k}"));
            }
        }
        (V::Array(a), V::Array(b)) => {
            assert_eq!(a.len(), b.len(), "{at}");
            for (i, (x, y)) in a.iter().zip(b).enumerate() {
                close(x, y, &format!("{at}[{i}]"));
            }
        }
        (V::Float(x), V::Float(y)) => assert!((x - y).abs() < 1e-9, "{at}: {x} vs {y}"),
        (a, b) => assert_eq!(a, b, "{at}"),
    }
}

#[test]
fn scenes_survive_the_round_trip() {
    for name in [
        "first_light",
        "lens",
        "d1_window_glass",
        "options_demo",
        "caustic",
    ] {
        let text = scene(&format!("{name}.echo.toml"));
        let layer = Layer::parse(&usd::export(&text).unwrap().to_usda()).unwrap();
        let (back, notes) = usd::import(&layer).unwrap();
        let mut a: toml::Table = text.parse().unwrap();
        let mut b: toml::Table = back.parse().unwrap();
        // The target is only a direction, and the up vector is made perpendicular to it.
        for t in [&mut a, &mut b] {
            let c = t["camera"].as_table_mut().unwrap();
            c.remove("target");
            c.remove("up");
        }
        close(&toml::Value::Table(a), &toml::Value::Table(b), name);
        assert!(
            notes.iter().all(|n| n.contains("明るさと色は読まない")),
            "{notes:?}"
        );
        let (x, y): (SceneFile, SceneFile) = (
            toml::from_str(&text).unwrap(),
            toml::from_str(&back).unwrap(),
        );
        let look = |s: &SceneFile| {
            let d: [f64; 3] = std::array::from_fn(|k| s.camera.target[k] - s.camera.eye[k]);
            let n = d.iter().map(|v| v * v).sum::<f64>().sqrt();
            d.map(|v| v / n)
        };
        for k in 0..3 {
            assert!((look(&x)[k] - look(&y)[k]).abs() < 1e-9);
        }
    }
}

#[test]
fn an_edit_in_another_tool_arrives() {
    let mut layer = usd::export(&scene("first_light.echo.toml")).unwrap();
    let ball = layer.prims[0]
        .children
        .iter_mut()
        .find(|p| p.kind == "Sphere")
        .unwrap();
    ball.attributes.get_mut("xformOp:translate").unwrap().value =
        Some(Value::of_vec3([0.1, 0.05, -0.2]));
    let (back, _) = usd::import(&layer).unwrap();
    let scene: SceneFile = toml::from_str(&back).unwrap();
    assert_eq!(scene.spheres[0].center, [0.1, 0.05, -0.2]);
    assert_eq!(scene.spheres[0].material, "n-bk7");
}

#[test]
fn a_foreign_file_gets_the_default_setup_and_says_so() {
    let layer = Layer::parse(
        "#usda 1.0\n(metersPerUnit = 1)\ndef Cube \"C\" {\nfloat3 xformOp:rotateXYZ = (0, 45, 0)\n\
         uniform token[] xformOpOrder = [\"xformOp:rotateXYZ\"]\n\
         color3f[] primvars:displayColor = [(1, 0, 0)]\n}\n",
    )
    .unwrap();
    let (back, notes) = usd::import(&layer).unwrap();
    let scene: SceneFile = toml::from_str(&back).unwrap();
    assert_eq!(scene.quads.len(), 6);
    assert!((scene.quads[0].albedo - 0.2126).abs() < 1e-12);
    assert!(notes.iter().any(|n| n.contains("既定のテスト値")));
    assert!(notes.iter().any(|n| n.contains("灰色")));
}
