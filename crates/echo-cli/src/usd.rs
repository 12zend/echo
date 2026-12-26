//! `echo-cli export-usd` and `import-usd`: a scene file as an OpenUSD text layer and back.
//!
//! The layer carries the geometry, the camera and the Sun as prims that other tools can move, and
//! the whole scene file as the string `echoScene` of `customLayerData`. The import starts from
//! that string (or from a plain default scene) and takes the prims over it, so what USD cannot say
//! — the sensor, the sky, measured glasses, a cup of water — survives the round trip.
//!
//! Terms: PH-28-001, PH-28-004

use std::path::Path;

use echo_scene::usd::{Attribute, Layer, MeshPrim, Prim, Stage, Value};
use toml::{Table, Value as Toml};

use crate::config::SceneFile;
use crate::{CliError, err};

/// Entry of `customLayerData` that holds the scene file.
const SCENE_KEY: &str = "echoScene";

/// The scene used when the layer does not come from echo. The sensor values are test values, as
/// in `scenes/first_light.echo.toml`.
const DEFAULT_SCENE: &str = r#"
[meta]
title = "imported from OpenUSD"
[render]
width = 480
height = 320
spp = 64
seed = 1
[camera]
eye = [0.0, 1.5, 4.0]
target = [0.0, 0.5, 0.0]
up = [0.0, 1.0, 0.0]
model = "thin_lens"
focal_length_m = 0.05
f_number = 8.0
focus_distance_m = 4.0
sensor_width_m = 0.036
sensor_height_m = 0.024
[sun]
zenith_deg = 40.0
azimuth_deg = 60.0
[sky]
temperature_k = 10000.0
horizontal_ratio = 0.2
[ground]
albedo = 0.18
[sensor]
qe = 0.5
gain_e_per_dn = 1000.0
full_well_e = 6.5e7
read_noise_e_rms = 10.0
dark_rate_e_per_s = 0.0
black_level_dn = 64
adc_bits = 16
[exposure]
rule = "sunny16"
iso = 100.0
"#;

fn tuple(v: [f64; 3]) -> Value {
    Value::of_vec3(v)
}

fn moved(prim: Prim, at: [f64; 3]) -> Prim {
    ordered(
        prim.with("double3", "xformOp:translate", tuple(at)),
        "xformOp:translate",
    )
}

fn ordered(prim: Prim, op: &str) -> Prim {
    let order = Value::Array(vec![Value::Text(op.into())]);
    prim.with("uniform token[]", "xformOpOrder", order)
}

/// A frame with the axes `x`, `y`, `z` at `origin`, as a matrix operation.
fn framed(prim: Prim, axes: [[f64; 3]; 3], origin: [f64; 3]) -> Prim {
    let row = |v: [f64; 3], w: f64| {
        Value::Tuple(vec![
            Value::Number(v[0]),
            Value::Number(v[1]),
            Value::Number(v[2]),
            Value::Number(w),
        ])
    };
    let rows = vec![
        row(axes[0], 0.0),
        row(axes[1], 0.0),
        row(axes[2], 0.0),
        row(origin, 1.0),
    ];
    ordered(
        prim.with("matrix4d", "xformOp:transform", Value::Tuple(rows)),
        "xformOp:transform",
    )
}

fn grey(prim: Prim, albedo: f64) -> Prim {
    let color = Value::Array(vec![tuple([albedo; 3])]);
    prim.with("color3f[]", "primvars:displayColor", color).with(
        "custom double",
        "echo:albedo",
        Value::Number(albedo),
    )
}

fn tag(prim: Prim, name: &str, value: impl Into<String>) -> Prim {
    prim.with(
        "custom string",
        &format!("echo:{name}"),
        Value::Text(value.into()),
    )
}

fn index(prim: Prim, i: usize) -> Prim {
    prim.with("custom int", "echo:index", Value::Number(i as f64))
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn unit(v: [f64; 3]) -> [f64; 3] {
    let n = dot(v, v).sqrt();
    v.map(|x| x / n)
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|k| a[k] * b[k]).sum()
}

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|k| a[k] + b[k])
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|k| a[k] - b[k])
}

fn quad(name: String, o: [f64; 3], u: [f64; 3], v: [f64; 3]) -> Prim {
    let points = [o, add(o, u), add(add(o, u), v), add(o, v)];
    let ints = |v: &[f64]| Value::Array(v.iter().map(|&x| Value::Number(x)).collect());
    Prim::new("Mesh", &name)
        .with("int[]", "faceVertexCounts", ints(&[4.0]))
        .with("int[]", "faceVertexIndices", ints(&[0.0, 1.0, 2.0, 3.0]))
        .with(
            "point3f[]",
            "points",
            Value::Array(points.map(tuple).to_vec()),
        )
        .with(
            "uniform token",
            "subdivisionScheme",
            Value::Text("none".into()),
        )
        .with("uniform bool", "doubleSided", Value::Bool(true))
}

/// The scene file `text` as a layer.
pub fn export(text: &str) -> Result<Layer, CliError> {
    let scene: SceneFile = toml::from_str(text).map_err(err)?;
    let mut world = Prim::new("Xform", "World");

    let c = &scene.camera;
    let forward = unit(sub(c.target, c.eye));
    let right = unit(cross(forward, c.up));
    let up = cross(right, forward);
    // Metres per unit is 1, so tenths of a unit are 10 per metre.
    let mut camera = framed(
        Prim::new("Camera", "Camera"),
        [right, up, forward.map(|x| -x)],
        c.eye,
    )
    .with(
        "float",
        "horizontalAperture",
        Value::Number(10.0 * c.sensor_width_m),
    )
    .with(
        "float",
        "verticalAperture",
        Value::Number(10.0 * c.sensor_height_m),
    )
    .with("float", "focusDistance", Value::Number(c.focus_distance_m));
    if let Some(f) = c.focal_length_m {
        camera = camera.with("float", "focalLength", Value::Number(10.0 * f));
    }
    if let Some(n) = c.f_number {
        camera = camera.with("float", "fStop", Value::Number(n));
    }
    world.children.push(camera);

    if let Some(zenith) = scene.sun.zenith_deg.filter(|_| scene.sun.enabled) {
        let (sz, cz) = zenith.to_radians().sin_cos();
        let (sa, ca) = scene.sun.azimuth_deg.unwrap_or(0.0).to_radians().sin_cos();
        let z = [sz * ca, cz, sz * sa];
        let x = unit(cross([0.0, 0.0, 1.0], z));
        let sun = framed(
            Prim::new("DistantLight", "Sun"),
            [x, cross(z, x), z],
            [0.0; 3],
        );
        world
            .children
            .push(sun.with("float", "inputs:angle", Value::Number(0.533)));
    }

    for (i, s) in scene.spheres.iter().enumerate() {
        let prim = moved(Prim::new("Sphere", &format!("Sphere_{i}")), s.center).with(
            "double",
            "radius",
            Value::Number(s.radius_m),
        );
        let prim = index(tag(prim, "material", &s.material), i);
        world.children.push(match s.albedo {
            Some(a) => grey(prim, a),
            None => prim,
        });
    }
    for (i, b) in scene.boxes.iter().enumerate() {
        let size = sub(b.max, b.min);
        let mid = add(b.min, size.map(|x| 0.5 * x));
        let axes = std::array::from_fn(|k| {
            let mut a = [0.0; 3];
            a[k] = size[k];
            a
        });
        let prim = framed(Prim::new("Cube", &format!("Box_{i}")), axes, mid);
        world.children.push(grey(
            prim.with("double", "size", Value::Number(1.0)),
            b.albedo,
        ));
    }
    for (i, q) in scene.quads.iter().enumerate() {
        let prim = quad(format!("Quad_{i}"), q.origin, q.edge_u, q.edge_v);
        world.children.push(grey(prim, q.albedo));
    }
    for (i, w) in scene.windows.iter().enumerate() {
        let prim = quad(format!("Window_{i}"), w.origin, w.edge_u, w.edge_v);
        let prim = tag(prim, "kind", "window");
        world.children.push(prim.with(
            "float[]",
            "primvars:displayOpacity",
            Value::Array(vec![Value::Number(0.2)]),
        ));
    }
    for (i, cup) in scene.cups.iter().enumerate() {
        let shape = Prim::new("Cylinder", "Shape")
            .with("double", "radius", Value::Number(cup.outer_radius_m))
            .with("double", "height", Value::Number(cup.height_m))
            .with("uniform token", "axis", Value::Text("Y".into()));
        let mut prim = moved(Prim::new("Xform", &format!("Cup_{i}")), cup.base);
        prim = index(tag(prim, "kind", "cup"), i);
        prim.children
            .push(moved(shape, [0.0, 0.5 * cup.height_m, 0.0]));
        world.children.push(prim);
    }

    let mut layer = Layer::default();
    for (k, v) in [
        ("defaultPrim", Value::Text("World".into())),
        ("metersPerUnit", Value::Number(1.0)),
        ("upAxis", Value::Text("Y".into())),
        ("doc", Value::Text(scene.meta.title.clone())),
        (
            "customLayerData",
            Value::Dictionary(vec![(
                "string".into(),
                SCENE_KEY.into(),
                Value::Text(text.into()),
            )]),
        ),
    ] {
        layer.metadata.insert(k.into(), v);
    }
    layer.prims.push(world);
    Ok(layer)
}

/// The scene file described by `layer`, and notes on what was assumed or left out.
pub fn import(layer: &Layer) -> Result<(String, Vec<String>), CliError> {
    let stage = Stage::from_layer(layer).map_err(err)?;
    let mut notes = stage.ignored.clone();
    let own = match layer.metadata.get("customLayerData") {
        Some(Value::Dictionary(entries)) => entries
            .iter()
            .find(|e| e.1 == SCENE_KEY)
            .and_then(|e| e.2.text()),
        _ => None,
    };
    if own.is_none() {
        notes.push("echo の設定がない。センサー、空、地面、露出は既定のテスト値にした".into());
    }
    let mut scene: Table = own.unwrap_or(DEFAULT_SCENE).parse().map_err(err)?;

    if let Some(c) = stage.cameras.first() {
        let base = section(&mut scene, "camera")?;
        let focus = c.focus_distance.unwrap_or_else(|| {
            notes.push(format!("{}: 焦点距離の指定がない。1 m にした", c.path));
            1.0
        });
        base.insert("eye".into(), array(c.eye));
        base.insert(
            "target".into(),
            array(add(c.eye, c.forward.map(|x| x * focus))),
        );
        base.insert("up".into(), array(c.up));
        base.insert("focus_distance_m".into(), Toml::Float(focus));
        base.insert("sensor_width_m".into(), Toml::Float(c.aperture[0]));
        base.insert("sensor_height_m".into(), Toml::Float(c.aperture[1]));
        if base.get("model").and_then(Toml::as_str) == Some("thin_lens") {
            base.insert("focal_length_m".into(), Toml::Float(c.focal_length));
            let n = c.f_number.unwrap_or_else(|| {
                notes.push(format!(
                    "{}: 絞りの指定がない（ピンホール）。F/16 にした",
                    c.path
                ));
                16.0
            });
            base.insert("f_number".into(), Toml::Float(n));
        }
        if stage.cameras.len() > 1 {
            notes.push(format!("カメラは最初の {} だけを使う", c.path));
        }
        // Square pixels: the picture height follows the sensor.
        let render = section(&mut scene, "render")?;
        if let Some(w) = render.get("width").and_then(Toml::as_integer) {
            let h = (w as f64 * c.aperture[1] / c.aperture[0]).round().max(1.0);
            render.insert("height".into(), Toml::Integer(h as i64));
        }
    }
    if !scene.contains_key("place_time") {
        if let Some(l) = stage.distant_lights.first() {
            let zenith = l.toward[1].clamp(-1.0, 1.0).acos().to_degrees();
            if zenith < 90.0 {
                let sun = section(&mut scene, "sun")?;
                sun.insert("zenith_deg".into(), Toml::Float(zenith.max(1e-6)));
                let azimuth = l.toward[2].atan2(l.toward[0]).to_degrees();
                sun.insert("azimuth_deg".into(), Toml::Float(azimuth));
            } else {
                notes.push(format!("{}: 地平線より下の太陽は使わない", l.path));
            }
        }
    }

    // Materials without a tag: the diffuse colour becomes a spectrally flat albedo.
    let albedo = |echo: Option<f64>, path: &str, own: Option<[f64; 3]>, bound: Option<&str>| {
        if let Some(a) = echo {
            return (a, None);
        }
        let material = bound.and_then(|b| stage.materials.iter().find(|m| m.path == b));
        let color = material.map(|m| m.diffuse).or(own).unwrap_or([0.18; 3]);
        let a = 0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2];
        let note =
            format!("{path}: 色を輝度の等しい灰色 {a:.3} にした（分光反射率に色の情報がない）");
        (a.clamp(0.0, 1.0), Some(note))
    };
    let tagged = |echo: &std::collections::BTreeMap<String, Value>| {
        echo.get("albedo").and_then(Value::number)
    };

    let old = |scene: &Table, key: &str| -> Vec<Table> {
        let items = scene.get(key).and_then(Toml::as_array);
        items
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_table().cloned())
            .collect()
    };
    let before = old(&scene, "sphere");
    let mut spheres = Vec::new();
    for s in &stage.spheres {
        let i = s.echo.get("index").and_then(Value::number);
        let mut t = match i.and_then(|i| before.get(i as usize)) {
            Some(t) => t.clone(),
            None => {
                let (a, note) = albedo(
                    tagged(&s.echo),
                    &s.path,
                    s.display_color,
                    s.material.as_deref(),
                );
                notes.extend(note);
                let mut t = Table::new();
                t.insert("material".into(), Toml::String("lambert".into()));
                t.insert("albedo".into(), Toml::Float(a));
                t
            }
        };
        t.insert("center".into(), array(s.center));
        t.insert("radius_m".into(), Toml::Float(s.radius));
        spheres.push(Toml::Table(t));
    }
    let mut boxes = Vec::new();
    let mut quads = Vec::new();
    let mut windows = Vec::new();
    for c in &stage.cubes {
        let (a, note) = albedo(
            tagged(&c.echo),
            &c.path,
            c.display_color,
            c.material.as_deref(),
        );
        notes.extend(note);
        let far = c.edges.iter().fold(c.origin, |p, e| add(p, *e));
        let straight = c
            .edges
            .iter()
            .all(|e| e.iter().filter(|x| x.abs() > 1e-9).count() == 1);
        if straight {
            let mut t = Table::new();
            let low = std::array::from_fn(|k| c.origin[k].min(far[k]));
            let high = std::array::from_fn(|k| c.origin[k].max(far[k]));
            t.insert("min".into(), array(low));
            t.insert("max".into(), array(high));
            t.insert("albedo".into(), Toml::Float(a));
            boxes.push(Toml::Table(t));
            continue;
        }
        // A turned cube is six parallelograms.
        for k in 0..3 {
            let (u, v) = (c.edges[(k + 1) % 3], c.edges[(k + 2) % 3]);
            for o in [c.origin, add(c.origin, c.edges[k])] {
                quads.push(quad_table(o, u, v, Some(a)));
            }
        }
    }
    for m in &stage.meshes {
        let window = m.echo.get("kind").and_then(Value::text) == Some("window");
        let (a, note) = if window {
            (0.0, None)
        } else {
            albedo(
                tagged(&m.echo),
                &m.path,
                m.display_color,
                m.material.as_deref(),
            )
        };
        let faces: Vec<_> = m.faces.iter().filter_map(|f| parallelogram(m, f)).collect();
        if faces.len() < m.faces.len() {
            notes.push(format!(
                "{}: 平行四辺形でない面 {} 枚は使わない（一般のメッシュは echo-studio で開く）",
                m.path,
                m.faces.len() - faces.len()
            ));
        }
        if !faces.is_empty() {
            notes.extend(note);
        }
        for (o, u, v) in faces {
            if window {
                windows.push(quad_table(o, u, v, None));
            } else {
                quads.push(quad_table(o, u, v, Some(a)));
            }
        }
    }
    let before = old(&scene, "cup");
    let mut cups = Vec::new();
    for t in &stage.tagged {
        let i = t.echo.get("index").and_then(Value::number);
        if t.echo.get("kind").and_then(Value::text) == Some("cup") {
            if let Some(cup) = i.and_then(|i| before.get(i as usize)) {
                let mut cup = cup.clone();
                cup.insert("base".into(), array(t.origin));
                cups.push(Toml::Table(cup));
                continue;
            }
        }
        notes.push(format!("{}: 分からない echo の物体", t.path));
    }
    for (key, items) in [
        ("sphere", spheres),
        ("box", boxes),
        ("quad", quads),
        ("window", windows),
        ("cup", cups),
    ] {
        scene.remove(key);
        if !items.is_empty() {
            scene.insert(key.into(), Toml::Array(items));
        }
    }
    let text = toml::to_string(&scene).map_err(err)?;
    toml::from_str::<SceneFile>(&text).map_err(err)?;
    Ok((text, notes))
}

fn quad_table(o: [f64; 3], u: [f64; 3], v: [f64; 3], albedo: Option<f64>) -> Toml {
    let mut t = Table::new();
    t.insert("origin".into(), array(o));
    t.insert("edge_u".into(), array(u));
    t.insert("edge_v".into(), array(v));
    if let Some(a) = albedo {
        t.insert("albedo".into(), Toml::Float(a));
    }
    Toml::Table(t)
}

/// Corner and edges of a face with four corners, when it is a parallelogram.
fn parallelogram(m: &MeshPrim, f: &[u32]) -> Option<([f64; 3], [f64; 3], [f64; 3])> {
    let [a, b, c, d] = <[u32; 4]>::try_from(f).ok()?.map(|i| m.points[i as usize]);
    let (u, v) = (sub(b, a), sub(d, a));
    let gap = sub(c, add(add(a, u), v));
    let size = dot(u, u) + dot(v, v);
    (dot(gap, gap) <= 1e-10 * size && size > 0.0).then_some((a, u, v))
}

fn section<'a>(scene: &'a mut Table, key: &str) -> Result<&'a mut Table, CliError> {
    scene
        .entry(key)
        .or_insert_with(|| Toml::Table(Table::new()))
        .as_table_mut()
        .ok_or_else(|| CliError(format!("[{key}] must be a table")))
}

fn array(v: [f64; 3]) -> Toml {
    Toml::Array(v.map(Toml::Float).to_vec())
}

/// Time (s), eye, target and up hint of a camera.
pub type CameraSample = (f64, [f64; 3], [f64; 3], [f64; 3]);

/// Adds the camera path of a shot to the layer: time samples of the eye and the target, in
/// seconds, for tools that follow the camera.
///
/// Terms: PH-28-001
pub fn animate_camera(layer: &mut Layer, samples: &[CameraSample]) {
    let Some(camera) = layer
        .prims
        .iter_mut()
        .flat_map(|p| &mut p.children)
        .find(|p| p.kind == "Camera")
    else {
        return;
    };
    let value = |eye, target, up| {
        let forward = unit(sub(target, eye));
        let right = unit(cross(forward, up));
        let axes = [right, cross(right, forward), forward.map(|x| -x)];
        framed(Prim::new("Camera", ""), axes, eye)
            .value("xformOp:transform")
            .cloned()
            .unwrap_or(Value::Blocked)
    };
    let samples = samples
        .iter()
        .map(|&(t, eye, target, up)| (t, value(eye, target, up)))
        .collect();
    camera.attributes.insert(
        "xformOp:transform".into(),
        Attribute {
            kind: "matrix4d".into(),
            value: None,
            samples,
        },
    );
    layer
        .metadata
        .insert("timeCodesPerSecond".into(), Value::Number(1.0));
}

/// Makes the relative file names of a scene absolute, so that the text can be written elsewhere.
pub fn anchor_paths(text: &str, base: &Path) -> Result<String, CliError> {
    fn walk(v: &mut Toml, base: &Path) {
        match v {
            Toml::Table(t) => {
                for (k, v) in t.iter_mut() {
                    match v {
                        Toml::String(s) if k.ends_with("_file") => {
                            let joined = base.join(s.as_str());
                            let path = joined.canonicalize().unwrap_or(joined);
                            *s = path.display().to_string();
                        }
                        v => walk(v, base),
                    }
                }
            }
            Toml::Array(a) => a.iter_mut().for_each(|v| walk(v, base)),
            _ => {}
        }
    }
    let mut table = Toml::Table(text.parse().map_err(err)?);
    walk(&mut table, base);
    toml::to_string(&table).map_err(err)
}
