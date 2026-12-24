//! What echo can use of a layer, in metres with `y` up.

use std::collections::BTreeMap;

use super::UsdError;
use super::layer::{Layer, Prim, Value};

/// Row-vector affine matrix, as in USD: `p' = p M`.
type Matrix = [[f64; 4]; 4];

const IDENTITY: Matrix = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn mul(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..4).map(|k| a[i][k] * b[k][j]).sum()))
}

fn point(m: &Matrix, p: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|j| p[0] * m[0][j] + p[1] * m[1][j] + p[2] * m[2][j] + m[3][j])
}

fn direction(m: &Matrix, d: [f64; 3]) -> [f64; 3] {
    let v: [f64; 3] = std::array::from_fn(|j| d[0] * m[0][j] + d[1] * m[1][j] + d[2] * m[2][j]);
    let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    v.map(|x| x / n)
}

fn determinant(m: &Matrix) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// A polygon mesh.
#[derive(Debug, Clone, PartialEq)]
pub struct MeshPrim {
    /// Prim path.
    pub path: String,
    /// Points, m.
    pub points: Vec<[f64; 3]>,
    /// Faces as point indices, counter-clockwise from the front.
    pub faces: Vec<Vec<u32>>,
    /// Texture coordinates per point (vertex interpolation only).
    pub uvs: Option<Vec<[f64; 2]>>,
    /// `primvars:displayColor`, linear, when it is one colour.
    pub display_color: Option<[f64; 3]>,
    /// Path of the bound material.
    pub material: Option<String>,
    /// Custom attributes in the namespace `echo`.
    pub echo: BTreeMap<String, Value>,
}

/// A sphere. A non-uniform scale is refused.
#[derive(Debug, Clone, PartialEq)]
pub struct SpherePrim {
    /// Prim path.
    pub path: String,
    /// Centre, m.
    pub center: [f64; 3],
    /// Radius, m.
    pub radius: f64,
    /// `primvars:displayColor`, linear.
    pub display_color: Option<[f64; 3]>,
    /// Path of the bound material.
    pub material: Option<String>,
    /// Custom attributes in the namespace `echo`.
    pub echo: BTreeMap<String, Value>,
}

/// A cube, as its corner and its three edges.
#[derive(Debug, Clone, PartialEq)]
pub struct CubePrim {
    /// Prim path.
    pub path: String,
    /// One corner, m.
    pub origin: [f64; 3],
    /// Edges from it, m.
    pub edges: [[f64; 3]; 3],
    /// `primvars:displayColor`, linear.
    pub display_color: Option<[f64; 3]>,
    /// Path of the bound material.
    pub material: Option<String>,
    /// Custom attributes in the namespace `echo`.
    pub echo: BTreeMap<String, Value>,
}

/// A perspective camera.
#[derive(Debug, Clone, PartialEq)]
pub struct CameraPrim {
    /// Prim path.
    pub path: String,
    /// Position, m.
    pub eye: [f64; 3],
    /// Unit view direction.
    pub forward: [f64; 3],
    /// Unit up direction of the picture.
    pub up: [f64; 3],
    /// Focal length, m.
    pub focal_length: f64,
    /// Sensor width and height, m.
    pub aperture: [f64; 2],
    /// f-number. `None` for a pinhole (`fStop = 0`).
    pub f_number: Option<f64>,
    /// Focus distance, m. `None` when absent or zero.
    pub focus_distance: Option<f64>,
    /// Shutter open and close, in time codes.
    pub shutter: [f64; 2],
}

/// A distant light.
#[derive(Debug, Clone, PartialEq)]
pub struct DistantLightPrim {
    /// Prim path.
    pub path: String,
    /// Unit vector toward the light.
    pub toward: [f64; 3],
    /// Angular diameter, degrees.
    pub angle: f64,
}

/// `UsdPreviewSurface` inputs. Textured inputs are listed in `textured` and keep their fallback.
#[derive(Debug, Clone, PartialEq)]
pub struct PreviewMaterial {
    /// Path of the material.
    pub path: String,
    /// `diffuseColor`, linear.
    pub diffuse: [f64; 3],
    /// `emissiveColor`, linear.
    pub emissive: [f64; 3],
    /// `metallic`.
    pub metallic: f64,
    /// `roughness`.
    pub roughness: f64,
    /// `opacity`.
    pub opacity: f64,
    /// `ior`.
    pub ior: f64,
    /// Inputs driven by a texture, which the subset does not follow.
    pub textured: Vec<String>,
}

/// An `Xform` that stands for an object of echo.
#[derive(Debug, Clone, PartialEq)]
pub struct TaggedPrim {
    /// Prim path.
    pub path: String,
    /// Origin of its frame, m.
    pub origin: [f64; 3],
    /// Custom attributes in the namespace `echo`.
    pub echo: BTreeMap<String, Value>,
}

/// The usable content of a layer.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Stage {
    /// Meshes.
    pub meshes: Vec<MeshPrim>,
    /// Spheres.
    pub spheres: Vec<SpherePrim>,
    /// Cubes.
    pub cubes: Vec<CubePrim>,
    /// Cameras.
    pub cameras: Vec<CameraPrim>,
    /// Distant lights.
    pub distant_lights: Vec<DistantLightPrim>,
    /// `Xform` prims with attributes in the namespace `echo`: objects that USD cannot describe.
    pub tagged: Vec<TaggedPrim>,
    /// Materials.
    pub materials: Vec<PreviewMaterial>,
    /// Prims and properties that were not used, each with its reason.
    pub ignored: Vec<String>,
}

struct Walk {
    out: Stage,
    /// Metres per scene unit.
    unit: f64,
}

impl Stage {
    /// Resolves transforms, units and the up axis. Animated attributes take their default, or
    /// their first sample.
    pub fn from_layer(layer: &Layer) -> Result<Self, UsdError> {
        let unit = layer
            .metadata
            .get("metersPerUnit")
            .and_then(Value::number)
            // The fallback of the UsdGeom schema.
            .unwrap_or(0.01);
        if !(unit.is_finite() && unit > 0.0) {
            return Err(plain(format!("metersPerUnit = {unit} is not a length")));
        }
        let mut root = IDENTITY;
        match layer.metadata.get("upAxis").and_then(Value::text) {
            None | Some("Y") => {}
            // (x, y, z) -> (x, z, -y)
            Some("Z") => {
                root[1] = [0.0, 0.0, -1.0, 0.0];
                root[2] = [0.0, 1.0, 0.0, 0.0];
            }
            Some(a) => return Err(plain(format!("upAxis = {a}"))),
        }
        for row in root.iter_mut().take(3) {
            for v in row.iter_mut().take(3) {
                *v *= unit;
            }
        }
        let mut walk = Walk {
            out: Self::default(),
            unit,
        };
        for key in ["subLayers"] {
            if layer.metadata.contains_key(key) {
                walk.out.ignored.push(format!("{key}: 合成は読まない"));
            }
        }
        for p in &layer.prims {
            walk.prim(p, "", &root, None)?;
        }
        Ok(walk.out)
    }
}

fn plain(message: String) -> UsdError {
    UsdError { line: 0, message }
}

impl Walk {
    fn prim(
        &mut self,
        p: &Prim,
        parent: &str,
        above: &Matrix,
        inherited: Option<&str>,
    ) -> Result<(), UsdError> {
        let path = format!("{parent}/{}", p.name);
        if p.specifier != "def" {
            self.ignore(&path, "def 以外の prim は読まない");
            return Ok(());
        }
        if p.value("visibility").and_then(Value::text) == Some("invisible") {
            self.ignore(&path, "見えない設定");
            return Ok(());
        }
        if p.metadata.get("active") == Some(&Value::Bool(false)) {
            return Ok(());
        }
        for key in [
            "references",
            "payload",
            "inherits",
            "variants",
            "specializes",
        ] {
            if p.metadata
                .keys()
                .any(|k| k == key || k.ends_with(&format!(" {key}")))
            {
                self.ignore(&path, &format!("{key} は読まない"));
            }
        }
        if p.attributes.values().any(|a| a.samples.len() > 1) {
            self.ignore(&path, "動きは読まない（既定値か最初の時刻を使う）");
        }
        let m = mul(&local(p, &path)?, above);
        let m = if p
            .value("xformOpOrder")
            .and_then(Value::items)
            .is_some_and(|o| o.first().and_then(Value::text) == Some("!resetXformStack!"))
        {
            self.ignore(&path, "resetXformStack は読まない");
            m
        } else {
            m
        };
        let bound = p.value("material:binding").and_then(|v| match v {
            Value::Paths(p) => p.first().map(String::as_str),
            _ => None,
        });
        let material = bound.or(inherited);
        let echo = || tags(p);
        match p.kind.as_str() {
            "" | "Xform" | "Scope" => {
                let echo = echo();
                if !echo.is_empty() {
                    self.out.tagged.push(TaggedPrim {
                        path: path.clone(),
                        origin: point(&m, [0.0; 3]),
                        echo,
                    });
                    // Its children only show the object in other tools.
                    return Ok(());
                }
            }
            "Mesh" => self.mesh(p, &path, &m, material)?,
            "Sphere" => {
                let r = p.value("radius").and_then(Value::number).unwrap_or(1.0);
                let axes: [f64; 3] =
                    std::array::from_fn(|i| (0..3).map(|j| m[i][j] * m[i][j]).sum::<f64>().sqrt());
                let square = |a: usize, b: usize| {
                    let dot: f64 = (0..3).map(|j| m[a][j] * m[b][j]).sum();
                    (axes[a] / axes[b] - 1.0).abs() < 1e-6 && dot.abs() < 1e-6 * axes[a] * axes[b]
                };
                if square(0, 1) && square(1, 2) {
                    self.out.spheres.push(SpherePrim {
                        center: point(&m, [0.0; 3]),
                        radius: r * axes[0],
                        display_color: color(p),
                        material: material.map(str::to_string),
                        echo: echo(),
                        path: path.clone(),
                    });
                } else {
                    self.ignore(&path, "向きで拡大率が違う球は読まない");
                }
            }
            "Cube" => {
                let s = p.value("size").and_then(Value::number).unwrap_or(2.0);
                let h = 0.5 * s;
                let origin = point(&m, [-h; 3]);
                let edge = |i: usize| -> [f64; 3] { std::array::from_fn(|j| s * m[i][j]) };
                self.out.cubes.push(CubePrim {
                    origin,
                    edges: [edge(0), edge(1), edge(2)],
                    display_color: color(p),
                    material: material.map(str::to_string),
                    echo: echo(),
                    path: path.clone(),
                });
            }
            "Camera" => {
                let get = |n: &str| p.value(n).and_then(Value::number);
                if p.value("projection").and_then(Value::text) == Some("orthographic") {
                    self.ignore(&path, "平行投影のカメラは読まない");
                    return Ok(());
                }
                // Focal length and apertures are in tenths of a scene unit.
                let tenth = 0.1 * self.unit;
                self.out.cameras.push(CameraPrim {
                    eye: point(&m, [0.0; 3]),
                    forward: direction(&m, [0.0, 0.0, -1.0]),
                    up: direction(&m, [0.0, 1.0, 0.0]),
                    focal_length: tenth * get("focalLength").unwrap_or(50.0),
                    aperture: [
                        tenth * get("horizontalAperture").unwrap_or(20.955),
                        tenth * get("verticalAperture").unwrap_or(15.2908),
                    ],
                    f_number: get("fStop").filter(|&f| f > 0.0),
                    focus_distance: get("focusDistance")
                        .filter(|&d| d > 0.0)
                        .map(|d| d * self.unit),
                    shutter: [
                        get("shutter:open").unwrap_or(0.0),
                        get("shutter:close").unwrap_or(0.0),
                    ],
                    path: path.clone(),
                });
            }
            "DistantLight" => {
                self.out.distant_lights.push(DistantLightPrim {
                    toward: direction(&m, [0.0, 0.0, 1.0]),
                    angle: p
                        .value("inputs:angle")
                        .and_then(Value::number)
                        .unwrap_or(0.53),
                    path: path.clone(),
                });
                self.ignore(
                    &path,
                    "明るさと色は読まない（太陽の放射輝度は params/astro から決まる）",
                );
            }
            "Material" => {
                self.material(p, &path);
                return Ok(());
            }
            kind => {
                self.ignore(&path, &format!("{kind} は対象外"));
            }
        }
        for c in &p.children {
            self.prim(c, &path, &m, material)?;
        }
        Ok(())
    }

    fn ignore(&mut self, path: &str, why: &str) {
        self.out.ignored.push(format!("{path}: {why}"));
    }

    fn mesh(
        &mut self,
        p: &Prim,
        path: &str,
        m: &Matrix,
        material: Option<&str>,
    ) -> Result<(), UsdError> {
        let bad = |what: &str| plain(format!("{path}: {what}"));
        let points = p
            .value("points")
            .and_then(Value::vec3s)
            .ok_or_else(|| bad("points がない"))?;
        let integers = |name: &str| -> Result<Vec<u32>, UsdError> {
            p.value(name)
                .and_then(Value::numbers)
                .and_then(|v| {
                    v.into_iter()
                        .map(|x| {
                            (x >= 0.0 && x <= f64::from(u32::MAX) && x.fract() == 0.0)
                                .then_some(x as u32)
                        })
                        .collect()
                })
                .ok_or_else(|| bad(&format!("{name} が読めない")))
        };
        let counts = integers("faceVertexCounts")?;
        let indices = integers("faceVertexIndices")?;
        if counts.iter().map(|&c| c as usize).sum::<usize>() != indices.len()
            || indices.iter().any(|&i| i as usize >= points.len())
        {
            return Err(bad("面の番号が点の数と合わない"));
        }
        // Left-handed faces and mirroring transforms turn the surface inside out.
        let left = p.value("orientation").and_then(Value::text) == Some("leftHanded");
        let flip = left != (determinant(m) < 0.0);
        let mut faces = Vec::with_capacity(counts.len());
        let mut at = 0;
        for c in counts {
            let mut f = indices[at..at + c as usize].to_vec();
            at += c as usize;
            if f.len() < 3 {
                continue;
            }
            if flip {
                f.reverse();
            }
            faces.push(f);
        }
        if !matches!(
            p.value("subdivisionScheme").and_then(Value::text),
            Some("none")
        ) {
            self.ignore(path, "細分割曲面は元の多面体として読む");
        }
        let uvs = p
            .value("primvars:st")
            .and_then(Value::items)
            .filter(|v| v.len() == points.len())
            .and_then(|v| {
                v.iter()
                    .map(|v| v.numbers().and_then(|n| n.try_into().ok()))
                    .collect()
            });
        self.out.meshes.push(MeshPrim {
            echo: tags(p),
            path: path.to_string(),
            points: points.into_iter().map(|q| point(m, q)).collect(),
            faces,
            uvs,
            display_color: color(p),
            material: material.map(str::to_string),
        });
        Ok(())
    }

    fn material(&mut self, p: &Prim, path: &str) {
        let shader = p
            .children
            .iter()
            .find(|c| c.value("info:id").and_then(Value::text) == Some("UsdPreviewSurface"));
        let Some(s) = shader else {
            self.ignore(path, "UsdPreviewSurface のない材質");
            return;
        };
        let number = |n: &str, d: f64| {
            s.value(&format!("inputs:{n}"))
                .and_then(Value::number)
                .unwrap_or(d)
        };
        let rgb = |n: &str, d: f64| {
            s.value(&format!("inputs:{n}"))
                .and_then(Value::vec3)
                .unwrap_or([d; 3])
        };
        let textured: Vec<String> = s
            .attributes
            .keys()
            .filter_map(|k| k.strip_prefix("inputs:")?.strip_suffix(".connect"))
            .map(str::to_string)
            .collect();
        if !textured.is_empty() {
            self.ignore(path, &format!("画像は読まない：{}", textured.join(", ")));
        }
        // Fallbacks of the UsdPreviewSurface specification.
        self.out.materials.push(PreviewMaterial {
            path: path.to_string(),
            diffuse: rgb("diffuseColor", 0.18),
            emissive: rgb("emissiveColor", 0.0),
            metallic: number("metallic", 0.0),
            roughness: number("roughness", 0.5),
            opacity: number("opacity", 1.0),
            ior: number("ior", 1.5),
            textured,
        });
    }
}

/// The attributes in the namespace `echo`.
fn tags(p: &Prim) -> BTreeMap<String, Value> {
    p.attributes
        .iter()
        .filter_map(|(k, a)| Some((k.strip_prefix("echo:")?.to_string(), a.value.clone()?)))
        .collect()
}

/// The display colour when it is one value.
fn color(p: &Prim) -> Option<[f64; 3]> {
    match p.value("primvars:displayColor")?.items()? {
        [one] => one.vec3(),
        _ => None,
    }
}

/// The local matrix from `xformOpOrder`.
fn local(p: &Prim, path: &str) -> Result<Matrix, UsdError> {
    let mut m = IDENTITY;
    let Some(order) = p.value("xformOpOrder").and_then(Value::items) else {
        return Ok(m);
    };
    // The last operation is applied to the point first.
    for op in order.iter().rev() {
        let name = op.text().unwrap_or_default();
        if name == "!resetXformStack!" {
            continue;
        }
        let bad = || plain(format!("{path}: {name} が読めない"));
        if name.starts_with("!invert!") {
            return Err(plain(format!("{path}: {name} は対象外")));
        }
        let value = p.value(name).ok_or_else(bad)?;
        let kind = name.split(':').nth(1).unwrap_or_default();
        let step = match kind {
            "translate" => {
                let t = value.vec3().ok_or_else(bad)?;
                let mut s = IDENTITY;
                s[3] = [t[0], t[1], t[2], 1.0];
                s
            }
            "scale" => {
                let k = value.vec3().ok_or_else(bad)?;
                let mut s = IDENTITY;
                (0..3).for_each(|i| s[i][i] = k[i]);
                s
            }
            "transform" => {
                let rows = value.items().ok_or_else(bad)?;
                let mut s = IDENTITY;
                if rows.len() != 4 {
                    return Err(bad());
                }
                for (r, row) in s.iter_mut().zip(rows) {
                    *r = row
                        .numbers()
                        .and_then(|v| v.try_into().ok())
                        .ok_or_else(bad)?;
                }
                s
            }
            "orient" => {
                let q = value.numbers().ok_or_else(bad)?;
                let [w, x, y, z]: [f64; 4] = q.try_into().map_err(|_| bad())?;
                let n = (w * w + x * x + y * y + z * z).sqrt();
                quaternion([w / n, x / n, y / n, z / n])
            }
            "rotateX" | "rotateY" | "rotateZ" => {
                let axis = usize::from(kind.as_bytes()[6] - b'X');
                rotation(axis, value.number().ok_or_else(bad)?)
            }
            k if k.starts_with("rotate") && k.len() == 9 => {
                let angles = value.vec3().ok_or_else(bad)?;
                let mut s = IDENTITY;
                for letter in k.bytes().skip(6) {
                    let axis = usize::from(letter.wrapping_sub(b'X'));
                    if axis > 2 {
                        return Err(bad());
                    }
                    s = mul(&s, &rotation(axis, angles[axis]));
                }
                s
            }
            _ => return Err(bad()),
        };
        m = mul(&m, &step);
    }
    Ok(m)
}

fn rotation(axis: usize, degrees: f64) -> Matrix {
    let (s, c) = degrees.to_radians().sin_cos();
    let (a, b) = ((axis + 1) % 3, (axis + 2) % 3);
    let mut m = IDENTITY;
    m[a][a] = c;
    m[a][b] = s;
    m[b][a] = -s;
    m[b][b] = c;
    m
}

fn quaternion([w, x, y, z]: [f64; 4]) -> Matrix {
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y + w * z),
            2.0 * (x * z - w * y),
            0.0,
        ],
        [
            2.0 * (x * y - w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z + w * x),
            0.0,
        ],
        [
            2.0 * (x * z + w * y),
            2.0 * (y * z - w * x),
            1.0 - 2.0 * (x * x + y * y),
            0.0,
        ],
        [0.0, 0.0, 0.0, 1.0],
    ]
}
