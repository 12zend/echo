//! Reading and writing the OpenUSD subset. Expected values are worked by hand from the UsdGeom
//! conventions (row vectors, tenths of a unit for the camera, light along -z).

use echo_scene::usd::{Layer, Stage, Value};

const SCENE: &str = r#"#usda 1.0
(
    "A test"
    defaultPrim = "World"
    metersPerUnit = 0.01
    upAxis = "Z"
)

def Xform "World" (
    kind = "component"
)
{
    double3 xformOp:translate = (100, 0, 0)
    float3 xformOp:rotateXYZ = (0, 0, 90)
    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ"]

    def Sphere "Ball" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {
        double radius = 5
        double3 xformOp:translate = (10, 0, 20)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        color3f[] primvars:displayColor = [(0.2, 0.3, 0.4)]
        rel material:binding = </World/Red>
        custom string echo:material = "n-bk7"
    }

    def Mesh "Quad"
    {
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)] ( interpolation = "vertex" )
        uniform token subdivisionScheme = "none"
        float2[] primvars:st = [(0, 0), (1, 0), (1, 1), (0, 1)]
    }

    def Camera "Cam"
    {
        float focalLength = 50
        float horizontalAperture = 36
        float verticalAperture = 24
        float fStop = 8
        float focusDistance = 200
        float focalLength.timeSamples = {
            0: 50,
            10: 85,
        }
    }

    def DistantLight "Sun"
    {
        float inputs:angle = 0.53 # comment
        float inputs:intensity = 3
    }

    def Material "Red"
    {
        token outputs:surface.connect = </World/Red/S.outputs:surface>
        def Shader "S"
        {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (0.8, 0.1, 0.1)
            float inputs:roughness = 0.3
            token outputs:surface
        }
    }

    def Capsule "Unknown" { }
}
"#;

fn near(a: [f64; 3], b: [f64; 3]) {
    for k in 0..3 {
        assert!((a[k] - b[k]).abs() < 1e-12, "{a:?} vs {b:?}");
    }
}

#[test]
fn units_axes_and_transforms_reach_the_world() {
    let stage = Stage::from_layer(&Layer::parse(SCENE).unwrap()).unwrap();
    // (10, 0, 20) cm turns by 90 degrees about z to (0, 10, 20), moves to (100, 10, 20), and is
    // (1.0, 0.2, -0.1) m with y up.
    let ball = &stage.spheres[0];
    near(ball.center, [1.0, 0.2, -0.1]);
    assert!((ball.radius - 0.05).abs() < 1e-15);
    assert_eq!(ball.display_color, Some([0.2, 0.3, 0.4]));
    assert_eq!(ball.material.as_deref(), Some("/World/Red"));
    assert_eq!(ball.echo["material"], Value::Text("n-bk7".into()));

    let cam = &stage.cameras[0];
    near(cam.eye, [1.0, 0.0, 0.0]);
    near(cam.forward, [0.0, -1.0, 0.0]); // -z of the file is down
    assert!((cam.focal_length - 0.05).abs() < 1e-15);
    assert!((cam.aperture[0] - 0.036).abs() < 1e-15);
    assert_eq!(cam.f_number, Some(8.0));
    assert_eq!(cam.focus_distance, Some(2.0));
    near(stage.distant_lights[0].toward, [0.0, 1.0, 0.0]);

    let quad = &stage.meshes[0];
    assert_eq!(quad.faces, vec![vec![0, 1, 2, 3]]);
    // (1, 0, 0) cm turns to (0, 1, 0), i.e. -z with y up.
    near(quad.points[1], [1.0, 0.0, -0.01]);
    assert_eq!(quad.uvs.as_ref().unwrap()[2], [1.0, 1.0]);

    assert_eq!(stage.materials[0].diffuse, [0.8, 0.1, 0.1]);
    assert_eq!(stage.materials[0].ior, 1.5);
    assert!(stage.ignored.iter().any(|s| s.contains("Capsule")));
    assert!(stage.ignored.iter().any(|s| s.contains("/World/Cam")));
}

#[test]
fn writing_and_reading_again_changes_nothing() {
    let first = Layer::parse(SCENE).unwrap();
    let second = Layer::parse(&first.to_usda()).unwrap();
    assert_eq!(first, second);
    let text = Value::Text("two\nlines \"quoted\" \\ 日本語".into());
    let mut layer = Layer::default();
    layer.metadata.insert(
        "customLayerData".into(),
        Value::Dictionary(vec![("string".into(), "a b".into(), text)]),
    );
    assert_eq!(Layer::parse(&layer.to_usda()).unwrap(), layer);
}

#[test]
fn euler_order_and_quaternion_agree() {
    let build = |ops: &str, order: &str| {
        let text = format!(
            "#usda 1.0\n(metersPerUnit = 1)\ndef Mesh \"M\" {{\n{ops}\nuniform token[] xformOpOrder = [{order}]\n\
             int[] faceVertexCounts = [3]\nint[] faceVertexIndices = [0, 1, 2]\n\
             point3f[] points = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]\n}}\n"
        );
        let stage = Stage::from_layer(&Layer::parse(&text).unwrap()).unwrap();
        stage.meshes[0].clone()
    };
    // rotateXYZ turns about x first, then y, then z.
    let all = build(
        "float3 xformOp:rotateXYZ = (30, 40, 50)",
        "\"xformOp:rotateXYZ\"",
    );
    let one = build(
        "float xformOp:rotateX = 30\nfloat xformOp:rotateY = 40\nfloat xformOp:rotateZ = 50",
        "\"xformOp:rotateZ\", \"xformOp:rotateY\", \"xformOp:rotateX\"",
    );
    let h = 0.5f64.sqrt();
    let quarter = build("float xformOp:rotateZ = 90", "\"xformOp:rotateZ\"");
    let turned = build(
        &format!("quatf xformOp:orient = ({h}, 0, 0, {h})"),
        "\"xformOp:orient\"",
    );
    for i in 0..3 {
        near(all.points[i], one.points[i]);
        near(quarter.points[i], turned.points[i]);
    }
    near(quarter.points[0], [0.0, 1.0, 0.0]);
    // A mirror turns the winding, so that the front stays the front.
    let mirrored = build("float3 xformOp:scale = (-1, 1, 1)", "\"xformOp:scale\"");
    assert_eq!(mirrored.faces, vec![vec![2, 1, 0]]);
}

#[test]
fn broken_files_give_an_error_with_the_line() {
    assert!(Layer::parse("PXR-USDC").is_err());
    let e = Layer::parse("#usda 1.0\ndef Sphere \"a\" {\n double radius = 1x2\n}").unwrap_err();
    assert_eq!(e.line, 3);
    assert!(Layer::parse("#usda 1.0\ndef Sphere \"a\" {").is_err());
    let deep = format!("#usda 1.0\n(a = {}", "(".repeat(100_000));
    assert!(Layer::parse(&deep).is_err());
    let bad = "#usda 1.0\ndef Mesh \"m\" {\nint[] faceVertexCounts = [3]\n\
               int[] faceVertexIndices = [0, 1, 9]\npoint3f[] points = [(0,0,0)]\n}";
    assert!(Stage::from_layer(&Layer::parse(bad).unwrap()).is_err());
}
