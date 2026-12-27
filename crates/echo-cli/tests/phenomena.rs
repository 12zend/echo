//! Phenomena and finishes in scene files.
//!
//! Terms: PH-08-001, PH-28-004

use std::path::Path;

use echo_cli::{phenomena, render, setup};

fn small(id: &str) -> String {
    phenomena::example(id)
        .unwrap()
        .replace("width = 480", "width = 48")
        .replace("height = 320", "height = 32")
        .replace("spp = 64", "spp = 8")
        .replace("paths = 4000", "paths = 60")
}

fn build(text: &str) -> Result<setup::RenderSetup, String> {
    let registry = echo_phenomena::library::registry();
    let extra = echo_params::Overrides::new();
    setup::build_in_world(text, Path::new("."), registry, &extra)
        .map(|r| r.0)
        .map_err(|e| e.to_string())
}

/// The meter exposes a candle in the dark so that the picture is neither black nor white.
#[test]
fn a_candle_in_the_dark_is_exposed() {
    let s = build(&small("candle")).unwrap();
    assert!(s.sensor.exposure.value() > 2.0 * s.sunny16.value());
    let f = render::render(&s, 4).unwrap();
    let top = f.expected_e.iter().copied().fold(0.0, f64::max);
    assert!(top > 100.0, "{top}");
    let manual = small("candle").replace("rule = \"auto\"", "rule = \"manual\"\ntime_s = 0.01");
    assert_eq!(build(&manual).unwrap().sensor.exposure.value(), 0.01);
}

#[test]
fn a_soap_film_ball_differs_from_a_grey_one() {
    let ball = |m: &str| {
        let text = small("soap_bubble");
        let (head, rest) = text.split_once("[[phenomenon]]").unwrap();
        let tail = &rest[rest.find("[sensor]").unwrap()..];
        let ball = format!("[[sphere]]\ncenter = [0.0, 0.1, 0.0]\nradius_m = 0.05\n{m}\n");
        let s = build(&format!("{head}{ball}{tail}")).unwrap();
        render::render(&s, 4).unwrap().expected_e
    };
    let film = ball(
        "material = \"finish\"\nfinish = { id = \"soap_film\", inputs = { thickness = 400.0 } }",
    );
    let grey = ball("material = \"lambert\"\nalbedo = 0.5");
    assert_ne!(film, grey);
}

#[test]
fn mistakes_are_named() {
    let text = small("candle");
    for (from, to, what) in [
        ("kind = \"candle\"", "kind = \"candel\"", "candel"),
        ("speed = ", "sped = ", "sped"),
        ("spp = 8", "camera_branch = 1\nspp = 8", "camera_branch"),
    ] {
        assert!(text.contains(from), "{from}");
        let e = build(&text.replace(from, to)).err().unwrap();
        assert!(e.contains(what), "{e}");
    }
}

/// A filter in front of the camera works with entries: two crossed filters share the light between them.
#[test]
fn filters_share_the_light_of_an_entry() {
    let text = small("oil_slick").replace("spp = 8", "spp = 64");
    let sum = |t: &str| -> f64 {
        let s = build(t).unwrap();
        let f = render::render(&s, 4).unwrap();
        // The exposure follows the brightness of the picture.
        f.expected_e.iter().sum::<f64>() / s.sensor.exposure.value()
    };
    let with = |deg: f64| {
        assert!(text.contains("[camera]"));
        sum(&text.replace("[camera]", &format!("[camera]\npolarizer_deg = {deg:?}")))
    };
    let (all, flat, tall) = (sum(&text), with(0.0), with(90.0));
    assert!(
        ((flat + tall) / all - 1.0).abs() < 0.03,
        "{flat} {tall} {all}"
    );
    // Light reflected off a wet road is polarized along the road.
    assert!((flat / tall - 1.0).abs() > 0.05, "{flat} {tall}");
}

/// Scene with one air: a stick of incense and a candle.
fn table(air: &str, extra: &str) -> String {
    let text = small("incense");
    let (head, rest) = text.split_once("[[phenomenon]]").unwrap();
    let tail = &rest[rest.find("[sensor]").unwrap()..];
    format!(
        "{head}[air]\ncells = 40\n{air}\n{extra}\n[[phenomenon]]\nkind = \"incense\"\n\
         [phenomenon.inputs]\nburn = 5.0\n\n{tail}"
    )
}

fn note(s: &setup::RenderSetup) -> &str {
    s.materials.iter().find(|m| m.starts_with("air:")).unwrap()
}

/// The smoke of an entry goes where the wind of the scene blows.
#[test]
fn smoke_follows_the_wind_of_the_scene() {
    // Middle of the box that the smoke fills.
    let mean = |wind: f64| {
        let s = build(&table(
            &format!("wind_m_s = [{wind:?}, 0.0]\nhaze = false"),
            "",
        ))
        .unwrap();
        let smoke = s.scene.volumes().last().expect("there is smoke");
        let b = smoke.local_box().0;
        0.5 * (b.min.x + b.max.x)
    };
    let (left, right) = (mean(-0.15), mean(0.15));
    assert!(left < -0.01 && right > 0.01, "{left} {right}");
}

/// Everything warm gives its heat to the one air: entries, finishes and hot water.
#[test]
fn all_warm_things_share_the_air() {
    let ball = "[[sphere]]\ncenter = [0.1, 0.03, 0.0]\nradius_m = 0.03\nmaterial = \"finish\"\n\
                finish = { id = \"hot_scale\", inputs = { temperature = 500.0 } }\n\
                [[phenomenon]]\nkind = \"candle\"\nposition = [-0.1, 0.0, 0.0]";
    let s = build(&table("time_s = 0.05", ball)).unwrap();
    assert!(note(&s).contains("3 sources"), "{}", note(&s));
    assert!(note(&s).contains("2 bodies"), "{}", note(&s));
}

/// The Sun of the scene warms the ground, dry ground more than wet.
#[test]
fn the_sun_warms_the_ground() {
    let heat = |air: &str| {
        let text = table(&format!("time_s = 0.05\n{air}"), "")
            .replace("enabled = false", "enabled = true");
        let s = build(&text).unwrap();
        let n = note(&s).split("ground ").nth(1).unwrap().to_string();
        n.split(' ').next().unwrap().parse::<f64>().unwrap()
    };
    let (dry, wet) = (heat("ground_wet = 0.0"), heat("ground_wet = 0.8"));
    assert!((wet / dry - 0.2).abs() < 0.01 && dry > 200.0, "{dry} {wet}");
    assert_eq!(heat("sun_warms = false"), 0.0);
}

/// What the shared air decides cannot be said twice.
#[test]
fn the_air_is_described_in_one_place() {
    let text = table("time_s = 0.05", "").replace("burn = 5.0", "draught = 0.1");
    let e = build(&text).err().unwrap();
    assert!(e.contains("draught") && e.contains("[air]"), "{e}");
    let e = build(&table("sides = \"shut\"", "")).err().unwrap();
    assert!(e.contains("shut"), "{e}");
}

/// A thing that crosses the picture while the shutter is open leaves a trace as long as its way, and a
/// sensor that reads its rows in turn sees the lower rows later.
///
/// Terms: PH-28-002, PH-28-003
#[test]
fn a_moving_thing_smears_and_leans() {
    let photo = |speed: f64, shutter: f64, motion: &str| {
        let text = small("candle");
        let (head, rest) = text.split_once("[[phenomenon]]").unwrap();
        let tail = &rest[rest.find("[sensor]").unwrap()..];
        // Lamp before a black background, seen from 1 m: 48 px show 0.36 m.
        let head = head
            .lines()
            .map(|l| match l.split(" =").next() {
                Some("eye") => "eye = [0.0, 0.1, 1.0]",
                Some("target") => "target = [0.0, 0.1, 0.0]",
                Some("up") => "up = [0.0, 1.0, 0.0]",
                Some("focal_length_m") => "focal_length_m = 0.05",
                Some("focus_distance_m") => "focus_distance_m = 1.0",
                Some("enabled") => "enabled = false",
                _ => l,
            })
            .collect::<Vec<_>>()
            .join("\n");
        let lamp = format!(
            "\n[[phenomenon]]\nkind = \"hot_bar\"\nposition = [-0.1, 0.0, 0.0]\nvelocity_m_s = [{speed}, 0.0, 0.0]\n"
        );
        let tail = tail
            .replace(
                "rule = \"auto\"",
                &format!("rule = \"manual\"\ntime_s = {shutter}"),
            )
            .replace(
                "rule = \"sunny16\"",
                &format!("rule = \"manual\"\ntime_s = {shutter}"),
            );
        let file: echo_cli::config::SceneFile =
            toml::from_str(&format!("{head}{lamp}{tail}{motion}")).unwrap();
        let registry = echo_phenomena::library::registry();
        let extra = echo_params::Overrides::new();
        let t = echo_cli::film::take(&file, Path::new("."), registry, &extra, 4).unwrap();
        assert!(t.photo.is_some());
        t.frame.expected_e
    };
    // Mean column of the light.
    let centre = |e: &[f64]| {
        let (mut sum, mut all) = (0.0, 0.0);
        for (i, v) in e.iter().enumerate() {
            sum += (i % 48) as f64 * v;
            all += v;
        }
        sum / all
    };
    let still = photo(0.0, 0.05, "\n[motion]\nslices = 4\n");
    let moving = photo(2.0, 0.05, "\n[motion]\nslices = 4\n");
    let (a, b) = (still.iter().sum::<f64>(), moving.iter().sum::<f64>());
    assert!((a / b - 1.0).abs() < 0.15, "{a} {b}");
    // 2 m/s for 0.05 s is 0.1 m; the middle of the trace is 0.05 m further, 6.3 px at 0.95 m · 36/50.
    let shift = centre(&moving) - centre(&still);
    let expected = 0.05 / (0.95 * 0.036 / 0.05) * 48.0;
    assert!((shift - expected).abs() < 1.0, "{shift} {expected}");
}

/// The sample scenes under the open sky have the Sun where the view wants it.
#[test]
fn the_sun_of_the_samples_stands_where_the_view_wants_it() {
    use echo_phenomena::gallery::Light;
    let sea = echo_phenomena::find("sea").unwrap();
    let Light::Sky(high, azimuth) = sea.view.light else {
        panic!("the sea has a sky");
    };
    let s = build(&small("sea")).unwrap();
    let d = s.sun_direction;
    assert!((d.y.asin().to_degrees() - high).abs() < 0.5, "{d:?}");
    let off = (d.z.atan2(d.x).to_degrees() - azimuth).rem_euclid(360.0);
    assert!(off.min(360.0 - off) < 0.5, "{d:?}");
    assert!(s.atmos.is_some());
}
