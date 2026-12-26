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
        (
            "f_number = 22",
            "polarizer_deg = 0.0\nf_number = 22",
            "polarizer_deg",
        ),
    ] {
        assert!(text.contains(from), "{from}");
        let e = build(&text.replace(from, to)).err().unwrap();
        assert!(e.contains(what), "{e}");
    }
}
