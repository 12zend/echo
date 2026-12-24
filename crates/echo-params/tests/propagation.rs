//! The consistent, local and direct modes, presets, keyframes, the lock and the divergence score.
//!
//! Terms: PH-01-039, PH-30-037

use std::path::PathBuf;

use echo_params::{Keyframes, Overrides, ParamError, ParamSet, Preset, Propagation, Registry};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn reality() -> Registry {
    Registry::load_dir(root().join("params")).expect("params/ must load")
}

fn set(id: &str, value: f64, mode: Propagation) -> ParamSet {
    let mut o = Overrides::new();
    o.set_with_mode(id, value, mode);
    reality().with_overrides(&o).unwrap()
}

fn close(a: f64, b: f64, rel: f64) {
    assert!((a / b - 1.0).abs() < rel, "{a:e} vs {b:e}");
}

/// The declared powers must be those of the closed formulas, evaluated away from the defaults.
#[test]
fn consistent_constants_follow_their_formulas() {
    let pi = std::f64::consts::PI;
    for id in [
        "const.h",
        "const.c",
        "const.e",
        "const.k_B",
        "const.epsilon_0",
    ] {
        let base = reality().def(id).unwrap().default;
        let p = set(id, base * 1.3, Propagation::Consistent);
        let v = |i: &str| p.si_value(i).unwrap();
        let (h, c, k, e, eps) = (
            v("const.h"),
            v("const.c"),
            v("const.k_B"),
            v("const.e"),
            v("const.epsilon_0"),
        );
        close(v("const.hbar"), h / (2.0 * pi), 1e-9);
        close(v("const.mu_0"), 1.0 / (eps * c * c), 1e-9);
        close(v("const.alpha"), e * e / (2.0 * eps * h * c), 1e-9);
        let sigma = 2.0 * pi.powi(5) * k.powi(4) / (15.0 * h.powi(3) * c * c);
        close(v("const.sigma_SB"), sigma, 1e-9);
    }
}

#[test]
fn a_stronger_g_reaches_weight_and_air_pressure() {
    let reg = reality();
    let g0 = reg.def("const.G").unwrap().default;
    let p = set("const.G", 2.0 * g0, Propagation::Consistent);
    for id in [
        "env.planet.gm",
        "env.planet.surface_gravity",
        "env.atmos.surface_pressure",
        "thermo.water.pressure",
    ] {
        close(
            p.si_value(id).unwrap(),
            2.0 * reg.def(id).unwrap().default,
            1e-12,
        );
    }
    let nd = p.non_default();
    let g = nd
        .iter()
        .find(|n| n.id == "env.planet.surface_gravity")
        .unwrap();
    assert_eq!(g.derived_from, ["env.planet.gm"]);
    assert!(p.warnings().iter().any(|w| w.starts_with("const.G")));
    assert!(reg.dependents("const.G").contains(&"thermo.water.pressure"));
}

#[test]
fn local_and_direct_change_one_parameter() {
    for mode in [Propagation::Local, Propagation::Direct] {
        let p = set("env.planet.gm", 2.0e14, mode);
        assert_eq!(p.non_default().len(), 1);
        assert!(p.warnings().is_empty());
    }
}

#[test]
fn an_explicit_value_wins_over_its_derivation() {
    let mut o = Overrides::new();
    o.set("env.planet.gm", 2.0e14);
    o.set("env.planet.surface_gravity", 5.0);
    let p = reality().with_overrides(&o).unwrap();
    assert_eq!(p.si_value("env.planet.surface_gravity").unwrap(), 5.0);
    let ratio = p.si_value("env.atmos.surface_pressure").unwrap() / 101_325.0;
    close(ratio, 5.0 / 9.798_286_553_478_626, 1e-12);
}

#[test]
fn defaults_have_no_divergence_and_reach_adds_to_it() {
    let reg = reality();
    assert_eq!(
        reg.with_overrides(&Overrides::new())
            .unwrap()
            .divergence_score(),
        0.0
    );
    let one = set("env.planet.gm", 2.0 * 3.98600435507e14, Propagation::Direct);
    close(one.divergence_score(), 1.0, 1e-12);
    let all = set(
        "env.planet.gm",
        2.0 * 3.98600435507e14,
        Propagation::Consistent,
    );
    let reached = all.non_default().len() as f64;
    close(all.divergence_score(), reached, 1e-12);
    assert!(reached > 10.0);
}

#[test]
fn a_locked_registry_is_reality_only() {
    let reg = reality().locked();
    let mut o = Overrides::new();
    o.set("const.c", 299_792_458.0);
    assert!(reg.with_overrides(&o).is_ok());
    o.set("const.c", 1.0e8);
    assert!(matches!(reg.with_overrides(&o), Err(ParamError::Locked(id)) if id == "const.c"));
}

#[test]
fn cycles_unknown_inputs_and_zero_inputs_are_rejected() {
    let one = |id: &str, default: f64, derived: &str| {
        format!(
            "[t.{id}]\nlabel = \"x\"\nunit = \"1\"\ndefault = {default:?}\nsource = \"test\"\n\
             range = [0.0, 9.0]\npropagation = [\"consistent\"]\n{derived}\n"
        )
    };
    let load = |text: String| Registry::from_toml_strs(&[("t.toml", &text)]);
    let a = one("a", 1.0, "derived = { \"t.b\" = 1 }");
    assert!(load(a.clone()).is_err());
    assert!(load(a.clone() + &one("b", 1.0, "derived = { \"t.a\" = 1 }")).is_err());
    assert!(load(a.clone() + &one("b", 0.0, "")).is_err());
    assert!(load(a + &one("b", 2.0, "")).is_ok());
}

#[test]
fn keyframes_interpolate_between_allowed_values() {
    let reg = reality();
    let text = r#"
[[track]]
param = "env.planet.surface_gravity"
keys  = [[0.0, 10.0], [10.0, 4.0]]
[[track]]
param = "const.c"
interpolation = "log"
propagation = "direct"
keys  = [[0.0, 1.0e8], [2.0, 1.0e6]]
"#;
    // The range of const.c decides whether these keys are allowed at all.
    let text = &text.replace("1.0e6", "4.0e7");
    let k = Keyframes::from_toml_str(text, &reg).unwrap();
    assert_eq!(k.span(), (0.0, 10.0));
    let at = |t: f64, id: &str| {
        let p = reg.with_overrides(&k.at(t)).unwrap();
        p.si_value(id).unwrap()
    };
    assert_eq!(at(-1.0, "env.planet.surface_gravity"), 10.0);
    close(at(5.0, "env.planet.surface_gravity"), 7.0, 1e-12);
    assert_eq!(at(99.0, "env.planet.surface_gravity"), 4.0);
    close(at(1.0, "const.c"), (1.0e8f64 * 4.0e7).sqrt(), 1e-12);
    for bad in [
        "[[track]]\nparam = \"const.c\"\nkeys = [[1.0, 3.0e8], [1.0, 2.9e8]]",
        "[[track]]\nparam = \"const.c\"\nkeys = [[1.0, -3.0]]",
        "[[track]]\nparam = \"thermo.water.pressure\"\nkeys = [[1.0, 1.0e5]]",
        "",
    ] {
        assert!(Keyframes::from_toml_str(bad, &reg).is_err(), "{bad}");
    }
}

#[test]
fn every_preset_loads_and_departs_from_reality() {
    let reg = reality();
    let presets = Preset::load_dir(root().join("presets"), &reg).unwrap();
    assert!(presets.len() >= 6);
    for p in &presets {
        let set = reg.with_overrides(&p.overrides).unwrap();
        assert!(set.divergence_score() > 0.0, "{}", p.name);
    }
}
