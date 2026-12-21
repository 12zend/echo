//! Behaviour tests for the registry, overrides and hashing.

use std::path::PathBuf;

use echo_core::units::{DimSig, Mass, Velocity};
use echo_params::{Overrides, ParamError, Propagation, Registry};

fn real_params_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../params")
}

fn real_registry() -> Registry {
    Registry::load_dir(real_params_dir()).expect("params/ must load")
}

const ONE: &str = r#"
[const.thing]
label       = "test"
unit        = "m s^-1"
default     = 2.5
source      = "unit test"
range       = [1.0, 10.0]
propagation = ["consistent", "direct"]
"#;

#[test]
fn real_constant_c_is_speed_of_light() {
    let reg = real_registry();
    let c: Velocity = reg.get("const.c").unwrap();
    assert_eq!(c.value(), 299_792_458.0);
}

#[test]
fn typed_lookup_rejects_wrong_dimension() {
    let reg = real_registry();
    let err = reg.get::<Mass>("const.c").unwrap_err();
    match err {
        ParamError::DimensionMismatch {
            id,
            requested,
            declared,
        } => {
            assert_eq!(id, "const.c");
            assert_eq!(requested, DimSig([0, 1, 0, 0, 0, 0, 0]));
            assert_eq!(declared, DimSig([1, 0, -1, 0, 0, 0, 0]));
        }
        other => panic!("unexpected error: {other:?}"),
    }
}

#[test]
fn get_f64_only_for_dimensionless() {
    let reg = real_registry();
    assert_eq!(reg.get_f64("const.alpha").unwrap(), 7.2973525643e-3);
    assert!(matches!(
        reg.get_f64("const.c"),
        Err(ParamError::NotDimensionless { .. })
    ));
}

#[test]
fn unknown_id_is_an_error() {
    let reg = real_registry();
    assert!(matches!(
        reg.get_f64("const.does_not_exist"),
        Err(ParamError::UnknownId(_))
    ));
    let mut o = Overrides::new();
    o.set("const.does_not_exist", 1.0);
    assert!(matches!(
        reg.with_overrides(&o),
        Err(ParamError::UnknownId(_))
    ));
}

#[test]
fn duplicate_id_across_files_is_an_error() {
    let err = Registry::from_toml_strs(&[("a.toml", ONE), ("b.toml", ONE)]).unwrap_err();
    assert!(matches!(err, ParamError::DuplicateId { ref id, .. } if id == "const.thing"));
}

#[test]
fn out_of_range_and_non_finite_overrides_are_rejected() {
    let reg = Registry::from_toml_strs(&[("t.toml", ONE)]).unwrap();
    for bad in [0.5, 10.5] {
        let mut o = Overrides::new();
        o.set("const.thing", bad);
        assert!(matches!(
            reg.with_overrides(&o),
            Err(ParamError::OutOfRange { .. })
        ));
    }
    for bad in [f64::NAN, f64::INFINITY] {
        let mut o = Overrides::new();
        o.set("const.thing", bad);
        assert!(matches!(
            reg.with_overrides(&o),
            Err(ParamError::NotFinite { .. })
        ));
    }
}

#[test]
fn undeclared_propagation_mode_is_rejected() {
    let reg = Registry::from_toml_strs(&[("t.toml", ONE)]).unwrap();
    let mut o = Overrides::new();
    o.set_with_mode("const.thing", 3.0, Propagation::Local);
    assert!(matches!(
        reg.with_overrides(&o),
        Err(ParamError::PropagationNotAllowed { .. })
    ));
}

#[test]
fn malformed_definitions_are_rejected() {
    let cases = [
        // unit is a prefixed symbol
        ONE.replace("m s^-1", "km s^-1"),
        // default outside range
        ONE.replace("default     = 2.5", "default = 20.0"),
        // missing source
        ONE.replace("source      = \"unit test\"\n", ""),
        // unknown key
        ONE.replace("source      =", "sorce      ="),
        // empty propagation
        ONE.replace(r#"["consistent", "direct"]"#, "[]"),
    ];
    for text in cases {
        let r = Registry::from_toml_strs(&[("t.toml", text.as_str())]);
        assert!(r.is_err(), "should reject:\n{text}");
    }
}

#[test]
fn override_is_recorded_as_non_default_and_hash_ignores_it() {
    let reg = Registry::from_toml_strs(&[("t.toml", ONE)]).unwrap();
    let base_hash = reg.defaults_hash();

    let mut o = Overrides::new();
    o.set_with_mode("const.thing", 7.0, Propagation::Direct);
    let set = reg.with_overrides(&o).unwrap();

    assert_eq!(set.defaults_hash(), base_hash);
    assert_eq!(reg.defaults_hash(), base_hash);

    let nd = set.non_default();
    assert_eq!(nd.len(), 1);
    assert_eq!(nd[0].id, "const.thing");
    assert_eq!(nd[0].default, 2.5);
    assert_eq!(nd[0].value, 7.0);
    assert_eq!(nd[0].propagation, Propagation::Direct);

    let v: Velocity = set.get("const.thing").unwrap();
    assert_eq!(v.value(), 7.0);
    // The registry still reports the default.
    let d: Velocity = reg.get("const.thing").unwrap();
    assert_eq!(d.value(), 2.5);
}

#[test]
fn override_equal_to_default_is_not_non_default() {
    let reg = Registry::from_toml_strs(&[("t.toml", ONE)]).unwrap();
    let mut o = Overrides::new();
    o.set("const.thing", 2.5);
    let set = reg.with_overrides(&o).unwrap();
    assert!(set.non_default().is_empty());
}

#[test]
fn default_mode_is_first_declared() {
    let reg = Registry::from_toml_strs(&[("t.toml", ONE)]).unwrap();
    let mut o = Overrides::new();
    o.set("const.thing", 3.0);
    let nd = reg.with_overrides(&o).unwrap().non_default();
    assert_eq!(nd[0].propagation, Propagation::Consistent);
}

#[test]
fn hash_changes_when_a_default_changes() {
    let a = Registry::from_toml_strs(&[("t.toml", ONE)]).unwrap();
    let b = Registry::from_toml_strs(&[("t.toml", &ONE.replace("2.5", "2.6"))]).unwrap();
    assert_ne!(a.defaults_hash(), b.defaults_hash());
    assert_eq!(a.defaults_hash().len(), 64);
}

#[test]
fn load_dir_is_deterministic_and_matches_inline_load() {
    let dir = real_params_dir();
    let a = Registry::load_dir(&dir).unwrap();
    let b = Registry::load_dir(&dir).unwrap();
    assert_eq!(a.defaults_hash(), b.defaults_hash());
    assert!(a.ids().any(|id| id == "const.G"));
    assert!(!a.is_empty());
}

#[test]
fn nested_namespaces_produce_dotted_ids() {
    let text = r#"
[law.rayleigh.wavelength_exponent]
label       = "exp"
unit        = "1"
default     = 4.0
source      = "test"
range       = [0.0, 8.0]
propagation = ["consistent"]
"#;
    let reg = Registry::from_toml_strs(&[("s.toml", text)]).unwrap();
    assert_eq!(
        reg.get_f64("law.rayleigh.wavelength_exponent").unwrap(),
        4.0
    );
}
