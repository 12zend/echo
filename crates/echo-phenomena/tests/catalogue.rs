//! Every entry and every finish can be computed and gives light in its own view.
//!
//! Terms: PH-08-001

use std::collections::HashSet;

use echo_core::math::Vec3;
use echo_light::integrator::PrimitiveShape;
use echo_phenomena::{Group, Phenomenon, Placement, entries, gallery, library, surfaces};
use rayon::prelude::*;

fn time(p: &Phenomenon) -> f64 {
    p.duration.unwrap_or(0.0) * 0.25
}

#[test]
fn entries_are_consistent() {
    let mut ids = HashSet::new();
    let inputs = entries()
        .map(|p| (p.id, p.inputs, p.terms))
        .chain(surfaces::FINISHES.iter().map(|f| (f.id, f.inputs, f.terms)));
    for (id, inputs, terms) in inputs {
        assert!(ids.insert(id), "{id} twice");
        assert!(!terms.is_empty(), "{id} has no terms");
        for i in inputs {
            assert!(
                i.min < i.max && (i.min..=i.max).contains(&i.default),
                "{id}: {}",
                i.key
            );
        }
    }
}

/// With `ECHO_ENTRIES=id,id` in the environment only these entries are drawn: for work on a few.
fn wanted(id: &str) -> bool {
    std::env::var("ECHO_ENTRIES").map_or(true, |list| list.split(',').any(|w| w == id))
}

/// Failures among the entries of a group.
fn failures(group: Group) -> Vec<String> {
    entries()
        .filter(|p| p.group == group && wanted(p.id))
        .filter_map(|p| {
            let parts = match p.build(library::params(), &[], time(p)) {
                Ok(parts) => parts,
                Err(e) => return Some(format!("{}: {e}", p.id)),
            };
            // A copy without a place is not seen, and the picture does not tell.
            let lost = parts.primitives.iter().any(|q| match &q.shape {
                PrimitiveShape::Many(h) => h.copies().iter().any(|c| {
                    let far = c.position.norm() + c.rotation.mul_vec(c.position).norm();
                    !(far + c.scale).is_finite()
                }),
                _ => false,
            });
            if lost {
                return Some(format!("{}: a copy lies nowhere", p.id));
            }
            let n = parts.primitives.len() + parts.volumes.len() + parts.benders.len();
            let scene = gallery::stage(parts, &p.view, library::params()).ok()?;
            let shot = gallery::shoot(&scene, &p.view, (24, 18), 4, 1);
            let good = shot.xyz.iter().flatten().all(|v| v.is_finite());
            let lit = shot.xyz.iter().any(|c| c[1] > 0.0);
            (n == 0 || !good || !lit).then(|| format!("{}: {n} parts, {good}, {lit}", p.id))
        })
        .collect()
}

macro_rules! every_entry_gives_a_picture {
    ($($name:ident $group:ident),*) => {
        $(#[test]
        fn $name() {
            let failed = failures(Group::$group);
            assert!(failed.is_empty(), "{failed:#?}");
        })*
    };
}

every_entry_gives_a_picture!(
    light Light, fire Fire, air Air, water Water, matter Matter, earth Earth, electric Electric,
    pattern Pattern, space Space, life Life, place Place
);

/// In the air of a scene no entry moves air of its own, and the warm ones tell what they give.
#[test]
fn entries_share_the_air_of_a_scene() {
    let air = echo_phenomena::air::Setup::default();
    let at = Placement::default();
    let build = |id: &str| {
        let p = echo_phenomena::find(id).unwrap();
        p.build_in(library::params(), &[], 0.0, Some((&air, &at)))
    };
    for id in [
        "candle",
        "gas_burner",
        "light_bulb",
        "hot_bar",
        "incense",
        "hot_drink",
        "chimney",
        "gas_tube",
    ] {
        let parts = build(id).unwrap();
        assert!(
            parts.sources.iter().map(|s| s.heat).sum::<f64>() > 0.0,
            "{id}"
        );
        assert!(parts.benders.is_empty(), "{id}");
    }
    // The quick ones of the others can stand in still air.
    let slow = [
        "tablecloth",
        "grain_pile",
        "mud_cracks",
        "campfire",
        "fireball",
    ];
    let failed: Vec<String> = entries()
        .filter(|p| p.group != Group::Air && !slow.contains(&p.id))
        .par_bridge()
        .filter_map(|p| Some(format!("{}: {}", p.id, build(p.id).err()?)))
        .collect();
    assert!(failed.is_empty(), "{failed:#?}");
    assert!(build("levitation").unwrap().sources[0].heat < 0.0);
    assert!(build("cumulus").is_err());
}

/// A model of half the size keeps the shape of its plume: its heat is smaller by 2^(5/2).
#[test]
fn small_models_give_less_heat() {
    let air = echo_phenomena::air::Setup::default();
    let at = Placement {
        scale: 0.5,
        ..Placement::default()
    };
    let p = echo_phenomena::find("candle").unwrap();
    let parts = p
        .build_in(library::params(), &[], 0.0, Some((&air, &at)))
        .unwrap();
    let heat = parts.sources[0].heat;
    let small = parts.placed(&at).unwrap().sources[0].heat;
    assert!((small / heat - 0.5f64.powf(2.5)).abs() < 1e-12);
}

#[test]
fn every_finish_gives_a_picture() {
    let failed: Vec<String> = surfaces::FINISHES
        .par_iter()
        .filter_map(|f| {
            let shot = gallery::sample_ball(f, library::params(), &[], 0.0)
                .and_then(|(parts, view)| {
                    Ok((gallery::stage(parts, &view, library::params())?, view))
                })
                .map(|(scene, view)| gallery::shoot(&scene, &view, (16, 12), 4, 1));
            match shot {
                Err(e) => Some(format!("{}: {e}", f.id)),
                Ok(s) => (!s.xyz.iter().flatten().all(|v| v.is_finite())
                    || s.xyz.iter().all(|c| c[1] == 0.0))
                .then(|| f.id.to_string()),
            }
        })
        .collect();
    assert!(failed.is_empty(), "{failed:#?}");
}

/// Moving an entry and the camera together does not change the picture.
#[test]
fn placement_moves_the_whole_entry() {
    let p = echo_phenomena::find("candle").unwrap();
    let parts = p.build(library::params(), &[], 0.0).unwrap();
    let by = Vec3::new(3.0, 1.0, -2.0);
    let at = Placement {
        position: by,
        ..Placement::default()
    };
    let mut view = p.view;
    view.light = gallery::Light::Void;
    let shoot = |parts, view: &gallery::View| {
        let scene = gallery::stage(parts, view, library::params()).unwrap();
        gallery::shoot(&scene, view, (24, 18), 8, 1)
    };
    let a = shoot(parts.clone(), &view);
    for (k, d) in [by.x, by.y, by.z].into_iter().enumerate() {
        view.eye[k] += d;
        view.target[k] += d;
    }
    let b = shoot(parts.placed(&at).unwrap(), &view);
    let sum = |s: &gallery::Shot| s.xyz.iter().map(|c| c[1]).sum::<f64>();
    assert!(
        (sum(&a) / sum(&b) - 1.0).abs() < 0.02,
        "{} {}",
        sum(&a),
        sum(&b)
    );
}

#[test]
fn wrong_inputs_are_named() {
    let p = echo_phenomena::find("candle").unwrap();
    let e = p.build(library::params(), &[("sooot".into(), 1.0)], 0.0);
    assert!(e.unwrap_err().contains("sooot"));
}
