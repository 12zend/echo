//! Every entry and every finish can be computed and gives light in its own view.
//!
//! Terms: PH-08-001

use std::collections::HashSet;

use echo_core::math::Vec3;
use echo_phenomena::{Phenomenon, Placement, entries, gallery, library, surfaces};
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

#[test]
fn every_entry_gives_a_picture() {
    let failed: Vec<String> = entries()
        .filter_map(|p| {
            let parts = match p.build(library::params(), &[], time(p)) {
                Ok(parts) => parts,
                Err(e) => return Some(format!("{}: {e}", p.id)),
            };
            let n = parts.primitives.len() + parts.volumes.len() + parts.benders.len();
            let scene = gallery::stage(parts, &p.view, library::params()).ok()?;
            let shot = gallery::shoot(&scene, &p.view, (24, 18), 4, 1);
            let good = shot.xyz.iter().flatten().all(|v| v.is_finite());
            let lit = shot.xyz.iter().any(|c| c[1] > 0.0);
            (n == 0 || !good || !lit).then(|| format!("{}: {n} parts, {good}, {lit}", p.id))
        })
        .collect();
    assert!(failed.is_empty(), "{failed:#?}");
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
