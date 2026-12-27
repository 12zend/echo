//! Every lab has something that a monitor in a scene can show.
//!
//! Terms: PH-20-007, PH-31-017

use echo_cli::{lab, screen, setup};
use rayon::prelude::*;

#[test]
fn every_lab_has_a_picture() {
    let params = echo_phenomena::library::params();
    let failed: Vec<String> = lab::all_labs()
        .into_par_iter()
        .filter_map(|l| {
            let section = echo_cli::config::ScreenSection {
                lab: Some(l.id.into()),
                ..Default::default()
            };
            match screen::picture(&section, params, std::path::Path::new(".")) {
                Ok((w, h, p)) => {
                    let lit = p.iter().flatten().any(|v| *v > 0.01);
                    (p.len() != w * h || !lit).then(|| format!("{}: {w} x {h}, lit {lit}", l.id))
                }
                Err(e) => Some(format!("{}: {e}", l.id)),
            }
        })
        .collect();
    assert!(failed.is_empty(), "{failed:#?}");
}

#[test]
fn the_sample_scene_of_a_lab_can_be_built() {
    let text = screen::example("em.existing_s07_c.alfven")
        .unwrap()
        .replace("paths = 4000", "paths = 40")
        .replace("spp = 64", "spp = 1");
    let registry = echo_phenomena::library::registry();
    let extra = echo_params::Overrides::new();
    let (s, _) = setup::build_in_world(&text, std::path::Path::new("."), registry, &extra).unwrap();
    assert!(s.materials.iter().any(|m| m.contains("PH-21-008")));
    let wrong = text.replace("alfven", "alven");
    let e = setup::build_in_world(&wrong, std::path::Path::new("."), registry, &extra);
    assert!(e.err().unwrap().to_string().contains("alven"));
}
