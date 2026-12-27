//! Measured optical data that materials refer to by id. All tables are those of the repository
//! (`data/optics`, sources in the README files there), compiled into the application.

use std::sync::OnceLock;

use echo_core::spectral::Spectrum;
use echo_core::units::{Density, Length, Temperature};
use echo_optmat::dispersion::Glass;
use echo_optmat::metal::MetalIor;
use echo_optmat::natural::SurfaceTable;
use echo_optmat::transparent::WaterIor;
use echo_params::{Overrides, ParamSet, Registry};

use crate::rgb;

/// `(id, label)` of the metals.
pub const METALS: [(&str, &str); 8] = [
    ("Au", "金"),
    ("Ag", "銀"),
    ("Cu", "銅"),
    ("Fe", "鉄"),
    ("Ti", "チタン"),
    ("Cr", "クロム"),
    ("Al", "アルミニウム"),
    ("Hg", "水銀"),
];
/// `(id, label)` of the clear media.
pub const CLEARS: [(&str, &str); 4] = [
    ("N-BK7", "光学ガラス N-BK7"),
    ("fused_silica", "石英ガラス"),
    ("water", "水 (20 °C)"),
    ("ice", "氷"),
];
/// `(id, label)` of the surfaces with a complete visible range.
pub const SURFACES: [(&str, &str); 10] = [
    ("soil_playa_mud_2001", "乾いた泥"),
    ("sand_del2_dry", "砂（乾）"),
    ("sand_del2_wet", "砂（湿）"),
    ("rock_basalt_fresh", "玄武岩"),
    ("rock_limestone", "石灰岩"),
    ("leaf_oak_fresh", "オークの葉"),
    ("leaf_maple", "カエデの葉"),
    ("grass_lawn_green", "芝"),
    ("canopy_spruce_forest", "トウヒ林"),
    ("snow_melting_mSnw01a", "融けかけの雪"),
];

/// Measured `n(λ)`, `k(λ)` of a metal, or of the oxides `Fe2O3` and `TiO2`.
pub fn metal(id: &str) -> Result<(Spectrum, Spectrum), String> {
    let text = match id {
        "Au" => include_str!("../../../data/optics/metal/Au.csv"),
        "Ag" => include_str!("../../../data/optics/metal/Ag.csv"),
        "Cu" => include_str!("../../../data/optics/metal/Cu.csv"),
        "Fe" => include_str!("../../../data/optics/metal/Fe.csv"),
        "Ti" => include_str!("../../../data/optics/metal/Ti.csv"),
        "Cr" => include_str!("../../../data/optics/metal/Cr.csv"),
        "Al" => include_str!("../../../data/optics/metal/Al.csv"),
        "Hg" => include_str!("../../../data/optics/metal/Hg.csv"),
        // Oxides, for films.
        "Fe2O3" => include_str!("../../../data/optics/metal/Fe2O3.csv"),
        "TiO2" => include_str!("../../../data/optics/metal/TiO2.csv"),
        _ => return Err(format!("未知の金属: {id}")),
    };
    let m = MetalIor::from_csv_str(id, text).map_err(|e| e.to_string())?;
    let at = |l| m.ior_at(l).map_err(|e| e.to_string());
    at(Length::new(360e-9))?;
    at(Length::new(830e-9))?;
    Ok((
        rgb::sampled(|l| at(l).map_or(0.0, |i| i.n)),
        rgb::sampled(|l| at(l).map_or(0.0, |i| i.k)),
    ))
}

/// Measured dispersion of a clear medium.
pub fn clear(id: &str) -> Result<Glass, String> {
    match id {
        "N-BK7" => Glass::from_toml_str(include_str!("../../../data/optics/glass/N-BK7.toml"))
            .map_err(|e| e.to_string()),
        "fused_silica" => {
            Glass::from_toml_str(include_str!("../../../data/optics/glass/fused_silica.toml"))
                .map_err(|e| e.to_string())
        }
        "water" => {
            let w =
                WaterIor::from_toml_str(include_str!("../../../data/optics/liquid/water_r97.toml"))
                    .map_err(|e| e.to_string())?;
            // 20 °C and the density used by the D1 scene, 998.2 kg/m³.
            let n = move |l: Length| {
                w.refractive_index(l, Temperature::new(293.15), Density::new(998.2))
                    .unwrap_or(f64::NAN)
            };
            Ok(Glass::from_function("water", [0.3, 0.9], n))
        }
        // Warren & Brandt (2008).
        "ice" => {
            let t = echo_optmat::transparent::table::SpectralTable::from_csv_str(include_str!(
                "../../../data/optics/liquid/ice_warren2008.csv"
            ))
            .map_err(|e| e.to_string())?;
            let n = move |l: Length| t.n_at(l).unwrap_or(f64::NAN);
            Ok(Glass::from_function("ice", [0.3, 0.9], n))
        }
        _ => Err(format!("未知の透明体: {id}")),
    }
}

/// Measured reflectance of a surface, held constant beyond the ends of its table.
pub fn surface(id: &str) -> Result<Spectrum, String> {
    let t = SurfaceTable::load().map_err(|e| e.to_string())?;
    let v = t.node_values(id).map_err(|e| e.to_string())?;
    let points: Vec<(Length, f64)> = t
        .wavelengths_nm()
        .iter()
        .zip(v)
        .filter_map(|(&nm, v)| Some((Length::new(nm * 1e-9), (*v)?.clamp(0.0, 1.0))))
        .collect();
    Spectrum::new(&points).map_err(|e| e.to_string())
}

/// The default parameters of `params/`.
pub fn params() -> &'static ParamSet {
    static SET: OnceLock<ParamSet> = OnceLock::new();
    SET.get_or_init(|| {
        registry()
            .with_overrides(&Overrides::new())
            .expect("the defaults are valid")
    })
}

/// The parameter definitions of `params/`.
pub fn registry() -> &'static Registry {
    static SET: OnceLock<Registry> = OnceLock::new();
    SET.get_or_init(|| {
        Registry::from_toml_strs(&include!(concat!(env!("OUT_DIR"), "/params.rs")))
            .expect("the parameter files are checked by the repository tests")
    })
}

/// Linear sRGB of the normal-incidence reflectance of a measured metal under D65.
pub fn metal_color(id: &str) -> [f64; 3] {
    use echo_core::spectral::cie1931_2deg;
    use echo_observer::output::color::xyz_to_linear_srgb;
    let Ok((n, k)) = metal(id) else {
        return [0.0; 3];
    };
    let (mut xyz, mut y) = ([0.0; 3], 0.0);
    for nm in (360..=830).step_by(5) {
        let l = Length::new(f64::from(nm) * 1e-9);
        let (n, k) = (n.eval(l), k.eval(l));
        let r = ((n - 1.0).powi(2) + k * k) / ((n + 1.0).powi(2) + k * k);
        let (c, e) = (cie1931_2deg().eval(l), rgb::d65(l));
        y += c[1] * e;
        for i in 0..3 {
            xyz[i] += c[i] * e * r;
        }
    }
    xyz_to_linear_srgb(xyz.map(|v| v / y))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_entry_loads_over_the_visible_range() {
        for (id, _) in METALS {
            assert!(metal(id).is_ok(), "{id}");
        }
        for (id, _) in CLEARS {
            let g = clear(id).unwrap();
            for nm in [360.0, 830.0] {
                let n = g.refractive_index(Length::new(nm * 1e-9)).unwrap();
                assert!((1.3..1.6).contains(&n), "{id}: {n}");
            }
        }
        for (id, _) in SURFACES {
            let s = surface(id).unwrap();
            assert!((0.0..=1.0).contains(&s.eval(Length::new(550e-9))), "{id}");
        }
        assert!(!params().get::<Length>("astro.au").unwrap().value().is_nan());
    }

    #[test]
    fn metal_colours_are_warm_for_gold_and_copper() {
        let [r, g, b] = metal_color("Au");
        assert!(r > g && g > b && b < 0.5, "{r} {g} {b}");
        let s = metal_color("Ag");
        assert!(s.iter().all(|&x| x > 0.85), "{s:?}");
    }
}
