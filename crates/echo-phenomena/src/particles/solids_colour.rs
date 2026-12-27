//! Clear crystals that defects have coloured.
//!
//! Terms: PH-22-006

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::Length;
use echo_solidstate::crystals::defect::f_center_optical_depth;

use super::crystals::{SODIUM, cube, gem, quartz_index, striated_quartz, surf, turned};
use super::faces::{backdrop, polygons};
use crate::gallery::{Light, View};
use crate::places::upright;
use crate::shapes::v;
use crate::surfaces::band;
use crate::{Cx, Group, Parts, Phenomenon, input, stuff};

/// Salt with the distance of neighbouring ions (nm), its index at 589 nm and the full width of the band of
/// its F centre at room temperature (eV). Handbook values, unverified.
struct Salt {
    ions: f64,
    index: f64,
    width: f64,
}

const NACL: Salt = Salt {
    ions: 0.2820,
    index: 1.544,
    width: 0.46,
};
const KCL: Salt = Salt {
    ions: 0.3147,
    index: 1.490,
    width: 0.36,
};
const KBR: Salt = Salt {
    ions: 0.3298,
    index: 1.560,
    width: 0.35,
};

/// Centre of the F band, m: an electron in the box that a missing ion leaves absorbs at a wavelength that
/// grows with the box as `d^1.84` (Mollwo 1931, Ivey 1947), from the band of sodium chloride.
fn f_band(cx: &Cx, salt: &Salt) -> Result<f64, String> {
    Ok(cx.si("solid.defect.f_center_wavelength")? * (salt.ions / NACL.ions).powf(1.84))
}

/// Cross section (m²) at the middle of a Gaussian band by Smakula's rule: the area of the band is
/// `e² h / (4 ε₀ m c)` times the oscillator strength (0.8) and the local field `(n² + 2)²/(9 n)`.
fn cross_section(cx: &Cx, salt: &Salt) -> Result<f64, String> {
    // 1.0976e-20 m² eV, from the constants.
    let e = cx.si("const.e")?;
    let area = {
        let (eps, m) = (8.854_187_8e-12, 9.109_383_7e-31);
        e * cx.si("const.h")? / (4.0 * eps * m * cx.si("const.c")?)
    };
    let field = (salt.index.powi(2) + 2.0).powi(2) / (9.0 * salt.index);
    let w = salt.width / (2.0 * 2f64.ln().sqrt());
    Ok(area * 0.8 * field / (PI.sqrt() * w))
}

/// Absorption (1/m) of `density` F centres per m³.
///
/// Terms: PH-22-006
fn absorption(cx: &Cx, salt: &Salt, density: f64, l: Length) -> Result<f64, String> {
    if density <= 0.0 {
        return Ok(0.0);
    }
    f_center_optical_depth(
        l.value() * 1e9,
        density,
        Length::new(1.0),
        f_band(cx, salt)? * 1e9,
        salt.width / (2.0 * 2f64.ln().sqrt()),
        cross_section(cx, salt)?,
        cx.si("const.h")?,
        cx.si("const.c")?,
        cx.si("const.e")?,
    )
    .map_err(|e| e.to_string())
}

fn colour_centres(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x2206);
    let density = cx.get("density") * 1e21;
    let mut parts = vec![backdrop(
        0.30,
        stuff::linen([0.62, 0.61, 0.58], 0.0005, 21)?,
    )?];
    // In front: cleaved salts, the first without centres.
    let salts = [(&NACL, 0.0), (&NACL, 1.0), (&KCL, 1.0), (&KBR, 1.0)];
    for (i, (salt, share)) in salts.into_iter().enumerate() {
        let u = |k| rng.uniform_f64(i as u32, 0, k);
        let half = 0.0068 + 0.0012 * u(10);
        let p = polygons(&cube(half, u, i == 2));
        let low = p.iter().flatten().map(|q| q.y).fold(0.0, f64::min);
        let at = v(-0.033 + 0.022 * i as f64, 3e-5 - low, 0.012 + 0.006 * u(11));
        let p = turned(p, &upright(v(0.0, 1.0, 0.0), 0.35 + 0.5 * u(12)), at);
        let a = |l: Length| 0.3 + absorption(cx, salt, share * density, l).unwrap_or(f64::NAN);
        parts.push(surf(&p).with(gem("salt", salt.index, a, 1.0)?)?);
    }
    // Behind: points of quartz sawn off at the foot; clear, smoky, amethyst.
    let dose = cx.get("dose");
    let smoky = [
        (band(460.0, 70.0), 95.0),
        (band(620.0, 95.0), 55.0),
        (band(380.0, 40.0), 120.0),
    ];
    let violet = [(band(545.0, 48.0), 75.0), (band(357.0, 45.0), 60.0)];
    for i in 0..3u32 {
        let u = |k| rng.uniform_f64(i, 1, k);
        let r = 0.0078 + 0.0014 * u(10);
        let p = striated_quartz(r, r * (3.0 + 1.2 * u(11)), seed + 40 + u64::from(i), u);
        let at = v(-0.029 + 0.027 * f64::from(i), 3e-5, -0.016 + 0.006 * u(12));
        let p = turned(p, &upright(v(0.0, 1.0, 0.0), 2.0 * u(13)), at);
        let list: &[(echo_core::spectral::Spectrum, f64)] = match i {
            0 => &[],
            1 => &smoky,
            _ => &violet,
        };
        let a = |l: Length| 0.4 + dose * list.iter().map(|(b, k)| k * b.eval(l)).sum::<f64>();
        parts.push(surf(&p).with(gem("quartz", quartz_index(SODIUM), a, 1.5)?)?);
    }
    Ok(parts.into())
}

/// Salts and quartz with colour centres.
pub(in crate::particles) const COLOUR_CENTRES: Phenomenon = Phenomenon {
    id: "colour_centres",
    label: "色中心で色のついた結晶",
    group: Group::Earth,
    terms: &["PH-22-006"],
    about: "手前は左から、無色の岩塩、色中心（陰イオンの抜けた穴に入った電子）のある岩塩・塩化カリウム・臭化カリウム。吸収の波長はイオンの間隔の 1.84 乗に比例し（モルウォ・アイヴィの式）、強さはスマクラの式で濃度から求める。奥は水晶、放射線で色のついた煙水晶、紫水晶で、この三つの吸収の帯の形と強さは代表値（未照合）。大きさと向きは乱数。屈折率は波長で変えない",
    inputs: &[
        input("density", "塩の色中心の濃度", "10¹⁵ cm⁻³", 6.0, 0.0, 100.0),
        input("dose", "水晶の色の濃さ", "1", 1.0, 0.0, 5.0),
        input("seed", "形の種", "1", 1.0, 0.0, 999.0),
    ],
    duration: None,
    view: View::new([0.01, 0.085, 0.17], [0.0, 0.0145, 0.0], 25.0, Light::Studio),
    build: colour_centres,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::library;

    fn cx() -> Cx<'static> {
        Cx::new(library::params(), COLOUR_CENTRES.inputs, &[], 0.0).unwrap()
    }

    /// Measured F bands at room temperature: KCl 560 nm, KBr 625 nm (textbook values, unverified).
    #[test]
    fn the_band_moves_with_the_size_of_the_hole() {
        let cx = cx();
        for (salt, nm) in [(&KCL, 560.0), (&KBR, 625.0)] {
            let l = f_band(&cx, salt).unwrap() * 1e9;
            assert!((l / nm - 1.0).abs() < 0.03, "{l} {nm}");
        }
    }

    /// The practical form of Smakula's rule: `N f = 0.87e17 n/(n² + 2)² α W` (cm⁻³, cm⁻¹, eV; Gaussian band).
    #[test]
    fn strength_follows_smakula() {
        let cx = cx();
        for salt in [&NACL, &KCL, &KBR] {
            let peak = Length::new(f_band(&cx, salt).unwrap());
            let alpha = absorption(&cx, salt, 1e22, peak).unwrap() / 100.0;
            let n = salt.index;
            let count = 0.87e17 * n / (n * n + 2.0).powi(2) * alpha * salt.width / 0.8;
            assert!((count / 1e16 - 1.0).abs() < 0.02, "{count}");
        }
    }
}
