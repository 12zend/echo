//! Measured data and laws as numbers for formulas: curves over the wavelength, pictures, thermal light.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use echo_core::formula::{Builder, Edge, Formula, Grid, Label, One, Op, Table, Two};
use echo_core::spectral::Spectrum;
use echo_core::units::Length;
use echo_params::ParamSet;
use echo_phenomena::{library, rgb};
use echo_studio::doc::{ColorSpace, ImageData};
use rayon::prelude::*;

/// Number of the input with the wavelength, nm.
pub const NM: u8 = 3;

/// Names and labels of the curves, by group.
pub fn curves() -> Vec<(&'static str, String, String)> {
    let mut out = Vec::new();
    for (id, label) in library::METALS {
        out.push((
            "金属の複素屈折率",
            format!("{id}.n"),
            format!("{label}の n"),
        ));
        out.push((
            "金属の複素屈折率",
            format!("{id}.k"),
            format!("{label}の k"),
        ));
    }
    for (id, label) in library::CLEARS {
        out.push(("透明な物の屈折率", id.into(), format!("{label}の n")));
    }
    for (id, label) in library::SURFACES {
        out.push(("反射率", id.into(), label.into()));
    }
    out.push(("光", "D65".into(), "昼の光 CIE D65（560 nm で 100）".into()));
    out
}

fn table(f: impl Fn(Length) -> f64) -> Arc<Table> {
    let nm = (0..=94).map(|i| 360.0 + 5.0 * f64::from(i));
    Arc::new(Table::Curve(
        nm.map(|x| [x, f(Length::new(x * 1e-9))]).collect(),
    ))
}

/// A curve over the wavelength by its name. The same name is the same table.
///
/// # Errors
/// Fails for unknown names.
pub fn curve(id: &str) -> Result<Arc<Table>, String> {
    static KEPT: Mutex<Option<HashMap<String, Arc<Table>>>> = Mutex::new(None);
    let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    let kept = kept.get_or_insert_default();
    if let Some(t) = kept.get(id) {
        return Ok(t.clone());
    }
    let known = |l: &[(&str, &str)], id: &str| l.iter().any(|x| x.0 == id);
    let spectrum = |s: Spectrum| table(|l| s.eval(l));
    let t = if id == "D65" {
        table(rgb::d65)
    } else if known(&library::CLEARS, id) {
        let g = library::clear(id)?;
        table(|l| g.refractive_index(l).unwrap_or(1.0))
    } else if known(&library::SURFACES, id) {
        spectrum(library::surface(id)?)
    } else {
        match id.rsplit_once('.') {
            Some((m, part @ ("n" | "k"))) if known(&library::METALS, m) => {
                let (n, k) = library::metal(m)?;
                spectrum(if part == "n" { n } else { k })
            }
            _ => return Err(format!("実測データ「{id}」はありません")),
        }
    };
    kept.insert(id.into(), t.clone());
    Ok(t)
}

/// Reflectance of a linear sRGB colour over the wavelength.
pub fn reflectance(c: [f64; 3]) -> Arc<Table> {
    table(|l| rgb::mix(c, rgb::basis_at(l)))
}

/// The three reflectances of which all others from red, green and blue are mixtures.
pub fn basis(k: usize) -> Arc<Table> {
    static B: std::sync::OnceLock<[Arc<Table>; 3]> = std::sync::OnceLock::new();
    B.get_or_init(|| std::array::from_fn(|k| table(|l| rgb::basis_at(l)[k])))[k].clone()
}

/// Colour of a reflectance over the wavelength under daylight, linear sRGB.
pub fn colour(f: impl Fn(f64) -> f64) -> [f32; 3] {
    let (mut sum, mut white) = ([0.0; 3], 0.0);
    for i in 0..=94 {
        let nm = 360.0 + 5.0 * f64::from(i);
        let l = Length::new(nm * 1e-9);
        let (d, c) = (rgb::d65(l), echo_core::spectral::cie1931_2deg().eval(l));
        let r = f(nm);
        (0..3).for_each(|k| sum[k] += r * d * c[k]);
        white += d * c[1];
    }
    let [x, y, z] = sum.map(|v| v / white);
    // IEC 61966-2-1
    [
        3.240_6 * x - 1.537_2 * y - 0.498_6 * z,
        -0.968_9 * x + 1.875_8 * y + 0.041_5 * z,
        0.055_7 * x - 0.204_0 * y + 1.057_0 * z,
    ]
    .map(|v| v as f32)
}

/// Luminance (cd/m²) of a radiance over the wavelength in W m⁻² sr⁻¹ nm⁻¹.
pub fn luminance(f: impl Fn(f64) -> f64) -> f64 {
    let y = (360..=830).map(|nm| {
        let x = f64::from(nm);
        let l = Length::new(x * 1e-9);
        f(x) * echo_core::spectral::cie1931_2deg().eval(l)[1]
    });
    echo_studio::render::build::K_M * y.sum::<f64>()
}

/// Adds the radiance of a black body, W m⁻² sr⁻¹ nm⁻¹, in the world of `params`. The temperature (K) is on the
/// stack, the wavelength in a register.
///
/// Terms: PH-08-059
pub fn planck(b: &mut Builder, params: &ParamSet, nm: u8) -> Result<(), String> {
    let c = echo_optmat::emission::planck::PlanckConstants::from_params(params)
        .map_err(|e| e.to_string())?;
    let (h, light, k) = (c.h.value(), c.c.value(), c.k_b.value());
    let before = b.in_use();
    let t = b.register()?;
    b.push(Op::Store(t));
    // hc / (λ k T)
    let x = |b: &mut Builder| {
        b.push(Op::Const(h * light / (k * 1e-9)));
        b.push(Op::Load(nm));
        b.push(Op::Load(t));
        b.push(Op::Two(Two::Mul));
        b.push(Op::Two(Two::Div));
    };
    let (cold, end): (Label, Label) = (b.label(), b.label());
    b.push(Op::Load(t));
    b.push(Op::Const(1.0));
    b.push(Op::Two(Two::Gt));
    b.unless(cold);
    // 2 h c² / λ⁵, per nm.
    b.push(Op::Const(2.0 * h * light * light * 1e45 * 1e-9));
    b.push(Op::Load(nm));
    b.push(Op::Const(5.0));
    b.push(Op::Two(Two::Pow));
    b.push(Op::Two(Two::Div));
    x(b);
    if !c.rayleigh_jeans {
        b.push(Op::One(One::Exp));
        b.push(Op::Const(1.0));
        b.push(Op::Two(Two::Sub));
    }
    b.push(Op::Two(Two::Div));
    if c.spd_exponent != 0.0 {
        b.push(Op::Load(nm));
        b.push(Op::Const(560.0));
        b.push(Op::Two(Two::Div));
        b.push(Op::Const(c.spd_exponent));
        b.push(Op::Two(Two::Pow));
        b.push(Op::Two(Two::Mul));
    }
    b.jump(end);
    b.land(cold);
    b.push(Op::Const(0.0));
    b.land(end);
    b.release(before);
    Ok(())
}

/// Picture for formulas, linear.
///
/// # Errors
/// Fails for files that are no pictures.
pub fn picture(image: &ImageData) -> Result<Arc<Table>, String> {
    let t = echo_studio::render::texture::linear(&image.encoded, ColorSpace::Srgb)
        .map_err(|e| format!("「{}」を読めません: {e}", image.name))?;
    Ok(Arc::new(Table::Image {
        width: t.width,
        texels: t.texels.iter().map(|p| [p[0], p[1], p[2]]).collect(),
    }))
}

/// Most cells of a grid.
const CELLS: f64 = 8e6;

/// Values of a formula at the middles of the cells of a box around the origin.
///
/// # Errors
/// Fails for boxes without a size, too many cells, and formulas of the wavelength.
pub fn sampled(f: &Formula, size: [f64; 3], cells: [f64; 3], edge: Edge) -> Result<Grid, String> {
    if size.iter().any(|s| !(s.is_finite() && *s > 0.0)) {
        return Err("箱の大きさは 0 より大きくしてください".into());
    }
    let cells = cells.map(|n| n.round().max(1.0));
    if cells.iter().product::<f64>() > CELLS {
        return Err("マスが多すぎます（全部で 8000000 まで）".into());
    }
    if f.uses(NM) {
        return Err("波長で変わる値は、マスに写し取れません。at( ) で波長を決めてください".into());
    }
    let mut g = Grid {
        cells: cells.map(|n| n as usize),
        size,
        edge,
        values: Vec::new(),
    };
    g.values = (0..g.cells.iter().product())
        .into_par_iter()
        .with_min_len(256)
        .map(|i| f.at(&g.middle(i)))
        .collect();
    Ok(g)
}

/// Formula that reads a grid at the place.
///
/// # Errors
/// Never fails for a grid.
pub fn over_place(g: Grid) -> Result<Formula, String> {
    let mut b = Builder::new();
    (0..3).for_each(|i| b.push(Op::Input(i)));
    b.table(Arc::new(Table::Grid(g)))?;
    b.done()
}

/// Formula of the wavelength that reads a table.
pub fn over_wavelength(t: Arc<Table>) -> Result<Formula, String> {
    let mut b = Builder::new();
    b.push(Op::Input(NM));
    b.table(t)?;
    b.done()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grids_take_values() {
        let mut b = Builder::new();
        b.push(Op::Input(0));
        let f = b.done().unwrap();
        let g = sampled(&f, [2.0, 1.0, 1.0], [4.0, 1.0, 2.0], Edge::Hold).unwrap();
        assert_eq!(g.values[..4], [-0.75, -0.25, 0.25, 0.75]);
        let back = over_place(g).unwrap();
        assert!((back.at(&[0.1, 0.0, 0.0]) - 0.1).abs() < 1e-12);
        assert!(sampled(&f, [0.0; 3], [1.0; 3], Edge::Hold).is_err());
        assert!(sampled(&f, [1.0; 3], [1e4; 3], Edge::Hold).is_err());
    }

    #[test]
    fn curves_have_their_names() {
        for (_, id, _) in curves() {
            let f = over_wavelength(curve(&id).unwrap()).unwrap();
            assert!(f.at(&[0.0, 0.0, 0.0, 550.0]) > 0.0, "{id}");
        }
        assert!(curve("Xx.n").is_err());
    }

    #[test]
    fn colours_come_back() {
        let c = [0.6, 0.3, 0.1];
        let f = over_wavelength(reflectance(c)).unwrap();
        let got = colour(|nm| f.at(&[0.0, 0.0, 0.0, nm]));
        for k in 0..3 {
            assert!((f64::from(got[k]) - c[k]).abs() < 3e-3, "{got:?}");
        }
    }

    #[test]
    fn a_black_body_shines_as_planck_says() {
        use echo_core::units::Temperature;
        use echo_optmat::emission::planck::{PlanckConstants, spectral_radiance};
        let params = library::params();
        let mut b = Builder::new();
        let nm = b.register().unwrap();
        b.push(Op::Input(NM));
        b.push(Op::Store(nm));
        b.push(Op::Input(0));
        planck(&mut b, params, nm).unwrap();
        let f = b.done().unwrap();
        let c = PlanckConstants::from_params(params).unwrap();
        for (t, x) in [(1200.0, 650.0), (5800.0, 500.0)] {
            let real = spectral_radiance(&c, Length::new(x * 1e-9), Temperature::new(t)).value();
            let got = f.at(&[t, 0.0, 0.0, x]) * 1e9;
            assert!((got / real - 1.0).abs() < 1e-9, "{got} {real}");
        }
        assert_eq!(f.at(&[0.0, 0.0, 0.0, 500.0]), 0.0);
    }
}
