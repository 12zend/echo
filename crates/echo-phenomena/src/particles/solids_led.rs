//! Chip of a light-emitting diode in its reflector, before the resin is cast.
//!
//! Terms: PH-22-004, PH-22-005

use std::sync::Arc;

use echo_core::spectral::Spectrum;
use echo_core::units::SpectralRadiance;
use echo_light::integrator::Material;
use echo_light::integrator::texture::{Image, Placement, SpectralMap, Wrap};
use echo_solidstate::electrons::band::{conductivity, varshni_gap};

use super::faces::backdrop;
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, v};
use crate::surfaces::{matte, metal};
use crate::{Cx, Group, Parts, Phenomenon, flat, input, rgb};

/// Side of the chip, its height and the radius of the contact on top, m.
const CHIP: [f64; 3] = [0.35e-3, 0.22e-3, 0.055e-3];

/// Band gap in eV of (AlₓGa₁₋ₓ)₀.₅In₀.₅P at `kelvin`: 1.90 + 0.61 x at 300 K while it is direct (Prins et al.
/// 1995), and the shift of InP with the temperature (Varshni; 0.363 meV/K, 162 K). Unverified.
fn gap(share: f64, kelvin: f64) -> Result<f64, String> {
    let (alpha, beta) = (3.63e-4, 162.0);
    let zero = 1.90 + 0.61 * share + alpha * 300.0 * 300.0 / (300.0 + beta);
    varshni_gap(kelvin, zero, alpha, beta, 1.0).map_err(|e| e.0)
}

/// Photons per energy from carriers that recombine across the gap: `√(E − E_g) exp(−(E − E_g)/kT)`, as
/// power per wavelength (1/m) with the integral 1.
fn line(gap_ev: f64, kt_ev: f64, hc_ev: f64) -> Result<Spectrum, String> {
    let raw = |l: f64| {
        let e = hc_ev / l;
        let x = (e - gap_ev) / kt_ev;
        // Disorder of the alloy rounds the edge below the gap (Urbach tail of 8 meV, unverified).
        let shape = if x > 0.5 {
            x.sqrt() * (-x).exp()
        } else {
            0.5f64.sqrt() * (-0.5f64).exp() * ((e - gap_ev - 0.5 * kt_ev) / 0.008).exp()
        };
        shape * e / (l * l)
    };
    let sum: f64 = (360..830).map(|nm| raw(f64::from(nm) * 1e-9) * 1e-9).sum();
    // Every nanometre: the line is narrow.
    let points: Vec<(f64, f64)> = (360..=830)
        .map(|nm| (f64::from(nm), raw(f64::from(nm) * 1e-9) / sum))
        .collect();
    crate::spectrum(&points)
}

/// Holes per m³ that `acceptors` of the depth `depth_ev` give: `p²/(N − p) = N_v/4 · exp(−E_a/kT)`. For a gap
/// so wide that no electrons cross it.
///
/// Terms: PH-22-005
fn holes(acceptors: f64, nv: f64, depth_ev: f64, kt_ev: f64) -> f64 {
    let k = 0.25 * nv * (-depth_ev / kt_ev).exp();
    2.0 * acceptors / (1.0 + (1.0 + 4.0 * acceptors / k).sqrt())
}

/// Hole conductivity (S/m) of the p-type window layer with `acceptors` per m³: GaP with magnesium (density of
/// states 1.9e25 m⁻³, depth 54 meV, hole mobility 75 cm²/(V s); typical values, unverified).
///
/// Terms: PH-22-005
fn window(cx: &Cx, acceptors: f64, kelvin: f64) -> Result<f64, String> {
    let q = cx.si("const.e")?;
    let kt = cx.si("const.k_B")? * kelvin / q;
    let p = holes(acceptors, 1.9e25, 0.054, kt);
    conductivity(0.0, p, 0.011, 0.0075, q).map_err(|e| e.0)
}

/// Length (m) over which the current spreads sideways in a layer of the conductivity `sigma` and the
/// thickness `t` before it enters the junction with the density `j0` (Thompson 1980; Schubert, *Light-
/// Emitting Diodes*, ch. 8): `√(t σ n kT / (q J₀))`.
fn spreading(sigma: f64, t: f64, j0: f64, kt_ev: f64) -> f64 {
    (t * sigma * IDEALITY * kt_ev / j0).sqrt()
}

const IDEALITY: f64 = 2.0;

/// Current density at the distance `x` from the edge of the contact, over that below it.
fn share(x: f64, ls: f64) -> f64 {
    let s = 2f64.sqrt();
    2.0 / (x.max(0.0) / ls + s).powi(2)
}

/// Mean of [`share`] over the chip.
fn mean_share(ls: f64) -> f64 {
    let n = 80;
    let at = |i: usize| CHIP[0] * ((i as f64 + 0.5) / n as f64 - 0.5);
    (0..n * n)
        .map(|k| share(at(k % n).hypot(at(k / n)) - CHIP[2], ls))
        .sum::<f64>()
        / (n * n) as f64
}

fn led_chip(cx: &Cx) -> Result<Parts, String> {
    let kelvin = cx.get("temperature") + 273.15;
    let q = cx.si("const.e")?;
    let kt = cx.si("const.k_B")? * kelvin / q;
    let hc = cx.si("const.h")? * cx.si("const.c")? / q;
    let eg = gap(cx.get("aluminium"), kelvin)?;
    let current = cx.get("current") * 1e-3;
    let sigma = window(cx, 10f64.powf(cx.get("acceptors")) * 1e6, kelvin)?;
    let area = CHIP[0] * CHIP[0];
    // The spreading depends on the density below the contact, which depends on the spreading.
    let mut ls = 1e-4;
    for _ in 0..60 {
        let j0 = current.max(1e-9) / area / mean_share(ls);
        ls = 0.5 * (ls + spreading(sigma, cx.get("window") * 1e-6, j0, kt));
    }
    // Light that leaves: the photon energy times the current times the external quantum efficiency.
    let power = current * (eg + 0.5 * kt) * cx.get("efficiency");
    let sides = 4.0 * CHIP[0] * CHIP[1];
    let light = line(eg, kt, hc)?;
    let to_sides = 0.45;
    let pi = std::f64::consts::PI;
    let top_level = power * (1.0 - to_sides) / (pi * area) / mean_share(ls);
    let side_level = power * to_sides / (pi * sides);

    let foot = 3.0e-3;
    let floor = foot + 0.25e-3;
    let high = floor + CHIP[1];
    let half = 0.5 * CHIP[0];
    // Upper face with the pattern of the current.
    let px = 256usize;
    let texels = (0..px * px)
        .map(|k| {
            let at = |i: usize| CHIP[0] * ((i as f64 + 0.5) / px as f64 - 0.5);
            let r = at(k % px).hypot(at(k / px));
            let on = if r > CHIP[2] {
                share(r - CHIP[2], ls)
            } else {
                0.0
            };
            [on as f32, 0.0, 0.0, 1.0]
        })
        .collect();
    let lid = Surf::grid(1, 1, false, |a, b| {
        v(CHIP[0] * (a - 0.5), high, CHIP[0] * (0.5 - b))
    });
    let uvs = lid
        .t
        .iter()
        .map(|t| {
            t.map(|i| {
                let p = lid.v[i as usize];
                [(p.x / CHIP[0] + 0.5) as f32, (p.z / CHIP[0] + 0.5) as f32]
            })
        })
        .collect::<Vec<_>>();
    let map = SpectralMap {
        placement: Placement {
            image: Arc::new(Image::new(px, px, texels).ok_or("size")?),
            uvs: Arc::new(uvs),
            transform: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            wrap: [Wrap::Clamp; 2],
        },
        basis: Arc::new([light.clone(), flat(0.0), flat(0.0)]),
    };
    let crystal = [0.30, 0.17, 0.10];
    let lid = lid.with(
        matte(crystal)
            .with_emission(SpectralRadiance::new(top_level))
            .with_emission_map(map),
    )?;
    let mut walls = Surf::default();
    for k in 0..4 {
        let (s, c) = (0.5 * pi * f64::from(k)).sin_cos();
        walls.add(Surf::grid(1, 1, false, |a, b| {
            let p = v(CHIP[0] * (a - 0.5), floor + CHIP[1] * b, half);
            v(p.x * c + p.z * s, p.y, p.z * c - p.x * s)
        }));
    }
    let glow = rgb::sampled(|l| side_level * light.eval(l));
    let walls = walls.with(matte(crystal).with_emission_spectrum(glow))?;

    // Lead frame: a stamped post with a conical cup, and the other lead beside it. Silver plate.
    let mm = |r: f64, y: f64| (r * 1e-3, foot + y * 1e-3);
    let cup = Surf::lathe(
        &[
            mm(0.62, -3.0),
            mm(0.62, -0.5),
            mm(0.70, -0.42),
            mm(0.98, -0.05),
            mm(1.02, 0.02),
            mm(1.02, 0.60),
            mm(1.00, 0.64),
            mm(0.86, 0.64),
            mm(0.83, 0.62),
            mm(0.42, 0.265),
            mm(0.36, 0.25),
            mm(0.0, 0.25),
        ],
        128,
    );
    let post_x = 1.9e-3;
    let post_top = foot + 0.75e-3;
    let post = Surf::block(
        v(post_x - 0.45e-3, 0.0, -0.3e-3),
        v(post_x + 0.45e-3, post_top, 0.3e-3),
        0.04e-3,
    );
    let plate = silver;
    let mut gold = Surf::lathe(
        &[
            (CHIP[2], high),
            (CHIP[2], high + 2e-6),
            (0.044e-3, high + 2.5e-6),
            (0.047e-3, high + 10e-6),
            (0.040e-3, high + 24e-6),
            (0.016e-3, high + 30e-6),
            (0.0, high + 30e-6),
        ],
        64,
    );
    // Bonded wire of 25 µm: up from the ball, over, and down to a flat stitch on the post.
    let (a, b) = (v(0.0, high + 28e-6, 0.0), v(1.62e-3, post_top + 8e-6, 0.0));
    let path: Vec<V> = (0..=80)
        .map(|i| {
            let t = f64::from(i) / 80.0;
            // Cubic curve: upright at the ball, nearly flat at the post.
            let (p, q) = (a + v(0.02e-3, 0.95e-3, 0.0), b + v(-0.75e-3, 0.62e-3, 0.0));
            let s = 1.0 - t;
            a * (s * s * s) + p * (3.0 * s * s * t) + q * (3.0 * s * t * t) + b * (t * t * t)
        })
        .collect();
    gold.add(Surf::tube(
        &path,
        20,
        |i| {
            if i > 77 { 9e-6 } else { 12.5e-6 }
        },
    ));

    // Lamp of the photographer: a soft box above on the left.
    let lamp = cx.get("lamp");
    let soft = rgb::sampled(|l| lamp * rgb::d65(l) * 1.62e10 / 100.0);
    let panel = Surf::grid(1, 1, false, |a, b| {
        v(-0.030 + 0.024 * a, 0.018 + 0.012 * a, 0.012 - 0.026 * b)
    });
    let mut parts = vec![
        lid,
        walls,
        cup.round(plate()?)?,
        post.with(plate()?)?,
        gold.round(metal("Au", 0.12)?)?,
        backdrop(0.02, matte([0.16, 0.17, 0.19]))?,
    ];
    // White card on the right that sends some of it back.
    let card = Surf::grid(1, 1, false, |a, b| {
        v(0.016 + 0.004 * a, 0.014 * b, 0.016 - 0.024 * a)
    });
    let back = rgb::sampled(|l| 0.12 * lamp * rgb::d65(l) * 1.62e10 / 100.0);
    if lamp > 0.0 {
        parts.push(card.with(matte([0.0; 3]).with_emission_spectrum(back))?);
        parts.push(panel.with(matte([0.0; 3]).with_emission_spectrum(soft))?);
    }
    Ok(parts.into())
}

fn silver() -> Result<Material, String> {
    metal("Ag", 0.13)
}

/// Light-emitting diode.
pub(in crate::particles) const LED: Phenomenon = Phenomenon {
    id: "led_chip",
    label: "光る半導体（LED のチップ）",
    group: Group::Light,
    terms: &["PH-22-004", "PH-22-005"],
    about: "樹脂を入れる前の赤い LED。0.35 mm の AlGaInP のチップが銀めっきの反射皿の底で光り、金の細線が上の電極につながる。色はバンドギャップ（アルミニウムの割合と温度で決まる）と熱で広がった電子の分布から、明るさは電流と量子効率から求める。上の層の電気伝導率をドーピング濃度から求め、電流の広がる長さで明るさのむらが決まる。濃度を下げると電極のまわりだけが光る。側面から出る光の割合 0.45 と外部量子効率は代表値（未照合）。チップの中での光の往復は計算せず、出る面で一様に広がるとした。撮影用の白い照明を左上に、弱い照り返しを右に置く",
    inputs: &[
        input("current", "電流", "mA", 2.0, 0.0, 50.0),
        input("aluminium", "アルミニウムの割合 x", "1", 0.08, 0.0, 0.5),
        input("temperature", "温度", "°C", 25.0, -100.0, 120.0),
        input(
            "acceptors",
            "上の層のドーピング濃度（10 の何乗）",
            "cm⁻³",
            18.0,
            15.5,
            19.0,
        ),
        input("window", "上の層の厚さ", "µm", 8.0, 1.0, 60.0),
        input("efficiency", "外部量子効率", "1", 0.08, 0.0, 0.6),
        input(
            "lamp",
            "照明の明るさ（1 で 100 万 cd/m²）",
            "1",
            0.25,
            0.0,
            10.0,
        ),
    ],
    duration: None,
    view: View::new(
        [-0.0022, 0.0088, 0.0088],
        [0.0005, 0.0033, 0.0],
        14.5,
        Light::Void,
    ),
    build: led_chip,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::library;
    use echo_core::units::Length;
    use echo_solidstate::electrons::band::equilibrium_carriers;

    fn cx() -> Cx<'static> {
        Cx::new(library::params(), LED.inputs, &[], 0.0).unwrap()
    }

    /// A line `√x e^(−x)` has its peak at `E_g + kT/2` and, in energy, the width 1.80 kT.
    #[test]
    fn the_line_has_the_thermal_width() {
        let (kt, hc) = (0.025_69, 1.239_842e-6);
        let eg = gap(0.08, 298.15).unwrap();
        let s = line(eg, kt, hc).unwrap();
        let photons = |e: f64| s.eval(Length::new(hc / e)) / e.powi(3);
        let peak = (0..4000)
            .map(|i| eg - 0.05 + 5e-5 * f64::from(i))
            .max_by(|a, b| photons(*a).total_cmp(&photons(*b)))
            .unwrap();
        assert!((peak - eg - 0.5 * kt).abs() < 0.004, "{peak} {eg}");
        // The red of such diodes: 620 to 650 nm.
        assert!((615.0..655.0).contains(&(hc / peak * 1e9)));
        // Integral over the band is 1.
        let sum: f64 = (360..830)
            .map(|nm| s.eval(Length::new(f64::from(nm) * 1e-9)) * 1e-9)
            .sum();
        assert!((sum - 1.0).abs() < 0.02, "{sum}");
    }

    /// GaP with 10¹⁸ acceptors per cm³ has a resistivity of some 0.01 to 0.1 Ω cm; less doping, less current
    /// beside the contact.
    #[test]
    fn doping_spreads_the_current() {
        let cx = cx();
        let s = window(&cx, 1e24, 298.15).unwrap();
        assert!((3e-4..3e-3).contains(&(1.0 / s)), "{} ohm m", 1.0 / s);
        let ls = |n: f64| spreading(window(&cx, n, 298.15).unwrap(), 8e-6, 4e4, 0.0257);
        // Four times the ionized acceptors double the length; at 10²¹ and 10²² per m³ nearly all are.
        assert!((ls(4e21) / ls(1e21) - 2.0).abs() < 0.05);
        assert!((share(0.0, 1e-4) - 1.0).abs() < 1e-12);
    }

    /// The holes are those of the full neutrality equation, solved for a gap of 1.4 eV.
    #[test]
    fn holes_satisfy_neutrality() {
        let (q, kb) = (1.602_176_634e-19, 1.380_649e-23);
        for n in [1e22, 1e24, 1e25] {
            let full =
                equilibrium_carriers(1.8e25, 1.9e25, 1.4 * q, 0.0, 0.054 * q, 0.0, n, 300.0, kb)
                    .unwrap()
                    .1;
            let p = holes(n, 1.9e25, 0.054, kb * 300.0 / q);
            assert!((p / full - 1.0).abs() < 1e-6, "{p} {full}");
        }
    }
}
