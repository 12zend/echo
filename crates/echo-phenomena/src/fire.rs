//! Flames, glowing metal and sparks.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_atmos::air::{Obstacle, Place, Source};
use echo_chem::combustion::diffusion::{buoyant, hankel, mixture, soot};
use echo_core::rng::Rng;
use echo_core::spectral::Spectrum;
use echo_core::units::Quantity;
use echo_light::integrator::extended::{ScalarField, Volume, VolumeEmission};
use echo_light::volume::heterogeneous::Lattice;

use crate::air::{LAMP_HEAT, SOOT, smoke, warm_body};
use crate::fields::{cloud, tabulate};
use crate::gallery::{Light, View};
use crate::gas::{Rise, mapped, rise};
use crate::shapes::{Surf, V, v};
use crate::surfaces::{bare, glow, layer, matte, metal, oxide_thickness, oxidised};
use crate::{Cx, Group, Parts, Phenomenon, flat, input, library, phases, rgb};

fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

/// Absorption of soot per unit volume share, 1/m.
fn soot_absorption() -> Spectrum {
    rgb::sampled(|l| {
        soot::rayleigh_absorption_coefficient(Quantity::new(1e-6), l)
            .map_or(0.0, |k| k.value() * 1e6)
    })
}

/// Hot soot: the volume share and the temperature on lattices.
pub(crate) fn sooty(cx: &Cx, share: Lattice, kelvin: Lattice) -> Result<Volume, String> {
    // Soot grains are far below the wavelength: they absorb and hardly scatter.
    Ok(
        cloud(share, soot_absorption(), flat(0.0), phases::hg(0.0)?)?
            .with_emission(VolumeEmission::Thermal(Arc::new(kelvin), cx.planck()?)),
    )
}

/// Bands of excited radicals in a hydrocarbon flame: centre and width (nm), weight.
///
/// CH* at 431 and 390 nm, C2* (Swan) at 473, 516 and 563 nm. The C2* share grows with the fuel.
fn radicals(ratio: f64) -> Vec<(f64, f64, f64)> {
    let swan = ((ratio - 0.7) / 0.5).clamp(0.05, 2.5);
    vec![
        (431.4, 4.0, 1.0),
        (388.9, 3.0, 0.15),
        (473.7, 5.0, 0.25 * swan),
        (516.5, 5.0, 0.8 * swan),
        (563.5, 6.0, 0.35 * swan),
    ]
}

/// Spectrum of the bands whose integral over the wavelength is `total`.
fn bands(list: &[(f64, f64, f64)], total: f64) -> Spectrum {
    let sum: f64 = list.iter().map(|b| b.2).sum();
    rgb::sampled(|l| {
        let nm = l.value() * 1e9;
        list.iter()
            .map(|&(c, s, w)| {
                let g = (-0.5 * ((nm - c) / s).powi(2)).exp() / (s * 1e-9 * (2.0 * PI).sqrt());
                total * w / sum * g
            })
            .sum()
    })
}

/// Light that a region gives off, `field · spectrum`.
fn shining(field: Lattice, light: Spectrum) -> Result<Volume, String> {
    let field = Arc::new(field);
    Ok(
        cloud((*field).clone(), flat(0.0), flat(0.0), phases::hg(0.0)?)?
            .with_emission(VolumeEmission::Field(field, light)),
    )
}

/// Density of soot (kg/m³) and diameter of its grains (m); typical, unverified.
const SOOT_DENSITY: f64 = 1800.0;
const GRAIN: f64 = 30e-9;

/// Mass (kg m⁻² s⁻¹) that oxygen of the partial pressure `oxygen` (atm) burns off soot at `kelvin`: Nagle
/// & Strickland-Constable (1962), Proc. 5th Conf. on Carbon. Coefficients as commonly quoted, not checked
/// against the paper.
///
/// Terms: PH-12-005, PH-12-008
fn soot_burning(kelvin: f64, oxygen: f64) -> f64 {
    if oxygen <= 0.0 {
        return 0.0;
    }
    // cal/mol, g cm⁻² s⁻¹.
    let rate = |a: f64, e: f64| a * (-e / (1.987 * kelvin)).exp();
    let (ka, kb) = (rate(20.0, 30_000.0), rate(4.46e-3, 15_200.0));
    let (kt, kz) = (rate(1.51e5, 97_000.0), rate(21.3, -4_100.0));
    let quick = 1.0 / (1.0 + kt / (kb * oxygen));
    let moles = ka * oxygen / (1.0 + kz * oxygen) * quick + kb * oxygen * (1.0 - quick);
    12.0 * moles * 10.0
}

fn candle(cx: &Cx) -> Result<Parts, String> {
    let soot_share = cx.get("soot") * 1e-6;
    let wax = 0.06;
    let base = wax + 0.008;
    let jet = buoyant::BuoyantJet::new(
        Quantity::new(0.0014),
        Quantity::new(cx.get("speed")),
        Quantity::new(1.0e-4),
        Quantity::new(1700.0),
        Quantity::new(300.0),
    )
    .map_err(text)?;
    let stoich = mixture::METHANE.stoichiometric_mixture_fraction();
    let zs = stoich.value();
    let tall = jet.flame_height(stoich).map_err(text)?.value();
    let table = hankel::SimilarityTable::new(8.0, 0.05, 2e-3, 0.1).map_err(text)?;
    let step = 1.25 * tall / 160.0;
    let rows = (0..160)
        .map(|j| {
            let z = Quantity::new(step * (f64::from(j) + 0.5));
            let r = jet.radius(z).map_err(text)?.value();
            Ok((r, jet.row(&table, z).map_err(text)?))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let mix = |p: V| {
        let y = p.y - base;
        if y < 0.0 {
            return 0.0;
        }
        let (r, row) = &rows[((y / step) as usize).min(159)];
        table.interpolate(row, (p.x * p.x + p.z * p.z).sqrt() / r)
    };
    let streams = mixture::Streams {
        fuel_temperature: Quantity::new(800.0),
        oxidiser_temperature: Quantity::new(300.0),
        adiabatic_flame_temperature: Quantity::new(cx.get("temperature")),
    };
    let heat = |m: f64| {
        mixture::composition(
            &mixture::METHANE,
            &streams,
            Quantity::new(m.clamp(0.0, 1.0)),
        )
        .map_or(300.0, |c| c.temperature.value())
    };
    let (w, top) = (0.012, base + 1.2 * tall);
    let (lo, hi) = (v(-w, base, -w), v(w, top, w));
    // Soot grows on the rich side of the sheet. The gas carries it upwards through the sheet, and it burns
    // on the other side as fast as oxygen eats into the grains: the yellow tip above the blue sheet.
    let (columns, steps) = (48usize, 480usize);
    let (dr, dy) = (w / columns as f64, 1.2 * tall / steps as f64);
    let burnt: Vec<Vec<f64>> = (0..=columns)
        .map(|i| {
            // Most soot on the way up, and the diameter that is left of its grains.
            let (mut most, mut left) = (0.0f64, 1.0f64);
            (0..=steps)
                .map(|j| {
                    let y = (j as f64 + 0.5) * dy;
                    let z = mix(v(dr * i as f64, base + y, 0.0));
                    let x = z / zs - 1.0;
                    let made = if x <= 0.0 {
                        0.0
                    } else {
                        soot_share * (x * (1.0 - x)).max(0.0) * 4.0 * (y / (0.6 * tall)).min(1.0)
                    };
                    if made >= most * left.powi(3) {
                        (most, left) = (made, 1.0);
                    } else if x < 0.0 {
                        let up = jet
                            .velocity(Quantity::new(y))
                            .map_or(1.0, |u| u.value().max(0.1));
                        // Oxygen that is not yet used up; 0.2095 in air.
                        let oxygen = 0.2095 * -x;
                        left -=
                            2.0 * soot_burning(heat(z), oxygen) / (SOOT_DENSITY * GRAIN) * dy / up;
                        left = left.max(0.0);
                    }
                    most * left.powi(3)
                })
                .collect()
        })
        .collect();
    let share = tabulate(lo, hi, 129, |p| {
        let (r, y) = (
            (p.x * p.x + p.z * p.z).sqrt() / dr,
            ((p.y - base) / dy - 0.5).max(0.0),
        );
        let (i, j) = (r as usize, y as usize);
        if i >= columns || j >= steps {
            return 0.0;
        }
        let (a, b) = (r - i as f64, y - j as f64);
        (1.0 - a) * ((1.0 - b) * burnt[i][j] + b * burnt[i][j + 1])
            + a * ((1.0 - b) * burnt[i + 1][j] + b * burnt[i + 1][j + 1])
    })?;
    let kelvin = tabulate(lo, hi, 129, |p| heat(mix(p)))?;
    // The radicals shine where fuel and air burn, as fast as the two mix: the rate per volume goes with the
    // scalar dissipation |∇Z|² (Peters 1984, laminar flamelets). It is large at the foot of the flame,
    // where the sheet is thin, and faint at the tip, where the last fuel is spread out.
    let dissipation = |p: V| {
        let h = 1e-4;
        let slope = |d: V| (mix(p + d) - mix(p - d)) / (2.0 * h);
        slope(v(h, 0.0, 0.0)).powi(2)
            + slope(v(0.0, h, 0.0)).powi(2)
            + slope(v(0.0, 0.0, h)).powi(2)
    };
    // Steepest place of the sheet at a tenth of the height, just above the wick.
    let foot = (1..60)
        .map(|i| v(1e-4 * f64::from(i), base + 0.1 * tall, 0.0))
        .min_by(|a, b| (mix(*a) - zs).abs().total_cmp(&(mix(*b) - zs).abs()))
        .map_or(1.0, dissipation);
    let blue = tabulate(lo, hi, 129, |p| {
        let x = (mix(p) / zs - 1.0) / 0.25;
        let g = (-0.5 * x * x).exp() - 0.01;
        if g <= 0.0 {
            return 0.0;
        }
        g * (dissipation(p) / foot).min(1.0)
    })?;
    let wick_top = base + 0.004;
    let wick = Surf::tube(
        &[
            v(0.0, wax - 0.004, 0.0),
            v(0.0, wax + 0.004, 0.0),
            v(0.0006, wick_top, 0.0),
        ],
        10,
        |_| 0.0008,
    );
    // Pool of wax around the wick.
    let profile = [
        (0.0, 0.0),
        (0.011, 0.0),
        (0.011, wax),
        (0.0095, wax + 0.0012),
        (0.008, wax - 0.0005),
        (0.0, wax - 0.0015),
    ];
    Ok(Parts {
        primitives: vec![
            Surf::lathe(&profile, 64).with(crate::stuff::glaze([0.88, 0.84, 0.74], 0.3, 62)?)?,
            wick.with(matte([0.03; 3]))?,
        ],
        volumes: vec![
            sooty(cx, share, kelvin)?,
            shining(blue, bands(&radicals(1.0), 60.0))?,
        ],
        // A candle burns 0.1 g of wax a minute (43 MJ/kg); a quarter of the heat leaves as radiation.
        // Wax (CH2) gives 1.3 times its mass of water. A calm flame burns its soot (unverified).
        sources: vec![{
            let wax_rate = 1.7e-6 * cx.get("speed") / 0.75;
            Source {
                place: Place::Column {
                    foot: [0.0, base + 0.4 * tall, 0.0],
                    radius: 0.004,
                    height: 0.6 * tall,
                },
                heat: 0.75 * 43e6 * wax_rate,
                vapour: 1.3 * wax_rate,
                smoke: [0.0; 2],
            }
        }],
        obstacles: vec![Obstacle::Can([0.0; 3], [0.0, wax, 0.0], 0.011)],
        ..Parts::default()
    })
}

/// Cones of a premixed flame on a tube: distance from the sheet, in sheet widths.
fn bunsen(cx: &Cx, base: f64) -> Result<(Lattice, Lattice), String> {
    let (r, ratio) = (0.006, cx.get("ratio"));
    // Burning speed of methane and air, fit of Gu, Haq, Lawes & Woolley (2000): 0.36 m/s at the
    // best mixture (unverified).
    let sl = (0.36 - 1.4 * (ratio - 1.06).powi(2)).max(0.05);
    let u = cx.get("speed").max(1.02 * sl);
    // The gas meets the sheet at the burning speed: sin(α) = S_L/U.
    let sin = sl / u;
    let tan = sin / (1.0 - sin * sin).sqrt();
    let tall = r / tan;
    let (w, top) = (2.6 * r, base + 2.2 * tall + 0.01);
    let (lo, hi) = (v(-w, base, -w), v(w, top, w));
    let inner = tabulate(lo, hi, 161, |p| {
        let q = (p.x * p.x + p.z * p.z).sqrt();
        let y = p.y - base;
        // The tip is rounded by the curvature.
        let line = tall * (1.0 - (q * q + 1e-7).sqrt() / r);
        let d = (y - line) * sin.clamp(0.05, 0.999) / 0.00035;
        if q > 1.08 * r {
            0.0
        } else {
            (-0.5 * d * d).exp()
        }
    })?;
    let outer = tabulate(lo, hi, 81, |p| {
        let q = (p.x * p.x + p.z * p.z).sqrt();
        let y = (p.y - base) / (2.0 * tall);
        let edge = 1.6 * r * (1.0 - y.clamp(0.0, 1.0).powi(2)).sqrt() + 1e-6;
        let fresh = q < r * (1.0 - (p.y - base) / tall);
        if y > 1.0 || fresh {
            0.0
        } else {
            (1.0 - (q / edge).powi(4)).max(0.0) * (1.0 - y).sqrt()
        }
    })?;
    Ok((inner, outer))
}

/// Heat and vapour of a gas flame on the tube at the height `base`. Methane gives 35.8 MJ/m³ and two
/// parts of water; about 15 % of the heat leaves as radiation (unverified).
fn burnt_gas(cx: &Cx, base: f64) -> Source {
    let ratio = cx.get("ratio");
    let share = 1.0 / (1.0 + 9.52 / ratio);
    let methane = PI * 0.006f64.powi(2) * cx.get("speed") * share;
    Source {
        place: Place::Column {
            foot: [0.0, base + 0.01, 0.0],
            radius: 0.008,
            height: 0.03,
        },
        heat: 0.85 * 35.8e6 * methane,
        vapour: 2.0 * 0.748 * methane,
        smoke: [0.0; 2],
    }
}

/// Tube of a burner.
fn burner_tube(h: f64) -> Surf {
    let profile = [(0.0062, h), (0.0062, 0.012), (0.0075, 0.012), (0.0075, h)];
    let mut s = Surf::lathe(&profile, 48);
    let foot = [
        (0.0, 0.0),
        (0.035, 0.0),
        (0.035, 0.008),
        (0.0075, 0.014),
        (0.0, 0.014),
    ];
    s.add(Surf::lathe(&foot, 48));
    s
}

/// Heat that a premixed sheet releases, turned into light, W m⁻³ sr⁻¹ in the middle of the sheet.
///
/// Heat per area `ρ S_L c_p ΔT`; a share of 2·10⁻⁵ leaves as the light of radicals (order of
/// magnitude of chemiluminescence measurements, unverified).
fn sheet_light(ratio: f64) -> f64 {
    let sl = (0.36 - 1.4 * (ratio - 1.06).powi(2)).max(0.05);
    let heat = 1.17 * sl * 1100.0 * 1850.0;
    heat * 2.0e-5 / (4.0 * PI) / (0.00035 * (2.0 * PI).sqrt())
}

fn gas_burner(cx: &Cx) -> Result<Parts, String> {
    let h = 0.09;
    let (inner, outer) = bunsen(cx, h)?;
    let ratio = cx.get("ratio");
    let light = sheet_light(ratio);
    // The outer cone burns CO to CO2: a weak continuous blue (Gaydon).
    let pale = rgb::sampled(|l| {
        light * 0.004 * (-0.5 * ((l.value() * 1e9 - 420.0) / 70.0).powi(2)).exp() / 175e-9
    });
    Ok(Parts {
        primitives: vec![burner_tube(h).with(metal("Cr", 0.15)?)?],
        volumes: vec![
            shining(inner, bands(&radicals(ratio), light))?,
            shining(outer, pale)?,
        ],
        sources: vec![burnt_gas(cx, h)],
        obstacles: vec![Obstacle::Can([0.0; 3], [0.0, h, 0.0], 0.0075)],
        ..Parts::default()
    })
}

/// Element, and its lines and bands.
type Salt = (&'static str, &'static [(f64, f64, f64)]);

/// Lines and bands of salts in a flame, `(nm, width, weight)`: atoms from NIST ASD, molecules from
/// Gaydon, *The Spectroscopy of Flames* (weights are rough and unverified).
const SALTS: [Salt; 7] = [
    ("リチウム", &[(670.8, 1.5, 1.0), (610.4, 1.5, 0.05)]),
    ("ナトリウム", &[(589.0, 1.0, 0.67), (589.6, 1.0, 0.33)]),
    (
        "カリウム",
        &[(766.5, 1.5, 0.66), (769.9, 1.5, 0.34), (404.4, 1.5, 0.01)],
    ),
    (
        "カルシウム",
        &[(622.0, 7.0, 1.0), (554.0, 6.0, 0.45), (422.7, 1.5, 0.1)],
    ),
    (
        "ストロンチウム",
        &[
            (606.0, 5.0, 0.8),
            (648.0, 8.0, 0.6),
            (673.0, 9.0, 0.6),
            (460.7, 1.5, 0.15),
        ],
    ),
    (
        "バリウム",
        &[
            (513.0, 9.0, 1.0),
            (488.0, 8.0, 0.7),
            (524.0, 8.0, 0.8),
            (553.5, 1.5, 0.3),
        ],
    ),
    (
        "銅",
        &[
            (435.0, 12.0, 0.6),
            (515.0, 14.0, 0.6),
            (537.0, 14.0, 0.8),
            (550.0, 12.0, 0.5),
        ],
    ),
];

fn flame_test(cx: &Cx) -> Result<Parts, String> {
    let h = 0.09;
    let (inner, outer) = bunsen(cx, h)?;
    let light = sheet_light(cx.get("ratio"));
    let k = cx.count("element").clamp(1, SALTS.len()) - 1;
    let scale = cx.si("chem.flame.metal_vapor_scale")?;
    let amount = 10f64.powf(cx.get("salt")) * scale;
    // Salt from a loop at one side colours the half of the flame above it.
    let coloured = mapped(&outer, |p, s| {
        s * (0.5 + 0.5 * ((p.x - 0.0) / 0.003).tanh()).max(0.12)
    })?;
    let wire = Surf::tube(
        &[v(0.09, h + 0.012, 0.0), v(0.006, h + 0.012, 0.0)],
        10,
        |_| 0.0005,
    );
    Ok(Parts {
        primitives: vec![
            burner_tube(h).with(metal("Cr", 0.15)?)?,
            wire.with(metal("Fe", 0.2)?)?,
        ],
        volumes: vec![
            shining(inner, bands(&radicals(cx.get("ratio")), light))?,
            shining(coloured, bands(SALTS[k].1, 0.3 * light * amount))?,
        ],
        sources: vec![burnt_gas(cx, h)],
        obstacles: vec![Obstacle::Can([0.0; 3], [0.0, h, 0.0], 0.0075)],
        ..Parts::default()
    })
}

fn campfire(cx: &Cx) -> Result<Parts, String> {
    let r = cx.get("radius");
    let (width, height) = (5.0 * r, 11.0 * r);
    // Gases of heated wood burn with about six times their mass of air.
    let zs = 0.14;
    let peak = cx.get("temperature");
    let heat = move |z: f64| {
        let up = (z / zs).min((1.0 - z) / (1.0 - zs)).clamp(0.0, 1.0);
        300.0 + (peak - 300.0) * up
    };
    let g = 9.806_65 * cx.si("chem.flame.gravity_scale")?;
    let seed = cx.count("seed") as u64;
    // The start-up plume needs a second to clear the picture.
    let time = 1.8 + cx.time;
    // Gas supply per area for a heat release of 0.9 MW/m² (wood fires: 0.5 to 1.5; unverified):
    // 0.06 kg/(m² s) of gas at about 0.4 kg/m³.
    let supply = cx.get("supply") * 0.9e6 / 15.0e6 / 0.4;
    let deep = 0.3 * r;
    let field = rise(
        &Rise {
            width,
            height,
            cells: 36,
            mixing: 0.005 * r * (g * r).sqrt(),
            wind: [
                cx.of_air("wind", |a| a.wind[0])?,
                cx.air.as_ref().map_or(0.0, |a| a.wind[1]),
            ],
            duration: time * (r / 0.15).sqrt(),
            steps: 4000,
        },
        |z| g * (heat(z) / 300.0 - 1.0),
        |p, t, dt, s| {
            let q = (p.x * p.x + p.z * p.z).sqrt();
            if p.y > deep || q > r {
                return s;
            }
            // Uneven supply of gas by the logs.
            let n = crate::shapes::noise(seed, v(p.x / r * 2.0, t * 3.0, p.z / r * 2.0), 2);
            (s + dt * supply / deep * (1.0 + 1.5 * n).max(0.0)).min(0.95)
        },
        |_| 0.0,
    )?;
    let soot_share = cx.get("soot") * 1e-6;
    let share = mapped(&field, |p, z| {
        let x = (z / zs - 0.9) / 1.6;
        if x <= 0.0 || p.y < 0.1 * r {
            0.0
        } else {
            soot_share * 4.0 * (x * (1.0 - x)).max(0.0)
        }
    })?;
    let kelvin = mapped(&field, |_, z| heat(z))?;
    // Logs like a tent, charred and glowing below.
    let mut logs = Surf::default();
    for i in 0..7 {
        let (s, c) = (2.0 * PI * f64::from(i) / 7.0 + 0.3).sin_cos();
        let foot = v(1.25 * r * c, 0.1 * r, 1.25 * r * s);
        let head = v(-0.15 * r * c, 0.8 * r, -0.15 * r * s);
        logs.add(Surf::tube(
            &[foot, foot * 0.5 + head * 0.5, head],
            14,
            |k| 0.12 * r * (1.0 - 0.15 * k as f64),
        ));
    }
    let embers = tabulate(
        v(-1.5 * r, 0.0, -1.5 * r),
        v(1.5 * r, r, 1.5 * r),
        49,
        |p| {
            let q = (p.x * p.x + p.z * p.z).sqrt() / r;
            let n = crate::shapes::noise(seed + 1, p * (6.0 / r), 3);
            (300.0 + 950.0 * (1.1 - q).clamp(0.0, 1.0).sqrt() * (0.75 + 0.6 * n)).max(300.0)
        },
    )?;
    let embers = ScalarField::Grid(Arc::new(embers));
    let bed = Surf::heights((0.95 * r, 0.95 * r), (40, 40), |x, z| {
        let q = (x * x + z * z).sqrt() / r;
        let n = crate::shapes::noise(seed + 2, v(x, 0.0, z) * (8.0 / r), 3);
        0.16 * r * (1.0 - q * q).max(0.0) * (1.0 + 0.5 * n) + 1e-4
    });
    let coal = matte([0.04, 0.035, 0.03]).with_thermal(glow(cx, embers)?);
    // 0.9 MW/m², three tenths of it radiation; wood gives 15 MJ/kg, half its mass of water and 1.5 % of
    // its mass of soot (order of magnitude, unverified). Heskestad's law for the height of the flame.
    let power = cx.get("supply") * 0.9e6 * PI * r * r;
    let wood = power / 15e6;
    let flame = (0.235 * (power / 1e3).powf(0.4) - 1.02 * 2.0 * r).max(r);
    let fire = Source {
        place: Place::Column {
            foot: [0.0, 0.2 * r, 0.0],
            radius: 0.8 * r,
            height: 0.6 * flame,
        },
        heat: 0.7 * power,
        vapour: 0.5 * wood,
        smoke: smoke(0.015 * wood, SOOT),
    };
    Ok(Parts {
        primitives: vec![logs.with(coal.clone())?, bed.with(coal)?],
        volumes: vec![sooty(cx, share, kelvin)?],
        sources: vec![fire],
        ..Parts::default()
    })
}

fn hot_bar(cx: &Cx) -> Result<Parts, String> {
    let (length, side) = (0.5, 0.012);
    let (hot, room) = (cx.get("temperature") + 273.15, 293.15);
    let minutes = cx.get("minutes") * 60.0 + cx.time;
    // Steel: conductivity 30 W/(m K), density 7800 kg/m³, heat 650 J/(kg K) when hot.
    let (k, rho_c) = (30.0, 7800.0 * 650.0);
    let sigma = cx.si("const.sigma_SB")?;
    let n = 100;
    let dx = length / f64::from(n);
    // One end was in the forge up to 18 cm.
    let mut t: Vec<f64> = (0..=n)
        .map(|i| {
            let x = f64::from(i) * dx;
            room + (hot - room) / (1.0 + ((x - 0.18) / 0.02).exp())
        })
        .collect();
    let (area, edge) = (side * side, 4.0 * side);
    let dt = 0.2_f64.min(0.4 * dx * dx * rho_c / k);
    for _ in 0..(minutes / dt) as usize {
        let old = t.clone();
        for i in 0..t.len() {
            let (a, b) = (old[i.saturating_sub(1)], old[(i + 1).min(old.len() - 1)]);
            let flow = k * area * (a + b - 2.0 * old[i]) / (dx * dx);
            let lost =
                edge * (0.8 * sigma * (old[i].powi(4) - room.powi(4)) + 10.0 * (old[i] - room));
            t[i] += dt * (flow - lost) / (rho_c * area);
        }
    }
    let y = 0.03;
    // The bar in tenths, each as warm as its middle.
    let around = |i: usize| {
        let x = (0.1 * i as f64 - 0.5) * length;
        Obstacle::Box(
            [x, y, -0.5 * side],
            [x + 0.1 * length, y + side, 0.5 * side],
        )
    };
    let air = cx.air.as_ref().map_or(20.0, |a| a.celsius);
    let sources = (0..10)
        .map(|i| {
            let celsius = t[(i * 10 + 5).min(t.len() - 1)] - 273.15;
            warm_body(around(i), celsius, 0.1 * length * edge, side, air)
        })
        .collect();
    let field = ScalarField::Axial {
        origin: v(-0.5 * length, 0.0, 0.0),
        axis: v(1.0, 0.0, 0.0),
        step: dx,
        values: t.into(),
    };
    let bar = Surf::cuboid(
        v(-0.5 * length, y, -0.5 * side),
        v(0.5 * length, y + side, 0.5 * side),
    );
    let mut stand = Surf::cuboid(v(-0.12, 0.0, -0.04), v(-0.09, y, 0.04));
    stand.add(Surf::cuboid(v(0.15, 0.0, -0.04), v(0.18, y, 0.04)));
    Ok(Parts {
        primitives: vec![
            bar.with(matte([0.18, 0.17, 0.16]).with_thermal(glow(cx, field)?))?,
            stand.with(crate::stuff::concrete(63)?)?,
        ],
        sources,
        obstacles: (0..10).map(around).collect(),
        ..Parts::default()
    })
}

fn temper_bar(cx: &Cx) -> Result<Parts, String> {
    let (length, side) = (0.2, 0.02);
    let (cold, hot) = (cx.get("cold"), cx.get("hot"));
    let seconds = 60.0 * cx.get("minutes");
    let values = (0..=100)
        .map(|i| {
            let c = cold + (hot - cold) * f64::from(i) / 100.0;
            oxide_thickness(cx, c + 273.15, seconds)
        })
        .collect::<Result<Vec<f64>, _>>()?;
    let field = ScalarField::Axial {
        origin: v(-0.5 * length, 0.0, 0.0),
        axis: v(1.0, 0.0, 0.0),
        step: length / 100.0,
        values: values.into(),
    };
    let bar = Surf::cuboid(
        v(-0.5 * length, 0.0, -0.5 * side),
        v(0.5 * length, 0.004, 0.5 * side),
    );
    Ok(vec![bar.with(oxidised("Fe", "Fe2O3", field, 0.12)?)?].into())
}

fn sparks(cx: &Cx) -> Result<Parts, String> {
    let rng = Rng::new(cx.count("seed") as u64, 12_026);
    let (count, speed) = (cx.count("count"), cx.get("speed"));
    let shutter = cx.get("shutter") * 1e-3;
    let sigma = cx.si("const.sigma_SB")?;
    let source = v(-0.55, 0.5, 0.0);
    let mut groups: Vec<Surf> = (0..12).map(|_| Surf::default()).collect();
    for i in 0..count as u32 {
        let u = |k| rng.uniform_f64(i, 0, k);
        // Steel grains of 0.1 to 0.3 mm that leave the wheel along its rim.
        let d = 1e-4 * (1.0 + 2.0 * u(0));
        let spread = v(1.0, 0.25 + 0.35 * (u(1) - 0.5), 0.45 * (u(2) - 0.5)).normalized();
        let mut vel = spread * (speed * (0.6 + 0.5 * u(3)));
        let mut x = source;
        let mut t = 1500.0 + 500.0 * u(4);
        let (start, dt) = (0.25 * u(5), 2.5e-4);
        let mass = 7800.0 * PI * d.powi(3) / 6.0;
        let (mut path, mut heat, mut clock) = (Vec::new(), 0.0, 0.0);
        while clock < start + shutter && x.y > d {
            // Drag of a small ball (Schiller and Naumann).
            let w = vel.norm();
            let re = (1.2 * w * d / 1.8e-5).max(1e-3);
            let cd = 24.0 / re * (1.0 + 0.15 * re.powf(0.687));
            let a = vel * (-0.5 * 1.2 * cd * w * PI * d * d / 4.0 / mass) + v(0.0, -9.81, 0.0);
            vel = vel + a * dt;
            x = x + vel * dt;
            // Iron burns in flight, which holds the heat for a while.
            let burn = 6.0e5 * (-clock / 0.12).exp();
            let film = (2.0 + 0.6 * re.sqrt()) * 0.06 / d;
            let q = 0.7 * sigma * (t.powi(4) - 300f64.powi(4)) + film * (t - 300.0) - burn;
            t = (t - 6.0 * q / (d * 7800.0 * 650.0) * dt).clamp(300.0, 2400.0);
            clock += dt;
            if clock >= start {
                path.push(x);
                heat += t;
            }
        }
        if path.len() < 3 {
            continue;
        }
        let mean = heat / path.len() as f64;
        let k = (((mean - 900.0) / 125.0).max(0.0) as usize).min(11);
        groups[k].add(Surf::tube(&path, 5, |_| 0.5 * d));
    }
    let mut primitives = Vec::new();
    for (k, s) in groups.into_iter().enumerate() {
        if s.t.is_empty() {
            continue;
        }
        let kelvin = 962.5 + 125.0 * k as f64;
        // A streak shows each point for the time the grain needs to pass its own length.
        let share = 1.5e-4 / (0.5 * speed * shutter).max(1.5e-4);
        let c = cx.planck()?;
        let light = rgb::sampled(|l| {
            share
                * echo_optmat::emission::planck::spectral_radiance(&c, l, Quantity::new(kelvin))
                    .value()
        });
        primitives.push(s.with(matte([0.0; 3]).with_emission_spectrum(light))?);
    }
    let disc = [(0.0, -0.012), (0.1, -0.012), (0.1, 0.012), (0.0, 0.012)];
    let mut wheel = Surf::lathe(&disc, 64);
    wheel.map(|p| v(p.x - 0.6, p.z + 0.42, -p.y));
    primitives.push(wheel.with(matte([0.3, 0.3, 0.32]))?);
    primitives.push(
        Surf::cuboid(v(-0.7, 0.0, -0.05), v(-0.5, 0.3, 0.05)).with(matte([0.2, 0.22, 0.25]))?,
    );
    Ok(primitives.into())
}

fn light_bulb(cx: &Cx) -> Result<Parts, String> {
    let r = 0.03;
    let c = 0.075;
    // Ball that narrows to a neck, wall 0.6 mm, closed by the base.
    let bulb = |r: f64, y0: f64| -> Vec<(f64, f64)> {
        let mut p = vec![(0.0, y0), (0.42 * r, y0)];
        for i in 0..=40 {
            let a = -1.13 + (0.5 * PI + 1.13) * f64::from(i) / 40.0;
            p.push(((r * a.cos()).max(0.0), c + r * a.sin()));
        }
        p
    };
    // The thin wall is one surface that reflects like its two faces.
    let glass = Surf::lathe(&bulb(r, 0.03), 72);
    let pane = library::clear("N-BK7")?;
    let wall = layer(
        |l| pane.refractive_index(l).unwrap_or(f64::NAN),
        ScalarField::Uniform(6e-4),
    );
    let turns = 26.0;
    let coil: Vec<V> = (0..=(26 * 16))
        .map(|i| {
            let s = f64::from(i) / (26.0 * 16.0);
            let (sin, cos) = (2.0 * PI * turns * s).sin_cos();
            let a = PI * (s - 0.5);
            let (d, w) = (0.011 * a.sin(), 0.0006);
            v(
                d + w * cos * a.cos(),
                c + 0.004 * a.cos() + w * cos * a.sin(),
                w * sin,
            )
        })
        .collect();
    let wire = Surf::tube(&coil, 6, |_| 6e-5);
    let kelvin = cx.get("temperature");
    let e = cx.si("optmat.luminescence.tungsten_emissivity")?;
    let k = cx.planck()?;
    let light = rgb::sampled(|l| {
        e * echo_optmat::emission::planck::spectral_radiance(&k, l, Quantity::new(kelvin)).value()
    });
    let mut posts = Surf::tube(&[v(-0.004, 0.031, 0.0), v(-0.011, c, 0.0)], 8, |_| 3e-4);
    posts.add(Surf::tube(
        &[v(0.004, 0.031, 0.0), v(0.011, c, 0.0)],
        8,
        |_| 3e-4,
    ));
    // Power of the filament.
    let long: f64 = coil.windows(2).map(|p| (p[1] - p[0]).norm()).sum();
    let power = e * cx.si("const.sigma_SB")? * kelvin.powi(4) * long * 2.0 * PI * 6e-5;
    let globe = Obstacle::Ball([0.0, c, 0.0], r);
    let base = [
        (0.0, 0.0),
        (0.006, 0.0),
        (0.013, 0.008),
        (0.0135, 0.0298),
        (0.0, 0.0298),
    ];
    Ok(Parts {
        primitives: vec![
            glass.with(bare(vec![wall]))?,
            wire.with(matte([0.0; 3]).with_emission_spectrum(light))?,
            posts.with(metal("Fe", 0.2)?)?,
            Surf::lathe(&base, 48).with(metal("Al", 0.2)?)?,
        ],
        sources: vec![Source {
            place: Place::Around(globe),
            heat: LAMP_HEAT * power,
            vapour: 0.0,
            smoke: [0.0; 2],
        }],
        obstacles: vec![globe],
        ..Parts::default()
    })
}

fn fireball(cx: &Cx) -> Result<Parts, String> {
    let r = cx.get("radius");
    let peak = cx.get("temperature");
    let g = 9.806_65;
    let seed = cx.count("seed") as u64;
    let clock = (r / g).sqrt();
    let field = rise(
        &Rise {
            width: 8.0 * r,
            height: 11.0 * r,
            cells: 60,
            mixing: 0.004 * r * (g * r).sqrt(),
            wind: [0.0; 2],
            duration: cx.time.max(1e-3),
            steps: 4000,
        },
        |s| g * (peak / 300.0 - 1.0) * s,
        |_, _, _, s| s,
        |p| {
            let d = (p - v(0.0, 1.2 * r, 0.0)).norm() / r;
            let n = crate::shapes::noise(seed, p * (3.0 / r), 4);
            (1.25 - d + 0.5 * n).clamp(0.0, 1.0)
        },
    )?;
    // The cloud cools by radiation and mixing; the soot stays.
    let cool = 1.0 / (1.0 + cx.time / (3.0 * clock));
    let kelvin = mapped(&field, |_, s| 300.0 + (peak - 300.0) * s.sqrt() * cool)?;
    let smoke = cx.get("soot") * 1e-6;
    let share = mapped(&field, |_, s| smoke * s)?;
    Ok(Parts {
        volumes: vec![sooty(cx, share, kelvin)?],
        ..Parts::default()
    })
}

pub(crate) static ENTRIES: &[Phenomenon] = &[
    Phenomenon {
        id: "candle",
        label: "ろうそくの炎",
        group: Group::Fire,
        terms: &["PH-12-004", "PH-12-005", "PH-12-008", "PH-12-010"],
        about: "燃料と空気の混ざり方から、すすの量と温度を求めて光らせる。根元の青は分子の光",
        inputs: &[
            input("speed", "蒸気の速さ", "m/s", 0.75, 0.72, 1.2),
            input("soot", "すすの量", "ppm", 2.0, 0.0, 10.0),
            input("temperature", "炎の温度", "K", 1950.0, 1200.0, 2400.0),
        ],
        duration: None,
        view: View::new([0.0, 0.11, 0.42], [0.0, 0.082, 0.0], 24.0, Light::Dark),
        build: candle,
    },
    Phenomenon {
        id: "gas_burner",
        label: "ガスバーナーの青い炎",
        group: Group::Fire,
        terms: &["PH-12-003", "PH-12-005", "PH-12-007", "PH-12-010"],
        about: "予混合火炎の円錐。角度は燃焼速度と流速の比で決まり、CH と C2 の帯で光る",
        inputs: &[
            input("ratio", "当量比（燃料の濃さ）", "1", 1.05, 0.7, 1.45),
            input("speed", "ガスの速さ", "m/s", 1.6, 0.4, 4.0),
        ],
        duration: None,
        view: View::new([0.0, 0.14, 0.30], [0.0, 0.105, 0.0], 24.0, Light::Dark),
        build: gas_burner,
    },
    Phenomenon {
        id: "flame_test",
        label: "炎色反応",
        group: Group::Fire,
        terms: &["PH-12-018", "PH-08-094"],
        about: "塩の元素ごとの輝線と帯。元素は 1 リチウム 2 ナトリウム 3 カリウム 4 カルシウム 5 ストロンチウム 6 バリウム 7 銅",
        inputs: &[
            input("element", "元素の番号", "1", 5.0, 1.0, 7.0),
            input("salt", "塩の量（10 のべき）", "1", 0.0, -2.0, 2.0),
            input("ratio", "当量比", "1", 1.0, 0.7, 1.45),
            input("speed", "ガスの速さ", "m/s", 1.4, 0.4, 4.0),
        ],
        duration: None,
        view: View::new([0.0, 0.14, 0.30], [0.0, 0.105, 0.0], 24.0, Light::Dark),
        build: flame_test,
    },
    Phenomenon {
        id: "campfire",
        label: "焚き火",
        group: Group::Fire,
        terms: &["PH-12-004", "PH-12-006", "PH-12-009", "PH-05-029"],
        about: "浮力で上がるガスの流れを三次元で解き、混ざり具合からすすと温度を求める",
        inputs: &[
            input("radius", "火床の半径", "m", 0.15, 0.03, 3.0),
            input("temperature", "炎の温度", "K", 1500.0, 1100.0, 2000.0),
            input("soot", "すすの量", "ppm", 1.0, 0.0, 10.0),
            input(
                "supply",
                "火力（0.9 MW/m² に対する倍率）",
                "1",
                1.0,
                0.1,
                3.0,
            ),
            input("wind", "風", "m/s", 0.0, 0.0, 3.0),
            input("seed", "乱れの種", "1", 1.0, 0.0, 999.0),
        ],
        duration: Some(2.0),
        view: View::new([0.0, 0.75, 2.3], [0.0, 0.5, 0.0], 34.0, Light::Dark),
        build: campfire,
    },
    Phenomenon {
        id: "fireball",
        label: "立ち上る火の玉",
        group: Group::Fire,
        terms: &["PH-12-013", "PH-05-029", "PH-05-007"],
        about: "熱いガスの塊が浮力できのこ形になる。見た目と明るさだけを扱う",
        inputs: &[
            input("radius", "はじめの半径", "m", 1.0, 0.1, 30.0),
            input("temperature", "はじめの温度", "K", 2000.0, 1200.0, 2600.0),
            input("soot", "すすの量", "ppm", 0.6, 0.0, 5.0),
            input("seed", "乱れの種", "1", 1.0, 0.0, 999.0),
        ],
        duration: Some(1.6),
        view: View::new([0.0, 1.7, 13.0], [0.0, 4.0, 0.0], 44.0, Light::Dark),
        build: fireball,
    },
    Phenomenon {
        id: "hot_bar",
        label: "火から出した鉄の棒",
        group: Group::Fire,
        terms: &["PH-08-058", "PH-06-002", "PH-06-004"],
        about: "棒の中の熱伝導と放射で冷える。温度の分布がそのまま色と明るさになる",
        inputs: &[
            input("temperature", "はじめの温度", "°C", 1150.0, 500.0, 1400.0),
            input("minutes", "出してからの時間", "分", 0.2, 0.0, 10.0),
        ],
        duration: Some(300.0),
        view: View::new([-0.1, 0.35, 0.65], [-0.03, 0.03, 0.0], 38.0, Light::Dark),
        build: hot_bar,
    },
    Phenomenon {
        id: "temper_bar",
        label: "焼き戻し色の鋼の板",
        group: Group::Fire,
        terms: &["PH-06-062", "PH-08-052"],
        about: "温度の勾配をつけて熱した鋼。酸化膜の厚さで麦わら色・紫・青と並ぶ",
        inputs: &[
            input("cold", "冷たい端", "°C", 150.0, 20.0, 450.0),
            input("hot", "熱い端", "°C", 340.0, 20.0, 450.0),
            input("minutes", "加熱時間", "分", 60.0, 0.1, 600.0),
        ],
        duration: None,
        view: View::new([0.0, 0.2, 0.18], [0.0, 0.0, 0.0], 46.0, Light::Overcast),
        build: temper_bar,
    },
    Phenomenon {
        id: "sparks",
        label: "グラインダーの火花",
        group: Group::Fire,
        terms: &["PH-12-026", "PH-12-035", "PH-03-006", "PH-03-028"],
        about: "鉄の粒が空気抵抗と燃焼の中を飛ぶ。シャッターの間に進んだ筋が写る",
        inputs: &[
            input("count", "粒の数", "1", 900.0, 1.0, 5000.0),
            input("speed", "飛び出す速さ", "m/s", 14.0, 1.0, 60.0),
            input("shutter", "シャッター", "ms", 12.0, 0.5, 200.0),
            input("seed", "種", "1", 1.0, 0.0, 999.0),
        ],
        duration: None,
        view: View::new([0.0, 0.55, 2.0], [0.0, 0.42, 0.0], 40.0, Light::Dark),
        build: sparks,
    },
    Phenomenon {
        id: "light_bulb",
        label: "白熱電球",
        group: Group::Fire,
        terms: &["PH-08-060", "PH-07-035"],
        about: "巻いたタングステン線の熱放射がガラスを通る",
        inputs: &[input(
            "temperature",
            "フィラメントの温度",
            "K",
            2700.0,
            800.0,
            3600.0,
        )],
        duration: None,
        view: View::new([0.0, 0.10, 0.36], [0.0, 0.055, 0.0], 22.0, Light::Dark),
        build: light_bulb,
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Soot in lean gas of 1700 K burns off within some milliseconds, and faster when hotter or with
    /// more oxygen.
    #[test]
    fn soot_burns_in_milliseconds() {
        let life = |t, o| SOOT_DENSITY * GRAIN / (2.0 * soot_burning(t, o));
        let usual = life(1700.0, 0.05);
        assert!((1e-3..3e-2).contains(&usual), "{usual}");
        assert!(life(1900.0, 0.05) < usual && life(1700.0, 0.1) < usual);
        assert_eq!(soot_burning(1700.0, 0.0), 0.0);
    }
}
