//! Glass tubes in which a liquid is about to become something else: carbon dioxide at its critical point,
//! water at its triple point, and water that boils over with a bump.

use std::f64::consts::PI;

use echo_chem::solutions::{PengRobinson, is_supercritical};
use echo_core::rng::Rng;
use echo_core::units::{Pressure, Temperature, Time};
use echo_light::geometry::HerdCopy;
use echo_light::integrator::Primitive;
use echo_light::volume::MediumSpec;
use echo_thermo::boiling::bubble::{BubbleGrowthModel, mikic_radius};
use echo_thermo::equilibrium::phase_points::WaterTriplePoint;
use echo_thermo::water::{ice, liquid, phase, saturation, transport, vapor};

use super::kit::{
    BACKDROP, CLIMB, Desk, Layer, SEED, Vessel, ZERO, along, ball, can, clear, dice, herd, medium,
    moved, paint, plain, solid, still, text,
};
use crate::gallery::{Light, View};
use crate::places::{shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::stuff;
use crate::surfaces::metal;
use crate::{Cx, Group, Parts, Phenomenon, flat, input};

// ---------------------------------------------------------------- critical point

/// Critical temperature (K), pressure (Pa) and density (kg/m³) of carbon dioxide, as in `echo-chem`; the
/// density is that of Span & Wagner (1996), J. Phys. Chem. Ref. Data 25, 1509 (unverified).
const CO2: (f64, f64, f64) = (304.13, 7.3773e6, 467.6);
/// Molar refraction of carbon dioxide, m³/mol, and its molar mass, kg/mol (unverified).
const REFRACTION: f64 = 6.65e-6;
const MOLAR: f64 = 0.04401;

/// Densities of the liquid and the vapour over the critical one, at the reduced distance `t = 1 − T/Tc`:
/// `1 ± B t^0.3265` with the exponent of the Ising class. `B = 1.83` meets the densities at 20 °C.
///
/// Terms: PH-06-021, PH-19-014
pub(super) fn coexisting(t: f64) -> (f64, f64) {
    let half = 1.83 * t.max(0.0).powf(0.3265);
    (1.0 + half, (1.0 - half).max(0.0))
}

/// Index of refraction at the density `rho` (kg/m³), after Lorentz and Lorenz.
pub(super) fn index(rho: f64) -> f64 {
    let x = REFRACTION * rho / MOLAR;
    ((1.0 + 2.0 * x) / (1.0 - x)).sqrt()
}

/// Scattering coefficient (1/m) and mean cosine at the wavelength `nm` and the reduced distance `t` from the
/// critical point (positive above it): fluctuations of the density after Einstein and Smoluchowski, linked
/// over the correlation length after Ornstein and Zernike.
///
/// Compressibility `Γ |t|^-1.239 / Pc` with Γ = 0.046, 4.8 times smaller below Tc, and correlation length
/// `0.15 nm |t|^-0.630` (Sengers and others; amplitudes unverified).
///
/// Terms: PH-06-021, PH-19-014
pub(super) fn opalescence(nm: f64, t: f64, boltzmann: f64) -> (f64, f64) {
    let below = if t < 0.0 { 1.0 / 4.8 } else { 1.0 };
    let far = t.abs().max(1e-9);
    let squeeze = 0.046 * below * far.powf(-1.239) / CO2.1;
    let xi = 1.5e-10 * if t < 0.0 { 0.51 } else { 1.0 } * far.powf(-0.630);
    let n = index(CO2.2);
    let polar = (n * n - 1.0) * (n * n + 2.0) / 3.0;
    let l = nm * 1e-9;
    let k = 2.0 * PI * n / l;
    let whole = 8.0 * PI.powi(3) / (3.0 * l.powi(4)) * boltzmann * CO2.0 * polar * polar * squeeze;
    // Share of each direction: (1 + μ²) / (1 + 2 (kξ)² (1 − μ)).
    let a = 2.0 * (k * xi).powi(2);
    let (mut sum, mut lean) = (0.0, 0.0);
    // The variable s = ln(1 + a (1 − μ)) resolves the forward peak.
    let steps = 400;
    let end = (1.0 + 2.0 * a).ln();
    for i in 0..steps {
        let s = (f64::from(i) + 0.5) / f64::from(steps) * end;
        let mu = 1.0 - (s.exp() - 1.0) / a.max(1e-300);
        // dμ = −e^s/a ds, and the denominator is e^s.
        let w = (1.0 + mu * mu) / a * end / f64::from(steps);
        sum += w;
        lean += w * mu;
    }
    (whole * 3.0 / 8.0 * sum, lean / sum)
}

/// Fluid of the density over the critical one `share` as a medium.
fn fluid(cx: &Cx, share: f64, t: f64) -> Result<(f64, MediumSpec), String> {
    let k = cx.si("const.k_B")?;
    // Away from the critical density the fluctuations fade with the polarizability alone.
    let at = |nm: f64| opalescence(nm, t, k).0 * share * share;
    let g = opalescence(550.0, t, k).1;
    let list: Vec<(f64, f64)> = (0..=24)
        .map(|i| 350.0 + 20.0 * f64::from(i))
        .map(|nm| (nm, at(nm)))
        .collect();
    let m = MediumSpec::new(flat(0.0), crate::spectrum(&list)?, g).map_err(text)?;
    Ok((index(share * CO2.2), m))
}

fn critical_tubes(cx: &Cx) -> Result<Parts, String> {
    let course = (cx.time / 240.0).clamp(0.0, 1.0);
    let sweep = cx.get("sweep");
    // The middle tube cools slowly through the critical point.
    let middle = sweep * (1.0 - 2.0 * course);
    let uneven = 1.0e-3;
    let offsets = [cx.get("cold"), middle, cx.get("hot")];
    let (bore, wall, long) = (0.0040, 0.0030, 0.092);
    let base = 0.030;
    let eos = PengRobinson {
        critical_temperature: Temperature::new(CO2.0),
        critical_pressure: Pressure::new(CO2.1),
        acentric: 0.223_94,
    };
    let mut parts: Vec<Primitive> = Vec::new();
    let mut copper = Vec::new();
    let mut black = Vec::new();
    for (i, d) in offsets.into_iter().enumerate() {
        let x = 0.036 * (i as f64 - 1.0);
        let d = if d.abs() < uneven {
            uneven * d.signum()
        } else {
            d
        };
        let t = d / CO2.0;
        let mut inner: Vec<(f64, f64)> = (0..=12)
            .map(|k| {
                let (s, c) = (0.5 * PI * f64::from(k) / 12.0).sin_cos();
                (if k == 0 { 0.0 } else { bore * s }, wall + bore * (1.0 - c))
            })
            .collect();
        inner.extend((0..=12).map(|k| {
            let (s, c) = (0.5 * PI * f64::from(k) / 12.0).sin_cos();
            (
                if k == 12 { 0.0 } else { bore * c },
                wall + long - bore * (1.0 - s),
            )
        }));
        let tube = Vessel { inner, wall };
        let far = is_supercritical(
            &eos,
            Temperature::new(CO2.0 + d),
            // Along the critical density the pressure rises by about 7 Pc for each unit of T/Tc.
            Pressure::new(CO2.1 * (1.0 + 7.0 * t)),
        )
        .map_err(text)?;
        let layers = if far {
            let (n, m) = fluid(cx, 1.0, t)?;
            vec![Layer {
                top: f64::INFINITY,
                index: n,
                medium: Some(m),
            }]
        } else {
            let (l, g) = coexisting(-t);
            // The filling has the critical density, so that the mark stays near the middle.
            let level = wall + long * (1.0 - g) / (l - g);
            let (nl, ml) = fluid(cx, l, t)?;
            let (ng, mg) = fluid(cx, g, t)?;
            vec![
                Layer {
                    top: level,
                    index: nl,
                    medium: Some(ml),
                },
                Layer {
                    top: f64::INFINITY,
                    index: ng,
                    medium: Some(mg),
                },
            ]
        };
        let made = Parts::from(tube.filled(&layers, None)?).placed(&crate::Placement {
            position: v(x, base - 0.010, 0.0),
            ..crate::Placement::default()
        })?;
        parts.extend(made.primitives);
        // Heating jackets of copper that hold the ends.
        let (q, out) = (bore + wall + 0.0004, 0.0135);
        for (lo, hi) in [
            (0.016, base + 0.004),
            (base + long - 0.010, base + long + 0.006),
        ] {
            copper.push(moved(
                Surf::lathe(&[(q, hi - 0.0006), (q, lo)], 80),
                v(x, 0.0, 0.0),
            ));
            for ring in [
                [(q, lo), (out - 0.0006, lo)],
                [(out - 0.0006, lo), (out, lo + 0.0006)],
                [(out, lo + 0.0006), (out, hi - 0.0006)],
                [(out, hi - 0.0006), (out - 0.0006, hi)],
                [(out - 0.0006, hi), (q + 0.0006, hi)],
                [(q + 0.0006, hi), (q, hi - 0.0006)],
            ] {
                copper.push(moved(Surf::lathe(&ring, 80), v(x, 0.0, 0.0)));
            }
            // Wire of the heater.
            let y = 0.5 * (lo + hi);
            let coil: Vec<V> = (0..=400)
                .map(|k| {
                    let a = 2.0 * PI * 6.0 * f64::from(k) / 400.0;
                    let r = out + 0.0005;
                    v(
                        x + r * a.cos(),
                        y + 0.0066 * (f64::from(k) / 400.0 - 0.5),
                        r * a.sin(),
                    )
                })
                .collect();
            black.push(Surf::tube(&coil, 8, |_| 0.0005));
        }
    }
    parts.push(solid(copper, metal("Cu", 0.12)?)?);
    parts.push(solid(black, paint([0.55, 0.10, 0.03], 0.2)?)?);
    // Frame: a base and two posts with a bar.
    let mut frame = Surf::block(v(-0.066, 0.0, -0.030), v(0.066, 0.016, 0.030), 0.0012);
    let high = base + long + 0.006;
    frame.add(Surf::block(
        v(-0.066, high, -0.016),
        v(0.066, high + 0.008, 0.016),
        0.001,
    ));
    parts.push(frame.with(stuff::glaze([0.035, 0.035, 0.038], 0.35, 401)?)?);
    let mut posts = Vec::new();
    for x in [-0.059, 0.059] {
        posts.extend(
            can(0.0035, 0.016, high, 0.0002, 40)
                .into_iter()
                .map(|s| moved(s, v(x, 0.0, 0.0))),
        );
        posts.extend(
            can(0.0055, high + 0.008, high + 0.013, 0.0006, 6)
                .into_iter()
                .map(|s| moved(s, v(x, 0.0, 0.0))),
        );
    }
    parts.push(solid(posts, metal("Fe", 0.15)?)?);
    let mut desk = Desk::new()?;
    desk.wood = stuff::walnut(0.4, 402)?;
    desk.wall = [0.035, 0.037, 0.042];
    desk.back = 0.45;
    desk.around(cx, parts.into())
}

pub(super) const CRITICAL_TUBES: Phenomenon = Phenomenon {
    id: "critical_tubes",
    label: "臨界点で白くにごる二酸化炭素の管",
    group: Group::Water,
    terms: &["PH-06-021", "PH-19-014", "PH-11-061"],
    about: "二酸化炭素を臨界密度で封じた三本の厚い管。左は臨界温度より低く、液と気の境目が見える。中は臨界点を通ってゆっくり冷え、密度の揺らぎが光を散らして白くにごる。右は超臨界で、境目がなく透明。にごりは圧縮率と相関長のべき乗則から Einstein–Smoluchowski と Ornstein–Zernike の式で波長ごとに計算する。べきの前の係数は文献の値だが unverified。管の中の温度むらは 1 mK、重さによる密度の傾きは入れない。器具は決まった形",
    inputs: &[
        input(
            "cold",
            "左の管の温度（臨界点との差）",
            "K",
            -6.0,
            -30.0,
            -0.01,
        ),
        input("hot", "右の管の温度（臨界点との差）", "K", 8.0, 0.01, 40.0),
        input("sweep", "中の管が冷える幅の半分", "K", 0.06, 0.001, 5.0),
        BACKDROP,
    ],
    duration: Some(240.0),
    view: View::new([0.03, 0.098, 0.33], [0.0, 0.070, 0.0], 24.0, Light::Void),
    build: critical_tubes,
};

// ---------------------------------------------------------------- triple point

/// Radius (m) of the ice around a rod of the radius `a` that is kept `cold` K below the melting point for
/// `seconds`: heat goes through the ice as fast as the water freezes,
/// `k ΔT t / (ρ L) = r²/2 ln(r/a) − (r² − a²)/4`.
///
/// Terms: PH-06-022
pub(super) fn mantle(a: f64, cold: f64, seconds: f64) -> Result<f64, String> {
    let mean = Temperature::new(ZERO - 0.5 * cold);
    let k = ice::thermal_conductivity(mean).map_err(text)?.value();
    let p = Pressure::new(101_325.0);
    let rho = ice::properties(mean, p).map_err(text)?.density.value();
    let latent = phase::latent_heat_of_fusion(p).map_err(text)?.value();
    let want = k * cold * seconds / (rho * latent);
    let (mut lo, mut hi) = (a, a + 0.5);
    for _ in 0..60 {
        let r = 0.5 * (lo + hi);
        if 0.5 * r * r * (r / a).ln() - 0.25 * (r * r - a * a) < want {
            lo = r;
        } else {
            hi = r;
        }
    }
    Ok(lo)
}

fn triple_point_cell(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let triple = WaterTriplePoint::water(
        cx.si("thermo.equilibrium.triple_temperature_scale")?,
        cx.si("thermo.equilibrium.triple_pressure_scale")?,
    )
    .map_err(text)?;
    // Without air above, water boils away or freezes until its vapour has the pressure of the triple point.
    let zero = triple.temperature.value();
    let cold = cx.get("cold") + zero - ZERO;
    let (r, wall, high) = (0.0240, 0.0022, 0.225);
    let (well, thin) = (0.0062, 0.0011);
    let level = 0.192;
    let radius = mantle(well, cold, cx.time.max(1.0))?.min(r - 0.0035);
    let tip = 0.034;
    let glass = still("N-BK7")?;
    let (n_w, n_i) = (still("water")?, still("ice")?);
    let lathe = |p: &[(f64, f64)]| Surf::lathe(p, 160);
    let arc = |r: f64, c: f64, from: f64, to: f64, n: u32| -> Vec<(f64, f64)> {
        (0..=n)
            .map(|i| {
                let (s, co) = (from + (to - from) * f64::from(i) / f64::from(n)).sin_cos();
                ((r * co).max(0.0), c + r * s)
            })
            .collect()
    };
    let mut parts = Vec::new();
    // Outer face of the body, its shoulder, and the neck where the well leaves.
    let foot = r + wall;
    let mut outer = arc(foot, foot, -0.5 * PI, 0.0, 16);
    outer[0].0 = 0.0;
    let shoulder = |q: f64, end: f64| {
        let a = (end / q).acos();
        arc(q, high, 0.0, a, 16)
    };
    let neck = well + thin;
    outer.extend(shoulder(foot, neck + 0.0004));
    outer.push((neck, high + 0.036));
    outer.extend((1..6).map(|i| {
        let (s, c) = (PI * f64::from(i) / 6.0).sin_cos();
        (
            well + 0.5 * thin + 0.5 * thin * c,
            high + 0.036 + 0.5 * thin * s,
        )
    }));
    outer.push((well, high + 0.036));
    // The well, seen from its inside.
    outer.push((well, tip + well));
    let mut end = arc(well, tip + well, 0.0, -0.5 * PI, 12);
    end[12].0 = 0.0;
    outer.extend(end);
    parts.push(lathe(&outer).round(clear(glass.clone(), None, None))?);
    // Inner face of the body: water up to the level, vapour above.
    let edge = level + CLIMB.1;
    let mut wet = arc(r, foot, -0.5 * PI, 0.0, 16);
    wet[0].0 = 0.0;
    wet.push((r, edge));
    parts.push(lathe(&wet).round(clear(n_w.clone(), Some(glass.clone()), None))?);
    let mut dry = vec![(r, edge)];
    dry.extend(shoulder(r, neck));
    parts.push(lathe(&dry).round(clear(plain(1.0), Some(glass.clone()), None))?);
    // Outer face of the well: ice, water, vapour.
    let ice_top = level - 0.012;
    let mut iced = arc(neck, tip + well, -0.5 * PI, 0.0, 12);
    iced[0].0 = 0.0;
    iced.push((neck, ice_top));
    parts.push(lathe(&iced).round(clear(glass.clone(), Some(n_i.clone()), None))?);
    parts.push(lathe(&[(neck, ice_top), (neck, edge)]).round(clear(
        glass.clone(),
        Some(n_w.clone()),
        None,
    ))?);
    parts.push(lathe(&[(neck, edge), (neck, high + 0.024)]).round(clear(glass, None, None))?);
    // Ice around the well: clear with fine cracks and small bubbles near the cold wall, a wavy face outside.
    let grown = radius - well;
    let wavy = |p: V| {
        let d = 0.05 * grown * noise(seed, v(p.x * 110.0, p.y * 45.0, p.z * 110.0), 3);
        let q = p.x.hypot(p.z).max(1e-9);
        let t = super::kit::smooth(neck, neck + 0.0015, q);
        v(p.x * (1.0 + t * d / q), p.y, p.z * (1.0 + t * d / q))
    };
    let mut outside = arc(radius, tip + well, -0.5 * PI, 0.0, 24);
    outside[0].0 = 0.0;
    outside.extend((1..=60).map(|i| {
        (
            radius,
            tip + well + (ice_top - radius + neck - tip - well) * f64::from(i) / 60.0,
        )
    }));
    outside.extend(
        arc(radius - neck, ice_top - radius + neck, 0.0, 0.5 * PI, 14)
            .into_iter()
            .map(|p| (p.0 + neck, p.1)),
    );
    let mut coat = lathe(&outside);
    coat.map(wavy);
    let milky = medium(|_| 0.0, |_| 22.0, 0.8)?;
    parts.push(coat.round(clear(n_i.clone(), Some(n_w.clone()), Some(milky)))?);
    // Cracks: thin gaps in the ice that stand out from the well.
    let rng = Rng::new(seed, 0x3B1E);
    let mut cracks = Surf::default();
    if grown > 0.002 {
        for i in 0..70usize {
            let u = dice(&rng, i, 1);
            let a = 2.0 * PI * u(0);
            let y = tip + 0.012 + (ice_top - tip - 0.028) * u(1);
            let (tall, deep) = (0.003 + 0.010 * u(2), (0.25 + 0.55 * u(3)) * (radius - neck));
            let (lean, twist) = (0.9 * (u(4) - 0.5), 0.5 * (u(5) - 0.5));
            for face in 0..2 {
                let off = 6e-6 * f64::from(face);
                cracks.add(Surf::grid(8, 8, false, |s, w| {
                    let s = if face == 0 { s } else { 1.0 - s };
                    let q = neck + 0.0003 + deep * s;
                    let h = tall * (1.0 - s * s).max(0.0).sqrt() * (w - 0.5);
                    let g = a
                        + twist * s
                        + lean * h / q
                        + off / q
                        + 0.02 * noise(seed + i as u64, v(s * 3.0, w * 3.0, 0.0), 2);
                    v(q * g.cos(), y + h, q * g.sin())
                }));
            }
        }
        parts.push(cracks.with(clear(plain(1.0), Some(n_i), None))?);
    }
    // Free face of the water between the well and the wall.
    let face: Vec<(f64, f64)> = (0..=60)
        .map(|k| {
            let t = 0.5 - 0.5 * (PI * f64::from(k) / 60.0).cos();
            let q = r + (neck - r) * t;
            let up = (-(r - q) / CLIMB.0).exp() + (-(q - neck) / CLIMB.0).exp();
            (q, level + CLIMB.1 * up.min(1.0))
        })
        .collect();
    parts.push(lathe(&face).round(clear(n_w, None, None))?);
    // Probe in the well, with its head and cable.
    let probe = [
        (0.0, tip + well + 0.001),
        (0.0024, tip + well + 0.002),
        (0.0030, tip + well + 0.004),
        (0.0030, high + 0.075),
    ];
    parts.push(Surf::lathe(&probe, 48).round(metal("Fe", 0.10)?)?);
    parts.push(solid(
        can(0.0078, high + 0.062, high + 0.110, 0.0012, 64),
        paint([0.03, 0.03, 0.032], 0.25)?,
    )?);
    let cable: Vec<V> = (0..=60)
        .map(|i| {
            let t = f64::from(i) / 60.0;
            v(
                0.16 * t * t,
                high + 0.108 + 0.07 * (PI * (0.15 + t)).sin() - 0.032,
                -0.10 * t,
            )
        })
        .collect();
    parts.push(Surf::tube(&cable, 16, |_| 0.0021).round(paint([0.03; 3], 0.3)?)?);
    // Stand: a turned foot with a felt ring.
    let foot_y = 0.0;
    let lift = 0.016;
    let made = Parts::from(parts).placed(&crate::Placement {
        position: v(0.0, foot_y + lift, 0.0),
        ..crate::Placement::default()
    })?;
    let mut parts = made.primitives;
    let cup = foot + 0.0012;
    let hollow = |q: f64| lift + 0.0 - 0.0008 + foot - (foot * foot - q * q).max(0.0).sqrt();
    let mut line = vec![
        (0.0, 0.0),
        (0.050, 0.0),
        (0.052, 0.002),
        (0.052, 0.012),
        (0.049, 0.016),
        (cup + 0.007, 0.022),
        (cup + 0.006, 0.046),
        (cup + 0.004, 0.048),
        (cup + 0.001, 0.0478),
    ];
    line.extend((0..=20).map(|i| {
        let q = (cup - 0.0014) * (1.0 - f64::from(i) / 20.0);
        (q, hollow(q))
    }));
    parts.push(Surf::lathe(&line, 120).round(stuff::glaze([0.028, 0.03, 0.034], 0.4, 411)?)?);
    let mut desk = Desk::new()?;
    desk.wall = [0.13, 0.16, 0.19];
    desk.back = 0.55;
    desk.around(cx, parts.into())
}

pub(super) const TRIPLE_POINT_CELL: Phenomenon = Phenomenon {
    id: "triple_point_cell",
    label: "水の三重点セル",
    group: Group::Water,
    terms: &["PH-06-022"],
    about: "空気を抜いたガラスに純水を封じ、中央の管を冷やして氷の衣をつける。氷・水・水蒸気が一つの器の中で釣り合い、0.01 °C、約 612 Pa にとどまる。温度計の校正に使う道具。氷の厚さは管の冷たさと時間から、氷を通る熱と潜熱の釣り合いで計算する。氷の細かいひびと波、にごりは乱数と代表値。器の寸法は代表値",
    inputs: &[
        input("cold", "管の冷たさ（0 °C との差）", "K", 40.0, 1.0, 78.0),
        SEED,
        BACKDROP,
    ],
    duration: Some(1200.0),
    view: View::new([0.10, 0.215, 0.56], [0.0, 0.138, 0.0], 28.0, Light::Void),
    build: triple_point_cell,
};

// ---------------------------------------------------------------- bumping

/// Volume (m³) of a vapour bubble in water that is `hot` K above its boiling point, `seconds` after it began.
/// Beyond the width of the tube it keeps the rate of a free one.
///
/// Terms: PH-06-024
pub(super) fn burst(hot: f64, seconds: f64) -> Result<f64, String> {
    let p = Pressure::new(101_325.0);
    let boil = saturation::saturation_temperature(p).map_err(text)?;
    let l = liquid::properties(Temperature::new(boil.value() - 0.01), p).map_err(text)?;
    let g = vapor::properties(Temperature::new(boil.value() + 0.01), p).map_err(text)?;
    let model = BubbleGrowthModel {
        liquid_density: l.density,
        vapor_density: g.density,
        liquid_specific_heat: l.isobaric_heat_capacity,
        liquid_thermal_conductivity: transport::thermal_conductivity(
            Temperature::new(boil.value() - 0.01),
            p,
        )
        .map_err(text)?,
        latent_heat: phase::vaporization_enthalpy(boil).map_err(text)?,
        saturation_temperature: boil,
        shape_factor: 2.0 / 3.0,
    };
    let r = mikic_radius(&model, Temperature::new(hot), Time::new(seconds))
        .map_err(text)?
        .value();
    Ok(4.0 / 3.0 * PI * r.powi(3))
}

/// Lathe profile of a bubble of the volume `size` in a tube of the radius `r`: a ball while it fits, then a
/// bullet with a round nose, `film` from the wall.
fn bullet(size: f64, r: f64, film: f64, foot: f64) -> Vec<(f64, f64)> {
    let q = r - film;
    let free = (3.0 * size / (4.0 * PI)).cbrt();
    let (w, straight) = if free < q {
        (free, 0.0)
    } else {
        (q, (size - 4.0 / 3.0 * PI * q.powi(3)) / (PI * q * q))
    };
    let mut line: Vec<(f64, f64)> = (0..=20)
        .map(|i| {
            let (s, c) = (0.5 * PI * f64::from(i) / 20.0).sin_cos();
            (if i == 0 { 0.0 } else { w * s }, foot + w * (1.0 - c))
        })
        .collect();
    let n = 60;
    line.extend((1..=n).map(|i| (w, foot + w + straight * f64::from(i) / f64::from(n))));
    line.extend((1..=24).map(|i| {
        let (s, c) = (0.5 * PI * f64::from(i) / 24.0).sin_cos();
        (
            if i == 24 { 0.0 } else { w * c },
            foot + w + straight + w * s,
        )
    }));
    line
}

fn bumping_tube(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xB0B);
    let g = cx.si("env.planet.surface_gravity")?;
    let (r, wall, high) = (0.0092, 0.0012, 0.165);
    let rest = cx.get("water") * 1e-6 / (PI * r * r);
    let tube = Vessel::beaker(r, high, wall, 0.0085);
    let size = burst(cx.get("superheat"), cx.time)?;
    let film = 0.0007;
    let lift =
        |t: f64| -> Result<f64, String> { Ok(burst(cx.get("superheat"), t)? / (PI * r * r)) };
    let foot = wall + 0.0035;
    let line = bullet(size, r, film, foot);
    let nose = line[line.len() - 1].1;
    let level = wall + rest + size / (PI * r * r);
    let water = still("water")?;
    let n = 1.3185;
    let mut parts = Vec::new();
    // The slug of water between the nose and the free face; what is above the mouth has left as drops.
    let mouth = high - 0.004;
    let top = level.min(mouth);
    let open = nose + 0.002 > mouth;
    let shape = |s: Surf, k: u64, weight: f64| {
        let mut s = s;
        s.map(|p| {
            let q = p.x.hypot(p.z);
            let t = 1.0 - (q / (r - film)).powi(6).min(1.0);
            let w = noise(seed + k, v(p.x * 260.0, p.y * 90.0, p.z * 260.0), 3);
            v(p.x, p.y + weight * 0.0016 * t * w, p.z)
        });
        s
    };
    let fluid = Layer {
        top,
        index: n,
        medium: None,
    };
    parts.extend(tube.filled(&[fluid], None)?);
    let hollow = if open {
        // The bubble has broken through: the film on the wall is left, open at the top.
        line.iter().map(|p| (p.0, p.1.min(top + 0.0005))).collect()
    } else {
        line
    };
    if size > 1e-12 {
        parts.push(
            shape(
                Surf::lathe(&hollow, 120),
                1,
                if size > 2e-6 { 1.0 } else { 0.0 },
            )
            .round(clear(plain(1.0), Some(plain(n)), None))?,
        );
    }
    // Small bubbles in the hot water around.
    let bead = shared(ball(v(0.0, 0.0, 0.0), v(1.0, 1.0, 1.0), 12), true)?;
    let mut bubbles = Vec::new();
    for i in 0..60usize {
        let u = dice(&rng, i, 2);
        let s = 0.00025 + 0.0011 * u(0).powi(3);
        let q = (r - 0.0004 - s) * u(1).sqrt();
        let a = 2.0 * PI * u(2);
        let y = nose + s + 0.001 + (top - nose - 0.003).max(0.0) * u(3);
        if y + s + 0.0005 < top && cx.time > 0.004 {
            bubbles.push(HerdCopy {
                mesh: 0,
                rotation: upright(v(0.0, 1.0, 0.0), 0.0),
                scale: s,
                position: v(q * a.cos(), y, q * a.sin()),
            });
        }
    }
    if !bubbles.is_empty() {
        parts.push(herd(
            vec![bead.clone()],
            bubbles,
            clear(plain(1.0), Some(plain(n)), None),
        )?);
    }
    // Drops thrown from the free face: they left it at some moment with its speed and fly on.
    let mut drops = Vec::new();
    let mut seen = 0usize;
    for i in 0..900usize {
        let u = dice(&rng, i, 3);
        let born = cx.get("course") * u(0);
        if born > cx.time {
            continue;
        }
        let up = (lift(born + 1e-4)? - lift(born)?) / 1e-4;
        // Bond number: drops break off when the push beats the surface tension.
        if up < 0.25 {
            continue;
        }
        let start = (wall + rest + lift(born)?).min(high);
        let age = cx.time - born;
        let v0 = up * (0.9 + 0.8 * u(1));
        let a = 2.0 * PI * u(2);
        let side = 0.16 * v0 * u(3);
        let y = start + v0 * age - 0.5 * g * age * age;
        let q = 0.7 * r * u(4).sqrt() + side * age;
        let s = 0.0005 + 0.0021 * u(5).powi(3);
        // In the tube the wall catches those that fly aside.
        if y < high + 0.002 && q > r - s - 0.0004 || y < level.min(high) + 2.0 * s || y < 0.0 {
            continue;
        }
        seen += 1;
        drops.push(HerdCopy {
            mesh: 0,
            rotation: upright(v(0.0, 1.0, 0.0), 0.0),
            scale: s,
            position: v(q * a.cos(), y, q * a.sin()),
        });
    }
    if seen > 0 {
        parts.push(herd(vec![bead], drops, clear(water, None, None))?);
    }
    // Tube in a clamp over a spirit lamp.
    let lift_up = 0.126;
    let made = Parts::from(parts).placed(&crate::Placement {
        position: v(0.0, lift_up, 0.0),
        ..crate::Placement::default()
    })?;
    let mut parts = made;
    parts
        .primitives
        .extend(clamp(v(0.0, lift_up + 0.125, 0.0), r + wall)?);
    let lamp = super::kit::burner(cx, v(0.0, 0.0, 0.0))?;
    parts.primitives.extend(lamp.primitives);
    parts.volumes.extend(lamp.volumes);
    let mut desk = Desk::new()?;
    desk.wall = [0.10, 0.115, 0.125];
    desk.back = 0.7;
    desk.around(cx, parts)
}

/// Clamp of cast iron with cork, that holds a tube of the radius `r` at `at`, on a rod behind it.
pub(super) fn clamp(at: V, r: f64) -> Result<Vec<Primitive>, String> {
    let post = v(0.085, 0.0, -0.045);
    let mut iron = Vec::new();
    let mut cork = Vec::new();
    let half = 0.007;
    let way = v(post.x - at.x, 0.0, post.z - at.z).normalized();
    let across = v(-way.z, 0.0, way.x);
    for side in [-1.0, 1.0] {
        // Jaw: a bent flat finger around the tube.
        let arc = |q: f64, a: f64| at + (way * -a.cos() + across * (side * a.sin())) * q;
        let (lo, hi) = (0.35, 2.75);
        let shell = |q0: f64, q1: f64| {
            let f = |q: f64, flip: bool| {
                Surf::grid(24, 1, false, move |u, w| {
                    let u = if flip { 1.0 - u } else { u };
                    let a = lo + (hi - lo) * u;
                    arc(q, a) + v(0.0, half * (2.0 * w - 1.0), 0.0)
                })
            };
            let ring = |y: f64, flip: bool| {
                Surf::grid(24, 1, false, move |u, w| {
                    let u = if flip { 1.0 - u } else { u };
                    arc(q0 + (q1 - q0) * w, lo + (hi - lo) * u) + v(0.0, y, 0.0)
                })
            };
            let s = side > 0.0;
            vec![f(q1, s), f(q0, !s), ring(half, !s), ring(-half, s)]
        };
        cork.extend(shell(r + 0.0002, r + 0.0030));
        iron.extend(shell(r + 0.0030, r + 0.0058));
        iron.push(Surf::tube(
            &[
                arc(r + 0.0045, 2.70),
                at + way * (r + 0.020) + across * (side * 0.008),
                at + way * (r + 0.036) + across * (side * 0.004),
            ],
            16,
            |_| 0.0042,
        ));
    }
    let start = at + way * (r + 0.032);
    let end = v(post.x, at.y, post.z);
    iron.push(Surf::tube(
        &[start, start + (end - start) * 0.5, end],
        24,
        |_| 0.0055,
    ));
    iron.push(Surf::block(
        end - v(0.013, 0.012, 0.013),
        end + v(0.013, 0.012, 0.013),
        0.003,
    ));
    iron.push(along(
        Surf::lathe(
            &[
                (0.0026, 0.0),
                (0.0026, 0.016),
                (0.0075, 0.016),
                (0.0075, 0.020),
                (0.0, 0.020),
            ],
            30,
        ),
        end + v(0.0, 0.0, 0.013),
        v(0.0, 0.0, 1.0),
    ));
    let mut out = vec![
        solid(iron, stuff::glaze([0.17, 0.175, 0.18], 0.4, 421)?)?,
        solid(cork, stuff::pine(0.0, 422)?)?,
    ];
    out.push(solid(
        can(0.006, 0.008, at.y + 0.10, 0.0008, 48)
            .into_iter()
            .map(|s| moved(s, v(post.x, 0.0, post.z)))
            .collect(),
        metal("Fe", 0.12)?,
    )?);
    let base = Surf::block(
        v(post.x - 0.16, 0.0, post.z - 0.045),
        v(post.x + 0.03, 0.010, post.z + 0.10),
        0.003,
    );
    out.push(base.with(stuff::glaze([0.045, 0.06, 0.055], 0.4, 423)?)?);
    Ok(out)
}

pub(super) const BUMPING_TUBE: Phenomenon = Phenomenon {
    id: "bumping_tube",
    label: "突沸で噴き出す試験管の水",
    group: Group::Water,
    terms: &["PH-06-024"],
    about: "きれいな試験管の水は沸点を過ぎても沸かず、過熱した所に一つ泡ができると一気に育って、上の水を押し出す。泡の体積は過熱度から Mikic らの式で求め、管より太くなった後も同じ体積の速さで伸びるとする。水面は泡の体積の分だけ上がり、しぶきはその時の速さで飛ぶ。しぶきの大きさと向き、面の乱れは乱数。蒸気の圧力の抜けと管の口より上の水のかたまりは省く",
    inputs: &[
        input("superheat", "過熱度", "K", 19.0, 5.0, 40.0),
        input("water", "水の量", "mL", 17.0, 5.0, 30.0),
        input("course", "しぶきの出る間", "s", 0.24, 0.05, 1.0),
        SEED,
        BACKDROP,
    ],
    duration: Some(0.30),
    view: View::new([0.02, 0.25, 0.62], [0.022, 0.215, 0.0], 25.0, Light::Void),
    build: bumping_tube,
};
