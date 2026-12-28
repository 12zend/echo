//! Cold things: helium that climbs out of a warmed tube, dry-ice snow from a fire extinguisher, and a pond
//! under ice.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::{Density, Pressure, Temperature};
use echo_light::geometry::HerdCopy;
use echo_thermo::transitions::superfluid::{fountain_pressure, superfluid_fraction};
use echo_thermo::water::{ice, liquid, phase};

use super::kit::{
    BACKDROP, Desk, Layer, SEED, Vessel, ZERO, along, ball, can, clear, dice, herd, moved, paint,
    plain, smooth, solid, still, text,
};
use crate::fields::{cloud, filled, tabulate};
use crate::gallery::{Light, View};
use crate::places::{shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::metal;
use crate::{Cx, Group, Parts, Phenomenon, flat, input, phases, stuff};

// ---------------------------------------------------------------- helium

/// Entropy (J/(kg K)) of liquid helium at `kelvin`, below the λ point `top`: `1580 (T/Tλ)^5.6`, a fit
/// (unverified).
pub(super) fn entropy(kelvin: f64, top: f64) -> f64 {
    1580.0 * (kelvin / top).powf(5.6)
}

/// Height (m) to which the fountain pressure lifts helium at `kelvin` that is `warmer` K warmer inside: the
/// pressure `ρ s ΔT` over the weight `ρ g`. Nothing flows without a superfluid part.
///
/// Terms: PH-06-031
pub(super) fn fountain(
    (kelvin, warmer): (f64, f64),
    (top, exponent): (f64, f64),
    g: f64,
) -> Result<f64, String> {
    let part = superfluid_fraction(Temperature::new(kelvin), Temperature::new(top), exponent)
        .map_err(text)?;
    if part <= 0.0 {
        return Ok(0.0);
    }
    let rho = 145.0;
    let p = fountain_pressure(
        Density::new(rho),
        entropy(kelvin, top),
        Temperature::new(warmer),
    )
    .map_err(text)?;
    Ok(p.value() / (rho * g))
}

fn helium_fountain(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let g = cx.si("env.planet.surface_gravity")?;
    let law = (
        cx.si("thermo.superfluid.lambda_temperature")?,
        cx.si("thermo.superfluid.exponent")?,
    );
    let rise = fountain((cx.get("bath"), cx.get("warmer") * 1e-3), law, g)?;
    // Index of liquid helium 1.026 (unverified).
    let index = 1.026;
    let level = 0.075;
    let tip = 0.096;
    let vessel = Vessel::beaker(0.036, 0.290, 0.0022, 0.022);
    let liquid = Layer {
        top: level,
        index,
        medium: None,
    };
    let lift = v(0.0, 0.022, 0.0);
    let parts: Vec<_> = vessel.filled(&[liquid], None)?.into_iter().collect();
    let made = Parts::from(parts).placed(&crate::Placement {
        position: lift,
        ..crate::Placement::default()
    })?;
    let mut parts = made.primitives;
    let steel = metal("Cr", 0.16)?;
    let foot = lift.y;
    // Tube with the plug of fine powder: a wide body, a cone and a thin nozzle.
    let body = [
        vec![(0.0, foot + 0.026), (0.0085, foot + 0.026)],
        vec![(0.0085, foot + 0.026), (0.0090, foot + 0.0265)],
        vec![(0.0090, foot + 0.0265), (0.0090, foot + 0.058)],
        vec![(0.0090, foot + 0.058), (0.0022, foot + 0.070)],
        vec![(0.0022, foot + 0.070), (0.0014, foot + tip - 0.001)],
        vec![(0.0014, foot + tip - 0.001), (0.0012, foot + tip)],
        vec![(0.0012, foot + tip), (0.0009, foot + tip)],
        vec![(0.0009, foot + tip), (0.0009, foot + tip - 0.01)],
    ];
    let mut iron: Vec<Surf> = body.iter().map(|l| Surf::lathe(l, 72)).collect();
    // Two rods carry it from the ring at the top.
    for x in [-0.021, 0.021] {
        iron.push(Surf::tube(
            &[
                v(x, foot + 0.045, 0.0),
                v(x, foot + 0.17, 0.0),
                v(x, foot + 0.296, 0.0),
            ],
            16,
            |_| 0.0011,
        ));
        iron.push(Surf::tube(
            &[
                v(x, foot + 0.045, 0.0),
                v(0.5 * x, foot + 0.045, 0.0),
                v(0.3 * x, foot + 0.045, 0.0),
            ],
            16,
            |_| 0.0011,
        ));
    }
    parts.push(solid(iron, metal("Cu", 0.22)?)?);
    let mut lid: Vec<Surf> = can(0.056, foot + 0.291, foot + 0.303, 0.001, 120);
    for i in 0..6 {
        let a = PI * f64::from(i) / 3.0 + 0.3;
        for p in can(0.0042, foot + 0.303, foot + 0.3065, 0.0006, 6) {
            lid.push(moved(p, v(0.047 * a.cos(), 0.0, 0.047 * a.sin())));
        }
    }
    for p in can(0.011, foot + 0.303, foot + 0.345, 0.001, 48) {
        lid.push(p);
    }
    parts.push(solid(lid, steel)?);
    // Foot of the outer vessel: a ring of cork.
    let cork = [
        (0.052, 0.0),
        (0.052, 0.016),
        (0.047, 0.018),
        (0.036, 0.017),
        (0.030, 0.006),
        (0.0, 0.004),
    ];
    parts.push(Surf::lathe(&cork, 100).with(stuff::glaze([0.045, 0.045, 0.05], 0.5, 811)?)?);
    let film = clear(plain(index), None, None);
    let start = foot + tip;
    let most = 0.170;
    let high = rise.min(most);
    if high > 0.002 {
        // Jet: it widens as it slows, r v² = const.
        let line: Vec<(f64, f64)> = (0..=80)
            .map(|i| {
                let t = f64::from(i) / 80.0;
                let y = 0.985 * high * t;
                let r = 0.0009 * (1.0 - y / high).powf(-0.25);
                let ripple = 1.0 + 0.10 * t * noise(seed + 3, v(y * 700.0, 0.0, 0.0), 2);
                (
                    if i == 80 {
                        0.0
                    } else {
                        r * ripple * (1.0 - t.powi(30)).sqrt()
                    },
                    start + y,
                )
            })
            .collect();
        parts.push(Surf::lathe(&line, 48).round(film.clone())?);
        // Drops that turn over at the top and fall in arcs.
        let rng = Rng::new(seed, 0x4E11);
        let drop = shared(ball(v(0.0, 0.0, 0.0), v(1.0, 1.0, 1.0), 20), true)?;
        let fall = (2.0 * (high + start - foot - level) / g).sqrt();
        let copies: Vec<HerdCopy> = (0..cx.count("drops"))
            .filter_map(|i| {
                let u = dice(&rng, i, 1);
                let t = fall * u(0);
                // They leave the top at up to a tenth of the speed of the jet.
                let out = 0.02 + 0.085 * (2.0 * g * high).sqrt() * u(1).sqrt();
                let a = 2.0 * PI * u(2);
                let up = high * (0.90 + 0.10 * u(3));
                let y = start + up - 0.5 * g * t * t;
                let q = out * t;
                (y > foot + level + 0.001 && q < 0.034).then(|| HerdCopy {
                    mesh: 0,
                    rotation: upright(v(0.0, 1.0, 0.0), 0.0),
                    scale: 0.00030 + 0.00055 * u(4) * u(4),
                    position: v(q * a.cos(), y, q * a.sin()),
                })
            })
            .collect();
        if !copies.is_empty() {
            parts.push(herd(vec![drop], copies, film)?);
        }
    }
    // Bright boards behind with a dark gap: only light that is bent reaches the eye from the gap.
    if cx.get("backdrop") >= 0.5 {
        for side in [-1.0, 1.0] {
            parts.push(super::kit::panel(
                v(side * 0.045 - 0.024, 0.19, -0.20),
                v(0.020, 0.0, 0.0),
                v(0.0, 0.16, 0.0),
                super::kit::white(cx.get("lamp")),
            )?);
        }
    }
    let mut desk = Desk::new()?;
    desk.nits = (300.0, 100.0);
    desk.wood = stuff::glaze([0.10, 0.10, 0.11], 0.35, 812)?;
    desk.wall = [0.025, 0.028, 0.034];
    desk.back = 0.6;
    desk.around(cx, parts.into())
}

pub(super) const HELIUM_FOUNTAIN: Phenomenon = Phenomenon {
    id: "helium_fountain",
    label: "超流動ヘリウムの噴水",
    group: Group::Water,
    terms: &["PH-06-031"],
    about: "2.17 K より冷たい液体ヘリウムに、細かい粉をつめた銅の管を立てる。粘らない成分だけが粉を通って暖かい内側へ流れこみ、管の先から噴き上がる。高さは噴水圧 ρsΔT と重さの釣り合いで計算し、空気や縁の抵抗は入れていない。外側の魔法瓶は省いた。ヘリウムは屈折率がほとんど 1 なので淡くしか見えない。それで、すき間のある明るい板を後ろに置き、曲がった光で縁を光らせる（暗視野の照明）。エントロピーの式と屈折率は代表値（unverified）。噴水の頂の散り方としずくの大きさは仮定で乱数。装置の高さで噴水は 17 cm までにとどめる",
    inputs: &[
        input("bath", "ヘリウムの温度", "K", 1.6, 1.0, 2.5),
        input("warmer", "内側の温度の差", "mK", 3.6, 0.0, 20.0),
        input("lamp", "後ろの板の輝度", "cd/m²", 1500.0, 0.0, 20000.0),
        input("drops", "しずくの数", "個", 900.0, 0.0, 5000.0),
        SEED,
        BACKDROP,
    ],
    duration: None,
    view: View::new([0.06, 0.19, 0.50], [0.0, 0.165, 0.0], 25.0, Light::Void),
    build: helium_fountain,
};

// ---------------------------------------------------------------- dry ice

/// Share of the mass of liquid carbon dioxide at `celsius` that becomes snow when it is let out to one
/// atmosphere: the enthalpy stays, `h = x h_s + (1 − x) h_g` at −78.5 °C.
///
/// Enthalpy of the liquid (0 °C: 200 kJ/kg) as a line through 200 at 0 °C and 256 at 20 °C; of the gas 424;
/// heat of sublimation 571 kJ/kg. Handbook values, unverified.
///
/// Terms: PH-06-042
pub(super) fn snow_share(celsius: f64) -> f64 {
    ((424.0 - (200.0 + 2.8 * celsius)) / 571.0).clamp(0.0, 1.0)
}

fn co2_extinguisher(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let share = snow_share(cx.get("bottle"));
    let flow = cx.get("flow");
    let mut parts = Vec::new();
    // Bottle at the left; the horn points right and down.
    let at = v(-0.52, 0.0, -0.10);
    let bottle = [
        (0.060, 0.004),
        (0.069, 0.012),
        (0.070, 0.030),
        (0.070, 0.400),
        (0.067, 0.428),
        (0.056, 0.455),
        (0.038, 0.474),
        (0.024, 0.482),
        (0.022, 0.500),
        (0.0, 0.5005),
    ];
    parts.push(moved(Surf::lathe(&bottle, 128), at).round(paint([0.50, 0.012, 0.010], 0.06)?)?);
    let mut brass: Vec<Surf> = can(0.019, 0.500, 0.545, 0.002, 48)
        .into_iter()
        .map(|p| moved(p, at))
        .collect();
    brass.push(Surf::tube(
        &[
            at + v(0.0, 0.525, 0.0),
            at + v(0.030, 0.525, 0.0),
            at + v(0.052, 0.525, 0.0),
        ],
        32,
        |_| 0.011,
    ));
    parts.push(solid(brass, metal("Au", 0.25)?)?);
    let mut grips = Surf::block(
        at + v(-0.105, 0.549, -0.011),
        at + v(0.020, 0.556, 0.011),
        0.002,
    );
    grips.add(Surf::tube(
        &[
            at + v(-0.105, 0.578, 0.0),
            at + v(-0.050, 0.578, 0.0),
            at + v(0.012, 0.560, 0.0),
        ],
        20,
        |_| 0.0065,
    ));
    parts.push(grips.round(stuff::glaze([0.03, 0.03, 0.032], 0.3, 821)?)?);
    let way = v(0.90, -0.40, 0.0).normalized();
    let root = at + v(0.052, 0.525, 0.0);
    let mouth = root + way * 0.285;
    let neck = Surf::tube(
        &[
            root,
            root + v(0.018, -0.002, 0.0),
            root + way * 0.045,
            root + way * 0.075,
        ],
        32,
        |_| 0.0085,
    );
    parts.push(neck.round(metal("Cr", 0.15)?)?);
    // Horn of black plastic, open at its end, with a frosted rim.
    let horn = [
        (0.010, 0.060),
        (0.013, 0.070),
        (0.017, 0.110),
        (0.043, 0.280),
        (0.0445, 0.284),
        (0.0420, 0.285),
        (0.0405, 0.280),
        (0.0140, 0.110),
        (0.0, 0.105),
    ];
    parts.push(along(Surf::lathe(&horn, 96), root, way).round(stuff::glaze(
        [0.022, 0.022, 0.024],
        0.35,
        822,
    )?)?);
    // Snow in the air: it fills a cone of gas that draws in air and slows down.
    let speed = 30.0;
    let grain = cx.get("grain") * 1e-6;
    let ground = 0.0;
    let hit = mouth + way * ((mouth.y - ground) / -way.y);
    let (lo, hi) = (v(-0.30, 0.002, -0.55), v(1.25, 0.62, 0.55));
    let blow = cx.time * 4.0;
    let started = smooth(0.0, 0.3, cx.time);
    let density = |p: V| -> f64 {
        let d = p - mouth;
        let s = d.dot(way);
        // Folds of the turbulent edge drift with the stream.
        let q = p * 7.0 - way * blow;
        let curl = v(
            noise(seed + 1, q, 3),
            noise(seed + 2, q, 3),
            noise(seed + 3, q, 3),
        );
        let ragged =
            |k: f64| (0.55 + 1.5 * noise(seed + 4, p * k - way * (blow * k / 7.0), 4)).max(0.0);
        // Free jet: half width 0.1 of the way from its virtual start.
        let r0 = 0.040;
        let free = if s > -0.012 {
            let w = r0 + 0.13 * s.max(0.0);
            let q = (d - way * s + curl * (0.55 * s.clamp(0.0, 0.6) * 0.35)).norm();
            // Mass flow of snow over the area and the speed, that falls as r0/w.
            let c = flow * share / (PI * w * w * speed * (r0 / w));
            let edge = (-(q / w).powi(2) * 1.4).exp();
            c * edge
                * ragged(16.0 - 6.0 * s.min(1.0))
                * if s < 0.0 { smooth(-0.012, 0.0, s) } else { 1.0 }
        } else {
            0.0
        };
        // Wall jet: after the ground it spreads as a low, cold layer.
        let e = p - hit;
        let far = e.x.hypot(e.z);
        let lean = 0.5 + 0.5 * e.x / far.max(1e-6);
        let reach = 0.30 + 0.75 * lean;
        let tall = 0.045 + 0.16 * far;
        let layer = flow * share / (2.0 * PI * (far + 0.12) * tall * 3.0)
            * (-(p.y / tall).powi(2)).exp()
            * (1.0 - smooth(0.55 * reach, reach, far + 0.25 * curl.x))
            * (0.3 + 1.4 * lean)
            * ragged(9.0);
        // Air that was drawn in loses its moisture as mist: counted as the snow that scatters as much.
        let w = r0 + 0.13 * s.max(0.0);
        let drawn = 1.0 - r0 / w;
        let mist = cx.get("moist") * 1e-3 * drawn * 1560.0 * grain / (1000.0 * 2.0e-6);
        let peak = flow * share / (PI * r0 * w * speed);
        free.max(layer) * (1.0 + mist / peak.max(1e-6))
    };
    let field = tabulate(lo, hi, cx.count("nodes"), |p| started * density(p))?;
    // Scattering of a cloud of balls: 3 c / (2 ρ r).
    let per = 3.0 / (2.0 * 1560.0 * grain);
    let volumes = vec![cloud(field, flat(0.0), flat(per), phases::hg(0.80)?)?];
    // Snow that settled, a hill of loose grains (density 500 kg/m³).
    let fallen = flow * share * 0.35 * cx.time;
    let area = PI * 0.24 * 0.17;
    let deep = 2.0 * fallen / 500.0 / area;
    let mound = Surf::grid(260, 200, false, |a, b| {
        let (x, z) = (1.0 * (a - 0.5), 0.8 * (0.5 - b));
        let q = ((x - 0.05) / 0.30).hypot(z / 0.21);
        let rough = 1.0 + 0.9 * noise(seed + 8, v(x * 14.0, 0.0, z * 14.0), 4);
        let fine = 0.0035 * noise(seed + 9, v(x * 60.0, 0.0, z * 60.0), 3);
        let h =
            deep * (1.35 - q * q - 0.45 * noise(seed + 10, v(x * 6.0, 0.0, z * 6.0), 3)) * rough;
        v(hit.x + x, (h + fine).max(-0.004), hit.z + z)
    });
    if fallen > 1e-3 {
        parts.push(mound.round(stuff::snow(823)?)?);
    }
    let floor = Surf::cuboid(v(-6.0, -0.1, -1.1), v(6.0, 0.002, 6.0));
    parts.push(floor.with(stuff::asphalt(824)?)?);
    let wall = Surf::cuboid(v(-6.0, -0.1, -1.3), v(6.0, 3.2, -1.1));
    parts.push(wall.with(stuff::bricks(825)?)?);
    Ok(Parts {
        primitives: parts,
        volumes,
        ..Parts::default()
    })
}

pub(super) const CO2_EXTINGUISHER: Phenomenon = Phenomenon {
    id: "co2_extinguisher",
    label: "二酸化炭素の消火器の雪",
    group: Group::Air,
    terms: &["PH-06-042"],
    about: "消火器の中で液体の二酸化炭素が、ラッパの中で一気に 1 気圧まで広がって −78.5 °C に冷え、一部がドライアイスの雪になる。雪の割合はエンタルピーが変わらない条件から計算する（表の値は unverified）。白い雲の濃さは雪の流量と粒の大きさ、それに吸いこまれた空気の水分が霧（半径 2 µm と仮定）になった分から出る。噴流の広がりの割合、粒の半径、地面に残る割合、速さは代表値で、雲のちぎれ方は乱数。真ちゅうの色は金の実測値で代える",
    inputs: &[
        input("bottle", "ボンベの温度", "°C", 20.0, -10.0, 30.0),
        input("flow", "出る量", "kg/s", 0.3, 0.0, 1.0),
        input("grain", "雪の粒の半径", "µm", 6.0, 1.0, 200.0),
        input("moist", "空気の水分", "g/m³", 9.0, 0.0, 40.0),
        input("nodes", "雲の格子の細かさ", "点", 190.0, 40.0, 400.0),
        SEED,
    ],
    duration: Some(10.0),
    view: View::new([0.45, 0.62, 2.15], [0.24, 0.25, 0.0], 38.0, Light::Overcast),
    build: co2_extinguisher,
};

// ---------------------------------------------------------------- pond

/// Thickness (m) of the ice on still water after `seconds` with its top at `cold` K below freezing: the heat
/// of freezing leaves through the ice (Stefan 1891).
///
/// Terms: PH-06-054
pub(super) fn sheet(cold: f64, seconds: f64) -> Result<f64, String> {
    let mean = Temperature::new(ZERO - 0.5 * cold);
    let p = Pressure::new(101_325.0);
    let k = ice::thermal_conductivity(mean).map_err(text)?.value();
    let rho = ice::properties(mean, p).map_err(text)?.density.value();
    let latent = phase::latent_heat_of_fusion(p).map_err(text)?.value();
    Ok((2.0 * k * cold * seconds / (rho * latent)).sqrt())
}

/// Temperature (°C) at which water is densest.
///
/// Terms: PH-06-054
pub(super) fn densest() -> Result<f64, String> {
    let rho = |c: f64| -> Result<f64, String> {
        Ok(
            liquid::properties(Temperature::new(c + ZERO), Pressure::new(101_325.0))
                .map_err(text)?
                .density
                .value(),
        )
    };
    let mut best = (0.0, 0.0);
    for i in 1..400 {
        let c = 0.02 * f64::from(i);
        let r = rho(c)?;
        if r > best.1 {
            best = (c, r);
        }
    }
    Ok(best.0)
}

/// Carp of the length 1 that looks along `+x`; `bend` moves the tail aside.
fn carp(bend: f64) -> (Surf, Surf) {
    let sway = move |x: f64| bend * (0.35 - x).max(0.0).powi(2);
    let half = |t: f64| {
        0.145 * (PI * t.powf(0.62)).sin().max(0.0).powf(0.72) * (1.0 - 0.25 * t) + 0.030 * t
    };
    let body = Surf::grid(90, 48, false, |a, b| {
        // From the nose at x = 0.5 to the root of the tail.
        let x = 0.5 - 0.80 * a;
        let h = if a < 1e-9 { 0.0 } else { half(a) };
        let w = 0.56 * h;
        let g = 2.0 * PI * b;
        let belly = if g.sin() < 0.0 { 0.86 } else { 1.0 };
        v(x, h * g.sin() * belly, w * g.cos() + sway(x))
    });
    // Fins: thin leaves with rays, seen from both sides.
    let mut fins = Surf::default();
    let mut fin = |f: &dyn Fn(f64, f64) -> (f64, f64, f64)| {
        for side in [-1.0, 1.0] {
            let mut s = Surf::grid(30, 24, false, |a, b| {
                let (x, y, z) = f(a, b);
                let ray = 0.0012 * (a * 70.0).sin();
                v(x, y, z + sway(x) + ray + side * 0.0012 * (1.0 - b))
            });
            if side < 0.0 {
                s.t.iter_mut().for_each(|t| t.swap(1, 2));
            }
            fins.add(s);
        }
    };
    // Tail with a notch.
    fin(&|a, b| {
        let y = 2.0 * a - 1.0;
        let long = 0.20 * (0.55 + 0.45 * y.abs().powf(1.4));
        (-0.285 - b * long, y * (0.026 + 0.115 * b), 0.0)
    });
    // Back fin.
    fin(&|a, b| {
        let x = 0.17 - 0.32 * a;
        let tall = 0.085 * (1.0 - 0.55 * a) * (a * 14.0).min(1.0);
        (
            x - 0.05 * b,
            half((0.5 - x) / 0.8).min(0.135) * 0.97 + b * tall,
            0.0,
        )
    });
    // Belly and side fins.
    for z in [-1.0, 1.0] {
        fin(&move |a, b| {
            let r = 0.115 * b * (0.7 + 0.3 * (PI * a).sin());
            let g = -0.35 - 1.0 * a;
            (
                0.21 - r * g.cos().abs() * 1.0 - 0.02,
                -0.075 + r * g.sin() * 0.55,
                z * (0.055 + 0.55 * r),
            )
        });
        fin(&move |a, b| {
            let r = 0.085 * b;
            (
                -0.02 - r - 0.04 * a,
                -0.105 - r * 0.6 * (1.0 - a),
                z * (0.028 + 0.25 * r),
            )
        });
    }
    (body, fins)
}

fn frozen_pond(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xF15);
    let thick = sheet(cx.get("frost"), cx.time)?;
    let deep = 1.30;
    let warm = densest()?;
    // Cold sinks in from the ice: T = Tm erf(y / √(4 α t)). The fish stay where it is nearly the densest.
    let alpha = 1.33e-7;
    let reach = (4.0 * alpha * cx.time).sqrt();
    let erf = |x: f64| {
        let n = 200;
        let h = x / f64::from(n);
        (0..n)
            .map(|i| (-((f64::from(i) + 0.5) * h).powi(2)).exp() * h)
            .sum::<f64>()
            * 2.0
            / PI.sqrt()
    };
    let water = |y: f64| warm * erf(y / reach);
    let layer = (1..100)
        .map(|i| deep * f64::from(i) / 100.0)
        .find(|y| water(*y) > 0.85 * water(deep))
        .unwrap_or(deep);
    let (frozen, wet) = (still("ice")?, still("water")?);
    let wide = 9.0;
    let mut parts = Vec::new();
    // Water below, ice, air above. The lower face of the ice is smooth with long, low waves.
    let low = Surf::grid(260, 260, false, |a, b| {
        let (x, z) = (wide * (2.0 * a - 1.0), wide * (2.0 * b - 1.0));
        let wave = 0.006 * noise(seed + 1, v(x * 1.7, 0.0, z * 1.7), 3);
        v(x, -thick + wave, z)
    });
    parts.push(low.round(clear(frozen.clone(), Some(wet.clone()), None))?);
    let top = Surf::grid(200, 200, false, |a, b| {
        let (x, z) = (wide * (2.0 * a - 1.0), wide * (1.0 - 2.0 * b));
        v(x, 0.0015 * noise(seed + 2, v(x * 3.0, 0.0, z * 3.0), 3), z)
    });
    parts.push(top.round(clear(frozen, None, None))?);
    // Snow in patches on the ice.
    let drift = Surf::grid(420, 420, false, |a, b| {
        let (x, z) = (wide * (2.0 * a - 1.0), wide * (1.0 - 2.0 * b));
        let h = 0.055 * (noise(seed + 3, v(x * 0.8, 0.0, z * 0.8), 5) + cx.get("snow"));
        v(x, 0.002 + h.max(0.0), z)
    });
    let mut thin = drift;
    let v0 = thin.v.clone();
    thin.t
        .retain(|t| t.iter().any(|i| v0[*i as usize].y > 0.0021));
    // The lower side is what shows through the ice.
    let mut under = thin.clone();
    under.t.iter_mut().for_each(|t| t.swap(1, 2));
    under.map(|p| v(p.x, 0.0018, p.z));
    thin.add(under);
    if !thin.t.is_empty() {
        parts.push(thin.with(stuff::snow(831)?)?);
    }
    // Gas that rose from the mud froze in as stacks of flat bubbles.
    let bubble = shared(ball(v(0.0, 0.0, 0.0), v(1.0, 0.16, 1.0), 16), true)?;
    let mut flat_ones = Vec::new();
    for i in 0..90 {
        let u = dice(&rng, i, 1);
        let at = v(5.0 * (u(0) - 0.5), 0.0, 1.5 - 5.0 * u(1));
        let n = 2 + (u(2) * 6.0) as usize;
        for k in 0..n {
            let w = dice(&rng, i * 16 + k, 2);
            let y = -thick * (0.12 + 0.76 * (k as f64 + 0.5 * w(0)) / n as f64);
            flat_ones.push(HerdCopy {
                mesh: 0,
                rotation: upright(v(0.0, 1.0, 0.0), 6.0 * w(1)),
                scale: (0.008 + 0.030 * w(2) * w(3)).min(thick * 0.7),
                position: at + v(0.02 * (w(4) - 0.5), y, 0.02 * (w(5) - 0.5)),
            });
        }
    }
    // Hoar lines the bubbles: they look white.
    parts.push(herd(vec![bubble], flat_ones, stuff::snow(832)?)?);
    // Bed of mud with stones, sunken leaves and weed.
    let bed = |x: f64, z: f64| {
        -deep
            + 0.10 * noise(seed + 5, v(x * 1.1, 0.0, z * 1.1), 4)
            + 0.02 * (z + 1.0).min(0.0) * 0.5
    };
    let floor = Surf::grid(400, 400, false, |a, b| {
        let (x, z) = (wide * (2.0 * a - 1.0), wide * (1.0 - 2.0 * b));
        v(
            x,
            bed(x, z) + 0.012 * noise(seed + 6, v(x * 9.0, 0.0, z * 9.0), 3),
            z,
        )
    });
    parts.push(floor.round(stuff::soil(1.0, 833)?)?);
    let stones: Vec<_> = (0..4u64)
        .map(|k| {
            let mut s = ball(v(0.0, 0.0, 0.0), v(1.0, 0.62, 0.8), 40);
            s.map(|p| p * (1.0 + 0.30 * noise(seed + 50 + k, p * 1.5, 3)));
            shared(s, true)
        })
        .collect::<Result<_, _>>()?;
    let copies = (0..60)
        .map(|i| {
            let u = dice(&rng, i, 3);
            let (x, z) = (5.0 * (u(0) - 0.5), 1.0 - 5.0 * u(1));
            HerdCopy {
                mesh: (u(2) * 4.0) as u32,
                rotation: upright(v(0.3 * (u(3) - 0.5), 1.0, 0.3 * (u(4) - 0.5)), 6.3 * u(5)),
                scale: 0.025 + 0.12 * u(6).powi(3),
                position: v(x, bed(x, z), z),
            }
        })
        .collect();
    parts.push(herd(
        stones,
        copies,
        stuff::stone("rock_basalt_fresh", 834)?,
    )?);
    let mut weed = Surf::default();
    for i in 0..220 {
        let u = dice(&rng, i, 4);
        let clump = dice(&rng, i / 22, 5);
        let (x, z) = (
            4.2 * (clump(0) - 0.5) + 0.22 * (u(0) - 0.5),
            -0.2 - 2.6 * clump(1) + 0.22 * (u(1) - 0.5),
        );
        let tall = 0.18 + 0.42 * u(2) * (0.4 + clump(2));
        let lean = v(0.35 * (u(3) - 0.5), 0.0, 0.35 * (u(4) - 0.5));
        let w = 0.004 + 0.004 * u(5);
        let spin = 6.3 * u(6);
        weed.add(Surf::grid(2, 16, false, |a, b| {
            let s = b * tall;
            let twist = spin + 2.5 * b;
            let c = v(x, bed(x, z) - 0.02 + s, z)
                + lean * (b * b * tall * 1.6)
                + v(
                    0.02 * noise(seed + i as u64, v(b * 3.0, 0.0, 0.0), 2),
                    0.0,
                    0.0,
                );
            c + v(twist.cos(), 0.0, twist.sin()) * (w * (2.0 * a - 1.0) * (1.0 - 0.8 * b * b))
        }));
    }
    parts.push(weed.round(stuff::leaf(
        &[[0.055, 0.075, 0.020], [0.10, 0.085, 0.030]],
        835,
    )?)?);
    // Carp that rest above the bed, in the warmest water.
    for i in 0..cx.count("fish") {
        let u = dice(&rng, i, 6);
        let long = 0.27 + 0.13 * u(0);
        let (x, z) = (
            -0.55 + 0.37 * i as f64 % 1.45 + 0.12 * (u(1) - 0.5),
            -0.15 - 0.62 * u(2),
        );
        let y = (-(layer + (deep - layer) * (0.25 + 0.4 * u(3)))).max(bed(x, z) + 0.30 * long);
        let turn = if u(4) < 0.35 { PI } else { 0.0 } + 0.9 * (u(5) - 0.5);
        let (s, c) = turn.sin_cos();
        let place = |mut q: Surf| {
            q.map(|p| {
                v(
                    x + long * (c * p.x + s * p.z),
                    y + long * (p.y + 0.06 * p.x),
                    z + long * (c * p.z - s * p.x),
                )
            });
            q
        };
        let (body, fins) = carp(0.9 * (u(6) - 0.5));
        let skin = [
            ([0.42, 0.10, 0.015], [0.65, 0.30, 0.08]),
            ([0.10, 0.075, 0.035], [0.30, 0.22, 0.10]),
            ([0.50, 0.44, 0.36], [0.62, 0.56, 0.48]),
        ][(u(7) * 3.0) as usize % 3];
        parts.push(place(body).round(fish_skin(skin.0, skin.1, 840 + i as u32)?)?);
        parts.push(place(fins).round(stuff::leaf(&[skin.1, skin.0], 850 + i as u32)?)?);
        for side in [-1.0, 1.0] {
            let e = ball(v(0.405, 0.030, side * 0.046), v(0.014, 0.014, 0.008), 14);
            parts.push(place(e).round(paint([0.008; 3], 0.05)?)?);
        }
    }
    // Haze of the pond: pure water takes the red; stained matter takes the blue; fine mud scatters.
    let stain = cx.get("stain");
    let a = |nm: f64| {
        0.0005 * ((nm - 420.0).max(0.0) / 28.0).exp().min(1600.0)
            + stain * (-(nm - 440.0) / 65.0).exp()
    };
    let mud = cx.get("mud");
    let of = |f: &dyn Fn(f64) -> f64| crate::rgb::sampled(|l| f(l.value() * 1e9));
    let volumes = vec![filled(
        v(-wide, -deep - 0.4, -wide),
        v(wide, -thick - 0.008, wide),
        of(&a),
        of(&|nm| mud * 550.0 / nm),
        phases::hg(0.90)?,
    )?];
    // Cloudy winter sky over the ice.
    parts.push(super::kit::panel(
        v(0.0, 6.0, 0.0),
        v(0.0, 0.0, 14.0),
        v(-14.0, 0.0, 0.0),
        super::kit::white(cx.get("sky")),
    )?);
    // Dark banks end the view.
    let mut bank = Surf::default();
    for (lo, hi) in [
        (v(-wide, -deep - 0.5, -wide), v(wide, 0.0, -wide + 0.1)),
        (v(-wide, -deep - 0.5, -wide), v(-wide + 0.1, 0.0, wide)),
        (v(wide - 0.1, -deep - 0.5, -wide), v(wide, 0.0, wide)),
        (v(-wide, -deep - 0.5, wide - 0.1), v(wide, 0.0, wide)),
    ] {
        bank.add(Surf::cuboid(lo, hi));
    }
    parts.push(bank.with(stuff::soil(1.0, 836)?)?);
    Ok(Parts {
        primitives: parts,
        volumes,
        ..Parts::default()
    })
}

/// Wet scales: the colour `back` with lighter grains of the size of a scale.
fn fish_skin(
    back: [f64; 3],
    light: [f64; 3],
    seed: u32,
) -> Result<echo_light::integrator::Material, String> {
    stuff::Kit {
        tones: vec![
            crate::rgb::reflectance(back),
            crate::rgb::reflectance(light),
        ],
        tone: stuff::grain(
            0.35,
            (0.0, 1.0),
            vec![
                stuff::fractal([0.05, 0.03, 0.05], 3, 0.5, seed),
                stuff::fractal([0.006; 3], 2, 0.35, seed + 100),
            ],
        ),
        index: 1.45,
        alpha: stuff::grain(0.22, (0.1, 0.5), Vec::new()),
        relief: None,
        through: 0.0,
        lying: false,
    }
    .made()
}

pub(super) const FROZEN_POND: Phenomenon = Phenomenon {
    id: "frozen_pond",
    label: "凍った池の下の鯉",
    group: Group::Water,
    terms: &["PH-06-054"],
    about: "冬の池を水の中から見る。水は約 4 °C で一番重いので、冷えた水は上に残って表面から凍り、底には 4 °C に近い水がたまる。鯉はその底の層にじっとしている。氷の厚さは Stefan の式、いちばん重い温度は水の状態式、冷えの深さは熱伝導の式で計算し、底からの熱と流れは入れていない。見上げると、全反射で外の空は丸い窓の中だけに見える。池の濁り、鯉の形と色、氷に閉じこめられた泡、雪の模様は代表値と乱数",
    inputs: &[
        input(
            "frost",
            "氷の上面の冷たさ（0 °C より下）",
            "K",
            6.0,
            0.0,
            40.0,
        ),
        input("sky", "くもり空の輝度", "cd/m²", 4000.0, 0.0, 20000.0),
        input("snow", "雪におおわれる割合の目安", "1", 0.02, -1.0, 1.0),
        input("fish", "鯉の数", "匹", 5.0, 0.0, 12.0),
        input(
            "stain",
            "水の茶色い色素の吸収（440 nm）",
            "1/m",
            0.55,
            0.0,
            10.0,
        ),
        input("mud", "濁りの散乱（550 nm）", "1/m", 0.7, 0.0, 20.0),
        SEED,
    ],
    duration: Some(60.0 * 86_400.0),
    view: View::new([0.15, -0.86, 1.15], [0.0, -0.78, -0.6], 62.0, Light::Void),
    build: frozen_pond,
};
