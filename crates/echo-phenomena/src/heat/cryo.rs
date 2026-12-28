//! Cold things: helium that climbs out of a warmed tube, and dry-ice snow from a fire extinguisher.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::{Density, Temperature};
use echo_light::geometry::HerdCopy;
use echo_thermo::transitions::superfluid::{fountain_pressure, superfluid_fraction};

use super::kit::{
    BACKDROP, Desk, Layer, SEED, Vessel, along, ball, can, clear, dice, herd, moved, paint, plain,
    smooth, solid, text,
};
use crate::fields::{cloud, tabulate};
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
