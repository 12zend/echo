//! Heat that does work: a small engine on a hot cup, and a gauze that makes a tube hum.

use std::f64::consts::PI;

use echo_core::units::Temperature;
use echo_light::integrator::extended::ScalarField;
use echo_thermo::equilibrium::heat::carnot_efficiency;

use super::kit::{
    BACKDROP, Desk, ZERO, along, can, clear, medium, moved, paint, plain, solid, text,
};
use super::tubes::clamp;
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, v};
use crate::surfaces::{glow, metal};
use crate::{Cx, Group, Parts, Phenomenon, input, stuff};

// ---------------------------------------------------------------- engine on a cup

/// Work (J) that air of the volume `air` (m³) at one atmosphere gives in a turn of an ideal Stirling engine
/// between `hot` and `cold` K, while its volume changes by the ratio `ratio`: `n R (Th − Tc) ln(ratio)`.
///
/// Terms: PH-06-014, PH-03-034
pub(super) fn turn_work(air: f64, hot: f64, cold: f64, ratio: f64) -> f64 {
    let moles_r = 101_325.0 * air / (0.5 * (hot + cold));
    moles_r * (hot - cold) * ratio.ln()
}

fn stirling_engine(cx: &Cx) -> Result<Parts, String> {
    let (hot, cold) = (cx.get("cup") + ZERO, cx.get("room") + ZERO);
    let (plate, tall) = (0.050, 0.020);
    let base = 0.098;
    // Swept by the small piston: 14 mm wide, 5 mm of way.
    let (pr, throw) = (0.007, 0.0025);
    let air = PI * plate * plate * tall * 0.45;
    let ratio = 1.0 + PI * pr * pr * 2.0 * throw / air;
    // A share of the ideal work is left; friction takes it, growing with the speed.
    let work = if hot > cold {
        carnot_efficiency(Temperature::new(hot), Temperature::new(cold)).map_err(text)?;
        turn_work(air, hot, cold, ratio) * cx.get("share")
    } else {
        0.0
    };
    let speed = work / cx.get("drag");
    let angle = speed * cx.time + 0.9;
    let mut parts = Vec::new();
    // Mug of hot coffee: a glazed wall around, open above.
    let mug = [
        (0.0, 0.0),
        (0.032, 0.0),
        (0.036, 0.003),
        (0.0385, 0.012),
        (0.0400, 0.060),
        (0.0410, 0.0935),
        (0.0400, base - 0.0025),
        (0.0385, 0.0945),
        (0.0370, 0.060),
        (0.0350, 0.010),
        (0.0, 0.006),
    ];
    let glaze = stuff::glaze([0.72, 0.71, 0.68], 0.08, 901)?;
    parts.push(Surf::lathe(&mug, 128).round(glaze.clone())?);
    let ear: Vec<V> = (0..=24)
        .map(|i| {
            let a = PI * (-0.5 + f64::from(i) / 24.0);
            v(-0.0385 - 0.026 * a.cos(), 0.050 + 0.026 * a.sin(), 0.0)
        })
        .collect();
    parts.push(Surf::tube(&ear, 24, |_| 0.0048).round(glaze)?);
    let brown = medium(
        |nm| 900.0 * (-(nm - 440.0) / 95.0).exp() + 60.0,
        |_| 20.0,
        0.8,
    )?;
    let coffee = Surf::lathe(&[(0.0384, 0.082), (0.0, 0.082)], 96);
    parts.push(coffee.round(clear(plain(1.335), None, Some(brown)))?);
    // Two plates of aluminium with a rim, posts and the clear ring between them.
    let lift = |p: Vec<Surf>, by: V| p.into_iter().map(move |s| moved(s, by)).collect::<Vec<_>>();
    let top = base + 0.004 + tall;
    let mut alu = Vec::new();
    alu.extend(can(plate, base, base + 0.004, 0.0005, 144));
    alu.extend(can(plate, top, top + 0.004, 0.0005, 144));
    parts.push(solid(alu, metal("Al", 0.20)?)?);
    let mut bolts = Vec::new();
    for i in 0..6 {
        let a = PI * f64::from(i) / 3.0 + 0.2;
        bolts.extend(lift(
            can(0.0024, top + 0.004, top + 0.0062, 0.0004, 6),
            v(0.045 * a.cos(), 0.0, 0.045 * a.sin()),
        ));
    }
    let wall = [
        vec![(0.0480, base + 0.004), (0.0480, top)],
        vec![(0.0465, top), (0.0465, base + 0.004)],
    ];
    parts.push(solid(
        wall.iter().map(|l| Surf::lathe(l, 144)).collect(),
        super::kit::pane(),
    )?);
    // Displacer of foam: moved by the crank a quarter turn ahead of the piston.
    let sway = 0.0045;
    let push = base + 0.004 + 0.5 * (tall - 0.009) + sway * (angle + 0.5 * PI).sin();
    parts.push(solid(
        can(0.0435, push, push + 0.009, 0.0012, 120),
        stuff::plaster([0.78, 0.80, 0.80], 902)?,
    )?);
    // Shaft in two upright bearings, a crank at each end of it and the flywheel.
    let axle = top + 0.058;
    let mut steel = Vec::new();
    let shaft = |x0: f64, x1: f64| {
        Surf::tube(
            &[
                v(x0, axle, 0.0),
                v(0.5 * (x0 + x1), axle, 0.0),
                v(x1, axle, 0.0),
            ],
            20,
            |_| 0.0015,
        )
    };
    steel.push(shaft(-0.0245, 0.040));
    // Rod of the displacer in its guide.
    steel.push(Surf::tube(
        &[
            v(0.0, push + 0.008, 0.0),
            v(0.0, push + 0.02, 0.0),
            v(0.0, axle - 0.022 + sway * (angle + 0.5 * PI).sin(), 0.0),
        ],
        16,
        |_| 0.0009,
    ));
    let pin = |a: f64, r: f64, x: f64| v(x, axle + r * a.sin(), r * a.cos());
    let (first, second) = (pin(angle + 0.5 * PI, sway, 0.0), pin(angle, throw, -0.0265));
    let rod = |a: V, b: V| Surf::tube(&[a, (a + b) * 0.5, b], 14, |_| 0.0010);
    steel.push(rod(
        first,
        v(0.0, axle - 0.022 + sway * (angle + 0.5 * PI).sin(), 0.0),
    ));
    let piston = top + 0.0165 + throw * angle.sin();
    steel.push(rod(second, v(-0.0265, piston + 0.004, 0.0)));
    for p in [first, second] {
        steel.push(Surf::tube(
            &[p - v(0.003, 0.0, 0.0), p, p + v(0.003, 0.0, 0.0)],
            12,
            |_| 0.0012,
        ));
    }
    steel.extend(bolts);
    parts.push(solid(steel, metal("Fe", 0.10)?)?);
    let mut brass = Vec::new();
    // Webs of the cranks and the guide on the plate.
    for (x, a, r) in [
        (-0.0035, angle + 0.5 * PI, sway),
        (0.0035, angle + 0.5 * PI, sway),
        (-0.0235, angle, throw),
    ] {
        for d in can(0.0042 + 0.5 * r, -0.0008, 0.0008, 0.0002, 40) {
            brass.push(along(d, pin(a, 0.5 * r, x), v(1.0, 0.0, 0.0)));
        }
    }
    brass.extend(can(0.0035, top + 0.004, top + 0.016, 0.0006, 40));
    for d in can(0.0065, -0.004, 0.004, 0.0006, 48) {
        brass.push(along(d, v(0.034, axle, 0.0), v(1.0, 0.0, 0.0)));
    }
    // Flywheel: a rim with six spokes.
    let wheel = 0.034;
    for l in [
        vec![(wheel - 0.0045, -0.003), (wheel, -0.003)],
        vec![(wheel, -0.003), (wheel, 0.003)],
        vec![(wheel, 0.003), (wheel - 0.0045, 0.003)],
        vec![(wheel - 0.0045, 0.003), (wheel - 0.0045, -0.003)],
    ] {
        brass.push(along(
            Surf::lathe(&l, 144),
            v(0.034, axle, 0.0),
            v(1.0, 0.0, 0.0),
        ));
    }
    for i in 0..6 {
        let a = angle + PI * f64::from(i) / 3.0;
        let d = v(0.0, a.sin(), a.cos());
        let c = v(0.034, axle, 0.0);
        brass.push(Surf::tube(
            &[c + d * 0.005, c + d * 0.018, c + d * (wheel - 0.004)],
            14,
            |_| 0.0013,
        ));
    }
    parts.push(solid(brass, metal("Au", 0.18)?)?);
    // Bearings and the glass cylinder of the piston of graphite.
    let mut stand = Surf::default();
    for x in [-0.015, 0.018] {
        stand.add(Surf::block(
            v(x - 0.0016, top + 0.004, -0.007),
            v(x + 0.0016, axle + 0.006, 0.007),
            0.0006,
        ));
    }
    parts.push(stand.with(metal("Al", 0.25)?)?);
    let q = v(-0.0265, 0.0, 0.0);
    let tube = [
        vec![(pr + 0.0018, top + 0.004), (pr + 0.0018, top + 0.026)],
        vec![(pr + 0.0018, top + 0.026), (pr + 0.0001, top + 0.026)],
        vec![(pr + 0.0001, top + 0.026), (pr + 0.0001, top + 0.004)],
    ];
    parts.push(solid(
        tube.iter().map(|l| moved(Surf::lathe(l, 64), q)).collect(),
        super::kit::pane(),
    )?);
    parts.push(solid(
        lift(
            can(pr - 0.0001, piston - 0.005, piston + 0.005, 0.0005, 56),
            q,
        ),
        paint([0.035, 0.035, 0.038], 0.4)?,
    )?);
    let mut desk = Desk::new()?;
    desk.wall = [0.30, 0.33, 0.35];
    desk.back = 0.7;
    desk.around(cx, parts.into())
}

pub(super) const STIRLING_ENGINE: Phenomenon = Phenomenon {
    id: "stirling_engine",
    label: "コーヒーの熱で回るスターリングエンジン",
    group: Group::Matter,
    terms: &["PH-06-014", "PH-03-034", "PH-03-035"],
    about: "熱い飲み物の上で回る小さな熱機関。下の板で暖まり上の板で冷える空気が、右の細い筒のピストンを押して仕事をし、はずみ車の運動になる。白い円板は空気を上下に移すもので、ピストンより 90 度先に動く。一回転の仕事は、逆向きにも回せる理想の Stirling サイクルの nRΔT ln(V比) に、残る割合をかけたもの。その割合と摩擦の大きさは代表値（unverified）で、回る速さはその釣り合いで決まる。動き始めと速さのむらは解いていない。真ちゅうの色は金の実測値で代える",
    inputs: &[
        input("cup", "飲み物の温度", "°C", 80.0, 0.0, 100.0),
        input("room", "上の板の温度", "°C", 30.0, 0.0, 60.0),
        input("share", "理想の仕事のうち残る割合", "1", 0.12, 0.0, 1.0),
        input(
            "drag",
            "摩擦（一回転の損失÷角速度）",
            "J·s",
            1.4e-5,
            1.0e-6,
            1.0e-2,
        ),
        BACKDROP,
    ],
    duration: Some(10.0),
    view: View::new([0.22, 0.235, 0.37], [0.0, 0.110, 0.0], 30.0, Light::Void),
    build: stirling_engine,
};

// ---------------------------------------------------------------- humming tube

/// Temperature (K) of a wire of the radius `r` (m) that stood at `hot` K, `seconds` after the flame was taken
/// away: radiation and the draught, `film` W/(m² K), cool it. Steel: 7850 kg/m³, 600 J/(kg K), emissivity of
/// the scale 0.8 (typical, unverified).
///
/// Terms: PH-06-059
pub(super) fn afterglow(sigma: f64, hot: f64, r: f64, film: f64, seconds: f64) -> f64 {
    let n = 4000;
    let dt = seconds / f64::from(n);
    let air = 293.0f64;
    (0..n).fold(hot, |t, _| {
        t - dt * 2.0 / (7850.0 * 600.0 * r)
            * (0.8 * sigma * (t.powi(4) - air.powi(4)) + film * (t - air))
    })
}

fn rijke_tube(cx: &Cx) -> Result<Parts, String> {
    let wire = 0.5e-3 * cx.get("wire");
    let kelvin = afterglow(
        cx.si("const.sigma_SB")?,
        cx.get("hot") + ZERO,
        wire,
        cx.get("film"),
        cx.time,
    );
    let (r, long) = (0.0175, 0.40);
    let low = 0.115;
    let mut parts = super::kit::burner(cx, v(0.155, 0.0, 0.035))?;
    // Tube of glass, open at both ends; it hums best with the gauze at a quarter of its length.
    let (a, b) = (low, low + long);
    let wall = 0.0018;
    let mut lines = vec![vec![(r + wall, a), (r + wall, b)], vec![(r, b), (r, a)]];
    for (y, s) in [(b, 1.0), (a, -1.0)] {
        let mut l: Vec<(f64, f64)> = (0..=8)
            .map(|i| {
                let (p, q) = (PI * f64::from(i) / 8.0).sin_cos();
                (r + 0.5 * wall + 0.5 * wall * q, y + s * 0.5 * wall * p)
            })
            .collect();
        if s < 0.0 {
            l.reverse();
        }
        lines.push(l);
    }
    parts.primitives.push(solid(
        lines.iter().map(|l| Surf::lathe(l, 128)).collect(),
        clear(super::kit::still("N-BK7")?, None, None),
    )?);
    // Gauze: two layers of wires that pass over and under each other.
    let y = low + 0.25 * long;
    let pitch = 0.0016;
    let mut net = Surf::default();
    let n = (r / pitch) as i32;
    for layer in 0..2 {
        for i in -n..=n {
            let x = f64::from(i) * pitch;
            let half = ((r - 0.0004) * (r - 0.0004) - x * x).max(0.0).sqrt();
            if half < pitch {
                continue;
            }
            for turned in [false, true] {
                let path: Vec<V> = (0..=80)
                    .map(|k| {
                        let s = half * (f64::from(k) / 40.0 - 1.0);
                        let sign = if (i + i32::from(turned)).rem_euclid(2) == 0 {
                            1.0
                        } else {
                            -1.0
                        };
                        let up = sign * wire * (PI * s / pitch).cos()
                            + 0.0016 * f64::from(layer)
                            + 0.0008 * ((x * 90.0).sin() + (s * 70.0).cos());
                        if turned {
                            v(s, y + up, x)
                        } else {
                            v(x, y + up, s)
                        }
                    })
                    .collect();
                net.add(Surf::tube(&path, 6, |_| wire));
            }
        }
    }
    let scale = stuff::glaze([0.07, 0.066, 0.064], 0.5, 911)?;
    parts
        .primitives
        .push(net.round(scale.with_thermal(glow(cx, ScalarField::Uniform(kelvin))?))?);
    // Stand with a clamp at the upper half.
    parts
        .primitives
        .extend(clamp(v(0.0, low + 0.66 * long, 0.0), r + wall)?);
    let mut desk = Desk::new()?;
    desk.wall = [0.10, 0.11, 0.125];
    desk.back = 0.6;
    let lamp = cx.get("lamp");
    desk.nits = (lamp, 0.35 * lamp);
    desk.around(cx, parts)
}

pub(super) const RIJKE_TUBE: Phenomenon = Phenomenon {
    id: "rijke_tube",
    label: "赤く焼けた金網で鳴る管",
    group: Group::Fire,
    terms: &["PH-06-059"],
    about: "縦に立てたガラス管の下から四分の一の所に金網を入れ、炎で赤くしてから炎をどける。昇る空気が網で脈打つように暖まり、管の長さで決まる低い音が大きくなる（Rijke の管）。網が冷えて赤みが消えると鳴りやむ。場面に見えるのは装置と網の熱放射だけで、音と空気の揺れは出していない。網の冷え方は放射と通り風の釣り合いで計算し、風の熱伝達、放射率、鉄の比熱は代表値（unverified）",
    inputs: &[
        input(
            "hot",
            "炎をどけたときの網の温度",
            "°C",
            980.0,
            100.0,
            1200.0,
        ),
        input("wire", "針金の太さ", "mm", 0.5, 0.1, 1.2),
        input("film", "通り風の熱伝達", "W/(m²·K)", 90.0, 1.0, 1000.0),
        input("lamp", "窓の明かりの輝度", "cd/m²", 160.0, 0.0, 20000.0),
        BACKDROP,
    ],
    duration: Some(8.0),
    view: View::new([0.10, 0.36, 0.78], [0.045, 0.265, 0.0], 40.0, Light::Void),
    build: rijke_tube,
};
