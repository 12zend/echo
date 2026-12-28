//! Etched and marked metal faces in the eyepiece of a microscope.
//!
//! A metallurgical microscope lights the face through its own lens. A flat face sends all of the light back;
//! a face that leans sends part of it past the lens ([`bright_field`]).
//!
//! Terms: PH-04-039, PH-04-038, PH-04-031, PH-04-032

use std::f64::consts::PI;

use echo_continuum::fracture_modes::ductile::plane_strain_pure_shear_localization;
use echo_continuum::metallurgy::age_hardening::{
    interparticle_spacing, lsw_radius, orowan_increment,
};
use echo_continuum::metallurgy::dislocation::{DislocationMaterial, dislocation_velocity};
use echo_continuum::metallurgy::martensite::koistinen_marburger_fraction;
use echo_core::rng::Rng;
use echo_core::units::{Dimensionless, Energy, Length, Pressure, Temperature, Time, Velocity};

use super::kit::{EYEPIECE, N, SEED, bright_field, cells, eyepiece, mix, smooth, text};
use crate::shapes::{noise, v};
use crate::{Cx, Group, Parts, Phenomenon, input, library};

// ---------------------------------------------------------------- martensite

/// Temperature at which the first martensite appears, °C (Andrews 1965, carbon only; unverified).
pub(super) fn martensite_start(carbon: f64) -> f64 {
    539.0 - 423.0 * carbon
}

/// Share of the austenite that has turned over at `celsius`.
pub(super) fn turned(cx: &Cx, celsius: f64) -> Result<f64, String> {
    let shift = cx.si("continuum.metallurgy.martensite_ms_shift")?;
    let start = 273.15 + martensite_start(cx.get("carbon")) + shift;
    // Koistinen & Marburger 1959: 0.011 per kelvin.
    Ok(koistinen_marburger_fraction(
        Temperature::new(273.15 + celsius),
        Temperature::new(start),
        0.011,
    )
    .map_err(text)?
    .value())
}

/// Plates that shoot through grains of austenite one after another, each until it meets a boundary or an
/// older plate, until they fill the share `goal`. For each pixel: 0 for austenite, else the number of its
/// plate; and the distance from the middle of the plate in units of its half width.
pub(super) fn plates(
    n: usize,
    width: f64,
    grain: f64,
    goal: f64,
    seed: u64,
) -> (Vec<u32>, Vec<f32>) {
    let rng = Rng::new(seed, 0x3A27);
    let px = width / n as f64;
    // Grains of austenite: the nearest of points strewn on a grid.
    let cells = (width / grain).ceil() as i64 + 2;
    let point = |i: i64, j: i64| {
        let k = ((i + 50) * 200 + j + 50) as u32;
        let u = |c| rng.uniform_f64(k, 0, c);
        [
            (i as f64 + 0.1 + 0.8 * u(0)) * grain,
            (j as f64 + 0.1 + 0.8 * u(1)) * grain,
        ]
    };
    let owner: Vec<u32> = (0..n * n)
        .map(|q| {
            let p = [(q % n) as f64 * px, (q / n) as f64 * px];
            let c = [(p[0] / grain) as i64, (p[1] / grain) as i64];
            let mut best = (f64::INFINITY, 0);
            for i in c[0] - 2..=c[0] + 2 {
                for j in c[1] - 2..=c[1] + 2 {
                    let o = point(i, j);
                    let d = (o[0] - p[0]).hypot(o[1] - p[1]);
                    if d < best.0 {
                        best = (d, ((i + 2) * (cells + 4) + j + 2) as u32);
                    }
                }
            }
            best.1
        })
        .collect();
    let mut plate = vec![0u32; n * n];
    let mut rib = vec![1f32; n * n];
    let (mut done, mut count) = (0usize, 0u32);
    for tries in 0..400_000u32 {
        if done as f64 >= goal * (n * n) as f64 {
            break;
        }
        let u = |c| rng.uniform_f64(tries, 1, c);
        let from = [(u(0) * n as f64) as usize, (u(1) * n as f64) as usize];
        let start = from[1] * n + from[0];
        if plate[start] != 0 {
            continue;
        }
        let home = owner[start];
        // Traces of the habit planes {2 5 9} on the polish: many directions, the same ones in a grain.
        let variant = (u(2) * 12.0) as u32;
        let turn = PI * rng.uniform_f64(home, 2, variant);
        let (s, c) = turn.sin_cos();
        let free = |plate: &[u32], x: f64, y: f64| {
            x >= 0.0 && y >= 0.0 && (x as usize) < n && (y as usize) < n && {
                let q = y as usize * n + x as usize;
                plate[q] == 0 && owner[q] == home
            }
        };
        let mid = [from[0] as f64 + 0.5, from[1] as f64 + 0.5];
        let reach = |way: f64| {
            let mut l = 0.0;
            while free(&plate, mid[0] + way * l * c, mid[1] + way * l * s) {
                l += 1.0;
            }
            l
        };
        let (a, b) = (reach(1.0), reach(-1.0));
        let half = 0.5 * (a + b);
        if half < 3.0 {
            continue;
        }
        let centre = [mid[0] + 0.5 * (a - b) * c, mid[1] + 0.5 * (a - b) * s];
        // Lens: the thickness that the elastic energy allows is about a tenth of the length.
        let thick = (half * (0.05 + 0.07 * u(3))).max(0.9);
        count += 1;
        let r = half.ceil() as i64 + 1;
        for j in -r..=r {
            for i in -r..=r {
                let (x, y) = (centre[0] + i as f64, centre[1] + j as f64);
                if !free(&plate, x, y) {
                    continue;
                }
                let (dx, dy) = (x.floor() + 0.5 - centre[0], y.floor() + 0.5 - centre[1]);
                let (along, across) = ((dx * c + dy * s) / half, -dx * s + dy * c);
                let edge = thick * (1.0 - along * along);
                if across.abs() <= edge.max(0.5) && along.abs() < 1.0 {
                    let q = y as usize * n + x as usize;
                    rib[q] = (across.abs() / edge.max(0.5)) as f32;
                    done += 1;
                    plate[q] = count;
                }
            }
        }
    }
    (plate, rib)
}

fn martensite(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let goal = turned(cx, cx.get("quench"))?;
    let width = cx.get("width");
    let (plate, rib) = plates(N, width, cx.get("grain"), goal, seed);
    let rng = Rng::new(seed, 0x3A28);
    // Iron under white light; nital eats martensite rough and brown and leaves austenite bright.
    let iron = library::metal_color("Fe");
    eyepiece(|x, y| {
        let p = |a: f64| (((a + 1.0) * 0.5 * N as f64) as usize).min(N - 1);
        let (i, j) = (p(x), p(y));
        let q = j * N + i;
        let k = plate[q];
        let um = v(x, y, 0.0) * (0.5 * width);
        let fine = noise(seed + 3, um * 2.6, 3);
        let mut c = if k == 0 {
            iron.map(|c| c * (0.94 + 0.03 * noise(seed + 2, um * 0.3, 2)))
        } else {
            let t = rng.uniform_f64(k, 5, 0);
            let tone = mix([0.42, 0.31, 0.21], [0.17, 0.13, 0.11], t);
            let near = f64::from(rib[q]);
            // The twinned middle is attacked most.
            let mid = 1.0 - 0.45 * smooth(0.22, 0.05, near);
            tone.map(|c| c * mid * (1.0 + 0.28 * fine))
        };
        // Steps at the borders of the plates and of the grains.
        let other = [(1, 0), (0, 1)]
            .iter()
            .any(|&(a, b)| i + a < N && j + b < N && plate[(j + b) * N + i + a] != k);
        if other {
            c = c.map(|c| c * 0.6);
        }
        c
    })
}

pub(super) const MARTENSITE: Phenomenon = Phenomenon {
    id: "martensite",
    label: "焼入れた鋼の針状の組織",
    group: Group::Matter,
    terms: &["PH-04-039"],
    about: "水で急冷した高炭素鋼を磨き、硝酸のアルコール液で腐食して見た金属顕微鏡の像を、接眼レンズの視野（直径 20 mm）の大きさで置く。冷やす温度が低いほど多くのオーステナイト（白い地）がマルテンサイト（茶色の針）に変わる。変わった割合はコイスティネン・マルブルガーの式、変わり始める温度は炭素の量の式（アンドリュース 1965、高い炭素では外挿、未照合）。針は粒界か先にできた針に当たるまで一気に伸び、その割合になるまで加える（フィッシャーの幾何の模型）。針の向きと場所と細さは乱数。腐食の色は代表的な見本の色で、計算でない",
    inputs: &[
        input("carbon", "炭素", "%", 1.1, 0.6, 1.6),
        input("quench", "冷やした温度", "°C", 20.0, -196.0, 300.0),
        input("grain", "オーステナイトの粒", "µm", 70.0, 10.0, 300.0),
        input("width", "視野の幅", "µm", 160.0, 20.0, 600.0),
        SEED,
    ],
    duration: None,
    view: EYEPIECE,
    build: martensite,
};

// ---------------------------------------------------------------- ageing

/// Yield stress (Pa) and radius of the precipitates (m) of aluminium with scandium after `seconds` at `kelvin`.
pub(super) fn aged(cx: &Cx, percent: f64, kelvin: f64, seconds: f64) -> Result<(f64, f64), String> {
    let r_gas = cx.gas_constant()?;
    let seconds = seconds * cx.si("continuum.metallurgy.age_hardening_kinetics_scale")?;
    // Scandium in aluminium: 5.31e-4 m²/s and 173 kJ/mol (Fujikawa 1997; unverified).
    let d = 5.31e-4 * (-173.0e3 / (r_gas * kelvin)).exp();
    // Share of atoms that stays dissolved: 0.23 % at the eutectic, 933 K, and 0.006 % at 673 K (unverified).
    let solved = 2.3e-3 * (-8810.0 * (1.0 / kelvin - 1.0 / 933.0)).exp();
    // Weight to atoms: 26.98 / 44.96.
    let atoms = 1e-2 * percent * 26.98 / 44.96;
    let most = ((atoms - solved) / (0.25 - solved)).max(0.0);
    let matrix = 20.0e6;
    if most <= 0.0 {
        return Ok((matrix, 0.0));
    }
    let r0 = 1.0e-9;
    let reach = 0.5
        * interparticle_spacing(Dimensionless::new(most), Length::new(r0))
            .map_err(text)?
            .value();
    let f = most * (1.0 - (-d * seconds / (reach * reach)).exp());
    // Coarsening (Lifshitz, Slyozov & Wagner) with 0.094 J/m² and 1.0e-5 m³/mol.
    let k = 8.0 / 9.0 * 0.094 * 1.0e-5 * solved * d / (r_gas * kelvin * 0.25);
    let r = lsw_radius(Length::new(r0), k, Time::new(seconds)).map_err(text)?;
    if f < 1e-9 {
        return Ok((matrix, r.value()));
    }
    let (taylor, g, b) = (3.06, 25.4e9, 2.86e-10);
    // Small particles are cut: strain of coherency (Ardell 1985), misfit 1.25 %.
    let e: f64 = 2.0 / 3.0 * 0.0125;
    let cut = taylor * 2.6 * (g * e).powf(1.5) * (r.value() * f / (0.5 * g * b)).sqrt();
    // Large ones are passed around.
    let around = orowan_increment(
        taylor,
        Pressure::new(g),
        Length::new(b),
        interparticle_spacing(Dimensionless::new(f), r).map_err(text)?,
        r * 2.0,
        Length::new(b),
    )
    .map_err(text)?
    .value();
    let more = cut.min(around) * cx.si("continuum.metallurgy.age_hardening_strength_scale")?;
    Ok((matrix + more, r.value()))
}

/// Diagonal (m) of the mark of a Vickers pyramid under `newton` in a metal with the yield stress `stress`.
pub(super) fn vickers(newton: f64, stress: f64) -> f64 {
    // Tabor 1951: the pressure under the pyramid is three times the yield stress.
    (2.0 * (68f64.to_radians()).sin() * newton / (3.0 * stress)).sqrt()
}

const MARKS: usize = 9;

fn aged_marks(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let seconds = 3600.0 * cx.get("hours");
    let (cold, hot) = (273.15 + cx.get("cold"), 273.15 + cx.get("hot"));
    let half = 0.5 * cx.get("width") * 1e-6;
    let marks: Vec<[f64; 3]> = (0..MARKS)
        .map(|i| {
            let q = i as f64 / (MARKS - 1) as f64;
            let (s, _) = aged(cx, cx.get("scandium"), cold + (hot - cold) * q, seconds)?;
            // Two rows leave room for the large marks.
            Ok([
                half * 0.80 * (2.0 * q - 1.0),
                half * if i % 2 == 0 { 0.10 } else { -0.10 },
                0.5 * vickers(cx.get("load"), s),
            ])
        })
        .collect::<Result<_, String>>()?;
    let grey = library::metal_color("Al");
    let na = 0.25;
    // Faces of the pyramid lean by 22° (136° between them).
    let steep = 22f64.to_radians().tan();
    eyepiece(|x, y| {
        let p = [x * half, y * half];
        let um = v(p[0], p[1], 0.0) * 1e6;
        // Last polish: faint scratches in two directions.
        let scratch = |a: f64, k: u64| {
            let (s, c) = a.sin_cos();
            let q = v(
                (um.x * c + um.y * s) * 0.0016,
                (um.y * c - um.x * s) * 0.42,
                0.0,
            );
            smooth(0.52, 0.75, noise(seed + k, q, 2))
        };
        let mut slope = 0.012 + 0.05 * scratch(0.5, 5) + 0.04 * scratch(1.9, 6);
        let mut scatter = 0.0;
        for [cx, cy, d] in &marks {
            let (a, b) = ((p[0] - cx).abs(), (p[1] - cy).abs());
            // The sides of the square bow in a little where the metal sinks.
            let r = (a + b) / d;
            if r < 1.0 {
                slope = steep;
                // Pressed metal is not smooth: a few hundredths of the light find the lens.
                let quarter =
                    f64::from(u8::from(p[0] > *cx)) + 2.0 * f64::from(u8::from(p[1] > *cy));
                scatter = 0.055 + 0.025 * (quarter * 1.7).sin()
                    + 0.02 * noise(seed + 9, um * 0.25, 3)
                    // The edges between the faces are rounded and shine.
                    + 0.30 * smooth(0.035, 0.0, a.min(b) / d) * smooth(0.0, 0.1, r);
            } else if r < 1.35 {
                // Metal piled up around the mark.
                slope += 0.10 * (1.0 - (r - 1.0) / 0.35).powi(2);
            }
        }
        let light = bright_field(slope, na) + scatter;
        grey.map(|c| c * light)
    })
}

pub(super) const AGED_MARKS: Phenomenon = Phenomenon {
    id: "aged_marks",
    label: "時効で硬くなった合金の圧痕",
    group: Group::Matter,
    terms: &["PH-04-038"],
    about: "左が低く右が高い温度に傾けた炉で時効したアルミニウム・スカンジウム合金の棒に、同じ力でダイヤモンドの四角錐（ビッカース）を押した跡の列。顕微鏡の像を接眼レンズの視野の大きさで置く。左は析出物がまだ少なく、中ほどは細かい析出物が転位を止めて硬いので跡が小さく、右は析出物が粗くなって（過時効）また柔らかい。析出の進みは拡散、粗大化は LSW の式、強さは小さい粒を切る式と粒を回り込むオロワンの式の小さい方。跡の大きさは硬さ（降伏応力の 3 倍）から。拡散係数、固溶限、界面エネルギー、地の強さ 20 MPa は代表値（未照合）。磨き傷と、面のざらつきで戻る光は決めた値",
    inputs: &[
        input("hours", "時効の時間", "h", 24.0, 0.01, 10000.0),
        input("cold", "左端の温度", "°C", 180.0, 20.0, 600.0),
        input("hot", "右端の温度", "°C", 540.0, 20.0, 600.0),
        input("scandium", "スカンジウム", "%", 0.3, 0.05, 0.4),
        input("load", "押す力", "N", 0.5, 0.05, 5.0),
        input("width", "視野の幅", "µm", 900.0, 200.0, 5000.0),
        SEED,
    ],
    duration: None,
    view: EYEPIECE,
    build: aged_marks,
};

// ---------------------------------------------------------------- shear band

/// Width (m) of an adiabatic shear band: the heat of the work leaves as fast as it is made
/// (Dodd & Bai 1985: half width `√(λ ΔT / (τ γ̇))`).
pub(super) fn band_width(conductivity: f64, rise: f64, stress: f64, rate: f64) -> f64 {
    2.0 * (conductivity * rise / (stress * rate)).sqrt()
}

fn shear_band(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    // Steel at speed: 40 W/(m K), 1000 K of heating in the band, 600 MPa of shear stress (unverified).
    let wide = 1e6 * band_width(40.0, 1000.0, 600.0e6, 10f64.powf(cx.get("rate")));
    let youngs = cx.si("continuum.fracture_modes.steel_youngs")?;
    let soft = cx.si("continuum.fracture_modes.softening_ratio")?;
    let found = plane_strain_pure_shear_localization(
        Pressure::new(youngs),
        Dimensionless::new(cx.si("continuum.fracture_modes.steel_poisson")?),
        Pressure::new(600.0e6),
        Pressure::new(-soft * youngs),
    )
    .map_err(text)?;
    let half = 0.5 * cx.get("width");
    // Without softening the strain stays spread out and there is no band.
    let lost = found.normalized_min_determinant < 0.0;
    let shift = if lost { cx.get("strain") * wide } else { 0.0 };
    let iron = library::metal_color("Fe");
    // Direction of the band from the loss of stability; the press works along `y`.
    let (s, c) = (found.angle_rad - 0.5 * PI).abs().sin_cos();
    let rng = Rng::new(seed, 0x3A2A);
    eyepiece(|x, y| {
        let p = [x * half, y * half];
        // Along and across the band; it wanders a little.
        let along = p[0] * c + p[1] * s;
        let across =
            p[1] * c - p[0] * s + 0.12 * wide * noise(seed + 1, v(along / 60.0, 0.0, 0.0), 2);
        let q = 2.0 * across / wide;
        // Velocity profile of a band that carries heat to both sides: the strain falls as sech².
        let moved = 0.5 * shift * q.tanh();
        let o = [p[0] - moved * c, p[1] - moved * s];
        // Rolled steel: grains in rows along x, dark pearlite between pale ferrite.
        let row = noise(seed + 2, v(o[0] / 90.0, o[1] / 9.0, 0.0), 3);
        let grains = noise(seed + 3, v(o[0] / 11.0, o[1] / 6.0, 3.0), 3);
        let dark = smooth(-0.05, 0.12, row * 0.75 + grains * 0.6);
        let lamella = 0.5 + 0.5 * noise(seed + 4, v(o[0] / 1.2, o[1] / 1.2, 7.0), 2);
        let pearl = mix([0.17, 0.13, 0.10], [0.36, 0.29, 0.23], lamella);
        // Borders of the ferrite grains, 9 µm wide.
        let (border, own) = cells(&rng, 1, o[0] / 11.0, o[1] / 8.0, 0.9);
        let tone = 0.90 + 0.07 * rng.uniform_f64(own, 2, 0) - 0.42 * smooth(0.055, 0.02, border);
        let ferrite = iron.map(|c| c * tone);
        let steel = mix(ferrite, pearl, dark);
        // Inside, the grains are too fine to see and the acid hardly attacks them.
        let core = if lost {
            smooth(1.12, 0.86, q.abs())
        } else {
            0.0
        };
        let white = iron
            .map(|c| c * (0.88 + 0.13 * noise(seed + 5, v(along / 40.0, across / 1.6, 0.0), 4)));
        let edge = smooth(0.2, 0.0, (q.abs() - 1.0).abs()) * if lost { 0.35 } else { 0.0 };
        mix(steel, white, core).map(|c| c * (1.0 - edge))
    })
}

pub(super) const SHEAR_BAND: Phenomenon = Phenomenon {
    id: "shear_band",
    label: "鋼を走る白いせん断帯",
    group: Group::Matter,
    terms: &["PH-04-031"],
    about: "速く押しつぶした鋼の断面を磨いて腐食した金属顕微鏡の像を、接眼レンズの視野の大きさで置く。変形の熱が逃げる前に柔らかくなった所だけがすべり、斜め 45° の細い帯に集まる。帯の幅は、帯の中で生まれる熱と逃げる熱の釣り合い（ドッドとバイ 1985）から求め、速いほど細い。圧延で水平に並んだ縞が帯を境にずれ、帯の中で引き伸ばされる。帯の中は結晶が細かく、酸に侵されにくいので白い。帯の温度上昇 1000 K とせん断応力 600 MPa は代表値（未照合）。縞と粒の並びは乱数、腐食の色は見本の色",
    inputs: &[
        input("rate", "ひずみ速度の桁（10 の何乗 /s）", "1", 5.5, 4.5, 7.0),
        input("strain", "帯のせん断ひずみ", "1", 5.0, 0.0, 30.0),
        input("width", "視野の幅", "µm", 320.0, 40.0, 1000.0),
        SEED,
    ],
    duration: None,
    view: EYEPIECE,
    build: shear_band,
};

// ---------------------------------------------------------------- etch pits

/// Way (m) of a dislocation in lithium fluoride under the shear stress `mpa` during `seconds`.
pub(super) fn slid(cx: &Cx, mpa: f64, seconds: f64) -> Result<f64, String> {
    let ev = cx.si("const.e")?;
    let crystal = DislocationMaterial {
        burgers: Length::new(2.85e-10),
        // Fitted to the order of magnitude of Johnston & Gilman 1959: 1e-6 m/s at 7 MPa, 1e-3 at 14
        // (unverified).
        critical_shear: Pressure::new(40.0e6),
        activation_energy: Energy::new(1.0 * ev),
        p: 0.5,
        q: 1.0,
        attempt_velocity: Velocity::new(
            1.1e4 * cx.si("continuum.metallurgy.dislocation_mobility_scale")?,
        ),
    };
    let v = dislocation_velocity(
        Pressure::new(1e6 * mpa),
        cx.param("continuum.metallurgy.dislocation_temperature")?,
        cx.si("const.k_B")?,
        &crystal,
    )
    .map_err(text)?;
    Ok(v.value() * seconds)
}

/// Pit in the face of the crystal: middle (µm), half width, depth of its flat bottom from 0 (pointed) to 1.
struct Pit {
    at: [f64; 2],
    half: f64,
    flat: f64,
}

fn etch_pits(cx: &Cx) -> Result<Parts, String> {
    let rng = Rng::new(cx.count("seed") as u64, 0x3A29);
    let seed = cx.count("seed") as u64;
    let width = cx.get("width");
    let half = 0.5 * width;
    let way = 1e6 * slid(cx, cx.get("stress"), cx.get("seconds"))?;
    // Lines through a square centimetre, in the field.
    let count = (cx.get("density") * width * width * 1e-8) as u32;
    let (old, new) = (cx.get("pit"), 0.55 * cx.get("pit"));
    let mut pits = Vec::new();
    for i in 0..count {
        let u = |k| rng.uniform_f64(i, 0, k);
        let at = [half * (2.2 * u(0) - 1.1), half * (2.2 * u(1) - 1.1)];
        // Lines that grew with the crystal are held by impurities; fresh ones slide.
        if u(2) < 0.45 {
            pits.push(Pit {
                at,
                half: 0.5 * (old + new),
                flat: 0.0,
            });
            continue;
        }
        // Slip on {110}: the traces of the planes run along the sides of the pits and at 45° to them.
        let dir = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]][(u(3) * 4.0) as usize % 4];
        // Every line meets its own obstacles.
        let l = way * (0.75 + 0.5 * u(4));
        if l > 0.3 {
            pits.push(Pit {
                at,
                half: 0.5 * (old + new),
                flat: 0.62,
            });
        }
        pits.push(Pit {
            at: [at[0] + dir[0] * l, at[1] + dir[1] * l],
            half: 0.5 * if l > 0.3 { new } else { old + new },
            flat: 0.0,
        });
    }
    // Boundary between two parts of the crystal that lean by a small angle: a line of pits, `b / θ` apart.
    let step = 1e6 * 2.85e-10 / (cx.get("lean") / 3600.0).to_radians();
    let mut s = -1.5 * half;
    while step > 0.5 && s < 1.5 * half {
        let bend = 0.16 * half * noise(seed + 7, v(1.1 * s / half, 0.0, 0.0), 2);
        let (a, b) = 1.22f64.sin_cos();
        let o = 0.30 * half + bend;
        pits.push(Pit {
            at: [s * b + o * a, s * a - o * b],
            half: (0.5 * (old + new)).min(0.62 * step),
            flat: 0.0,
        });
        s += step;
    }
    // Grid for a quick search.
    let cell = old + new;
    let n = (width / cell).ceil() as usize + 2;
    let mut grid = vec![Vec::new(); n * n];
    let place = |x: f64| (((x + half) / cell + 1.0).floor().max(0.0) as usize).min(n - 1);
    for (i, p) in pits.iter().enumerate() {
        grid[place(p.at[1]) * n + place(p.at[0])].push(i);
    }
    // Reflection of the clear crystal, n = 1.392 (Li 1976), and the lens.
    let mirror = ((1.392f64 - 1.0) / 2.392).powi(2);
    let na = 0.30;
    // Sides of the pits: shallow pyramids (slope 0.18, unverified), lit a little from the left.
    let steep = 0.18;
    eyepiece(|x, y| {
        let p = [x * half, y * half];
        let (ci, cj) = (place(p[0]), place(p[1]));
        let mut slope = [0.0, 0.0];
        let mut deep = 0.0;
        let mut rim = 0.0f64;
        for j in cj.saturating_sub(1)..=(cj + 1).min(n - 1) {
            for i in ci.saturating_sub(1)..=(ci + 1).min(n - 1) {
                for &k in &grid[j * n + i] {
                    let q = &pits[k];
                    let (a, b) = (p[0] - q.at[0], p[1] - q.at[1]);
                    let r = a.abs().max(b.abs());
                    if r >= q.half {
                        continue;
                    }
                    // The deepest pit wins where two overlap.
                    let bottom = q.half * q.flat;
                    let d = q.half - r.max(bottom);
                    if d > deep {
                        deep = d;
                        slope = if r < bottom {
                            [0.0, 0.0]
                        } else if a.abs() > b.abs() {
                            [-steep * a.signum(), 0.0]
                        } else {
                            [0.0, -steep * b.signum()]
                        };
                        rim = smooth(0.35, 0.0, q.half - r).max(if bottom > 0.0 {
                            0.6 * smooth(0.35, 0.0, (r - bottom).abs())
                        } else {
                            0.0
                        });
                    }
                }
            }
        }
        let wave = 0.012 * noise(seed + 8, v(p[0] / 25.0, p[1] / 25.0, 0.0), 3);
        // The lamp stands a little to the side, so opposite faces differ.
        let lean = (slope[0] + 0.05 + wave).hypot(slope[1] + 0.03);
        let light = bright_field(lean, na) * (1.0 - 0.75 * rim) + 0.05;
        [light, light, 0.98 * light].map(|c| c * mirror / 0.04)
    })
}

pub(super) const ETCH_PITS: Phenomenon = Phenomenon {
    id: "etch_pits",
    label: "転位の場所に開いた腐食孔",
    group: Group::Matter,
    terms: &["PH-04-032", "PH-22-006"],
    about: "フッ化リチウムの割った面を腐食し、力をかけてからもう一度腐食した顕微鏡の像を、接眼レンズの視野の大きさで置く。結晶の線状の欠陥（転位）が面に出る所だけが四角錐の孔になる。底の平らな大きい孔は転位がもういない場所、その隣の小さくとがった孔は力で動いた先で、間の距離が転位の進んだ距離（熱で障害を越える速さの式 × 時間。係数は公表された測定の桁に合わせた値で未照合）。動かない孔は成長のときの転位。斜めの列はわずかに傾いた結晶どうしの境で、孔の間隔は原子の段の大きさ ÷ 傾き。孔の場所、向き、動いた割合は乱数、孔の深さは決めた値",
    inputs: &[
        input("stress", "せん断応力", "MPa", 7.5, 0.0, 12.0),
        input("seconds", "力をかけた時間", "s", 10.0, 0.0, 1000.0),
        input("density", "転位の密度", "1/cm²", 1.6e5, 1e3, 3e6),
        input("lean", "境の傾き", "秒", 8.0, 1.0, 100.0),
        input("pit", "孔の大きさ", "µm", 9.0, 1.0, 40.0),
        input("width", "視野の幅", "µm", 260.0, 50.0, 1000.0),
        SEED,
    ],
    duration: None,
    view: EYEPIECE,
    build: etch_pits,
};
