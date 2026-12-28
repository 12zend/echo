//! Stress locked in glass, and cracks that hydrogen, salt water and heat drive into steel.
//!
//! Terms: PH-04-029, PH-04-045, PH-04-046, PH-04-048

use std::f64::consts::PI;
use std::sync::Arc;

use echo_continuum::fracture_modes::environmental::{
    SccLaw, grow_scc_crack, hydrogen_diffusion_1d, oriani_concentration,
};
use echo_continuum::fracture_modes::thermal::{
    coffin_manson_cycles, constrained_cyclic_plastic_strain_range,
};
use echo_continuum::inelastic::fracture::StressIntensity;
use echo_core::rng::Rng;
use echo_core::units::{Dimensionless, Length, Pressure, Temperature, Time, Velocity};
use echo_light::integrator::extended::ScalarField;
use echo_light::integrator::extended::surface::SheetKind;

use super::kit::{SEED, canvas, cells, coloured, mix, panel, smooth, text, workshop};
use crate::fields::tabulate;
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::{metal, sheet_of};
use crate::{Cx, Group, Parts, Phenomenon, input, library, stuff};

// ---------------------------------------------------------------- drop of glass

/// Stress-optic coefficient of soda-lime glass, 1/Pa (2.7 brewster; unverified).
const OPTIC: f64 = 2.7e-12;

/// Path difference (m) of light that crosses a chilled round rod of the radius `r` at the distance `y` from its axis.
/// `surface` is the pressure along the rod at its face, Pa.
///
/// The outside froze first, so the stress goes with the square of the radius: `σ_z = σ_s (1 − 2 y²/R²)`. The stress
/// across the ray adds to nothing over the whole way, because half of the rod is in balance with the other half.
///
/// Terms: PH-04-029
pub(super) fn locked_in(r: f64, y: f64, surface: f64) -> f64 {
    let half = (r * r - y * y).max(0.0).sqrt();
    let (a, b) = (y / r, half / r);
    OPTIC * surface * 2.0 * half * (1.0 - 2.0 * a * a - 2.0 / 3.0 * b * b)
}

/// Radius of the drop at the distance `x` from the tip of its head, m.
fn drop_radius(x: f64, head: f64, tail: f64) -> f64 {
    if x < 0.0 || x > tail {
        return 0.0;
    }
    let l = 2.6 * head;
    // Round head, then a neck that runs out into a thread.
    let round = if x < l {
        let q = x / l;
        // Blunt end: half circle at first.
        (1.0 - (1.0 - (q / 0.36).min(1.0)).powi(2)).sqrt() * (1.0 - smooth(0.30, 1.0, q) * 0.80)
    } else {
        0.20 * (-(x - l) / (1.5 * head)).exp()
    };
    head * round.max(0.055)
}

/// Middle line of the drop: the thread droops as it cools.
fn drop_line(x: f64, head: f64) -> f64 {
    let t = (x - 3.0 * head).max(0.0);
    -4.0 * t * t + 16.0 * t.powi(3)
}

fn rupert_drop(cx: &Cx) -> Result<Parts, String> {
    let head = 0.5e-3 * cx.get("head");
    let tail = 1e-3 * cx.get("tail");
    let surface = 1e6 * cx.get("stress");
    let up = 0.115;
    let x0 = -0.030;
    let field = tabulate(
        v(-0.034, up - 0.022, -1e-4),
        v(0.056, up + 0.012, 1e-4),
        1400,
        |p| {
            let x = p.x - x0;
            let r = drop_radius(x, head, tail);
            if r <= 0.0 {
                return 0.0;
            }
            // A thin part cools almost evenly: its stress falls with its thickness.
            locked_in(r, p.y - up - drop_line(x, head), surface * r / head).abs()
        },
    )?;
    let w = 0.060;
    let disc = |z: f64, r: f64| {
        Surf::grid(96, 1, true, move |a, b| {
            let (s, c) = (2.0 * PI * a).sin_cos();
            v(r * b * c, up + r * b * s, z)
        })
    };
    let axis = |deg: f64| {
        let (s, c) = deg.to_radians().sin_cos();
        v(c, s, 0.0)
    };
    let picture = {
        Surf::grid(1, 1, false, |a, b| {
            v(-0.034 + 0.090 * a, up - 0.022 + 0.034 * b, 0.0)
        })
    };
    // Rings that hold the two filters, on posts, and the trough of clear oil between them.
    let ring = |z: f64| {
        let r = 0.058;
        let mut s = Surf::lathe(
            &[
                (r - 0.004, -0.004),
                (r + 0.006, -0.004),
                (r + 0.007, -0.003),
                (r + 0.007, 0.003),
                (r + 0.006, 0.004),
                (r - 0.004, 0.004),
                (r - 0.004, -0.004),
            ],
            160,
        );
        s.map(|p| v(p.x, up - p.z, z + p.y));
        s.add(Surf::tube(
            &[v(0.0, 0.0, z), v(0.0, up - r - 0.004, z)],
            24,
            |_| 0.0055,
        ));
        s.add(Surf::lathe(
            &[
                (0.0, 0.0),
                (0.030, 0.0),
                (0.030, 0.007),
                (0.028, 0.009),
                (0.0, 0.009),
            ],
            80,
        ));
        let n = s.v.len();
        s.v[n - 80 * 5..].iter_mut().for_each(|p| p.z += z);
        s
    };
    let mut rings = ring(0.045);
    rings.add(ring(-0.045));
    let lamp = Surf::cuboid(v(-0.08, 0.0, -0.17), v(0.08, 0.20, -0.095));
    let parts = vec![
        panel(
            v(0.0, up, -0.0945),
            v(0.065, 0.0, 0.0),
            v(0.0, 0.065, 0.0),
            6000.0,
        )?,
        disc(-0.045, w).with(sheet_of(SheetKind::Polarizer(axis(45.0))))?,
        picture.with(sheet_of(SheetKind::Retarder(
            ScalarField::Grid(Arc::new(field)),
            v(1.0, 0.0, 0.0),
        )))?,
        disc(0.045, w).with(sheet_of(SheetKind::Polarizer(axis(
            45.0 + cx.get("analyser"),
        ))))?,
        rings.with(stuff::glaze([0.022; 3], 0.30, 851)?)?,
        lamp.with(stuff::glaze([0.10, 0.11, 0.12], 0.35, 852)?)?,
    ];
    workshop(parts.into(), stuff::oak(0.5, 853)?, 0.40, 400.0)
}

pub(super) const RUPERT_DROP: Phenomenon = Phenomenon {
    id: "rupert_drop",
    label: "ルパートの滴に閉じ込められた応力",
    group: Group::Light,
    terms: &["PH-04-029"],
    about: "溶けたガラスを水に落としてできた、尾のある滴。外側が先に固まり、あとから縮む中身に引かれて、外が圧縮、中が引張りの応力が残っている。屈折率の合う油に浸して 2 枚の偏光板の間に置くと、残った応力が虹色の縞になって見える。応力は太さの方向に放物線で変わるとして光の道に沿って足し、応力で変わる屈折から光の遅れを求める。色は偏光の計算。表面の圧縮 500 MPa は公表された測定（400〜700 MPa、未照合）の範囲の値で、細い所は太さに比例して弱いとした。滴の形は決まった形。油と容器は見えないので置いていない",
    inputs: &[
        input("stress", "表面の圧縮応力", "MPa", 500.0, 0.0, 900.0),
        input("head", "頭の太さ", "mm", 7.0, 3.0, 16.0),
        input("tail", "尾の先までの長さ", "mm", 60.0, 40.0, 85.0),
        input("analyser", "手前の偏光板の向き", "°", 90.0, 0.0, 180.0),
    ],
    duration: None,
    view: View::new(
        [-0.006, 0.117, 0.40],
        [-0.008, 0.113, 0.0],
        5.6,
        Light::Void,
    ),
    build: rupert_drop,
};

// ---------------------------------------------------------------- hydrogen

/// Depth (m) to which the hydrogen is enough to break the borders of the grains, after `hours` in the plating bath.
pub(super) fn brittle_depth(cx: &Cx, hours: f64, radius: f64) -> Result<f64, String> {
    if hours <= 0.0 {
        return Ok(0.0);
    }
    let face = cx.si("continuum.fracture_modes.hydrogen_surface_concentration")?;
    let n = 300;
    let inside = hydrogen_diffusion_1d(
        n,
        Length::new(radius),
        cx.si("continuum.fracture_modes.hydrogen_diffusivity")?,
        Time::new(3600.0 * hours),
        400,
        0.0,
        face,
    )
    .map_err(text)?;
    // The stress at the root of the thread draws more of it in.
    let more = oriani_concentration(
        1.0,
        cx.si("continuum.fracture_modes.hydrogen_partial_molar_volume")?,
        Pressure::new(1e6 * cx.get("stress")),
        cx.param("continuum.fracture_modes.hydrogen_temperature")?,
        cx.gas_constant()?,
    )
    .map_err(text)?;
    let limit = cx.si("continuum.fracture_modes.hydrogen_critical_concentration")?;
    let deep = inside.iter().take_while(|c| **c * more >= limit).count();
    Ok(radius * deep as f64 / n as f64)
}

fn hydrogen_bolt(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let r = 0.5e-3 * cx.get("bolt");
    let core = 0.85 * r;
    let deep = brittle_depth(cx, cx.get("hours"), core)?;
    let rng = Rng::new(seed, 0x0445);
    // Broken borders of grains: flat facets at all angles; torn metal in the middle.
    let grain = 1e-6 * cx.get("grain");
    let height = |x: f64, z: f64| {
        let q = core - x.hypot(z);
        let brittle = smooth(
            deep + 4e-4,
            deep - 2e-4,
            q + 3.5e-4 * noise(seed + 1, v(x, 0.0, z) * 900.0, 3),
        );
        let (_, own) = cells(&rng, 1, x / grain + 300.0, z / grain + 300.0, 0.95);
        let u = |k| rng.uniform_f64(own, 2, k) - 0.5;
        let facet = grain * (0.55 * u(0))
            + 0.9
                * (u(1) * ((x / grain).fract() - 0.5) + u(2) * ((z / grain).fract() - 0.5))
                * grain;
        let torn = 2.4e-4 * noise(seed + 2, v(x, 0.0, z) * 4200.0, 4)
            + 5.0e-4 * noise(seed + 3, v(x, 0.0, z) * 700.0, 3);
        let slope = 0.0011 * noise(seed + 4, v(x, 0.0, z) * 160.0, 2);
        slope + brittle * facet + (1.0 - brittle) * (torn + 3.0e-4)
    };
    let pitch = 0.0175e-1 * (r / 0.006);
    let thread = |from: f64, turns: usize| {
        let mut p = Vec::new();
        for i in 0..turns * 8 {
            let q = (i % 8) as f64 / 8.0;
            p.push((
                r - (r - core) * (1.0 - (2.0 * q - 1.0).abs()),
                from + pitch * i as f64 / 8.0,
            ));
        }
        p
    };
    // Two ends: the head with a short piece, and the long rest. Break at the first turn of the thread.
    let face = |up: f64, way: f64| {
        let s = Surf::grid(420, 190, true, |u, w| {
            let (s, c) = (2.0 * PI * u).sin_cos();
            let q = core * (1.0 - w);
            let (x, z) = (q * c, -q * s);
            v(x, up + way * height(x, z), z)
        });
        crate::ground::sorted(&s, 2, |[a, b, c]| {
            let m = (a + b + c) * (1.0 / 3.0);
            usize::from(core - m.x.hypot(m.z) > deep)
        })
    };
    let side = |mut p: Vec<(f64, f64)>, up: f64, way: f64| {
        p.push((core, up));
        let mut s = Surf::lathe(&p, 420);
        let n = s.v.len();
        // The last ring follows the break.
        s.v[n - 420..]
            .iter_mut()
            .for_each(|p| p.y = up + way * height(p.x * 0.9999, p.z * 0.9999));
        s
    };
    let head = {
        let mut s = Surf::lathe(
            &[
                (0.0, 0.0),
                (1.55 * r, 0.0),
                (1.72 * r, 0.0006),
                (1.72 * r, 1.2 * r),
                (0.0, 1.2 * r),
            ],
            6,
        );
        s.add(Surf::lathe(
            &[
                (1.5 * r, 1.2 * r),
                (1.5 * r, 1.2 * r + 3e-4),
                (0.0, 1.2 * r + 3e-4),
            ],
            96,
        ));
        s
    };
    let neck = 1.2 * r + 3e-4;
    let shank = 2.6 * r;
    let top1 = neck + shank + 1.0 * pitch;
    let mut p = vec![(r, neck)];
    p.push((r, neck + shank));
    p.extend(thread(neck + shank, 1));
    let one = side(p, top1, 1.0);
    let mut p = vec![(0.0, 0.0), (0.8 * r, 0.0)];
    p.extend(thread(0.0, 15));
    let top2 = 15.0 * pitch;
    let two = side(p, top2, -1.0);
    let place = |s: &mut Surf, to: V, spin: f64, at: V, top: f64| {
        let m = crate::places::upright(to, spin);
        s.map(|q| m.mul_vec(q - v(0.0, top, 0.0)) + at);
    };
    let (d1, a1) = (v(0.36, 0.02, 0.93), v(-0.013, 1.72 * r * 0.92, 0.014));
    let (d2, a2) = (v(-0.78, 0.0, 0.62), v(0.010, r, 0.018));
    let (mut smooth_side, mut hexagon) = (one, head);
    place(&mut smooth_side, d1, 0.2, a1, top1);
    place(&mut hexagon, d1, 0.2, a1, top1);
    let mut rest = two;
    place(&mut rest, d2, 0.0, a2, top2);
    smooth_side.add(rest);
    let mut faces = [Surf::default(), Surf::default()];
    for (up, way, d, spin, a) in [(top1, 1.0, d1, 0.2, a1), (top2, -1.0, d2, 0.0, a2)] {
        for (k, mut s) in face(up, way).into_iter().enumerate() {
            place(&mut s, d, spin, a, up);
            faces[k].add(s);
        }
    }
    let [brittle, torn] = faces;
    // Zinc from the bath: a brighter, bluish metal; aluminium stands in for its index.
    let mut parts = vec![
        smooth_side.with(metal("Al", 0.26)?)?,
        hexagon.with(metal("Al", 0.28)?)?,
    ];
    if !brittle.t.is_empty() {
        parts.push(brittle.with(metal("Fe", 0.13)?)?);
    }
    if !torn.t.is_empty() {
        parts.push(torn.round(metal("Fe", 0.45)?)?);
    }
    workshop(parts.into(), stuff::oak(0.4, 856)?, 0.35, 3500.0)
}

pub(super) const HYDROGEN_BOLT: Phenomenon = Phenomenon {
    id: "hydrogen_bolt",
    label: "水素でもろくなって折れたボルト",
    group: Group::Matter,
    terms: &["PH-04-045"],
    about: "亜鉛めっきのときに水素が入った高強度のボルトが、締めて数時間後に音もなく折れた。伸びもくびれも無い。水素は表面から拡散で入り、引張りの応力の高い所に集まる。濃さが限界を超えた深さまでは結晶の粒の境で割れて、きらきら光る平らな面が並ぶ。奥は引きちぎられた暗いざらざらの面になる。深さは拡散の式と応力で集まる量の式から。拡散係数と限界の濃さは桁の代表値（未照合）。粒の大きさは写真で見えるよう粗い鋼の 0.15 mm とした。面の凹凸は乱数。めっきの反射はアルミニウムの値で代用",
    inputs: &[
        input("hours", "めっき液に入れた時間", "h", 3.0, 0.0, 200.0),
        input("stress", "ねじの底の応力", "MPa", 900.0, 0.0, 2000.0),
        input("bolt", "ボルトの太さ", "mm", 12.0, 6.0, 30.0),
        input("grain", "結晶の粒", "µm", 150.0, 60.0, 1000.0),
        SEED,
    ],
    duration: None,
    view: View::new(
        [0.004, 0.046, 0.088],
        [0.001, 0.0075, 0.003],
        30.0,
        Light::Void,
    ),
    build: hydrogen_bolt,
};

// ---------------------------------------------------------------- stress corrosion

/// Half length (m) of a crack in stainless steel after `years` in warm salt water under tension.
pub(super) fn corroded_crack(cx: &Cx, years: f64) -> Result<f64, String> {
    let stress = Pressure::new(1e6 * cx.get("stress"));
    let k = |x: f64| StressIntensity::new(x).map_err(text);
    let law = SccLaw::new(
        k(10.0e6 * cx.si("continuum.fracture_modes.scc_threshold_scale")?)?,
        k(20.0e6 * cx.si("continuum.fracture_modes.scc_threshold_scale")?)?,
        k(200.0e6)?,
        Velocity::new(1.0e-9 * cx.si("continuum.fracture_modes.scc_velocity_scale")?),
        Dimensionless::new(4.0),
        Dimensionless::new(8.0),
    )
    .map_err(text)?;
    let start = Length::new(1e-3 * cx.get("flaw"));
    if years <= 0.0 {
        return Ok(start.value());
    }
    let way = grow_scc_crack(
        &law,
        stress,
        Dimensionless::new(1.0),
        start,
        Time::new(years * 3.156e7),
        400,
    )
    .map_err(text)?;
    Ok(way.last().map_or(start.value(), |x| x.1.value()))
}

/// Branches of a crack in the plane: lines with the width of the dye at each end.
fn branches(
    rng: &Rng,
    set: u32,
    from: [f64; 2],
    turn: f64,
    long: f64,
) -> Vec<([f64; 2], [f64; 2], f64)> {
    let mut out = Vec::new();
    let mut heads = vec![(from, turn, long, 1.0f64, 0u32)];
    let mut count = 0u32;
    while let Some((mut p, mut a, left, wide, level)) = heads.pop() {
        let step = 4.0e-4;
        let n = (left / step) as u32;
        let main = a;
        for i in 0..n {
            count += 1;
            let u = |k| rng.uniform_f64(count, set, k);
            // Through and between grains: it jumps about its way.
            a += 0.75 * (u(0) - 0.5) + 0.12 * (main - a);
            let q = [p[0] + step * a.cos(), p[1] + step * a.sin()];
            let t = f64::from(i) / f64::from(n.max(1));
            out.push((p, q, wide * (1.0 - 0.75 * t)));
            p = q;
            if level < 4 && u(1) < 0.055 && t > 0.10 {
                let side = if u(2) < 0.5 { 1.0 } else { -1.0 };
                heads.push((
                    p,
                    a + side * (0.45 + 0.4 * u(3)),
                    left * (1.0 - t) * (0.25 + 0.5 * u(4)),
                    wide * 0.65,
                    level + 1,
                ));
            }
        }
    }
    out
}

fn dye_cracks(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x0446);
    let long = corroded_crack(cx, cx.get("years"))?;
    let (hx, hz, top) = (0.075, 0.050, 0.008);
    // The weld pulls the steel together along its own line, so the cracks run away from it.
    let mut lines = Vec::new();
    if long > 1.05e-3 * cx.get("flaw") {
        for (i, (x, side)) in [(-0.043, 1.0), (-0.012, -1.0), (0.016, 1.0), (0.047, -1.0)]
            .iter()
            .enumerate()
        {
            let u = |k| rng.uniform_f64(i as u32, 1, k);
            let l = long * (0.55 + 0.45 * u(0));
            lines.extend(branches(
                &rng,
                10 + i as u32,
                [x + 0.006 * (u(1) - 0.5), side * 0.0068],
                side * (0.5 * PI + 0.3 * (u(2) - 0.5)),
                l.min(0.041),
            ));
        }
    }
    let n = [1800usize, 1200];
    let mut ink = vec![0f32; n[0] * n[1]];
    let px = 2.0 * hx / n[0] as f64;
    for (a, b, wide) in &lines {
        // The dye wells up from the crack and spreads in the powder: a few tenths of a millimetre.
        let r = 3.4e-4 * wide + 6e-5;
        let reach = 2.5 * r;
        let lo = [a[0].min(b[0]) - reach, a[1].min(b[1]) - reach];
        let hi = [a[0].max(b[0]) + reach, a[1].max(b[1]) + reach];
        let cell = |x: f64, h: f64, m: usize| (((x + h) / px).max(0.0) as usize).min(m - 1);
        for j in cell(lo[1], hz, n[1])..=cell(hi[1], hz, n[1]) {
            for i in cell(lo[0], hx, n[0])..=cell(hi[0], hx, n[0]) {
                let p = [(i as f64 + 0.5) * px - hx, (j as f64 + 0.5) * px - hz];
                let d = [b[0] - a[0], b[1] - a[1]];
                let l2 = d[0] * d[0] + d[1] * d[1];
                let t =
                    (((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / l2.max(1e-18)).clamp(0.0, 1.0);
                let q = (p[0] - a[0] - d[0] * t).hypot(p[1] - a[1] - d[1] * t);
                let e = &mut ink[j * n[0] + i];
                *e = e.max((-(q / r).powi(2)).exp() as f32);
            }
        }
    }
    let weld = |x: f64, z: f64| {
        let q = (z / 0.0065).abs();
        if q >= 1.0 {
            return 0.0;
        }
        // Ripples that the pool left as it froze: bows across the bead.
        let bow = x + 0.55 * z * z / 0.0065;
        0.0017 * (1.0 - q * q).sqrt()
            + 1.1e-4 * (1.0 - q * q) * (2.0 * PI * bow / 0.0014).sin()
            + 1.0e-4 * noise(seed + 3, v(x * 300.0, 0.0, z * 300.0), 2)
    };
    // Developer is sprayed on by hand: thick in the middle of the pass, thin at its edge.
    let spray = |x: f64, z: f64| {
        let e = ((x / 0.066).powi(4) + (z / 0.043).powi(4)).powf(0.25);
        smooth(
            1.05,
            0.82,
            e + 0.05 * noise(seed + 5, v(x * 60.0, 0.0, z * 60.0), 4),
        )
    };
    let whole = Surf::heights((hx - 5e-4, hz - 5e-4), (900, 620), |x, z| top + weld(x, z));
    let split = crate::ground::sorted(&whole, 2, |[a, b, c]| {
        let m = (a + b + c) * (1.0 / 3.0);
        usize::from(spray(m.x, m.z) > 0.12)
    });
    let mut split = split.into_iter();
    let (bare, white) = (
        split.next().unwrap_or_default(),
        split.next().unwrap_or_default(),
    );
    let steel = library::metal_color("Fe").map(|c| 0.8 * c);
    let paint = |u: f64, w: f64| {
        let (x, z) = ((2.0 * u - 1.0) * hx, (2.0 * w - 1.0) * hz);
        let (i, j) = (
            ((u * n[0] as f64) as usize).min(n[0] - 1),
            ((w * n[1] as f64) as usize).min(n[1] - 1),
        );
        let q = v(x, 0.0, z);
        let ground = mix(
            steel,
            [0.80, 0.80, 0.78],
            spray(x, z) * (0.90 + 0.12 * noise(seed + 6, q * 500.0, 4)),
        );
        // Traces of dye that the rag left beside the bead.
        let left = 0.20
            * smooth(0.0016, 0.0, (z.abs() - 0.0066).abs())
            * smooth(0.0, 0.5, noise(seed + 7, q * 90.0, 3));
        let red = f64::from(ink[j * n[0] + i]).max(left);
        // Red penetrant (colour typical, unverified).
        let mut c = mix(ground, [0.62, 0.025, 0.035], (1.6 * red).min(1.0));
        if red > 0.8 {
            c = mix(c, [0.40, 0.008, 0.016], 5.0 * (red - 0.8));
        }
        c
    };
    let at = |p: V| [(p.x + hx) / (2.0 * hx), (p.z + hz) / (2.0 * hz)];
    let mut parts = vec![
        coloured(white, n, paint, at, canvas(0.0009, 1.3, 0.75, 1.6e-5, 861)?)?,
        Surf::block(v(-hx, 0.0, -hz), v(hx, top - 3e-5, hz), 5e-4).with(metal("Fe", 0.26)?)?,
    ];
    if !bare.t.is_empty() {
        parts.push(bare.round(metal("Fe", 0.24)?)?);
    }
    workshop(parts.into(), stuff::concrete(862)?, 0.35, 3500.0)
}

pub(super) const DYE_CRACKS: Phenomenon = Phenomenon {
    id: "dye_cracks",
    label: "染料で浮き出た応力腐食割れ",
    group: Group::Matter,
    terms: &["PH-04-046"],
    about: "温かい塩水に使われたステンレス鋼の溶接部を、割れに染み込む赤い染料と白い粉（浸透探傷）で調べた所。溶接で残った引張りの応力と塩水が一緒に働くと、力だけでも塩水だけでも進まない割れが、枝分かれしながら毎秒 1 nm ほどで伸びる。長さは、割れの先の応力の強さで決まる速さを時間で積分したもの（しきい値と速さは桁の代表値、未照合）。応力がしきい値より弱いと伸びず、線は出ない。割れの場所と枝の形は乱数、溶接の盛り上がりと染料のにじむ幅は決めた値。反射は鉄の値で代用",
    inputs: &[
        input("years", "使った年数", "年", 1.0, 0.0, 10.0),
        input("stress", "残った引張り応力", "MPa", 250.0, 0.0, 600.0),
        input("flaw", "はじめの傷", "mm", 1.0, 0.1, 5.0),
        SEED,
    ],
    duration: None,
    view: View::new(
        [0.035, 0.150, 0.125],
        [0.0, 0.006, 0.004],
        35.0,
        Light::Void,
    ),
    build: dye_cracks,
};

// ---------------------------------------------------------------- heat checks

/// Number of heatings after which the face begins to crack.
pub(super) fn first_checks(cx: &Cx) -> Result<f64, String> {
    let range = constrained_cyclic_plastic_strain_range(
        12.0e-6 * cx.si("continuum.fracture_modes.thermal_expansion_scale")?,
        Temperature::new(cx.get("swing")),
        cx.param("continuum.fracture_modes.steel_youngs")?,
        cx.param("continuum.fracture_modes.fatigue_yield_stress")?,
    )
    .map_err(text)?;
    if range.value() <= 0.0 {
        return Ok(f64::INFINITY);
    }
    // Ductility 0.5 and exponent −0.5: the usual round numbers (unverified).
    Ok(
        coffin_manson_cycles(range, Dimensionless::new(0.5), Dimensionless::new(-0.5))
            .map_err(text)?
            .value()
            * cx.si("continuum.fracture_modes.fatigue_life_scale")?,
    )
}

/// Depth (m) that the heat of one stroke reaches.
pub(super) fn heated_depth(seconds: f64) -> f64 {
    // Hot steel: 6e-6 m²/s (typical, unverified).
    (6.0e-6 * seconds).sqrt()
}

fn heat_checks(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x0448);
    let life = first_checks(cx)?;
    let used = 1e3 * cx.get("strokes") / life;
    // Cracks from the first one on; the net is closed after three lives.
    let grown = smooth(0.8, 3.0, used);
    let size = 1.3 * heated_depth(cx.get("contact"));
    let (half, top) = (0.040, 0.030);
    // The hot middle of the face, where the metal is poured.
    let hot = |x: f64, z: f64| {
        smooth(
            1.12,
            0.62,
            (x / half).hypot(z / half) + 0.12 * noise(seed + 1, v(x * 60.0, 0.0, z * 60.0), 3),
        )
    };
    let warp = |x: f64, z: f64| {
        let q = v(x, 0.0, z) * (0.9 / size);
        [
            x / size + 0.30 * noise(seed + 2, q * 1.7, 4),
            z / size + 0.30 * noise(seed + 3, q * 1.7 + v(9.0, 0.0, 0.0), 4),
        ]
    };
    // 0 on the plate to 1 in the crack, for the first net and a finer one inside of it.
    let net = |x: f64, z: f64| {
        let [a, b] = warp(x, z);
        let open = (0.022 + 0.035 * grown) * grown * hot(x, z);
        let (e, own) = cells(&rng, 1, a + 100.0, b + 100.0, 0.95);
        let (f, _) = cells(&rng, 2, 2.3 * a + 200.0, 2.3 * b + 200.0, 0.95);
        // Not every border has opened yet.
        let share = noise(seed + 4, v(a * 1.1, b * 1.1, 2.0), 2) * 0.5 + 0.5;
        if open < 1.0e-3 {
            return (0.0, e);
        }
        let first = if share < 0.15 + 1.1 * grown * hot(x, z) {
            smooth(open, 0.35 * open, e)
        } else {
            0.0
        };
        let fine = if rng.uniform_f64(own, 3, 0) < 0.8 * grown * hot(x, z) {
            smooth(0.8 * open, 0.2 * open, f) * 0.7
        } else {
            0.0
        };
        (first.max(fine), e)
    };
    let n = 600;
    let face = Surf::heights((half - 6e-4, half - 6e-4), (n, n), |x, z| {
        let (c, e) = net(x, z);
        // Plates bulge a little; the hot metal has washed the edges of the cracks round.
        let bulge = 1.3e-4 * grown * hot(x, z) * smooth(0.0, 0.30, e);
        let mill =
            6.0e-6 * noise(seed + 5, v(x * 90.0, 0.0, z * 5200.0), 2) * (1.0 - 0.8 * hot(x, z));
        top + bulge + mill - 5.5e-4 * c
    });
    let steel = library::metal_color("Fe");
    let paint = |u: f64, w: f64| {
        let (x, z) = ((2.0 * u - 1.0) * half, (2.0 * w - 1.0) * half);
        let q = v(x, 0.0, z);
        let h = hot(x, z);
        let (c, _) = net(x, z);
        // Scale: grey-black in the middle, brown and thinner outwards.
        let scale = mix(
            [0.115, 0.082, 0.062],
            [0.062, 0.058, 0.056],
            h + 0.5 * noise(seed + 6, q * 120.0, 4),
        );
        let scale = scale.map(|c| c * (1.0 + 0.45 * noise(seed + 7, q * 900.0, 4)));
        let ground = mix(steel.map(|c| 0.42 * c), scale, 0.35 + 0.9 * h);
        mix(ground, [0.012, 0.009, 0.008], c)
    };
    let at = |p: V| [(p.x + half) / (2.0 * half), (p.z + half) / (2.0 * half)];
    let mut block = Surf::block(v(-half, 0.0, -half), v(half, top - 3e-5, half), 6e-4);
    // Open under the face, so that the cracks have room.
    block
        .t
        .retain(|t| t.iter().any(|&i| block.v[i as usize].y < top - 1e-4));
    let parts = vec![
        coloured(
            face,
            [1000, 1000],
            paint,
            at,
            canvas(0.0007, 1.5, 0.6, 3.0e-6, 871)?,
        )?,
        block.with(metal("Fe", 0.27)?)?,
    ];
    workshop(parts.into(), stuff::concrete(872)?, 0.30, 3500.0)
}

pub(super) const HEAT_CHECKS: Phenomenon = Phenomenon {
    id: "heat_checks",
    label: "熱疲労で亀甲に割れた型",
    group: Group::Matter,
    terms: &["PH-04-048"],
    about: "溶けた金属を何万回も受けた鋼の型の面。熱いとき面だけが膨らもうとして押しつぶされ、冷えると引っ張られる。1 回ごとに残る塑性ひずみから、割れ始める回数をコフィン・マンソンの式で求める。それを超えると、どの向きにも同じ力がかかるので亀の甲のような網の割れになり、回数とともに開く。温度の差が小さいと塑性ひずみが出ず、割れない。網の目の大きさは 1 回の熱がしみる深さと同じくらい（1.3 倍、比例の係数は未照合）とした。網の形は乱数の点の境、割れの開き、3 倍の回数で網が閉じること、酸化の色は決めた値",
    inputs: &[
        input("swing", "1 回の温度の差", "K", 480.0, 50.0, 900.0),
        input("strokes", "回数", "千回", 110.0, 0.0, 1000.0),
        input("contact", "熱い金属が触れる時間", "s", 4.0, 0.1, 60.0),
        SEED,
    ],
    duration: None,
    view: View::new(
        [0.030, 0.140, 0.110],
        [0.0, 0.026, 0.004],
        32.0,
        Light::Void,
    ),
    build: heat_checks,
};
