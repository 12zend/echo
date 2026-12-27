//! Films, gratings, polarization, drops and beams.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::units::{Length, Pressure, Temperature};
use echo_light::integrator::extended::surface::{Grooves, SheetKind};
use echo_light::integrator::extended::{Bender, ScalarField, ToLocal, VolumeEmission};
use echo_light::integrator::{Material, Primitive};
use echo_optmat::crystals_plasmon::photoelastic;
use echo_optmat::nonlinear::cherenkov;

use crate::fields::{cloud, filled, tabulate};
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, v};
use crate::surfaces::{
    OIL_INDEX, bare, coat, draining, grating, layer, matte, metal, photon_band, sheet_of, soapy,
};
use crate::{Cx, Group, Parts, Phenomenon, flat, input, phases, rgb};

/// Flat round plate with rounded wire edge: a ring of the radius `r` in the xy plane at `c`.
pub(crate) fn ring(c: V, r: f64, wire: f64) -> Surf {
    Surf::grid(96, 12, true, |a, b| {
        let ((s, cs), (sb, cb)) = ((2.0 * PI * a).sin_cos(), (-2.0 * PI * b).sin_cos());
        let d = r + wire * cb;
        c + v(d * cs, d * s, wire * sb)
    })
}

/// Rectangle in the xy plane that looks along `+z`.
pub(crate) fn screen(lo: V, w: f64, h: f64) -> Surf {
    Surf::grid(1, 1, false, |a, b| lo + v(a * w, b * h, 0.0))
}

/// Disc on `y`, front up.
pub(crate) fn disc(y: f64, r0: f64, r: f64, n: usize) -> Surf {
    Surf::grid(96, n, true, |a, b| {
        let (s, c) = (2.0 * PI * a).sin_cos();
        let q = r + (r0 - r) * b;
        v(q * c, y, -q * s)
    })
}

fn soap_bubble(cx: &Cx) -> Result<Parts, String> {
    let r = cx.get("radius") * 1e-2;
    let mean = cx.get("thickness") * 1e-9;
    let film = soapy(draining(2.0 * r, 2.0 * r, mean))?;
    let ball =
        echo_light::geometry::Shape::Sphere(echo_light::geometry::Sphere::new(v(0.0, r, 0.0), r));
    Ok(vec![Primitive::new(ball, bare(vec![film]))].into())
}

fn soap_frame(cx: &Cx) -> Result<Parts, String> {
    let r = cx.get("radius") * 1e-2;
    let wire = 0.02 * r;
    let c = v(0.0, r + wire, 0.0);
    let film = soapy(draining(c.y + r, 2.0 * r, cx.get("thickness") * 1e-9))?;
    let sheet = Surf::grid(96, 8, true, |a, b| {
        let (s, cs) = (2.0 * PI * a).sin_cos();
        c + v(cs, s, 0.0) * (r * (1.0 - b))
    });
    Ok(vec![
        sheet.with(bare(vec![film]))?,
        ring(c, r, wire).with(metal("Fe", 0.05)?)?,
    ]
    .into())
}

fn oil_slick(cx: &Cx) -> Result<Parts, String> {
    let r = cx.get("radius") * 1e-2;
    let max = cx.get("thickness") * 1e-9;
    let seed = cx.count("seed") as u64;
    // Drops that spread on water and met: thick in the middle, uneven by the flow of the water.
    let field = tabulate(v(-r, -0.02 * r, -r), v(r, 0.02 * r, r), 129, |p| {
        let q = (p.x * p.x + p.z * p.z).sqrt() / r;
        let n = crate::shapes::noise(seed, v(p.x, 0.0, p.z) * (3.0 / r), 4);
        max * (1.0 - q * q).max(0.0) * (1.0 + 0.6 * n).max(0.05)
    })?;
    let m = coat(
        flat(0.06),
        "water",
        vec![layer(|_| OIL_INDEX, ScalarField::Grid(Arc::new(field)))],
        0.0,
    )?;
    Ok(vec![disc(1e-3, 0.0, r, 1).with(m)?].into())
}

fn compact_disc(cx: &Cx) -> Result<Parts, String> {
    let tilt = cx.get("tilt").to_radians();
    let (s, c) = tilt.sin_cos();
    let outer = 0.06;
    let centre = v(0.0, outer * s + 1e-3, 0.0);
    let turn = move |p: V| centre + v(p.x, p.y * c - p.z * s, p.y * s + p.z * c);
    let grooves = Grooves::Circular {
        center: centre,
        axis: v(0.0, c, s),
    };
    // Pits a quarter wave deep in polycarbonate (n = 1.55) for 780 nm: 125 nm.
    let face = grating(cx.get("pitch") * 1e-6, 125e-9 * 1.55, grooves)?;
    let mut data = disc(0.0, 0.023, 0.058, 1);
    let mut rim = disc(0.0, 0.0075, 0.023, 1);
    rim.add(disc(0.0, 0.058, outer, 1));
    let mut back = Surf::grid(96, 1, true, |a, b| {
        let (s, c) = (2.0 * PI * a).sin_cos();
        let q = 0.0075 + (outer - 0.0075) * b;
        v(q * c, -1.2e-3, -q * s)
    });
    for part in [&mut data, &mut rim, &mut back] {
        part.map(turn);
    }
    Ok(vec![
        data.with(face)?,
        rim.with(metal("Al", 0.02)?)?,
        back.with(matte([0.75, 0.75, 0.78]))?,
    ]
    .into())
}

/// White light box of the given radiance scale behind a pair of polarizers.
fn light_box(w: f64, h: f64, level: f64) -> Result<Primitive, String> {
    // 6500 K panel of about 1000 cd/m² at level 1.
    let e = rgb::sampled(|l| level * rgb::d65(l) * 1.62e7 / 100.0);
    screen(v(-0.5 * w, 0.0, -0.1), w, h).with(matte([0.8; 3]).with_emission_spectrum(e))
}

fn polarized_plastic(cx: &Cx) -> Result<Parts, String> {
    let (w, h) = (0.30, 0.16);
    let mut parts = vec![light_box(w, h, 10f64.powf(cx.get("brightness")))?];
    let sheet = |z: f64, m: Material| screen(v(-0.5 * w, 0.0, z), w, h).with(m);
    let axis = |deg: f64| {
        let (s, c) = deg.to_radians().sin_cos();
        v(c, s, 0.0)
    };
    parts.push(sheet(-0.08, sheet_of(SheetKind::Polarizer(axis(45.0))))?);
    parts.push(sheet(
        0.08,
        sheet_of(SheetKind::Polarizer(axis(45.0 + cx.get("analyser")))),
    )?);
    // Beam on two supports with a load in the middle: the bending moment is a triangle.
    let c = cx.si("optmat.crystals.photoelastic_coefficient")?;
    let (length, height, thick) = (0.24, 0.04, 0.006);
    let edge = cx.get("stress") * 1e6;
    let (y0, x0) = (0.06, -0.5 * length);
    let field = tabulate(
        v(x0, y0, -0.002),
        v(x0 + length, y0 + height, 0.002),
        361,
        |p| {
            let arm = (1.0 - (2.0 * p.x / length).abs()).max(0.0);
            let y = (p.y - y0) - 0.5 * height;
            let bend = edge * arm * 2.0 * y / height;
            // Pressure below the punch (Flamant's line load) spreads over the depth.
            let d = (p.x * p.x + (0.5 * height - y).powi(2)).sqrt().max(0.003);
            let punch = edge * 0.012 * ((0.5 * height - y) / d).powi(3) / d;
            photoelastic::stress_optic_delta_n(c, bend + punch, 0.0).map_or(0.0, f64::abs) * thick
        },
    )?;
    parts.push(
        screen(v(x0, y0, 0.0), length, height).with(sheet_of(SheetKind::Retarder(
            ScalarField::Grid(Arc::new(field)),
            v(1.0, 0.0, 0.0),
        )))?,
    );
    Ok(parts.into())
}

fn cellophane(cx: &Cx) -> Result<Parts, String> {
    let (w, h) = (0.2, 0.2);
    let mut parts = vec![light_box(w, h, 10f64.powf(cx.get("brightness")))?];
    let axis = |deg: f64| {
        let (s, c) = deg.to_radians().sin_cos();
        v(c, s, 0.0)
    };
    let pol = |a: f64| sheet_of(SheetKind::Polarizer(axis(a)));
    parts.push(screen(v(-0.5 * w, 0.0, -0.08), w, h).with(pol(0.0))?);
    parts.push(screen(v(-0.5 * w, 0.0, 0.08), w, h).with(pol(cx.get("analyser")))?);
    // Strips crossed at random angles, each a wave plate.
    let rng = echo_core::rng::Rng::new(cx.count("seed") as u64, 8034);
    let path = cx.get("birefringence") * cx.get("thickness") * 1e-6;
    for i in 0..cx.count("strips") as u32 {
        let u = |k| rng.uniform_f64(i, 0, k);
        let a = PI * u(0);
        let (s, c) = a.sin_cos();
        let (long, wide) = (0.075, 0.012);
        let centre = v((u(1) - 0.5) * 0.1, 0.1 + (u(2) - 0.5) * 0.1, 0.0);
        let z = -0.05 + 0.1 * (f64::from(i) + 0.5) / cx.get("strips");
        let strip = Surf::grid(1, 1, false, |p, q| {
            let (p, q) = ((2.0 * p - 1.0) * long, (2.0 * q - 1.0) * wide);
            centre + v(p * c - q * s, p * s + q * c, z)
        });
        parts.push(strip.with(sheet_of(SheetKind::Retarder(
            ScalarField::Uniform(path),
            v(c, s, 0.0),
        )))?);
    }
    Ok(parts.into())
}

fn rain_shower(cx: &Cx) -> Result<Parts, String> {
    let radius = 0.5e-3 * cx.get("drop");
    let half = 0.5 * cx.get("width");
    let depth = cx.get("depth");
    let s = flat(cx.get("optical_depth") / depth);
    let (lo, hi) = (v(-half, 0.0, -depth), v(half, half, 0.0));
    // Flattened big drops have no bow; the drops here are round.
    Ok(Parts {
        volumes: vec![filled(lo, hi, flat(0.0), s, phases::drops(radius, 0.15)?)?],
        ..Parts::default()
    })
}

fn mist(cx: &Cx) -> Result<Parts, String> {
    let half = 0.5 * cx.get("width");
    let radius = cx.get("drop") * 1e-6;
    // Koschmieder: contrast falls to 2 % at the visibility.
    let s = flat(3.912 / cx.get("visibility"));
    let (lo, hi) = (v(-half, 0.0, -half), v(half, cx.get("height"), half));
    Ok(Parts {
        volumes: vec![filled(lo, hi, flat(0.0), s, phases::drops(radius, 0.2)?)?],
        ..Parts::default()
    })
}

fn ice_halo(cx: &Cx) -> Result<Parts, String> {
    let half = 0.5 * cx.get("width");
    let y = cx.get("altitude");
    let thick = (0.1 * cx.get("width")).min(0.2 * y);
    let level = cx.get("plates") * 1e-2;
    let (lo, hi) = (v(-half, y, -half), v(half, y + thick, half));
    let mut volumes = Vec::new();
    for (share, phase) in [
        (1.0 - level, phases::ice as fn() -> _),
        (level, phases::plates),
    ] {
        if share > 0.0 {
            let s = flat(share * cx.get("optical_depth") / thick);
            volumes.push(filled(lo, hi, flat(0.0), s, phase()?)?);
        }
    }
    Ok(Parts {
        volumes,
        ..Parts::default()
    })
}

fn cherenkov_pool(cx: &Cx) -> Result<Parts, String> {
    let beta = cx.get("speed");
    let n = cx.si("optmat.nonlinear.cherenkov_refractive_index")?;
    let alpha = cx.si("const.alpha")?;
    let hc = cx.si("const.h")? * cx.si("const.c")?;
    // Electrons that Compton scattering and beta decay release per m³ and second, each with a path
    // of `track` in water above the threshold.
    let (rate, track) = (10f64.powf(cx.get("electrons")), 3.0e-3);
    let light = rgb::sampled(|l| {
        let per_length = cherenkov::frank_tamm_density(beta, n, alpha, l).unwrap_or(0.0);
        rate * track * per_length * hc / l.value() / (4.0 * PI)
    });
    let (r, h) = (0.35, 1.2);
    // The rods glow through the water around them; the flux falls off with a length of 10 cm.
    let field = tabulate(v(-r, 0.0, -r), v(r, h, r), 65, |p| {
        let mut sum = 0.0;
        for i in -2i32..=2 {
            for k in -2i32..=2 {
                let (dx, dz) = (p.x - 0.09 * f64::from(i), p.z - 0.09 * f64::from(k));
                let d = (dx * dx + dz * dz).sqrt().max(0.012);
                sum += (-d / 0.10).exp() * 0.012 / d;
            }
        }
        let ends = (p.y / 0.1).min((h - p.y) / 0.1).clamp(0.0, 1.0);
        sum * ends
    })?;
    let field = Arc::new(field);
    let volume = cloud((*field).clone(), flat(0.0), flat(0.0), phases::hg(0.0)?)?
        .with_emission(VolumeEmission::Field(field, light));
    let mut rods = Surf::default();
    for i in -2i32..=2 {
        for k in -2i32..=2 {
            let (x, z) = (0.09 * f64::from(i), 0.09 * f64::from(k));
            rods.add(Surf::tube(&[v(x, 0.05, z), v(x, h - 0.05, z)], 20, |_| {
                0.011
            }));
        }
    }
    Ok(Parts {
        primitives: vec![rods.with(metal("Cr", 0.2)?)?],
        volumes: vec![volume],
        ..Parts::default()
    })
}

fn laser(cx: &Cx) -> Result<Parts, String> {
    let nm = cx.get("wavelength");
    let (power, r) = (cx.get("power") * 1e-3, 1.0e-3 * cx.get("beam"));
    let sigma = 3.912 / cx.get("visibility");
    let length = cx.get("length");
    // Light scattered out of the beam; the drops' forward preference is averaged over angles.
    let area = PI * r * r;
    let hc = cx.si("const.h")? * cx.si("const.c")?;
    let photons = power / (hc / (nm * 1e-9));
    let spot = photon_band(cx, photons * sigma / (4.0 * PI * area), nm, 4.0)?;
    let y = 0.1;
    let field = tabulate(v(0.0, 0.0, 0.0), v(1.0, 1.0, 1.0), 33, |p| {
        let q = ((p.y - 0.5).powi(2) + (p.z - 0.5).powi(2)) / 0.25;
        // Gaussian profile with the 1/e² radius `r`.
        2.0 * (-2.0 * q).exp() * f64::from(u8::from(q <= 1.0))
    })?;
    let field = Arc::new(field);
    let (lo, hi) = (v(0.0, y - r, -r), v(length, y + r, r));
    let s = hi - lo;
    let map = ToLocal {
        linear: echo_core::math::Mat3::from_rows([
            [1.0 / s.x, 0.0, 0.0],
            [0.0, 1.0 / s.y, 0.0],
            [0.0, 0.0, 1.0 / s.z],
        ]),
        translation: v(-lo.x / s.x, -lo.y / s.y, -lo.z / s.z),
    };
    let volume = cloud((*field).clone(), flat(0.0), flat(0.0), phases::hg(0.0)?)?
        .with_emission(VolumeEmission::Field(field, spot))
        .placed(&map);
    // Where it lands, a white screen returns the rest.
    let left = photons * (-sigma * length).exp();
    let spot = photon_band(cx, 0.8 * left / (area * PI), nm, 4.0)?;
    let dot = Surf::grid(24, 1, true, |a, b| {
        let (s, c) = (2.0 * PI * a).sin_cos();
        v(length - 1e-4, y, 0.0) + v(0.0, s, c) * (r * (1.0 - b))
    });
    let wall = Surf::cuboid(v(length, 0.0, -0.1), v(length + 5e-3, 0.2, 0.1));
    Ok(Parts {
        primitives: vec![
            Surf::cuboid(v(-0.12, y - 0.012, -0.012), v(-1e-3, y + 0.012, 0.012))
                .with(matte([0.03; 3]))?,
            wall.with(matte([0.8; 3]))?,
            dot.with(matte([0.8; 3]).with_emission_spectrum(spot))?,
        ],
        volumes: vec![volume],
        ..Parts::default()
    })
}

fn mirage(cx: &Cx) -> Result<Parts, String> {
    let (half, z) = (0.5 * cx.get("length"), 4.0);
    let (warm, air) = (cx.get("road") + 273.15, cx.get("air") + 273.15);
    let scale = cx.get("layer") * 1e-2;
    let top = 6.0 * scale;
    // The air above a hot road is hottest at the road; n − 1 is proportional to the density.
    let n0 = echo_optmat::air::refractive_index(
        Length::new(550e-9),
        Temperature::new(air),
        Pressure::new(101_325.0),
        50.0,
        450.0,
    ) - 1.0;
    let field = tabulate(v(0.0, 0.0, 0.0), v(1.0, 1.0, 1.0), 61, |p| {
        let t = air + (warm - air) * (-(p.y * top) / scale).exp();
        n0 * air / t
    })?;
    let map = ToLocal {
        linear: echo_core::math::Mat3::from_rows([
            [0.5 / half, 0.0, 0.0],
            [0.0, 1.0 / top, 0.0],
            [0.0, 0.0, 0.5 / z],
        ]),
        translation: v(0.5, 0.0, 0.5),
    };
    let road = Surf::heights((half, z), (1, 1), |_, _| 1e-3);
    Ok(Parts {
        primitives: vec![road.with(matte([0.09, 0.09, 0.095]))?],
        benders: vec![Bender::Index {
            to_local: map,
            field: Arc::new(field),
        }],
        ..Parts::default()
    })
}

pub(crate) static ENTRIES: &[Phenomenon] = &[
    Phenomenon {
        id: "soap_bubble",
        label: "シャボン玉",
        group: Group::Light,
        terms: &["PH-08-052", "PH-08-092", "PH-05-044"],
        about: "膜の厚さから計算した干渉色。液は下へ流れて、上が薄い",
        inputs: &[
            input("radius", "半径", "cm", 4.0, 0.5, 50.0),
            input("thickness", "平均の厚さ", "nm", 350.0, 5.0, 1500.0),
        ],
        duration: None,
        view: View::new([0.0, 0.10, 0.28], [0.0, 0.04, 0.0], 22.0, Light::Studio),
        build: soap_bubble,
    },
    Phenomenon {
        id: "soap_frame",
        label: "枠に張った石けん膜",
        group: Group::Light,
        terms: &["PH-08-052", "PH-05-045"],
        about: "重力で下が厚くなった膜。水平な色の縞が並び、上の端は黒い",
        inputs: &[
            input("radius", "枠の半径", "cm", 6.0, 1.0, 50.0),
            input("thickness", "平均の厚さ", "nm", 600.0, 5.0, 2000.0),
        ],
        duration: None,
        view: View::new([0.05, 0.10, 0.36], [0.0, 0.06, 0.0], 24.0, Light::Studio),
        build: soap_frame,
    },
    Phenomenon {
        id: "oil_slick",
        label: "水たまりの油膜",
        group: Group::Light,
        terms: &["PH-08-052"],
        about: "水に広がった油の薄い膜の干渉色",
        inputs: &[
            input("radius", "半径", "cm", 30.0, 2.0, 500.0),
            input("thickness", "中央の厚さ", "nm", 900.0, 50.0, 3000.0),
            input("seed", "むらの種", "1", 1.0, 0.0, 999.0),
        ],
        duration: None,
        view: View::new([0.0, 0.7, 0.9], [0.0, 0.0, 0.0], 36.0, Light::Overcast),
        build: oil_slick,
    },
    Phenomenon {
        id: "compact_disc",
        label: "光ディスク",
        group: Group::Light,
        terms: &["PH-08-032"],
        about: "同心円の溝による回折。CD は 1.6 µm、DVD は 0.74 µm 間隔",
        inputs: &[
            input("pitch", "溝の間隔", "µm", 1.6, 0.32, 5.0),
            input("tilt", "傾き", "°", 25.0, 0.0, 90.0),
        ],
        duration: None,
        view: View::new(
            [0.05, 0.22, 0.26],
            [0.0, 0.025, 0.0],
            26.0,
            Light::Day(45.0, 70.0),
        ),
        build: compact_disc,
    },
    Phenomenon {
        id: "polarized_plastic",
        label: "光弾性（偏光板で挟んだ梁）",
        group: Group::Light,
        terms: &["PH-08-099", "PH-08-033"],
        about: "中央を押した梁の応力が、直交した偏光板の間で色の縞になる",
        inputs: &[
            input("stress", "縁の応力", "MPa", 8.0, 0.0, 60.0),
            input("analyser", "手前の偏光板の角度", "°", 90.0, 0.0, 180.0),
            input(
                "brightness",
                "光源の明るさ（10 のべき）",
                "1",
                0.0,
                -3.0,
                3.0,
            ),
        ],
        duration: None,
        view: View::new([0.0, 0.08, 0.8], [0.0, 0.08, 0.0], 14.0, Light::Void),
        build: polarized_plastic,
    },
    Phenomenon {
        id: "cellophane",
        label: "偏光板の間のセロハン",
        group: Group::Light,
        terms: &["PH-08-034", "PH-08-033"],
        about: "複屈折フィルムの重なりが波長ごとに違う位相差を作る",
        inputs: &[
            input("birefringence", "複屈折", "1", 0.009, 0.0, 0.05),
            input("thickness", "厚さ", "µm", 25.0, 1.0, 200.0),
            input("strips", "枚数", "1", 9.0, 1.0, 40.0),
            input("analyser", "手前の偏光板の角度", "°", 90.0, 0.0, 180.0),
            input(
                "brightness",
                "光源の明るさ（10 のべき）",
                "1",
                0.0,
                -3.0,
                3.0,
            ),
            input("seed", "並べ方の種", "1", 3.0, 0.0, 999.0),
        ],
        duration: None,
        view: View::new([0.0, 0.1, 0.8], [0.0, 0.1, 0.0], 15.0, Light::Void),
        build: cellophane,
    },
    Phenomenon {
        id: "rain_shower",
        label: "日の当たる雨（虹）",
        group: Group::Light,
        terms: &["PH-08-053", "PH-08-014", "PH-10-017"],
        about: "雨粒のミー散乱。太陽を背にすると主虹と副虹が出る。粒は球とする",
        inputs: &[
            input("drop", "粒の直径", "mm", 0.6, 0.1, 1.0),
            input("width", "幅", "m", 400.0, 5.0, 5000.0),
            input("depth", "奥行き", "m", 100.0, 1.0, 2000.0),
            input("optical_depth", "光学的厚さ", "1", 0.3, 0.01, 5.0),
        ],
        duration: None,
        view: View::new(
            [0.0, 1.7, 200.0],
            [0.0, 75.0, 0.0],
            60.0,
            Light::Space(20.0, 90.0),
        ),
        build: rain_shower,
    },
    Phenomenon {
        id: "mist",
        label: "霧",
        group: Group::Light,
        terms: &["PH-10-022", "PH-08-026", "PH-08-055", "PH-08-112"],
        about: "細かい水滴のミー散乱。太陽の周りの光冠、反対側の白い虹と光輪が出る",
        inputs: &[
            input("drop", "粒の半径", "µm", 8.0, 1.0, 30.0),
            input("visibility", "視程", "m", 100.0, 1.0, 5000.0),
            input("width", "幅", "m", 60.0, 1.0, 5000.0),
            input("height", "高さ", "m", 8.0, 0.2, 500.0),
        ],
        duration: None,
        view: View::new(
            [0.0, 1.7, 25.0],
            [0.0, 3.0, 0.0],
            50.0,
            Light::Day(25.0, -80.0),
        ),
        build: mist,
    },
    Phenomenon {
        id: "ice_halo",
        label: "薄い氷の雲（暈と幻日）",
        group: Group::Light,
        terms: &["PH-08-054", "PH-08-113", "PH-08-115"],
        about: "向きがばらばらな六角柱の氷は太陽から 22° に輪を、水平にそろって落ちる六角板は太陽の横に幻日を作る。太陽が 32° より低いと天頂の近くに虹色の弧も出る",
        inputs: &[
            input(
                "plates",
                "水平にそろった六角板の割合",
                "%",
                30.0,
                0.0,
                100.0,
            ),
            input("optical_depth", "光学的厚さ", "1", 0.4, 0.01, 3.0),
            input("altitude", "高さ", "m", 1500.0, 1.0, 12_000.0),
            input("width", "幅", "m", 100_000.0, 5.0, 200_000.0),
        ],
        duration: None,
        view: View::new(
            [0.0, 1.7, 0.0],
            [0.0, 2.12, -1.0],
            62.0,
            Light::Day(20.0, -90.0),
        ),
        build: ice_halo,
    },
    Phenomenon {
        id: "cherenkov_pool",
        label: "水の中のチェレンコフ光",
        group: Group::Light,
        terms: &["PH-08-066"],
        about: "水中の光より速い電子が出す青い光（フランク・タムの式）。電子の数は与える。水は別に置く",
        inputs: &[
            input("speed", "電子の速さ（光速比）", "1", 0.95, 0.76, 0.999),
            input(
                "electrons",
                "電子の数の密度（10 のべき）",
                "1/(m³ s)",
                18.0,
                12.0,
                21.0,
            ),
        ],
        duration: None,
        view: View::new([0.0, 1.9, 1.9], [0.0, 0.55, 0.0], 42.0, Light::Void),
        build: cherenkov_pool,
    },
    Phenomenon {
        id: "laser_beam",
        label: "霧の中のレーザー光",
        group: Group::Light,
        terms: &["PH-08-068", "PH-08-022"],
        about: "細い光が粒で散って見える。散る向きは平均し、壁の点が周りを照らす分も計算する",
        inputs: &[
            input("wavelength", "波長", "nm", 532.0, 400.0, 700.0),
            input("power", "出力", "mW", 5.0, 0.1, 5000.0),
            input("beam", "太さ（半径）", "mm", 1.5, 0.2, 20.0),
            input("visibility", "空気の視程", "m", 50.0, 1.0, 20_000.0),
            input("length", "長さ", "m", 1.5, 0.1, 50.0),
        ],
        duration: None,
        view: View::new([0.75, 0.55, 1.6], [0.72, 0.1, 0.0], 38.0, Light::Dark),
        build: laser,
    },
    Phenomenon {
        id: "hot_road",
        label: "熱い道路の蜃気楼（逃げ水）",
        group: Group::Light,
        terms: &["PH-08-107", "PH-08-108"],
        about: "熱い空気の層で光が曲がり、低い角度では道路に空が映って見える",
        inputs: &[
            input("road", "路面の温度", "°C", 60.0, -20.0, 90.0),
            input("air", "気温", "°C", 30.0, -20.0, 45.0),
            input("layer", "層の厚さ", "cm", 2.0, 0.2, 50.0),
            input("length", "道路の長さ", "m", 600.0, 5.0, 3000.0),
        ],
        duration: None,
        view: View::new(
            [-290.0, 1.2, 0.0],
            [300.0, 1.2, 0.0],
            2.0,
            Light::Day(50.0, 60.0),
        ),
        build: mirage,
    },
];
