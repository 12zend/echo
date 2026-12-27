//! Polarized light: a reflection that a filter takes away, and a filter that makes a mirror black.

use std::f64::consts::PI;

use echo_light::geometry::{Shape, Sphere};
use echo_light::integrator::Primitive;
use echo_light::integrator::extended::ScalarField;
use echo_light::integrator::extended::surface::SheetKind;

use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, v};
use crate::surfaces::{matte, metal, sheet_of, with_medium};
use crate::{Cx, Group, Parts, Phenomenon, input, stuff};

/// Square sheet of the half side `half` across the line of sight `dir` at `centre`.
fn across(centre: V, dir: V, half: f64) -> Surf {
    let side = dir.cross(v(0.0, 1.0, 0.0)).normalized();
    let up = side.cross(dir);
    Surf::grid(1, 1, false, |a, b| {
        centre + side * (half * (2.0 * a - 1.0)) + up * (half * (2.0 * b - 1.0))
    })
}

/// Axis of a filter turned by `deg` from the upright of the picture, for the line of sight `dir`.
fn filter_axis(dir: V, deg: f64) -> V {
    let side = dir.cross(v(0.0, 1.0, 0.0)).normalized();
    let up = side.cross(dir);
    let (s, c) = deg.to_radians().sin_cos();
    up * c + side * s
}

/// Top of the tile of black glass on the table of the room, m.
const TILE: f64 = 0.006;

/// Camera of the tile, 0.6 m from the middle of the tile at the incidence `atan(1.5185)` = 56.6°,
/// the angle of Brewster of N-BK7 at 550 nm; the tile mirrors the window of the room.
const TILE_EYE: [f64; 3] = [0.0011, TILE + 0.3298, 0.0];
const TILE_AT: [f64; 3] = [-0.5, TILE, 0.0];

/// Body of a turned shape: `profile` of `(radius, height)` from the axis at `c`.
fn turned(c: V, profile: &[(f64, f64)]) -> Surf {
    let mut s = Surf::lathe(profile, 72);
    s.map(|p| p + c);
    s
}

fn brewster(cx: &Cx) -> Result<Parts, String> {
    let (x0, half) = (TILE_AT[0], 0.16);
    // Black glass: crown glass whose body takes up the light within a fraction of a millimetre.
    let tile = Surf::block(v(x0 - half, 1e-4, -half), v(x0 + half, TILE, half), 0.0006);
    let black = with_medium("N-BK7", |_| 2.0e4, |_| 0.0, 0.0)?;
    // A porcelain cup and an orange on it.
    let cup = turned(
        v(x0 - 0.06, TILE, -0.07),
        &[
            (0.0, 0.002),
            (0.024, 0.0),
            (0.03, 0.006),
            (0.04, 0.07),
            (0.0375, 0.07),
            (0.028, 0.008),
            (0.0, 0.008),
        ],
    );
    let orange = Primitive::new(
        Shape::Sphere(Sphere::new(v(x0 + 0.07, TILE + 0.037, 0.06), 0.037)),
        stuff::glaze([0.75, 0.28, 0.02], 0.3, 41)?,
    );
    let eye = v(TILE_EYE[0], TILE_EYE[1], TILE_EYE[2]);
    let dir = (v(TILE_AT[0], TILE_AT[1], TILE_AT[2]) - eye).normalized();
    // Polarizing filter 3 cm in front of the lens.
    let filter = across(eye + dir * 0.03, dir, 0.03);
    let axis = filter_axis(dir, cx.get("filter"));
    Ok(vec![
        tile.with(black)?,
        cup.round(stuff::glaze([0.9, 0.9, 0.88], 0.04, 42)?)?,
        orange,
        filter.with(sheet_of(SheetKind::Polarizer(axis)))?,
    ]
    .into())
}

/// Mirror tile on the table: its silver face.
const MIRROR: f64 = 0.004;

/// Path difference of the quarter-wave foil of a circular polarizer, m (λ/4 at 550 nm; stretched
/// foil of cheap filters and 3D glasses, unverified).
const QUARTER: f64 = 137.5e-9;

/// Filter ring at `(x, z)` on the mirror, with a polarizer and a quarter-wave foil whose fast axis is
/// at 45° to it; `polarizer_up`: the polarizer faces up, the way that makes the mirror black.
///
/// Terms: PH-08-036, PH-08-037
fn circular_filter(
    (x, z): (f64, f64),
    turn: f64,
    path: f64,
    polarizer_up: bool,
) -> Result<Vec<Primitive>, String> {
    let (r, ring, high) = (0.0255, 0.0285, 0.006);
    let disc = |y: f64| {
        Surf::grid(64, 1, true, move |a, b| {
            let (s, c) = (2.0 * PI * a).sin_cos();
            v(x + r * b * c, y, z - r * b * s)
        })
    };
    let pol = SheetKind::Polarizer(v(turn.cos(), 0.0, turn.sin()));
    let wave = SheetKind::Retarder(
        ScalarField::Uniform(path),
        v((turn + 0.25 * PI).cos(), 0.0, (turn + 0.25 * PI).sin()),
    );
    let (upper, lower) = if polarizer_up {
        (pol, wave)
    } else {
        (wave, pol)
    };
    let y0 = MIRROR + 0.0015;
    // Black anodised ring with its thread.
    let mut frame = Surf::lathe(
        &[
            (r - 0.0005, MIRROR + 1e-4),
            (ring, MIRROR + 1e-4),
            (ring, MIRROR + high),
            (r + 0.001, MIRROR + high),
            (r + 0.001, MIRROR + 0.0025),
            (r - 0.0005, MIRROR + 0.0025),
        ],
        96,
    );
    frame.map(|p| p + v(x, 0.0, z));
    Ok(vec![
        disc(y0 + 4e-4).with(sheet_of(upper))?,
        disc(y0).with(sheet_of(lower))?,
        frame.round(matte([0.025; 3]))?,
    ])
}

fn circular(cx: &Cx) -> Result<Parts, String> {
    let path = QUARTER * cx.get("retardance") / 0.25;
    let turn = cx.get("turn").to_radians();
    let mut p = circular_filter((-0.045, 0.02), turn, path, true)?;
    p.extend(circular_filter((0.05, -0.025), turn + 0.7, path, false)?);
    // Mirror tile of 30 cm: silver behind 4 mm of glass, seen as the silver face; dark green edge.
    let tile = Surf::block(v(-0.15, 0.0, -0.15), v(0.15, MIRROR - 1e-4, 0.15), 0.0008);
    p.push(tile.with(matte([0.05, 0.08, 0.07]))?);
    let face = Surf::grid(1, 1, false, |a, b| {
        v(-0.149 + 0.298 * a, MIRROR, 0.149 - 0.298 * b)
    });
    p.push(face.with(metal("Ag", 0.0)?)?);
    Ok(p.into())
}

pub(super) const BREWSTER: Phenomenon = Phenomenon {
    id: "brewster",
    label: "偏光フィルターで消える水面の反射",
    group: Group::Light,
    terms: &["PH-08-079"],
    about: "部屋の机の黒いガラス板（光を吸うクラウンガラス）を、ブリュースター角（約 57°）から偏光\
            フィルター越しに撮る。その角度で板が返す光は s 偏光だけなので、フィルターの軸を絵の縦に向けると\
            窓と湯のみとオレンジの映り込みが消え、板は黒くなる。filter を 90° にすると映り込みが戻る。反射の\
            強さは光の計算（偏光を追う経路追跡、フレネルの式）がそのまま出す。フィルターは理想の直線偏光子で\
            レンズの 3 cm 前にあり、カメラを動かすとずれる",
    inputs: &[input(
        "filter",
        "フィルターの軸（絵の縦から）",
        "°",
        0.0,
        0.0,
        90.0,
    )],
    duration: None,
    view: View::new(TILE_EYE, TILE_AT, 30.0, Light::Day(28.0, 190.0)),
    build: brewster,
};

pub(super) const CIRCULAR: Phenomenon = Phenomenon {
    id: "circular_polarizer",
    label: "鏡を黒くする円偏光フィルター",
    group: Group::Light,
    terms: &["PH-08-036", "PH-08-037"],
    about: "鏡の上に円偏光フィルターを二枚置く。偏光子を上にした左の一枚では、通った光が 1/4 波長板で\
            円偏光になり、鏡で回る向きが逆になって戻り、波長板で偏光子と直交する直線偏光になって止められる\
            ので、鏡が黒く見える。550 nm から離れた青と赤は楕円偏光で戻って少し漏れ、紫がかった黒になる。\
            裏返した右の一枚は普通の灰色のフィルターに見える。波長板の位相差 137.5 nm は安価なフィルムの\
            見積もり（unverified）。偏光子と波長板は理想の薄板",
    inputs: &[
        input(
            "retardance",
            "波長板の位相差（550 nm の波長に対して）",
            "波長",
            0.25,
            0.0,
            0.5,
        ),
        input("turn", "フィルターの向き", "°", 20.0, 0.0, 180.0),
    ],
    duration: None,
    view: View::new(
        [0.03, 0.27, -0.19],
        [0.0, 0.004, 0.01],
        34.0,
        Light::Day(28.0, 190.0),
    ),
    build: circular,
};

#[cfg(test)]
mod tests {
    use super::*;
    use echo_light::polarization::mueller::Mueller;
    use echo_optmat::fresnel::{ComplexIor, amplitudes, brewster_angle};

    /// The camera sees the middle of the water at Brewster's angle, where `r_p` vanishes.
    #[test]
    fn the_camera_looks_at_the_angle_of_brewster() {
        let n = crate::library::clear("N-BK7")
            .unwrap()
            .refractive_index(echo_core::units::Length::new(550e-9))
            .unwrap();
        let theta = brewster_angle(1.0, n);
        let (eye, at) = (TILE_EYE, TILE_AT);
        let d = [eye[0] - at[0], eye[1] - at[1], eye[2] - at[2]];
        let incidence = (d[0].hypot(d[2])).atan2(d[1]);
        assert!(
            (incidence - theta).abs() < 0.3f64.to_radians(),
            "{incidence} {theta}"
        );
        let a = amplitudes(ComplexIor::real(1.0), ComplexIor::real(n), incidence);
        assert!(a.r_p.norm_sqr() < 1e-5 && a.r_s.norm_sqr() > 0.13);
        // Filter across: a share of `R_p / (R_p + R_s)` of the reflection is left.
        assert!(a.r_p.norm_sqr() / (a.r_p.norm_sqr() + a.r_s.norm_sqr()) < 2e-4);
    }

    /// Polarizer, foil, mirror, foil, polarizer: the light that comes back is `½ cos² δ` of what fell
    /// on it, `δ = 2π Γ / λ`, nothing at the wavelength of the quarter wave.
    #[test]
    fn a_circular_polarizer_on_a_mirror_lets_back_cos_squared() {
        for nm in [450.0, 550.0, 650.0] {
            let delta = 2.0 * PI * QUARTER / (nm * 1e-9);
            // The mirror turns the frame over: the foil's axis is seen at −45° on the way back, and
            // a mirror at normal incidence is `diag(1, 1, −1, −1)`.
            let mirror = Mueller::from_rows([
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [0.0, 0.0, 0.0, -1.0],
            ]);
            let chain = Mueller::ideal_linear_polarizer(0.0)
                .then(&Mueller::linear_retarder(delta, 0.25 * PI))
                .then(&mirror)
                .then(&Mueller::linear_retarder(delta, -0.25 * PI))
                .then(&Mueller::ideal_linear_polarizer(0.0));
            let back = chain.apply_components(&[1.0, 0.0, 0.0, 0.0])[0];
            let expect = 0.5 * delta.cos().powi(2);
            assert!((back - expect).abs() < 1e-9, "{nm}: {back} {expect}");
        }
        assert!((2.0 * PI * QUARTER / 550e-9 - 0.5 * PI).abs() < 1e-12);
    }
}
