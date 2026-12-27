//! The jet stream, shown by the ice clouds that it draws out.
//!
//! Terms: PH-09-008

use echo_atmos::global_circulation::{
    beta_parameter, coriolis, stationary_wavenumber, thermal_wind_shear,
};
use echo_core::units::{Dimensionless, Length, Temperature};

use super::orbit::{Column, Globe, fair, lumps, ramp, rough, water};
use super::{SEED, text};
use crate::gallery::{Light, View};
use crate::shapes::v;
use crate::{Cx, Group, Parts, Phenomenon, input};

/// Wind (m/s) in the middle of a jet `deep` metres above ground without wind, where the air cools by `fall`
/// kelvin per metre towards the pole.
///
/// Terms: PH-09-008
fn fastest(cx: &Cx, latitude: f64, fall: f64, deep: f64) -> Result<f64, String> {
    let shear = thermal_wind_shear(
        cx.param("env.planet.surface_gravity")?,
        coriolis(
            cx.param("env.planet.angular_velocity")?,
            Dimensionless::new(latitude),
        ),
        Temperature::new(250.0),
        -fall,
    )
    .map_err(text)?;
    Ok(shear.value() * deep)
}

fn jet_cirrus(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let globe = Globe::new(cx)?;
    let latitude = 42f64.to_radians();
    let most = fastest(cx, latitude, cx.get("contrast") * 1e-6, 9e3)?;
    let beta = beta_parameter(
        cx.param("env.planet.angular_velocity")?,
        Length::new(globe.radius),
        Dimensionless::new(latitude),
    )
    .map_err(text)?;
    // The wave that stands still in this wind bends the jet; it swings by some 900 km (typical).
    let (k, _) = stationary_wavenumber(beta, most.max(0.1)).map_err(text)?;
    let k = k * 1e3;
    // Half width of the jet, km (typical; unverified).
    let wide = 260.0;
    let age = cx.get("age") * 3600.0;
    let sky = |e: f64, s: f64| -> [Column; 3] {
        let (x, z) = (e / 1e3, s / 1e3);
        let axis = |x: f64| 450.0 * ((k * (x + 300.0)).cos() - 1.0);
        // Distance to the warm side of the axis, km.
        let y = z - axis(x) + 100.0;
        let wind = most / (y / wide).cosh().powi(2);
        // The pattern was even when the clouds formed; since then each strip has gone its own way.
        let from = x - wind * (age + cx.time) / 1e3;
        let at = |l: f64| v(from / l, 0.0, y / l);
        let big = rough(seed + 1, at(310.0), 4, 0.55);
        let mid = rough(seed + 2, at(95.0), 6, 0.62);
        let fine = rough(seed + 3, at(24.0), 5, 0.66);
        // Air rises on the warm side and sinks beyond the axis: the edge there is sharp.
        let side = ramp(-35.0, 25.0, y + 22.0 * mid) * (1.0 - ramp(170.0, 430.0, y + 110.0 * big));
        let ice = side
            * ramp(
                -0.45,
                0.75,
                0.55 * mid + 0.45 * fine + 0.5 * big + 0.25 * side,
            );
        let rag = 220.0 * rough(seed + 5, v(x / 400.0, 0.0, z / 400.0), 5, 0.6);
        let edge = (1.0
            - ramp(1000.0, 1270.0, x.abs() + rag).max(ramp(700.0, 950.0, z.abs() + rag)))
            * (1.0 - ramp(1240.0, 1290.0, x.abs()).max(ramp(910.0, 960.0, z.abs())));
        let deck = ramp(
            0.02,
            0.5,
            rough(seed + 6, v(x / 480.0, 0.0, z / 480.0), 4, 0.55),
        ) * (0.3 + 0.7 * lumps(seed + 7, x / 18.0, z / 18.0));
        let heap = fair(seed + 8, x, z, -0.05);
        [
            Column {
                base: 9.0e3,
                top: 10.4e3,
                depth: 3.2 * ice * edge,
            },
            Column {
                base: 700.0,
                top: 1300.0,
                depth: 7.0 * deck * edge,
            },
            Column {
                base: 700.0,
                top: 1400.0 + 1500.0 * heap,
                depth: 9.0 * heap * edge,
            },
        ]
    };
    let half = [1300e3, 970e3];
    let mut volumes = globe.air(cx, super::air_of_a_view(&globe, 2600e3), 0.06)?;
    volumes.push(globe.clouds((half.map(|a| -a), half), 11.5e3, [620, 78, 480], sky)?);
    Ok(Parts {
        primitives: vec![globe.sea(8.0, water(0.2, 0.0))?],
        volumes,
        ..Parts::default()
    })
}

pub(super) const JET_CIRRUS: Phenomenon = Phenomenon {
    id: "jet_cirrus",
    label: "ジェット気流に沿う巻雲",
    group: Group::Air,
    terms: &["PH-09-008"],
    about: "高さ 1500 km から見た、ジェット気流に引き伸ばされた氷の雲の帯。風の強さは南北の温度の差から（温度風）、曲がりの長さは止まって見えるロスビー波の長さから求める。雲の模様は、帯の中の風の速さの差だけで筋になる。暖かい側に雲ができ、寒い側の縁が鋭いことと、帯の幅は代表値で、元のむらは乱数",
    inputs: &[
        input("contrast", "南北の温度の差", "K/1000 km", 12.0, 2.0, 25.0),
        input("age", "雲ができてからの時間", "時間", 9.0, 0.0, 24.0),
        SEED,
    ],
    duration: Some(21_600.0),
    view: View::new(
        [-150e3, 1450e3, 1050e3],
        [0.0, 0.0, 60e3],
        44.0,
        Light::Space(35.0, 200.0),
    ),
    build: jet_cirrus,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// 12 K over 1000 km at 42° gives `g ΔT/(f T) H` = 43 m/s at 9 km.
    #[test]
    fn wind_of_the_jet() {
        let cx = Cx::new(crate::library::params(), JET_CIRRUS.inputs, &[], 0.0).unwrap();
        let f = 2.0 * 7.292e-5 * 42f64.to_radians().sin();
        let want = 9.807 * 12e-6 / (f * 250.0) * 9e3;
        let got = fastest(&cx, 42f64.to_radians(), 12e-6, 9e3).unwrap();
        assert!((got / want - 1.0).abs() < 2e-3, "{got} {want}");
    }
}
