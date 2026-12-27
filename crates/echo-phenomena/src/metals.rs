//! Metals under heat and load, powders, and surfaces in contact.

use std::f64::consts::PI;

use echo_atmos::air::{Obstacle, Place, Source};
use echo_continuum::metallurgy::quench;
use echo_core::units::{Length, Temperature};
use echo_light::integrator::extended::ScalarField;

use crate::air::Setup;
use crate::gallery::{Light, Setting, View};
use crate::shapes::{Surf, noise, v};
use crate::surfaces::{clear, glow, matte, metal};
use crate::{Cx, Group, Parts, Phenomenon, input};

fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

/// Gives the heat and vapour of an entry to the air of the scene, or runs a box of its own.
fn blow(
    cx: &Cx,
    setup: &Setup,
    sources: &[Source],
    obstacles: &[Obstacle],
    mut parts: Parts,
) -> Result<Parts, String> {
    if cx.air.is_some() {
        parts.sources.extend(sources);
        parts.obstacles.extend(obstacles);
        return Ok(parts);
    }
    let mut air = setup.start(cx.params, sources, obstacles)?;
    air.run(setup.time, 20_000).map_err(|e| e.to_string())?;
    let seen = setup.show(&air)?;
    parts.volumes.extend(seen.volumes);
    parts.benders.extend(seen.benders);
    Ok(parts)
}

// ---------------------------------------------------------------------------------------------
// Quenching
// ---------------------------------------------------------------------------------------------

/// Steel: ρ c_p, J m⁻³ K⁻¹, and conductivity, W m⁻¹ K⁻¹ (Incropera & DeWitt, 6th ed., plain carbon
/// steel near 800 K; unverified).
const STEEL_RHO_C: f64 = 7850.0 * 600.0;
const STEEL_K: f64 = 35.0;
/// Latent heat of water at 100 °C, J/kg.
const LATENT: f64 = 2.257e6;

/// Temperatures (K) along a round bar of the radius `r` and length `long`, dipped from its foot to the
/// depth `dip` at the time zero, after `seconds`. Below the water it cools with the coefficient
/// `h_water`, above it by radiation and free convection, and heat runs along the bar.
pub(crate) fn dipped_bar(
    cx: &Cx,
    (r, long, dip): (f64, f64, f64),
    (hot, bath, air): (f64, f64, f64),
    h_water: f64,
    seconds: f64,
) -> Result<Vec<f64>, String> {
    let sigma = cx.si("const.sigma_SB")?;
    // Oxidised steel radiates with ε ≈ 0.8 (unverified).
    let emissivity = 0.8;
    let n = 120usize;
    let dx = long / n as f64;
    let mut t = vec![hot; n + 1];
    // A long cylinder loses heat through its side: V/A = r/2.
    let wet =
        quench::thermal_time_constant(STEEL_RHO_C, h_water, Length::new(0.5 * r)).map_err(text)?;
    let dt = 0.02_f64.min(0.4 * dx * dx * STEEL_RHO_C / STEEL_K);
    let steps = (seconds / dt).ceil() as usize;
    let dt = if steps > 0 {
        seconds / steps as f64
    } else {
        0.0
    };
    for _ in 0..steps {
        let old = t.clone();
        for i in 0..=n {
            let y = i as f64 * dx;
            let (a, b) = (old[i.saturating_sub(1)], old[(i + 1).min(n)]);
            let along = STEEL_K * (a + b - 2.0 * old[i]) / (dx * dx) / STEEL_RHO_C;
            let lost = if y <= dip {
                quench::lumped_cooling_rate(Temperature::new(old[i]), Temperature::new(bath), wet)
                    .map_err(text)?
            } else {
                // Free convection of a hot vertical cylinder, h ≈ 1.3 ΔT^(1/3) (unverified).
                let q = emissivity * sigma * (old[i].powi(4) - air.powi(4))
                    + 1.3 * (old[i] - air).abs().cbrt() * (old[i] - air);
                -q * 2.0 / (r * STEEL_RHO_C)
            };
            t[i] = old[i] + dt * (along + lost);
        }
    }
    Ok(t)
}

fn quench_bucket(cx: &Cx) -> Result<Parts, String> {
    let hot = cx.get("hot") + 273.15;
    let bath = cx
        .param::<Temperature>("continuum.metallurgy.quench_bath_temperature")?
        .value();
    let h = cx.get("h_water") * cx.si("continuum.metallurgy.quench_heat_transfer_scale")?;
    let room = cx.of_air("room", |a| a.celsius)?;
    let (r, long, dip) = (0.011, 0.42, cx.get("dip") * 1e-2);
    let seconds = cx.get("seconds") + cx.time;
    // Pail of water on the floor; the bar hangs in it from the tongs.
    let (pail, deep, level) = (0.15, 0.30, 0.26);
    let foot = level - dip;
    let t = dipped_bar(cx, (r, long, dip), (hot, bath, room + 273.15), h, seconds)?;
    let dx = long / (t.len() - 1) as f64;
    // Steam leaves where the water touches the hot steel near its surface: the heat of the top two
    // centimetres boils water, the rest warms the pail (share unverified).
    let near = 0.02;
    let boil: f64 = t
        .iter()
        .enumerate()
        .filter(|(i, _)| {
            let y = *i as f64 * dx;
            y <= dip && y >= dip - near
        })
        .map(|(_, &k)| h * 2.0 * PI * r * dx * (k - 373.15).max(0.0))
        .sum();
    let dry: f64 = t
        .iter()
        .enumerate()
        .filter(|(i, _)| *i as f64 * dx > dip)
        .map(|(_, &k)| {
            crate::air::exchange(k - 273.15, room, 2.0 * r)
                * 2.0
                * PI
                * r
                * dx
                * (k - 273.15 - room)
        })
        .sum();
    let humidity = cx.of_air("humidity", |a| 100.0 * a.humidity)? / 100.0;
    let sources = [
        Source {
            place: Place::Column {
                foot: [0.0, level, 0.0],
                radius: 2.5 * r,
                height: 0.01,
            },
            heat: 0.3 * boil,
            vapour: boil / LATENT,
            smoke: [0.0; 2],
        },
        Source {
            place: Place::Around(Obstacle::Can([0.0, level, 0.0], [0.0, long - dip, 0.0], r)),
            heat: dry,
            vapour: 0.0,
            smoke: [0.0; 2],
        },
    ];
    let setup = Setup {
        lo: [-0.3, level, -0.3],
        hi: [0.3, level + 0.6, 0.3],
        cells: 40,
        celsius: room,
        humidity,
        nuclei: 5e10,
        time: 1.5,
        start: (cx.count("seed") as u64, 0.05),
        ..Setup::default()
    };
    let field = ScalarField::Axial {
        origin: v(0.0, foot, 0.0),
        axis: v(0.0, 1.0, 0.0),
        step: dx,
        values: t.into(),
    };
    let bar = Surf::tube(&[v(0.0, foot, 0.0), v(0.0, foot + long, 0.0)], 32, |_| r);
    // Scale on steel: black-grey.
    let scale = matte([0.035, 0.033, 0.031]).with_thermal(glow(cx, field)?);
    // Pail: galvanised steel, thin wall, rolled rim.
    let w = 0.0012;
    let profile = [
        (0.0, 0.003),
        (pail * 0.86 - w, 0.003),
        (pail * 0.86, 0.0),
        (pail * 0.86 + w, 0.0),
        (pail + w, deep),
        (pail + 3.0 * w, deep + 0.002),
        (pail + w, deep + 0.004),
        (pail - w, deep),
        (pail * 0.86, 0.003 + w),
        (0.0, 0.003 + w),
    ];
    let mut zinc = Surf::lathe(&profile, 96);
    zinc.map(|p| {
        let bump = 3e-4 * noise(41, p * 30.0, 2);
        p + v(p.x, 0.0, p.z) * (bump / pail)
    });
    let inner = |y: f64| pail * 0.86 + (pail - pail * 0.86) * (y / deep);
    let water = Surf::lathe(
        &[
            (0.0, 0.0035),
            (inner(0.0035) - 2e-4, 0.0035),
            (inner(level) - 2e-4, level),
            (0.0, level),
        ],
        96,
    );
    // Tongs: two steel arms that grip the top of the bar.
    let mut tongs = Surf::default();
    let top = foot + long;
    for s in [-1.0, 1.0] {
        let path = [
            v(s * (r + 0.004), top - 0.03, 0.0),
            v(s * (r + 0.004), top + 0.02, 0.0),
            v(s * 0.004, top + 0.08, 0.0),
            v(s * 0.012, top + 0.30, 0.05),
        ];
        tongs.add(Surf::tube(&path, 10, |_| 0.004));
    }
    // Smithy: the only other light comes through a door, about 150 cd/m² of dull daylight
    // (unverified), so that the glow stands out as it does in a dim workshop.
    let door = Surf::grid(1, 1, false, |a, b| v(-1.6, 2.1 * b, -0.6 + 1.1 * a));
    let dull = crate::rgb::sampled(|l| 0.15 * crate::rgb::d65(l) * 1.62e7 / 100.0);
    let parts = vec![
        door.with(matte([0.8; 3]).with_emission_spectrum(dull))?,
        bar.round(scale)?,
        zinc.round(metal("Al", 0.12)?)?,
        water.round(clear("water")?)?,
        tongs.round(metal("Fe", 0.25)?)?,
    ];
    let obstacles = [Obstacle::Can([0.0, 0.0, 0.0], [0.0, level, 0.0], pail)];
    blow(cx, &setup, &sources, &obstacles, parts.into())
}

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

pub(crate) static ENTRIES: &[Phenomenon] = &[Phenomenon {
    id: "quench_bucket",
    label: "焼入れ（水に入れた赤い鋼）",
    group: Group::Fire,
    terms: &["PH-04-036"],
    about: "赤熱した鋼の棒をバケツの水に入れる。水の中では熱伝達係数で、外では放射と対流で冷え、棒に沿って熱が流れる。水面近くの熱が水を沸かして湯気になる（湯気になる割合は代表値）。膜沸騰の蒸気膜は形にしない",
    inputs: &[
        input("hot", "焼入れ温度", "°C", 850.0, 600.0, 1100.0),
        input(
            "h_water",
            "水の熱伝達係数",
            "W/(m² K)",
            3500.0,
            300.0,
            20000.0,
        ),
        input("dip", "水に入れた深さ", "cm", 14.0, 1.0, 25.0),
        input("seconds", "水に入れてからの時間", "s", 0.0, 0.0, 120.0),
        input("room", "気温", "°C", 15.0, -10.0, 35.0),
        input("humidity", "湿度", "%", 60.0, 5.0, 100.0),
        SEED,
    ],
    duration: Some(12.0),
    view: View::new([0.55, 0.62, 0.95], [0.0, 0.36, 0.0], 36.0, Light::Dark),
    build: quench_bucket,
}];

/// Surroundings of the entries in their sample pictures.
pub(crate) const SETTINGS: &[(&str, Setting)] = &[("quench_bucket", Setting::Ground("concrete"))];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::library;

    fn cx(entry: &str, given: &[(&str, f64)]) -> Cx<'static> {
        let e = crate::find(entry).unwrap();
        let given: Vec<(String, f64)> = given.iter().map(|(k, x)| ((*k).into(), *x)).collect();
        Cx::new(library::params(), e.inputs, &given, 0.0).unwrap()
    }

    /// Deep in the water, far from the dry part, the bar cools like a lumped body:
    /// T = T∞ + (T₀ − T∞) exp(−2 h t / (ρ c r)).
    #[test]
    fn dipped_steel_cools_with_the_lumped_time() {
        let c = cx("quench_bucket", &[]);
        let (r, h, t) = (0.011, 3500.0, 4.0);
        let bar = dipped_bar(&c, (r, 0.42, 0.20), (1123.15, 293.15, 288.15), h, t).unwrap();
        let tau = STEEL_RHO_C * r / (2.0 * h);
        let expect = 293.15 + 830.0 * (-t / tau).exp();
        // Half way down the dipped part, far from the dry part and from the foot.
        let at = bar[(0.10 / 0.42 * 120.0) as usize];
        assert!((at - expect).abs() < 5.0, "{at} {expect}");
        // The dry top stays red hot: radiation alone takes minutes.
        assert!(bar[120] > 1050.0, "{}", bar[120]);
    }
}
#[cfg(test)]
mod dbg {
    #[test]
    fn show() {
        let e = crate::find("quench_bucket").unwrap();
        let p = e.build(crate::library::params(), &[], 2.0).unwrap();
        eprintln!("volumes {} benders {}", p.volumes.len(), p.benders.len());
    }
}
