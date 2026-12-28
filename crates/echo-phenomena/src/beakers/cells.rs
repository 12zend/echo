//! A fuel cell that drinks two gases, and capacitors that keep their charge in a layer as thin as a molecule.

use std::f64::consts::PI;

use echo_chem::electrochemistry::{
    double_layer, faraday, fuel_cell::FuelCell, kinetics::ButlerVolmer, nernst,
    self_discharge::SelfDischarge,
};
use echo_core::units::Quantity;

use super::kit::{
    BACKDROP, Bench, CLOUDY, TOP, Vessel, bench, bottles, curve, face, join, moved, put, text,
    water,
};
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, v};
use crate::stuff;
use crate::surfaces::{matte, metal};
use crate::{Cx, Group, Parts, Phenomenon, input, rgb};

/// Room temperature, K, and pressure, Pa.
const ROOM: (f64, f64) = (298.15, 101_325.0);
/// Area of the cell, m².
const AREA: f64 = 1.6e-3;

/// Voltage of the cell at rest and with the current `amps`.
///
/// Exchange currents (10 and 10⁻³ A/m²) and the resistance (5·10⁻⁵ Ω m²) are representative of a small cell of
/// a class at room temperature (unverified).
///
/// Terms: PH-24-002, PH-24-008
pub(super) fn volts(amps: f64) -> Result<(f64, f64), String> {
    let t = Quantity::new(ROOM.0);
    // −237.13 kJ per mole of liquid water (CODATA).
    let rest = nernst::h2_o2_reversible_voltage(
        Quantity::new(-237.13e3),
        t,
        Quantity::new(ROOM.1),
        Quantity::new(ROOM.1),
    )
    .map_err(text)?;
    let side = |i0: f64| ButlerVolmer::new(Quantity::new(i0), 0.5, 0.5, 2, t).map_err(text);
    let cell = FuelCell::new(
        rest,
        side(10.0)?,
        side(1.0e-3)?,
        Quantity::new(5.0e-5),
        Quantity::new(5.0e3),
    )
    .map_err(text)?;
    Ok((
        rest.value(),
        cell.voltage(Quantity::new(amps / AREA))
            .map_err(text)?
            .value(),
    ))
}

/// Volumes (m³) of hydrogen and oxygen that `amps` use in `seconds`.
///
/// Terms: PH-24-008
pub(super) fn drunk(amps: f64, seconds: f64) -> Result<(f64, f64), String> {
    let gas = |z: u32| -> Result<f64, String> {
        let n = faraday::moles_from_charge(Quantity::new(amps * seconds), z, Quantity::new(1.0))
            .map_err(text)?;
        Ok(
            faraday::ideal_gas_volume(n, Quantity::new(ROOM.0), Quantity::new(ROOM.1))
                .map_err(text)?
                .value(),
        )
    };
    Ok((gas(2)?, gas(4)?))
}

/// Pointer meter that shows `share` of its scale of twelve lines.
fn meter(share: f64) -> Result<Parts, String> {
    let mut out = Parts::default();
    let tip = -0.30;
    let shift = v(0.0, 0.0445, 0.0);
    let lay = |mut s: Surf| {
        s.map(|p| p + shift);
        put(s, 0.0, tip, v(0.0, 0.004, 0.0))
    };
    let (w, h) = (0.046, 0.040);
    let case = Surf::block(v(-w, -h, -0.030), v(w, h, 0.0), 0.004);
    out.primitives
        .push(lay(case).with(stuff::glaze([0.025, 0.026, 0.028], 0.22, 1301)?)?);
    let plate = Surf::block(v(-0.041, -0.018, -0.001), v(0.041, 0.035, 0.0006), 0.0003);
    out.primitives
        .push(lay(plate).with(stuff::leaf_of_paper([0.84, 0.83, 0.78], 1302)?)?);
    let axis = v(0.0, -0.014, 0.0009);
    let ray = |t: f64, r0: f64, r1: f64, wide: f64| {
        let a = 0.25 * PI + 0.5 * PI * (1.0 - t);
        let d = v(a.cos(), a.sin(), 0.0);
        let n = v(-a.sin(), a.cos(), 0.0) * (0.5 * wide);
        Surf::grid(1, 1, false, |p, q| {
            axis + d * (r0 + (r1 - r0) * q) + n * (1.0 - 2.0 * p)
        })
    };
    let mut lines = Surf::default();
    for k in 0..=60u32 {
        let long = if k % 5 == 0 { 0.0052 } else { 0.0028 };
        lines.add(ray(
            f64::from(k) / 60.0,
            0.0400,
            0.0400 + long,
            if k % 5 == 0 { 0.0005 } else { 0.00028 },
        ));
    }
    for k in 0..60u32 {
        let t = f64::from(k) / 60.0;
        let at = |t: f64, r: f64| {
            let a = 0.25 * PI + 0.5 * PI * (1.0 - t);
            axis + v(a.cos(), a.sin(), 0.0) * r
        };
        lines.add(Surf::grid(1, 1, false, |p, q| {
            at(t + (1.0 - p) / 60.0, 0.0397 + 0.0004 * q)
        }));
    }
    let front = |mut s: Surf| {
        // All of these face the reader.
        let flips: Vec<bool> =
            s.t.iter()
                .map(|t| {
                    let [a, b, c] = t.map(|i| s.v[i as usize]);
                    (b - a).cross(c - a).z < 0.0
                })
                .collect();
        for (t, f) in s.t.iter_mut().zip(flips) {
            if f {
                t.swap(1, 2);
            }
        }
        s
    };
    out.primitives
        .push(lay(front(lines)).with(matte([0.02, 0.02, 0.02]))?);
    let mut needle = front(ray(share.clamp(-0.02, 1.02), 0.0, 0.0425, 0.0007));
    needle.map(|p| p + v(0.0, 0.0, 0.0022));
    out.primitives
        .push(lay(needle).with(matte([0.35, 0.02, 0.015]))?);
    // Black lower part with the pivot, and the two posts.
    let lower = Surf::block(v(-0.041, -0.036, -0.001), v(0.041, -0.010, 0.0042), 0.001);
    out.primitives
        .push(lay(lower).with(stuff::glaze([0.03, 0.03, 0.032], 0.3, 1303)?)?);
    for (x, c) in [(-0.026, [0.42, 0.02, 0.015]), (0.026, [0.02, 0.02, 0.022])] {
        let post = Surf::tube(&[v(x, -0.025, 0.003), v(x, -0.025, 0.012)], 24, |_| 0.0055);
        let mut post = post;
        post.add(super::kit::ball(
            v(x, -0.025, 0.012),
            v(0.0055, 0.0055, 0.0012),
            16,
        ));
        out.primitives
            .push(lay(post).with(stuff::glaze(c, 0.25, 1304)?)?);
    }
    // Clear cover.
    let pane = Surf::block(
        v(-0.0415, -0.0095, 0.0040),
        v(0.0415, 0.0365, 0.0052),
        0.0003,
    );
    out.primitives.push(lay(pane).with(face(1.49, 1.0))?);
    Ok(out)
}

/// Lead with a soft skin.
fn lead(
    points: &[V],
    colour: [f64; 3],
    seed: u32,
) -> Result<echo_light::integrator::Primitive, String> {
    let mut path = curve(points, 16);
    // It lies on the bench and does not go through it.
    path.iter_mut().for_each(|p| p.y = p.y.max(0.0015));
    Surf::tube(&path, 14, |_| 0.0014).round(stuff::glaze(colour, 0.35, seed)?)
}

const RED: [f64; 3] = [0.45, 0.02, 0.015];
const BLACK: [f64; 3] = [0.018, 0.018, 0.020];

fn fuel_cell(cx: &Cx) -> Result<Parts, String> {
    let amps = cx.get("current");
    let start = (24e-6, 24e-6);
    let mut out = Parts::default();
    let used = drunk(amps, cx.time)?;
    let glass = |high: f64| {
        let r = 0.0125;
        let mut p = vec![(0.0, 0.0, 0.0), (r, 0.0, 0.001), (r, high - r, 0.0)];
        p.extend((1..=14).map(|i| {
            let t = 0.5 * PI * f64::from(i) / 14.0;
            ((r * t.cos()).max(0.0), high - r + r * t.sin(), 0.0)
        }));
        if let Some(l) = p.last_mut() {
            l.0 = 0.0;
        }
        Vessel::new(&p, 0.0013)
    };
    let base = 0.026;
    let mut running = true;
    for (x, (have, take)) in [(-0.046, (start.0, used.0)), (0.046, (start.1, used.1))] {
        let tube = glass(0.105);
        let gas = have - take;
        running &= gas > 0.0;
        let all = tube.holds(0.105);
        let level = tube.level(all - gas.max(0.3e-6));
        let mut one = Parts::from(tube.filled(&[water(level)])?);
        one.primitives.push(tube.scale(0.034, 0.090, 26, 0.0)?);
        join(&mut out, moved(one, v(x, base, 0.0), 0.0)?);
        // Collar.
        let mut collar = Surf::lathe(
            &[
                (0.0142, base - 0.004),
                (0.0185, base - 0.004),
                (0.0185, base + 0.008),
                (0.0175, base + 0.009),
                (0.0142, base + 0.009),
            ],
            60,
        );
        collar.map(|p| p + v(x, 0.0, 0.0));
        out.primitives
            .push(collar.with(stuff::glaze([0.03, 0.03, 0.033], 0.25, 1311)?)?);
    }
    let body = Surf::block(
        v(-0.078, 0.004, -0.032),
        v(0.078, base - 0.002, 0.032),
        0.003,
    );
    out.primitives
        .push(body.with(stuff::glaze([0.045, 0.10, 0.19], 0.18, 1312)?)?);
    let mut feet = Surf::default();
    for (a, b) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
        feet.add(put(
            Surf::lathe(
                &[(0.0, 0.0), (0.006, 0.0), (0.006, 0.005), (0.0, 0.005)],
                24,
            ),
            0.0,
            0.0,
            v(0.068 * a, 0.0, 0.024 * b),
        ));
    }
    out.primitives
        .push(feet.with(stuff::glaze(BLACK, 0.5, 1313)?)?);
    // The cell between the two gases: clear end plates with screws, steel nets, and the black layer on its skin.
    let y0 = base - 0.002;
    let slab = |x0: f64, x1: f64, h: f64, d: f64, cut: f64| {
        Surf::block(v(x0, y0, -d), v(x1, y0 + h, d), cut)
    };
    let mut plates = slab(-0.0190, -0.0085, 0.056, 0.026, 0.001);
    plates.add(slab(0.0085, 0.0190, 0.056, 0.026, 0.001));
    out.primitives.push(plates.with(face(1.49, 1.0))?);
    let mut nets = slab(-0.0082, -0.0034, 0.050, 0.023, 0.0004);
    nets.add(slab(0.0034, 0.0082, 0.050, 0.023, 0.0004));
    out.primitives.push(nets.with(metal("Cr", 0.35)?)?);
    out.primitives.push(
        slab(-0.0031, 0.0031, 0.056, 0.026, 0.0004).with(stuff::glaze(
            [0.014, 0.014, 0.015],
            0.55,
            1314,
        )?)?,
    );
    let mut bolts = Surf::default();
    for (y, z) in [
        (0.006, -0.021),
        (0.006, 0.021),
        (0.050, -0.021),
        (0.050, 0.021),
    ] {
        bolts.add(Surf::tube(
            &[v(-0.0225, y0 + y, z), v(0.0225, y0 + y, z)],
            16,
            |_| 0.0014,
        ));
        for s in [-1.0, 1.0] {
            bolts.add(Surf::tube(
                &[v(0.0192 * s, y0 + y, z), v(0.0222 * s, y0 + y, z)],
                6,
                |_| 0.0030,
            ));
        }
    }
    out.primitives.push(bolts.with(metal("Cr", 0.2)?)?);
    // Hoses from the tubes to the cell.
    for s in [-1.0, 1.0] {
        let hose = curve(
            &[
                v(0.034 * s, base + 0.013, 0.006),
                v(0.028 * s, base + 0.016, 0.010),
                v(0.020 * s, base + 0.018, 0.008),
            ],
            10,
        );
        out.primitives
            .push(Surf::tube(&hose, 18, |_| 0.0026).round(stuff::glaze(
                [0.62, 0.62, 0.58],
                0.15,
                1315,
            )?)?);
    }
    let (_, shown) = if running { volts(amps)? } else { (0.0, 0.0) };
    // Scale of 0 to 1.5 V.
    join(
        &mut out,
        moved(meter(shown / 1.5)?, v(0.145, 0.0, 0.005), -0.25)?,
    );
    out.primitives.push(lead(
        &[
            v(0.0055, y0 + 0.050, 0.0),
            v(0.012, y0 + 0.085, 0.010),
            v(0.055, 0.060, 0.050),
            v(0.090, 0.0016, 0.068),
            v(0.108, 0.006, 0.050),
            v(0.116, 0.024, 0.036),
        ],
        RED,
        1316,
    )?);
    out.primitives.push(lead(
        &[
            v(-0.0055, y0 + 0.050, 0.0),
            v(-0.008, y0 + 0.080, 0.014),
            v(0.020, 0.050, 0.060),
            v(0.080, 0.0016, 0.090),
            v(0.150, 0.0016, 0.075),
            v(0.168, 0.024, 0.048),
        ],
        BLACK,
        1317,
    )?);
    // Load: a resistor between the two sockets of the cell.
    let clip = v(0.0, y0 + 0.064, -0.012);
    out.primitives.push(
        Surf::tube(
            &curve(
                &[
                    v(-0.0055, y0 + 0.049, -0.012),
                    clip + v(-0.012, 0.0, 0.0),
                    clip,
                    clip + v(0.012, 0.0, 0.0),
                    v(0.0055, y0 + 0.049, -0.012),
                ],
                8,
            ),
            10,
            |_| 0.0005,
        )
        .round(metal("Cr", 0.2)?)?,
    );
    out.primitives.push(
        Surf::tube(
            &[clip + v(-0.0065, 0.0, 0.0), clip + v(0.0065, 0.0, 0.0)],
            20,
            |_| 0.0024,
        )
        .with(stuff::glaze([0.42, 0.33, 0.20], 0.3, 1318)?)?,
    );
    join(&mut out, bottles(&[(-0.14, 0.15, false)])?);
    bench(cx, out, Bench::White)
}

pub(super) const FUEL_CELL: Phenomenon = Phenomenon {
    id: "fuel_cell",
    label: "燃料電池と電圧計",
    group: Group::Electric,
    terms: &["PH-24-002", "PH-24-008"],
    about: "左の筒の水素と右の筒の酸素を、真ん中の電池が使って電気を作る。同じ量から始めても水素は二倍の速さで減り、下から水が上がる。減る量は流れた電気の量から求める。針は 0〜1.5 V の目盛りで、つり合いの 1.23 V より過電圧の分だけ低い。電極の反応の速さと抵抗は代表値（未照合）。装置の形は教材を思わせる決めた形。放電なので泡は出ない",
    inputs: &[input("current", "電流", "A", 0.20, 0.001, 2.0), BACKDROP],
    duration: Some(1200.0),
    view: View::new(
        [0.055, 0.165 + TOP, 0.40],
        [0.050, 0.058 + TOP, 0.0],
        36.0,
        CLOUDY,
    ),
    build: fuel_cell,
};

// ---------------------------------------------------------------- capacitor

/// Capacitance (F) of a can: compact layer on two electrodes of carbon in series. The layer has the permittivity
/// 6 and 0.5 nm (molecules at the wall do not turn), and each electrode 1000 m² that ions reach
/// (representative, unverified).
///
/// Terms: PH-24-010
pub(super) fn farads() -> Result<f64, String> {
    let each = double_layer::helmholtz_capacitance(6.0, Quantity::new(5.0e-10)).map_err(text)?;
    Ok(double_layer::series_capacitance(each, each).value() * 1000.0)
}

/// Voltage after `days` on the shelf from 2.7 V: leaks to 1/e in `leak` days.
///
/// Terms: PH-24-011
pub(super) fn kept(days: f64, leak: f64) -> Result<f64, String> {
    let day = 86_400.0;
    let c = farads()?;
    let m = SelfDischarge::new(
        Quantity::new(leak * day),
        Quantity::new(ROOM.0),
        Quantity::new(0.0),
    )
    .map_err(text)?;
    Ok(m.charge_after(
        Quantity::new(2.7 * c),
        Quantity::new(ROOM.0),
        Quantity::new(days * day),
    )
    .value()
        / c)
}

/// Emissivity, length and radius of the filament of a torch bulb: 0.75 W at 2.5 V makes about 2600 K.
const WIRE: (f64, f64, f64) = (0.30, 0.0080, 1.9e-5);
const LAMP: f64 = 2.5 * 2.5 / 0.75;

/// Temperature (K) of the filament that gives off the power `watts` as light and heat rays.
fn filament(watts: f64) -> f64 {
    (watts / (WIRE.0 * 5.670_374e-8 * 2.0 * PI * WIRE.2 * WIRE.1) + 300f64.powi(4)).powf(0.25)
}

fn supercapacitor(cx: &Cx) -> Result<Parts, String> {
    let c = farads()?;
    let fall = (-cx.time / (LAMP * c)).exp();
    let mut out = Parts::default();
    let planck = cx.planck()?;
    for (i, days) in [0.0, cx.get("days")].into_iter().enumerate() {
        let x = -0.068 + 0.136 * i as f64;
        let mut one = Parts::default();
        // Can with a sleeve and two pins, standing on its closed end.
        let (r, high) = (0.0175, 0.060);
        let can = Surf::lathe(
            &[
                (0.0, 0.0),
                (r - 0.002, 0.0),
                (r, 0.002),
                (r, high - 0.006),
                (r - 0.0008, high - 0.005),
                (r - 0.0006, high - 0.003),
                (r - 0.0014, high - 0.001),
                (r - 0.003, high - 0.0006),
                (r - 0.0034, high - 0.0022),
            ],
            90,
        );
        one.primitives
            .push(can.round(stuff::glaze([0.022, 0.028, 0.055], 0.16, 1321)?)?);
        let stripe = Surf::grid(20, 1, false, |a, b| {
            let t = 0.5 * PI + 0.55 - 0.42 * a;
            let q = r + 5e-5;
            v(q * t.cos(), 0.004 + (high - 0.012) * b, q * t.sin())
        });
        one.primitives
            .push(stripe.round(stuff::glaze([0.50, 0.51, 0.53], 0.25, 1322)?)?);
        let lid = Surf::lathe(
            &[
                (0.0, high - 0.0040),
                (r - 0.0034, high - 0.0022),
                (0.0, high - 0.0020),
            ],
            60,
        );
        one.primitives
            .push(lid.round(stuff::glaze(BLACK, 0.5, 1323)?)?);
        let mut pins = Surf::tube(
            &[v(-0.005, high - 0.004, 0.0), v(-0.005, high + 0.007, 0.0)],
            14,
            |_| 0.0009,
        );
        pins.add(Surf::tube(
            &[v(0.005, high - 0.004, 0.0), v(0.005, high + 0.007, 0.0)],
            14,
            |_| 0.0009,
        ));
        one.primitives.push(pins.round(metal("Cr", 0.15)?)?);
        // Lamp holder with a torch bulb.
        let lamp = v(0.052, 0.0, 0.018);
        one.primitives.push(
            put(
                Surf::lathe(
                    &[
                        (0.0, 0.0),
                        (0.017, 0.0),
                        (0.018, 0.002),
                        (0.017, 0.007),
                        (0.009, 0.009),
                        (0.0085, 0.016),
                        (0.0, 0.016),
                    ],
                    60,
                ),
                0.0,
                0.0,
                lamp,
            )
            .round(stuff::glaze([0.55, 0.53, 0.47], 0.2, 1324)?)?,
        );
        let screw: Vec<(f64, f64)> = std::iter::once((0.0, 0.0150))
            .chain((0..=60).map(|k| {
                (
                    0.0047 + 0.00035 * (f64::from(k) * 0.63).sin(),
                    0.0150 + 0.0085 * f64::from(k) / 60.0,
                )
            }))
            .chain([(0.0, 0.0236)])
            .collect();
        one.primitives
            .push(put(Surf::lathe(&screw, 48), 0.0, 0.0, lamp).round(metal("Cu", 0.25)?)?);
        let ball_at = 0.0310;
        let globe: Vec<(f64, f64)> = std::iter::once((0.0, 0.0237))
            .chain((0..=30).map(|k| {
                let t = -0.92 + (0.5 * PI + 0.92) * f64::from(k) / 30.0;
                ((0.0057 * t.cos()).max(0.0), ball_at + 0.0057 * t.sin())
            }))
            .collect();
        let wall = crate::surfaces::layer(
            |_| 1.52,
            echo_light::integrator::extended::ScalarField::Uniform(4e-4),
        );
        one.primitives.push(
            put(Surf::lathe(&globe, 48), 0.0, 0.0, lamp).with(crate::surfaces::bare(vec![wall]))?,
        );
        let volts = kept(days, cx.get("leak"))? * fall;
        let kelvin = filament(volts * volts / LAMP);
        let light = rgb::sampled(|l| {
            WIRE.0
                * echo_optmat::emission::planck::spectral_radiance(
                    &planck,
                    l,
                    Quantity::new(kelvin),
                )
                .value()
        });
        // Coil: its wire is `WIRE.1` long.
        let turns = 14.0;
        let q = ((WIRE.1 / (2.0 * PI * turns)).powi(2) - (0.0030 / (2.0 * PI * turns)).powi(2))
            .max(0.0)
            .sqrt();
        let coil: Vec<V> = (0..=(14 * 14))
            .map(|k| {
                let s = f64::from(k) / (14.0 * 14.0);
                let (a, b) = (2.0 * PI * turns * s).sin_cos();
                lamp + v(0.0030 * (s - 0.5), ball_at + 0.0010 + q * a, q * b)
            })
            .collect();
        one.primitives.push(
            Surf::tube(&coil, 6, |_| WIRE.2)
                .with(matte([0.25, 0.25, 0.26]).with_emission_spectrum(light))?,
        );
        let mut posts = Surf::default();
        for s in [-1.0, 1.0] {
            posts.add(Surf::tube(
                &[
                    lamp + v(0.0008 * s, 0.0237, 0.0),
                    lamp + v(0.0016 * s, ball_at + 0.0010, 0.0),
                ],
                8,
                |_| 1.1e-4,
            ));
        }
        one.primitives.push(posts.with(metal("Fe", 0.2)?)?);
        for (s, colour) in [(-1.0, BLACK), (1.0, RED)] {
            let pin = v(0.005 * s, high + 0.005, 0.0);
            let foot = lamp + v(0.013 * s, 0.0060, -0.008);
            one.primitives.push(lead(
                &[
                    pin,
                    pin + v(0.003 * s, 0.012, 0.004),
                    v(0.026 + 0.012 * s, 0.046, -0.004 - 0.006 * s),
                    foot + v(-0.003, 0.012, -0.004),
                    foot,
                ],
                colour,
                1326,
            )?);
            one.primitives.push(
                Surf::tube(
                    &[pin + v(0.0, -0.0035, 0.0), pin + v(0.0, 0.0035, 0.0)],
                    14,
                    |_| 0.0021,
                )
                .with(stuff::glaze(colour, 0.35, 1327)?)?,
            );
            one.primitives.push(
                Surf::tube(
                    &[foot + v(0.0, -0.002, 0.0), foot + v(0.0, 0.002, 0.0)],
                    18,
                    |_| 0.0030,
                )
                .with(metal("Cr", 0.2)?)?,
            );
        }
        join(&mut out, moved(one, v(x - 0.018, 0.0, 0.0), 0.0)?);
    }
    bench(cx, out, Bench::Wood)
}

pub(super) const SUPERCAPACITOR: Phenomenon = Phenomenon {
    id: "supercapacitor",
    label: "大きな蓄電器と豆電球",
    group: Group::Electric,
    terms: &["PH-24-010", "PH-24-011"],
    about: "暗い部屋で、電気二重層の蓄電器で豆電球をともす。左は充電したて、右は充電してから棚に置いて自然に減ったもの。缶が小さくても容量が大きいのは、炭の細かい穴の面に分子ほどの薄い層で電気がたまるから。容量、減った電圧、消費する電力、フィラメントの温度と光を順に求める。電球の抵抗は一定とした。炭の面積、層の厚さ、漏れの速さ、電球の寸法は代表値（未照合）",
    inputs: &[
        input("days", "右を置いた日数", "日", 25.0, 0.0, 365.0),
        input("leak", "漏れて 1/e になる日数", "日", 40.0, 1.0, 1000.0),
        BACKDROP,
    ],
    duration: Some(400.0),
    view: View::new(
        [0.02, 0.110 + TOP, 0.30],
        [0.012, 0.032 + TOP, 0.0],
        36.0,
        Light::Dark,
    ),
    build: supercapacitor,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: f64, b: f64, share: f64) {
        assert!((a - b).abs() <= share * b.abs(), "{a} is not {b}");
    }

    /// Terms: PH-24-002, PH-24-008
    #[test]
    fn cell_gives_less_than_at_rest() {
        let (rest, small) = volts(0.01).unwrap();
        // 1.229 V at 25 °C and one atmosphere (CODATA).
        near(rest, 1.229, 1e-3);
        let (_, large) = volts(0.5).unwrap();
        assert!(
            large < small && small < rest && large > 0.3,
            "{large} {small}"
        );
        // One ampere for an hour: 0.456 L of hydrogen at 25 °C, and half as much oxygen.
        let (h, o) = drunk(1.0, 3600.0).unwrap();
        near(h, 0.4564e-3, 1e-3);
        near(h / o, 2.0, 1e-12);
    }

    /// Terms: PH-24-010, PH-24-011
    #[test]
    fn can_holds_tens_of_farads() {
        // 6 · 8.854e-12 / 5e-10 = 0.1062 F/m²; two in series over 1000 m²: 53 F.
        near(farads().unwrap(), 53.12, 1e-3);
        near(kept(40.0, 40.0).unwrap(), 2.7 / 1f64.exp(), 1e-9);
        // By hand: (0.75 / (0.30 · 5.6704e-8 · 9.5504e-7 m²))^¼ = 2606.7 K; tungsten melts at 3695 K.
        near(filament(0.75), 2606.7, 1e-3);
    }
}
