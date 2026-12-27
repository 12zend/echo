//! Drop of fuel that burns without weight.
//!
//! Terms: PH-12-019

use std::f64::consts::PI;

use super::flame::{GLIMMER, evening, heat, show};
use crate::shapes::{Surf, V, v};
use crate::stuff::glaze;
use crate::surfaces::{clear, glow, matte, metal};
use crate::{Cx, Parts};
use echo_light::geometry::{Shape, Sphere};
use echo_light::integrator::Primitive;
use echo_light::integrator::extended::ScalarField;

/// n-Heptane: density of the liquid (kg/m³), heat of burning (J/kg), mixture of the sheet in air.
const LIQUID: f64 = 684.0;
const HEAT: f64 = 44.6e6;
const SHEET: f64 = 0.062;
/// Transfer number of heptane in air (Turns; unverified).
const TRANSFER: f64 = 5.8;
/// Mean density of the gas around the drop, kg/m³: hot near it and cold outside, about 700 K.
const GAS: f64 = 0.50;

/// Width of the shining mixtures against that of the sheet.
const THIN: f64 = 0.16;

/// Fuel in the gas around a drop, from the ignition to the time `t`.
struct Cloud {
    /// Distance of the first cell and the size of the cells, m.
    first: f64,
    step: f64,
    mixture: Vec<f64>,
    /// Radius of the drop, m, and the fuel that leaves it, kg/s.
    drop: f64,
    supply: f64,
}

/// The square of the diameter falls at `rate` (m²/s). The vapour spreads by flow and diffusion through
/// round shells:
/// `ρ ∂Z/∂t + ṁ/(4π r²) ∂Z/∂r = 1/r² ∂/∂r (r² ρD ∂Z/∂r)`.
fn cloud(diameter: f64, rate: f64, t: f64) -> Cloud {
    let mass = |t: f64| (diameter * diameter - rate * t).max(0.0).sqrt();
    // ṁ = π/4 ρ_l K d, and also 2π d ρD ln(1 + B).
    let spread = rate * LIQUID / (8.0 * TRANSFER.ln_1p());
    let (n, first, step) = (600usize, 2.5e-4, 1.5e-4);
    let mut z = vec![0.0f64; n];
    let steps = (t / 2e-3).ceil().max(1.0) as usize;
    let dt = t / steps as f64;
    let face = |i: usize| first + step * i as f64;
    for k in 0..steps {
        let m = 0.25 * PI * LIQUID * rate * mass(dt * (k as f64 + 0.5));
        // Implicit step, solved from the inside out and back.
        let (mut c, mut d) = (vec![0.0; n], vec![0.0; n]);
        for i in 0..n {
            let (a, b) = (face(i), face(i + 1));
            let hold = 4.0 / 3.0 * PI * (b.powi(3) - a.powi(3)) * GAS / dt;
            let inner = 4.0 * PI * a * a * spread / step;
            let outer = 4.0 * PI * b * b * spread / step;
            // Fresh vapour enters the first cell; no fuel far away.
            let (low, gain) = if i == 0 { (0.0, m) } else { (m + inner, 0.0) };
            let diag = hold + m + outer + if i == 0 { 0.0 } else { inner };
            let (pc, pd) = if i == 0 {
                (0.0, 0.0)
            } else {
                (c[i - 1], d[i - 1])
            };
            // Flux through a face: m Z(left) − outer (Z(right) − Z(left)).
            let w = diag - low * pc;
            c[i] = outer / w;
            d[i] = (hold * z[i] + gain + low * pd) / w;
        }
        for i in (0..n).rev() {
            z[i] = d[i] + if i + 1 < n { c[i] * z[i + 1] } else { 0.0 };
        }
    }
    Cloud {
        first,
        step,
        mixture: z,
        drop: 0.5 * mass(t),
        supply: 0.25 * PI * LIQUID * rate * mass(t),
    }
}

impl Cloud {
    fn at(&self, r: f64) -> f64 {
        let s = ((r - self.first) / self.step - 0.5).max(0.0);
        let i = s as usize;
        if i + 1 >= self.mixture.len() {
            return 0.0;
        }
        let w = s - i as f64;
        (1.0 - w) * self.mixture[i] + w * self.mixture[i + 1]
    }

    /// Radius of the sheet, m.
    fn flame(&self) -> f64 {
        (0..self.mixture.len() * 10)
            .map(|i| self.first + 0.1 * self.step * i as f64)
            .take_while(|&r| self.at(r) > SHEET)
            .last()
            .unwrap_or(0.0)
    }
}

pub(super) fn build(cx: &Cx) -> Result<Parts, String> {
    let c = cloud(
        cx.get("diameter") * 1e-3,
        cx.get("rate") * 1e-6,
        cx.time + 0.05,
    );
    let peak = cx.get("temperature");
    let centre = v(0.0, 0.05, 0.0);
    let flame = c.flame();
    let kelvin = |r: f64| heat(c.at(r), SHEET, 371.0, peak);
    let mut primitives = Vec::new();
    // Thread of silicon carbide, 80 µm thin, that keeps the drop in place. It is as hot as the gas, less
    // what it radiates: Nu = 0.4 for a thin thread in calm gas (unverified).
    let thread = 4.0e-5;
    let sigma = cx.si("const.sigma_SB")?;
    let warm = |r: f64| {
        let gas = kelvin(r);
        let film = 0.4 * 0.08 / (2.0 * thread);
        let (mut lo, mut hi) = (300.0, gas.max(300.0));
        for _ in 0..40 {
            let t = 0.5 * (lo + hi);
            if film * (gas - t) > 0.9 * sigma * (t.powi(4) - 300f64.powi(4)) {
                lo = t;
            } else {
                hi = t;
            }
        }
        lo
    };
    let half = 0.09;
    let n = 600;
    let values: Vec<f64> = (0..=n)
        .map(|i| warm((f64::from(i) / f64::from(n) * 2.0 - 1.0).abs() * half))
        .collect();
    let field = ScalarField::Axial {
        origin: centre - v(half, 0.0, 0.0),
        axis: v(1.0, 0.0, 0.0),
        step: 2.0 * half / f64::from(n),
        values: values.into(),
    };
    let line: Vec<V> = (0..=60)
        .map(|i| centre + v((f64::from(i) / 30.0 - 1.0) * half, 0.0, 0.0))
        .collect();
    primitives.push(
        Surf::tube(&line, 8, |_| thread).with(matte([0.1; 3]).with_thermal(glow(cx, field)?))?,
    );
    if c.drop > 0.0 {
        // The index of heptane (1.39) is near that of water.
        primitives.push(Primitive::new(
            Shape::Sphere(Sphere::new(centre, c.drop)),
            clear("water")?,
        ));
    }
    // The two needles that set the drop down and the hot wires that lit it, drawn back.
    let mut tools = Surf::default();
    for s in [-1.0, 1.0] {
        tools.add(Surf::tube(
            &[
                centre + v(0.012 * s, -0.030, 0.010 * s),
                centre + v(0.020 * s, -0.060, 0.016 * s),
            ],
            12,
            |_| 4.0e-4,
        ));
        let coil: Vec<V> = (0..=160)
            .map(|i| {
                let a = f64::from(i) / 160.0;
                let (sin, cos) = (2.0 * PI * 8.0 * a).sin_cos();
                centre
                    + v(
                        s * 0.042 + 0.0012 * cos,
                        0.006 * (a - 0.5),
                        0.0012 * sin - 0.012,
                    )
            })
            .collect();
        tools.add(Surf::tube(&coil, 6, |_| 1.3e-4));
        for e in [-0.5, 0.5] {
            tools.add(Surf::tube(
                &[
                    centre + v(s * 0.0432, 0.006 * e, -0.012),
                    centre + v(s * 0.085, 0.012 * e, -0.012),
                ],
                8,
                |_| 4.0e-4,
            ));
        }
        // Posts of the thread.
        let p = centre + v(half * s, 0.0, 0.0);
        tools.add(Surf::tube(
            &[p - v(0.0, 0.05, 0.0), p + v(0.0, 0.01, 0.0)],
            16,
            |_| 0.002,
        ));
    }
    primitives.push(tools.with(metal("Fe", 0.3)?)?);
    // The dark wall of the chamber with the ring of a window, in weak light from the cabin.
    let wall = [
        (0.0, -0.004),
        (0.060, -0.004),
        (0.061, 0.0),
        (0.061, 0.005),
        (0.063, 0.006),
        (0.080, 0.006),
        (0.081, 0.005),
        (0.081, 0.0),
        (0.40, 0.0),
    ];
    let mut wall = Surf::lathe(&wall, 128);
    wall.map(|p| centre + v(p.x, -p.z, p.y - 0.12));
    primitives.push(wall.with(glaze([0.035, 0.035, 0.038], 0.45, 97)?)?);
    primitives.push(evening(cx, 15.0)?);
    let mut volumes = Vec::new();
    if c.supply > 0.0 && flame > 0.0 {
        // All the vapour burns in the sheet.
        let power = c.supply * HEAT;
        let slope = (c.at(flame - 3e-4) - c.at(flame + 3e-4)).max(1e-9) / 6e-4;
        // The light comes from mixtures within some percent of that of the sheet (unverified).
        let thick = THIN * SHEET / slope;
        let light =
            power / (4.0 * PI * flame * flame) * GLIMMER / (4.0 * PI) / (thick * (2.0 * PI).sqrt());
        let soot = cx.get("soot") * 1e-6;
        let w = v(1.0, 1.0, 1.0) * (1.6 * flame + 0.002);
        // Soot gathers in a shell between the drop and the sheet, where the vapour that flows out and the
        // heat that drives grains towards the cold hold it (seen at about 0.4 of the way in backlit
        // pictures of drops; unverified).
        let shell = c.drop + 0.30 * (flame - c.drop);
        volumes = show(cx, (centre - w, centre + w), 161, (light, 0.2), |p| {
            let r = (p - centre).norm();
            if r < c.drop {
                return super::flame::NOTHING;
            }
            let x = c.at(r) / SHEET - 1.0;
            [
                soot * ((-0.5 * ((r - shell) / (0.10 * flame)).powi(2)).exp() - 0.01).max(0.0),
                kelvin(r),
                ((-0.5 * (x / THIN).powi(2)).exp() - 0.01).max(0.0),
            ]
        })?;
    }
    Ok(Parts {
        primitives,
        volumes,
        ..Parts::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// After a long time the cloud around a drop that keeps its size is `Z = 1 − exp(−ṁ/(4π ρD r))`, and
    /// the sheet stands at `ln(1 + B)/ln(1/(1 − Z_s))` drop radii.
    #[test]
    fn cloud_comes_to_rest() {
        let (d, rate) = (3e-3, 0.75e-6);
        // A tiny loss of the drop: the same supply from a drop a hundred times heavier cannot be asked for,
        // so compare close to it, where the cloud is quick.
        let c = cloud(d, rate, 3.0);
        let b = c.supply / (4.0 * PI) / (rate * LIQUID / (8.0 * TRANSFER.ln_1p()));
        for r in [2e-3, 3e-3] {
            let still = 1.0 - (-b / r).exp();
            assert!((c.at(r) / still - 1.0).abs() < 0.12, "{} {still}", c.at(r));
        }
        assert!((b / c.drop - TRANSFER.ln_1p()).abs() < 1e-9);
    }

    /// The flame moves outwards while the vapour spreads (Law, Chung & Srinivasan 1980) and stays inside
    /// that of the cloud at rest, `ln(1 + B)/ln(1/(1 − Z_s))` drop radii.
    #[test]
    fn flame_stands_off() {
        let at = |t: f64| cloud(3e-3, 0.75e-6, t);
        let ratio = [0.2, 0.5, 1.0, 2.0, 4.0].map(|t| at(t).flame() / at(t).drop);
        assert!(ratio.windows(2).all(|r| r[1] > r[0]), "{ratio:?}");
        let rest = TRANSFER.ln_1p() / -(-SHEET).ln_1p();
        assert!(ratio[0] > 3.0 && ratio[4] < rest, "{ratio:?} {rest}");
        // The drop is gone after d²/K.
        assert_eq!(at(12.1).drop, 0.0);
    }

    /// Fuel that has left the drop is in the cloud.
    #[test]
    fn keeps_the_fuel() {
        let (d, rate, t) = (3e-3f64, 0.75e-6, 2.0);
        let c = cloud(d, rate, t);
        let held: f64 = (0..c.mixture.len())
            .map(|i| {
                let a = c.first + c.step * i as f64;
                4.0 / 3.0 * PI * ((a + c.step).powi(3) - a.powi(3)) * GAS * c.mixture[i]
            })
            .sum();
        let lost = PI / 6.0 * LIQUID * (d.powi(3) - (d * d - rate * t).powf(1.5));
        assert!((held / lost - 1.0).abs() < 0.01, "{held} {lost}");
    }
}
