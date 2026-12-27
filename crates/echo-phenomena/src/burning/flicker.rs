//! A gas flame that sings in an open glass tube.
//!
//! Terms: PH-12-027

use std::f64::consts::PI;

use echo_atmos::air::{Obstacle, Place, Source};
use echo_chem::flame_phenomena::{closed_tube_frequency, rayleigh_growth_rate};
use echo_core::units::{Length, Time, Velocity};

use super::flame::{GAS_HEAT, GLIMMER, blue, shining, text};
use crate::fields::tabulate;
use crate::shapes::{Surf, v};
use crate::surfaces::{bare, layer, metal};
use crate::{Cx, Parts, library, rgb};
use echo_light::integrator::extended::ScalarField;

/// Radius of the burner and of the glass tube, burning speed of the mixture (Gu et al. 2000, 0.36 m/s at
/// the best mixture, unverified), sound in the warm air of the tube.
const PORT: f64 = 0.011;
const TUBE: f64 = 0.028;
const BURNING: f64 = 0.36;
const SOUND: f64 = 360.0;
/// Density, heat capacity and temperature rise of the burning gas.
const DENSITY: f64 = 1.17;
const CAPACITY: f64 = 1100.0;
const RISE: f64 = 1850.0;
/// Loss of the tone to the wall and out of the ends, 1/s (order of magnitude for this tube, unverified).
const LOSS: f64 = 15.0;
/// Swing of the gas against its mean speed at which the tone stops growing: the gas stands still for a
/// moment and the heat cannot swing further (order of the measured limits, unverified).
const FULL: f64 = 1.0;

/// Frequency (Hz) and growth (1/s) of the tone of a tube of the length `long` with the flame `up` above its
/// lower end.
///
/// The heat follows the speed of the gas after the time in which a wrinkle runs up the cone,
/// `tall/(3 U)`. Its strength per area of the tube is `(γ − 1) Q'/(U L)`.
fn tone(long: f64, up: f64, speed: f64) -> Result<(f64, f64), String> {
    let sound = Velocity::new(SOUND);
    let f = closed_tube_frequency(1, sound, Length::new(long)).map_err(text)?;
    let tall = PORT * ((speed / BURNING).powi(2) - 1.0).sqrt();
    let strength = 0.4 * (PORT / TUBE).powi(2) * DENSITY * CAPACITY * RISE / long;
    // The model is for closed ends; an open tube has the same tones moved by a quarter of a wave.
    let growth = rayleigh_growth_rate(
        1,
        sound,
        Length::new(long),
        Length::new(up + 0.5 * long),
        Time::new(tall / (3.0 * speed)),
        strength,
        DENSITY,
    )
    .map_err(text)?;
    Ok((f, growth - LOSS))
}

/// Swing of the gas at the time `t`, that starts at 2 % and grows to [`FULL`] (Stuart and Landau).
fn swing(growth: f64, t: f64) -> f64 {
    let start = 0.02;
    if growth <= 0.0 {
        return start * (growth * t).exp();
    }
    let c = (FULL / start).powi(2) - 1.0;
    FULL / (1.0 + c * (-2.0 * growth * t).exp()).sqrt()
}

const NODES: usize = 300;

/// Height of the sheet over the port at `NODES + 1` distances from the axis, by the G-equation
/// `∂y/∂t = U(t) − S √(1 + (∂y/∂r)²)` with the sheet held at the rim.
fn front(speed: f64, f: f64, growth: f64, time: f64) -> Vec<f64> {
    let dr = PORT / NODES as f64;
    let slope = ((speed / BURNING).powi(2) - 1.0).sqrt();
    let mut y: Vec<f64> = (0..=NODES)
        .map(|i| slope * dr * (NODES - i) as f64)
        .collect();
    // The sheet forgets its past within the time that a wrinkle needs to run along it.
    let past = (3.0 * PORT * slope / speed).min(time);
    let dt = 0.4 * dr / BURNING;
    let steps = (past / dt).ceil() as usize;
    let dt = past / steps.max(1) as f64;
    for n in 0..steps {
        let t = time - past + dt * n as f64;
        let u = speed * (1.0 + swing(growth, t) * (2.0 * PI * f * t).sin());
        let old = y.clone();
        for i in 0..NODES {
            let back = if i == 0 {
                0.0
            } else {
                (old[i] - old[i - 1]) / dr
            };
            let ahead = (old[i + 1] - old[i]) / dr;
            // Godunov's choice for a sheet that moves down into the fresh gas.
            let p = back.max(0.0).max(-ahead.min(0.0));
            y[i] += dt * (u - BURNING * (1.0 + p * p).sqrt());
        }
    }
    y
}

pub(super) fn build(cx: &Cx) -> Result<Parts, String> {
    let (long, speed) = (cx.get("length"), cx.get("speed"));
    let below = 0.05;
    let up = cx.get("place") * long;
    let port = below + up;
    let (f, growth) = tone(long, up, speed)?;
    let y = front(speed, f, growth, cx.time);
    let dr = PORT / NODES as f64;
    let top = y.iter().copied().fold(0.0, f64::max);
    let w = 1.25 * PORT;
    // Distance from the sheet, across it.
    let thick = 0.00030;
    let sheet = tabulate(v(-w, port, -w), v(w, port + top + 0.002, w), 200, |p| {
        let r = (p.x * p.x + p.z * p.z).sqrt();
        let (h, i) = (p.y - port, (r / dr) as usize);
        // Nearest point of the profile: the sheet may be steep and folded.
        let reach = (3.0 * thick / dr) as usize;
        let near = (i.saturating_sub(reach)..(i + reach).min(NODES))
            .map(|k| {
                let (a, b) = ((dr * k as f64, y[k]), (dr * (k + 1) as f64, y[k + 1]));
                let (dx, dy) = (b.0 - a.0, b.1 - a.1);
                let s = (((r - a.0) * dx + (h - a.1) * dy) / (dx * dx + dy * dy)).clamp(0.0, 1.0);
                (r - a.0 - s * dx).hypot(h - a.1 - s * dy)
            })
            .fold(f64::INFINITY, f64::min);
        (-0.5 * (near / thick).powi(2)).exp()
    })?;
    let released = DENSITY * BURNING * CAPACITY * RISE;
    let light = released * GLIMMER / (4.0 * PI) / (thick * (2.0 * PI).sqrt());
    // Behind the sheet CO burns to CO2 with a faint even blue (Gaydon).
    let after = tabulate(
        v(-0.022, port, -0.022),
        v(0.022, port + 2.0 * top, 0.022),
        97,
        |p| {
            let r = (p.x * p.x + p.z * p.z).sqrt();
            let h = (p.y - port) / (1.9 * top);
            let inside = r < PORT && p.y - port < y[(r / dr) as usize];
            let edge = 1.7 * PORT * (1.0 - h.clamp(0.0, 1.0).powi(2)).sqrt() + 1e-6;
            if inside || h > 1.0 {
                0.0
            } else {
                (1.0 - (r / edge).powi(4)).max(0.0) * (1.0 - h).sqrt()
            }
        },
    )?;
    let pale = rgb::sampled(|l| {
        light * 0.004 * (-0.5 * ((l.value() * 1e9 - 420.0) / 70.0).powi(2)).exp() / 175e-9
    });
    // The thin wall is one surface that reflects like its two faces, as in the light bulb.
    let pane = library::clear("N-BK7")?;
    let wall = layer(
        |l| pane.refractive_index(l).unwrap_or(f64::NAN),
        ScalarField::Uniform(0.0015),
    );
    let b = TUBE + 0.0015;
    let (lo, hi) = (below, below + long);
    let glass = Surf::lathe(&[(b, lo), (b, hi)], 96);
    let mut burner = Surf::lathe(
        &[
            (PORT, port),
            (PORT, 0.012),
            (PORT + 0.001, 0.012),
            (PORT + 0.001, port),
            (PORT, port),
        ],
        48,
    );
    burner.add(Surf::lathe(
        &[
            (0.0, 0.0),
            (0.05, 0.0),
            (0.05, 0.008),
            (0.014, 0.015),
            (0.0, 0.015),
        ],
        64,
    ));
    // Stand: a rod with two rings around the tube.
    let rod = 0.085;
    let mut stand = Surf::tube(&[v(rod, 0.0, -0.03), v(rod, 0.95, -0.03)], 16, |_| 0.005);
    stand.add(Surf::block(
        v(0.055, 0.0, -0.10),
        v(0.17, 0.012, 0.04),
        0.002,
    ));
    for h in [lo + 0.06, lo + 0.5 * long] {
        let ring: Vec<_> = (0..=48)
            .map(|i| {
                let (s, c) = (2.0 * PI * f64::from(i) / 48.0).sin_cos();
                v((b + 0.002) * c, h, (b + 0.002) * s)
            })
            .collect();
        stand.add(Surf::tube(&ring, 10, |_| 0.002));
        stand.add(Surf::tube(
            &[v(b + 0.002, h, -0.004), v(rod, h, -0.03)],
            10,
            |_| 0.003,
        ));
    }
    let gas = PI * PORT * PORT * speed / 10.52;
    Ok(Parts {
        primitives: vec![
            glass.with(bare(vec![wall]))?,
            burner.with(metal("Cu", 0.25)?)?,
            stand.with(metal("Cr", 0.25)?)?,
        ],
        volumes: vec![shining(sheet, blue(light, 0.8))?, shining(after, pale)?],
        sources: vec![Source {
            place: Place::Column {
                foot: [0.0, port + top, 0.0],
                radius: 0.012,
                height: 0.03,
            },
            heat: 0.85 * GAS_HEAT * gas,
            vapour: 2.0 * 0.748 * gas,
            smoke: [0.0; 2],
        }],
        obstacles: vec![Obstacle::Can([0.0; 3], [0.0, port, 0.0], PORT)],
        ..Parts::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Half a wave fits into the open tube; the flame sings in the lower half and is quiet in the upper
    /// (Rijke 1859).
    #[test]
    fn sings_in_the_lower_half() {
        let (f, low) = tone(1.5, 0.38, 1.0).unwrap();
        assert!((f - 0.5 * SOUND / 1.5).abs() < 1e-9);
        let (_, high) = tone(1.5, 1.12, 1.0).unwrap();
        assert!(low > 0.0 && high < 0.0, "{low} {high}");
    }

    /// Power of the flame into the sound, summed over a period from the pressure and the late heat, against
    /// the energy of the standing wave.
    #[test]
    fn growth_is_rayleighs_integral() {
        let (long, up, speed) = (1.5, 0.38, 1.0);
        let (f, growth) = tone(long, up, speed).unwrap();
        let (w, k) = (2.0 * PI * f, PI / long);
        let delay = PORT * ((speed / BURNING).powi(2) - 1.0).sqrt() / (3.0 * speed);
        // Pressure 1 Pa: p = sin(kx) cos(ωt), so ρ ∂u/∂t = −∂p/∂x.
        let speed_of = |t: f64| -k * (k * up).cos() * (w * t).sin() / (DENSITY * w);
        let heat = |t: f64| (PORT / TUBE).powi(2) * DENSITY * CAPACITY * RISE * speed_of(t - delay);
        let n = 1000;
        let mean: f64 = (0..n)
            .map(|i| f64::from(i) / f64::from(n) / f)
            .map(|t| (k * up).sin() * (w * t).cos() * heat(t))
            .sum::<f64>()
            / f64::from(n);
        let stiff = DENSITY * SOUND * SOUND;
        // Energy per area L/(4 ρc²); the swing grows at half the rate of the energy.
        let expected = 0.5 * 0.4 / stiff * mean / (long / (4.0 * stiff));
        assert!(
            ((growth + LOSS) / expected - 1.0).abs() < 1e-6,
            "{growth} {expected}"
        );
    }

    /// Without a tone the sheet is a cone whose half angle is `asin(S/U)`.
    #[test]
    fn still_flame_is_a_cone() {
        let y = front(1.0, 120.0, -1e9, 0.1);
        let angle = (PORT / y[0]).atan();
        assert!((angle / (BURNING / 1.0f64).asin() - 1.0).abs() < 0.02);
    }

    /// The wrinkles run up with the gas: their distance is about `U cos²α / f`.
    #[test]
    fn wrinkles_have_the_length_of_the_flow() {
        let (speed, f) = (1.0, 120.0);
        // A quarter of a period after full turns the sheet as a whole is at rest.
        let time = 0.5 + 0.25 / f;
        let y = front(speed, f, 0.0, time);
        let flat = front(speed, f, -1e9, time);
        let d: Vec<f64> = y.iter().zip(&flat).map(|(a, b)| a - b).collect();
        // Heights of the zeros of the small wrinkle on the way up.
        let zeros: Vec<f64> = (1..NODES)
            .filter(|&i| d[i] * d[i + 1] < 0.0)
            .map(|i| flat[i])
            .collect();
        assert!(zeros.len() >= 3, "{}", zeros.len());
        let mean = (zeros[0] - zeros[zeros.len() - 1]) / (zeros.len() - 1) as f64;
        let expected = 0.5 * speed * (1.0 - (BURNING / speed).powi(2)) / f;
        assert!((mean / expected - 1.0).abs() < 0.15, "{mean} {expected}");
    }
}
