//! A jet of plasma near the speed of light out of the middle of a giant elliptical galaxy, like M87.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_cosmos::compact::{apparent_speed, beaming_factor, doppler_factor};

use rayon::prelude::*;

use super::{PC, V_ZERO, YEAR, body_shape, field_stars, point, text};
use crate::gallery::{Light, View};
use crate::shapes::{V, noise, v};
use crate::{Cx, Parts, rgb};

const KPC: f64 = 1e3 * PC;
/// Distance of M87, 16.4 Mpc (Cantiello et al. 2018; unverified).
const DISTANCE: f64 = 16.4e6 * PC;
/// One second of arc at that distance, m.
const ARCSEC: f64 = DISTANCE * PI / 648_000.0;
/// Middle of the picture beside the nucleus, so that the jet has room, m.
const ASIDE: [f64; 2] = [9.0 * ARCSEC, 3.0 * ARCSEC];
/// About 70 seconds of arc of sky.
pub(super) const VIEW: View = View::new(
    [ASIDE[0], ASIDE[1], DISTANCE],
    [ASIDE[0], ASIDE[1], 0.0],
    0.0195,
    Light::Void,
);
/// Half-light radius of the galaxy, 7.7 kpc (Kormendy et al. 2009; unverified).
const HALF_LIGHT: f64 = 7.7 * KPC;
/// Light of the galaxy between 360 and 830 nm: M_V = −22.5, some 8.6e10 L☉ in V, of which some 45 %
/// falls in the visible band (unverified).
const GALAXY_LIGHT: f64 = 8.6e10 * 3.828e26 * 0.45;
/// Spectral index of the optical synchrotron light, F_ν ∝ ν^−α with α ≈ 0.7 (Perlman et al. 2001;
/// unverified).
const ALPHA: f64 = 0.7;
/// Length of the jet, 1.6 kpc on the sky (some 20″).
const PROJECTED: f64 = 1.6 * KPC;

/// Surface density of a Hernquist sphere of the total one and the scale `a` at the projected radius
/// `r` (Hernquist 1990, eq. 32), m⁻².
pub(super) fn hernquist_projected(r: f64, a: f64) -> f64 {
    let s = (r / a).max(1e-6);
    let x = if s < 1.0 {
        ((1.0 + (1.0 - s * s).sqrt()) / s).ln() / (1.0 - s * s).sqrt()
    } else if s > 1.0 {
        (1.0 / s).acos() / (s * s - 1.0).sqrt()
    } else {
        1.0
    };
    if (s - 1.0).abs() < 1e-4 {
        return 2.0 / (15.0 * PI * a * a);
    }
    ((2.0 + s * s) * x - 3.0) / (2.0 * PI * a * a * (1.0 - s * s).powi(2))
}

/// Shape of the light of the galaxy at `r` (m) from its middle: the flat core of a giant elliptical
/// with a break at 7.5″, slopes of 0.25 inside and 1.3 outside (Lauer et al. 1992; Nuker law of Lauer
/// et al. 1995 with α = 2; unverified), 1 at the break.
pub(super) fn core(r: f64) -> f64 {
    let x = (r / (7.5 * ARCSEC)).max(0.01);
    let (inner, outer) = (0.25, 1.3);
    2f64.powf(0.5 * (outer - inner)) * x.powf(-inner) * (1.0 + x * x).powf(0.5 * (inner - outer))
}

/// Knots of the jet of M87: distance from the nucleus (″), light, half-length (″): D, E, F, I, A, B, C, G
/// (after Hubble pictures, Perlman et al. 2001; values read by eye, unverified).
const KNOTS: [(f64, f64, f64); 12] = [
    (0.9, 0.5, 0.10),
    (2.8, 0.55, 0.14),
    (3.3, 0.35, 0.28),
    (4.1, 0.22, 0.12),
    (6.0, 0.24, 0.30),
    (8.3, 0.65, 0.32),
    (8.9, 0.40, 0.18),
    (10.8, 0.40, 0.25),
    (12.4, 2.4, 0.26),
    (14.3, 1.5, 0.45),
    (17.6, 0.95, 0.40),
    (19.0, 0.25, 0.50),
];

/// Observed power of the jet and of the counter-jet, relative to the light that they give in their
/// own frame: `δ^(2+α)` for a steady jet.
pub(super) fn boosts(gamma: f64, theta: f64) -> Result<(f64, f64), String> {
    let near = doppler_factor(gamma, theta).map_err(text)?;
    let far = doppler_factor(gamma, PI - theta).map_err(text)?;
    Ok((
        beaming_factor(near, 2.0, ALPHA),
        beaming_factor(far, 2.0, ALPHA),
    ))
}

/// The galaxy and its jet.
pub(super) fn relativistic_jet(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let gamma = cx.get("lorentz").max(1.0001);
    let theta = cx.get("angle").to_radians();
    let rest = cx.get("power") * 1e33;
    let (near, far) = boosts(gamma, theta)?;
    // Knots leave the core and move at the apparent speed on the sky.
    let c = cx.si("const.c")?;
    let speed = apparent_speed(gamma, theta).map_err(text)? * c;
    let t = cx.time * 10.0 * YEAR;
    let along = |s: f64| -> f64 {
        let x = s / PROJECTED;
        let mut sum = 0.16;
        for &(start, strength, long) in &KNOTS {
            let (at, long) = (start * ARCSEC / PROJECTED, long * ARCSEC / PROJECTED);
            let at = (at + speed * t / PROJECTED).fract();
            // A knot has a sharp front of shocked plasma on the side of the core and fades outwards.
            let d = (x - at) / long;
            sum += strength * (-0.5 * if d < 0.0 { 3.0 * d * d } else { 0.6 * d * d }).exp();
        }
        sum
    };
    // Mean of the brightness along the jet, for its normalisation.
    let mean = (0..2000)
        .map(|i| along((f64::from(i) + 0.5) / 2000.0 * PROJECTED))
        .sum::<f64>()
        / 2000.0;
    // Light per metre of the jet's length on the sky, both sides of the core.
    let true_length = PROJECTED / theta.sin();
    let per_length = rest / true_length / theta.sin();
    // Direction of the jet on the sky: to the upper right of the picture, 290° east of north.
    let (sd, cd) = 20f64.to_radians().sin_cos();
    let dir = (cd, sd);
    let a = HALF_LIGHT / 1.8153;
    let half = DISTANCE * (0.5 * VIEW.fov).to_radians().tan();
    // Somewhat more than a picture of 16:9.
    let (wide, tall) = (1.85 * half, 1.12 * half);
    let mid = v(ASIDE[0], ASIDE[1], 0.0);
    let jet = |p: V| -> f64 {
        let s = p.x * dir.0 + p.y * dir.1;
        let w = -p.x * dir.1 + p.y * dir.0;
        let x = s.abs();
        if x > PROJECTED * 1.1 {
            return 0.0;
        }
        // Narrow up to the bright knot A, wider and kinked beyond it.
        let beyond = ((x - 12.4 * ARCSEC) / (6.0 * ARCSEC)).max(0.0);
        let width = 0.06 * ARCSEC + 0.017 * x + 0.10 * ARCSEC * beyond;
        let bend = width
            * (0.5 * noise(seed + 3, v(x / (1.6 * ARCSEC), 0.0, 0.0), 2)
                + 1.1 * beyond * (2.4 * beyond).sin());
        let q = (w - bend) / width;
        // Filaments that wind round the jet, and edges a little brighter than its middle.
        let twist = 1.0
            + 0.75 * noise(seed + 5, v(x / (0.9 * ARCSEC), 1.3 * q, 2.0), 3)
            + 0.35 * (4.2 * x / ARCSEC + 1.7 * q).sin();
        let across =
            (-0.5 * q * q).exp() * (0.8 + 0.35 * q * q) / ((2.0 * PI).sqrt() * width * 1.15);
        let end = 1.0 / (1.0 + ((x - PROJECTED) / (0.02 * PROJECTED)).exp());
        let boost = if s > 0.0 { near } else { far };
        per_length * boost * along(x) / mean * across * twist.max(0.15) * end / (4.0 * PI)
    };
    // The core law fixes the shape within the picture, the whole light of the galaxy its level at 40″.
    let join = 40.0 * ARCSEC;
    let level = GALAXY_LIGHT * hernquist_projected(join, a) / core(join);
    let stars = |p: V| level * core(p.x.hypot(p.y / 0.94)) / (4.0 * PI);
    let synchrotron = {
        let norm: f64 = (360..830)
            .map(|nm| ((f64::from(nm) + 0.5) / 550.0).powf(ALPHA - 2.0) * 1e-9)
            .sum();
        rgb::sampled(move |l| (l.value() / 550e-9).powf(ALPHA - 2.0) / norm)
    };
    let (nx, ny) = (1320usize, 800usize);
    let cell = 2.0 * wide / nx as f64;
    let mut texels: Vec<[f64; 3]> = (0..nx * ny)
        .into_par_iter()
        .map(|i| {
            let (x, y) = ((i % nx) as f64 + 0.5, (i / nx) as f64 + 0.5);
            let at = |x: f64, y: f64| {
                mid + v(
                    (x - 0.5 * nx as f64) * cell,
                    (0.5 * ny as f64 - y) * cell,
                    0.0,
                )
            };
            // The jet is hardly wider than a texel near the nucleus: the mean of nine points.
            let light = (0..9)
                .map(|k| {
                    jet(at(
                        x + f64::from(k % 3 - 1) / 3.0,
                        y + f64::from(k / 3 - 1) / 3.0,
                    ))
                })
                .sum::<f64>()
                / 9.0;
            [stars(at(x, y)), light, 0.0]
        })
        .collect();
    // Globular clusters, some thirteen thousand around M87 (Harris 2009; unverified): those within
    // the picture brighter than V = 25, which follow the light of the galaxy. Places are random.
    let eye = v(ASIDE[0], ASIDE[1], DISTANCE);
    let seeing = (0.5 * VIEW.fov).to_radians() / 420.0;
    let old_stars = body_shape(cx, 4500.0)?;
    let at_550 = echo_core::units::Length::new(550e-9);
    // The nucleus: a point of synchrotron light of V ≈ 16.6 (it varies; unverified).
    let mut primitives = vec![point(v(0.0, 0.0, 0.0), eye, seeing, |l| {
        V_ZERO * 10f64.powf(-0.4 * 16.6) * (l / 550e-9).powf(ALPHA - 2.0)
    })];
    let clusters = Rng::new(seed, 0x6C0B);
    for i in 0..1100u32 {
        let u = |j| clusters.uniform_f64(i, 0, j);
        // Peak of the luminosity function at V = 23.6 at this distance, width 1.4 mag (unverified).
        let m = 23.6 + 1.4 * (-2.0 * (u(0).max(1e-12)).ln()).sqrt() * (2.0 * PI * u(1)).cos();
        if m > 25.0 {
            continue;
        }
        let x = ASIDE[0] + (2.0 * u(2) - 1.0) * wide;
        let y = ASIDE[1] + (2.0 * u(3) - 1.0) * tall;
        let r = x.hypot(y);
        if u(4) > 0.55 * (0.6 * a / (r + 0.6 * a)).powi(2) {
            continue;
        }
        // Their light joins that of the galaxy, a spot of 0.1″ as Hubble sees it.
        let band = V_ZERO * 10f64.powf(-0.4 * m) / old_stars.eval(at_550);
        let spot = 0.11 * ARCSEC;
        let (px, py) = (
            (x - ASIDE[0]) / cell + 0.5 * nx as f64,
            0.5 * ny as f64 - (y - ASIDE[1]) / cell,
        );
        for j in -4i32..=4 {
            for i in -4i32..=4 {
                let (ix, iy) = (px.floor() + f64::from(i), py.floor() + f64::from(j));
                if ix < 0.0 || iy < 0.0 || ix >= nx as f64 || iy >= ny as f64 {
                    continue;
                }
                let d = (ix + 0.5 - px).hypot(iy + 0.5 - py) * cell / spot;
                let sr = 2.0 * PI * (spot / DISTANCE).powi(2);
                texels[ix as usize + nx * iy as usize][0] += band * (-0.5 * d * d).exp() / sr;
            }
        }
    }
    let sky = super::sheet(
        &VIEW,
        (mid, 2.0 * wide),
        (nx, &texels),
        [old_stars, synchrotron, crate::flat(0.0)],
        [[0.45, 0.4, 0.33], [0.3, 0.4, 0.5], [0.0; 3]],
    )?;
    primitives.push(sky);
    primitives.extend(field_stars(cx, &VIEW, 74.0, 19.5, 20, seed)?);
    Ok(primitives.into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use echo_cosmos::compact::beta_from_lorentz;

    /// The surface density of a Hernquist sphere holds its whole mass, and half of it within
    /// 1.8153 a (Hernquist 1990).
    ///
    /// Terms: PH-18-023
    #[test]
    fn hernquist_holds_its_mass() {
        let a = 1.0;
        let ring = |lo: f64, hi: f64| {
            let n = 200_000;
            (0..n)
                .map(|i| {
                    let r = lo + (hi - lo) * (f64::from(i) + 0.5) / f64::from(n);
                    2.0 * PI * r * hernquist_projected(r, a) * (hi - lo) / f64::from(n)
                })
                .sum::<f64>()
        };
        let half = ring(0.0, 1.8153);
        assert!((half - 0.5).abs() < 0.01, "{half}");
        let most = ring(0.0, 200.0);
        assert!((most - 0.99).abs() < 0.01, "{most}");
    }

    /// The core law bends from one slope to the other round its break, where it is one.
    ///
    /// Terms: PH-18-023
    #[test]
    fn the_core_of_the_galaxy_is_flat() {
        let slope = |x: f64| {
            let r = x * 7.5 * ARCSEC;
            (core(1.01 * r) / core(r)).ln() / 1.01f64.ln()
        };
        assert!((core(7.5 * ARCSEC) - 1.0).abs() < 1e-12);
        assert!((slope(0.05) + 0.25).abs() < 0.01 && (slope(30.0) + 1.3).abs() < 0.01);
    }

    /// For Γ = 4 at 17° from the line of sight the knots seem to move at 3.8 c, and the counter-jet
    /// is some thousands of times fainter than the jet (Biretta et al. 1999 see 6 c and no
    /// counter-jet in M87; unverified).
    ///
    /// Terms: PH-18-023
    #[test]
    fn jet_outshines_its_twin_and_runs_faster_than_light() {
        let theta = 17f64.to_radians();
        let b = apparent_speed(4.0, theta).unwrap();
        assert!((b - 3.81).abs() < 0.05, "{b}");
        let beta = beta_from_lorentz(4.0).unwrap();
        let by_hand = beta * theta.sin() / (1.0 - beta * theta.cos());
        assert!((b - by_hand).abs() < 1e-12);
        let (near, far) = boosts(4.0, theta).unwrap();
        let ratio = near / far;
        let expect = ((1.0 + beta * theta.cos()) / (1.0 - beta * theta.cos())).powf(2.7);
        assert!(
            (ratio / expect - 1.0).abs() < 1e-9 && ratio > 1e3,
            "{ratio}"
        );
    }
}
