//! A jet of plasma near the speed of light out of the middle of a giant elliptical galaxy, like M87.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_cosmos::compact::{apparent_speed, beaming_factor, doppler_factor};

use super::{PC, V_ZERO, YEAR, body_shape, field_stars, grid, planck_with, point, shine, text};
use crate::gallery::{Light, View};
use crate::shapes::{noise, v};
use crate::{Cx, Parts, rgb};

const KPC: f64 = 1e3 * PC;
/// Distance of M87, 16.4 Mpc (Cantiello et al. 2018; unverified).
const DISTANCE: f64 = 16.4e6 * PC;
/// About 50 seconds of arc of sky.
pub(super) const VIEW: View = View::new([0.0, 0.0, DISTANCE], [0.0; 3], 0.0139, Light::Void);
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
    let rng = Rng::new(seed, 0x1E7);
    let knots: Vec<(f64, f64, f64)> = (0..9u32)
        .map(|i| {
            let u = |j| rng.uniform_f64(i, 0, j);
            (u(0), 0.5 + u(1), 0.012 + 0.02 * u(2))
        })
        .collect();
    let along = |s: f64| -> f64 {
        let x = s / PROJECTED;
        let mut sum = 0.35;
        for &(start, strength, width) in &knots {
            let at = (start + speed * t / PROJECTED).fract();
            sum += strength * (-0.5 * ((x - at) / width).powi(2)).exp();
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
    // Galaxy and jet are thin in front of everything and absorb nothing, so the light along each
    // line of sight is spread evenly through a slab across it: the picture stays the same.
    let half = DISTANCE * (0.5 * VIEW.fov).to_radians().tan() * 1.4;
    let n = 401;
    let cell = 2.0 * half / (n - 1) as f64;
    // The sheet is as deep as it is wide, which lets the renderer find its light with little noise.
    let depth = half;
    let jet = |x: f64, y: f64| -> f64 {
        let s = x * dir.0 + y * dir.1;
        let w = -x * dir.1 + y * dir.0;
        if s.abs() > PROJECTED * 1.05 {
            return 0.0;
        }
        let x = s.abs();
        // The jet widens as a cone of a few degrees and wiggles a little.
        let width = 8.0 * PC + 0.035 * x;
        let wiggle = 0.25 * width * noise(seed + 3, v(x / (0.3 * KPC), 0.0, 0.0), 2);
        let across = (-0.5 * ((w - wiggle) / width).powi(2)).exp() / ((2.0 * PI).sqrt() * width);
        let end = 1.0 / (1.0 + ((x - PROJECTED) / (0.02 * PROJECTED)).exp());
        let boost = if s > 0.0 { near } else { far };
        per_length * boost * along(x) / mean * across * end / (4.0 * PI) / (2.0 * depth)
    };
    let stars = |x: f64, y: f64| -> f64 {
        let r = x.hypot(y).max(0.5 * cell);
        GALAXY_LIGHT * hernquist_projected(r, a) / (4.0 * PI) / (2.0 * depth)
    };
    let bounds = (v(-half, -half, -depth), v(half, half, depth));
    let synchrotron = {
        let norm: f64 = (360..830)
            .map(|nm| ((f64::from(nm) + 0.5) / 550.0).powf(ALPHA - 2.0) * 1e-9)
            .sum();
        rgb::sampled(move |l| (l.value() / 550e-9).powf(ALPHA - 2.0) / norm)
    };
    let volumes = vec![
        shine(
            grid(bounds, [n, n, 2], |p| stars(p.x, p.y))?,
            body_shape(cx, 4500.0)?,
        )?,
        shine(grid(bounds, [n, n, 2], |p| jet(p.x, p.y))?, synchrotron)?,
    ];
    // Globular clusters, some thirteen thousand around M87 (Harris 2009; unverified): those within
    // the picture brighter than V = 25, which follow the light of the galaxy. Places are random.
    let eye = v(0.0, 0.0, DISTANCE);
    let seeing = (0.5 * VIEW.fov).to_radians() / 300.0;
    let (h, cc, k) = super::constants(cx)?;
    let mut primitives = Vec::new();
    let clusters = Rng::new(seed, 0x6C0B);
    for i in 0..60u32 {
        let u = |j| clusters.uniform_f64(i, 0, j);
        // Peak of the luminosity function at V = 23.6 at this distance, width 1.4 mag (unverified).
        let m = 23.6 + 1.4 * (-2.0 * (u(0).max(1e-12)).ln()).sqrt() * (2.0 * PI * u(1)).cos();
        if m > 25.0 {
            continue;
        }
        let x = (2.0 * u(2) - 1.0) * half;
        let y = (2.0 * u(3) - 1.0) * half;
        let r = x.hypot(y);
        if u(4) > (1.5 * a / (r + 1.5 * a)).powi(2) {
            continue;
        }
        let tk = 5000.0;
        let v550 = V_ZERO * 10f64.powf(-0.4 * m) / planck_with(h, cc, k, 550e-9, tk);
        primitives.push(point(v(x, y, 0.0), eye, seeing, move |l| {
            v550 * planck_with(h, cc, k, l, tk)
        }));
    }
    primitives.extend(field_stars(cx, &VIEW, 74.0, 24.0, 20, seed)?);
    Ok(Parts {
        primitives,
        volumes,
        ..Parts::default()
    })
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
