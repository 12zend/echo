//! Stars that flare and blink: a classical nova and the pulsar in the middle of the Crab Nebula.

use std::f64::consts::{PI, TAU};

use echo_core::units::{Length, Time};
use echo_cosmos::stellar::{
    apparent_magnitude, nova_magnitude, pulsar_luminosity_p_pdot, pulse_phase,
};

use rayon::prelude::*;

use super::{PC, V_ZERO, constants, field_stars, lines, planck_with, point, text};
use crate::gallery::{Light, View};
use crate::shapes::{V, noise, v};
use crate::{Cx, Parts, rgb};

/// The nova among the crowded stars of the Milky Way, two degrees of sky.
pub(super) const NOVA_VIEW: View = View::new([0.0, 0.0, 1.0e3 * PC], [0.0; 3], 1.2, Light::Void);

/// Days of the course of the nova before its outburst.
const QUIET_DAYS: f64 = 3.0;
/// Days that the rise to the peak takes: one to three for fast novae (Warner 1995, §5.2; unverified).
const RISE_DAYS: f64 = 2.0;
/// Absolute visual magnitude of the binary between outbursts, a cataclysmic variable of high
/// accretion: about +4 (Warner 1995, §4; unverified).
const QUIET_ABSOLUTE: f64 = 4.0;
/// Extinction in the plane of the Milky Way, about one magnitude per kiloparsec in V (Spitzer 1978;
/// unverified).
const EXTINCTION_PER_KPC: f64 = 1.0;

/// Apparent visual magnitude of the nova `days` after the start of the course.
pub(super) fn nova_brightness(cx: &Cx, days: f64) -> Result<f64, String> {
    let d = Length::new(cx.si("cosmos.stellar.nova_distance")?);
    let peak_abs = cx.si("cosmos.stellar.nova_peak_absolute_magnitude")?;
    let t2 = cx.si("cosmos.stellar.nova_t2_days")? / 86_400.0;
    let extinct = EXTINCTION_PER_KPC * d.value() / (1e3 * PC);
    let peak = apparent_magnitude(peak_abs, d).map_err(text)? + extinct;
    let quiet = apparent_magnitude(QUIET_ABSOLUTE, d).map_err(text)? + extinct;
    let t = days - QUIET_DAYS;
    let m = if t <= 0.0 {
        quiet
    } else if t < RISE_DAYS {
        quiet + (peak - quiet) * t / RISE_DAYS
    } else {
        nova_magnitude(t - RISE_DAYS, peak, t2).map_err(text)?
    };
    Ok(m.min(quiet))
}

/// A classical nova.
pub(super) fn nova(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let days = cx.time;
    let m = nova_brightness(cx, days)?;
    let peak = nova_brightness(cx, QUIET_DAYS + RISE_DAYS)?;
    let (h, c, k) = constants(cx)?;
    // Near its peak the expanding fireball shows a continuum like that of an A–F supergiant, some
    // 8000 K; as it thins, the lines of hydrogen take over and the nova turns red (Warner 1995, §5;
    // unverified). The share of Hα in the light of the V band grows from a tenth to some times the
    // continuum two magnitudes below the peak.
    let t_fire = 8000.0;
    let fade = (m - peak).max(0.0);
    let share = 0.1 * 10f64.powf(0.5 * fade.min(3.0));
    let d = cx.si("cosmos.stellar.nova_distance")? / (1e3 * PC);
    let v550 = V_ZERO * 10f64.powf(-0.4 * m) / planck_with(h, c, k, 550e-9, t_fire);
    // Hα of the width of some 1500 km/s (FWHM), as the ejecta move.
    let sigma = 656.3e-9 * 1.5e6 / 3e8 / 2.355;
    let line_flux = share * V_ZERO * 10f64.powf(-0.4 * m) * 88e-9;
    let at = v(0.0, 0.0, 0.0);
    let eye = v(NOVA_VIEW.eye[0], NOVA_VIEW.eye[1], NOVA_VIEW.eye[2]);
    let seeing = (0.5 * NOVA_VIEW.fov).to_radians() / 160.0;
    let mut primitives = vec![point(at, eye, seeing, move |l| {
        // Dust reddens the light as 1/λ, normalised at 550 nm.
        let redden = 10f64.powf(-0.4 * EXTINCTION_PER_KPC * d * (550e-9 / l - 1.0));
        let line = line_flux / (sigma * (2.0 * PI).sqrt())
            * (-0.5 * ((l - 656.3e-9) / sigma).powi(2)).exp();
        redden * (v550 * planck_with(h, c, k, l, t_fire) + line)
    })];
    primitives.extend(field_stars(cx, &NOVA_VIEW, -4.0, 13.0, 900, seed)?);
    Ok(primitives.into())
}

/// Distance of the Crab Nebula, 2.0 kpc (Trimble 1973; unverified).
const CRAB_DISTANCE: f64 = 2.0e3 * PC;
/// The nebula from the Earth, some six minutes of arc high, with the camera
/// turned so that the long axis lies nearly across the picture.
pub(super) const CRAB_VIEW: View =
    View::new([0.0, 0.0, CRAB_DISTANCE], [0.0; 3], 0.099, Light::Void);
/// Moment of inertia of a neutron star, 10³⁸ kg m² (the usual value; unverified).
const INERTIA: f64 = 1e38;

/// Brightness of the pulsar at the rotational angle `phase` (rad), relative to its mean: the beams
/// of the two magnetic poles, inclined by `alpha` to the axis of rotation, sweep the line of sight at
/// the angle `zeta` from the axis; each beam falls off as a Gaussian of the half-angle `width`. Both
/// beams cross the line of sight, as a pulse and an interpulse half a turn apart, only when the poles
/// and the line of sight lie all near the equator.
pub(super) fn pulse(phase: f64, alpha: f64, zeta: f64, width: f64) -> f64 {
    let (sa, ca) = alpha.sin_cos();
    let (sz, cz) = zeta.sin_cos();
    let raw = |phi: f64| {
        // Angle between the line of sight and the first pole; the other pole is opposite.
        let angle = (ca * cz + sa * sz * phi.cos()).clamp(-1.0, 1.0).acos();
        let beam = |x: f64| (-0.5 * (x / width).powi(2)).exp();
        beam(angle) + beam(PI - angle)
    };
    // Mean over a turn, for the normalisation.
    let mean = (0..720)
        .map(|i| raw(f64::from(i) / 720.0 * TAU))
        .sum::<f64>()
        / 720.0;
    raw(phase) / mean.max(1e-300)
}

/// Share of the light that the dust in front of the Crab lets through at the wavelength `l` (m): 1.6
/// magnitudes in V (Miller 1973; unverified), as 1/λ.
fn crab_dust(l: f64) -> f64 {
    10f64.powf(-0.4 * 1.6 * 550e-9 / l)
}

/// Share of the power of the spin-down that leaves the Crab as light between 360 and 830 nm: 2.5 % (the
/// optical luminosity of some 1.3e30 W against 4.6e31 W; Hester 2008; unverified).
const CRAB_OPTICAL: f64 = 0.025;

/// Light of the nebula per wavelength over that of the whole band, 1/m: F_ν ∝ ν^−0.8 is
/// F_λ ∝ λ^−1.2.
fn crab_continuum(l: f64) -> f64 {
    let norm: f64 = (360..830)
        .map(|nm| ((f64::from(nm) + 0.5) / 550.0).powf(-1.2) * 1e-9)
        .sum();
    (l / 550e-9).powf(-1.2) / norm
}

/// Half axes of the nebula, pc: 4.4 by 2.9 pc (Hester 2008; unverified).
const CRAB_AXES: (f64, f64) = (2.2, 1.45);

/// Distance of `q` (pc, `x` along the long axis) from the middle of the nebula in units of that of its
/// ragged outline.
fn crab_outline(seed: u64, q: V) -> f64 {
    let ragged = 1.0 + 0.20 * noise(seed + 2, q * 0.9, 2) + 0.07 * noise(seed + 3, q * 3.1, 2);
    (q.x / CRAB_AXES.0)
        .hypot(q.y / CRAB_AXES.1)
        .hypot(q.z / CRAB_AXES.1)
        / ragged
}

/// Synchrotron light along the line of sight at (`x`, `y`), relative units.
fn crab_glow(seed: u64, x: f64, y: f64) -> f64 {
    let far = (x / CRAB_AXES.0).hypot(y / CRAB_AXES.1);
    if far > 1.25 {
        return 0.0;
    }
    let deep = 1.2 * CRAB_AXES.1 * (1.0 - (far / 1.25).powi(2)).sqrt();
    let n = 48;
    let step = 2.0 * deep / f64::from(n);
    (0..n)
        .map(|i| {
            let q = v(x, y, -deep + (f64::from(i) + 0.5) * step);
            let s = crab_outline(seed, q);
            let inside = 1.0 / (1.0 + ((s - 0.78) / 0.045).exp());
            // Fibres of the magnetic field.
            let fibres = 1.0 + 0.7 * noise(seed + 4, v(q.x * 1.6, q.y * 4.0, q.z * 4.0), 3);
            inside * (0.20 + 1.45 * (-(s / 0.44).powi(2)).exp()) * fibres.max(0.1) * step
        })
        .sum()
}

/// Gas of low (H, N, S) and high (O III) ionisation along the line of sight at (`x`, `y`), relative
/// units. It hangs as a cage of threads on the outer half of the nebula: on each of five ragged shells,
/// front and back, a thread runs where a random field is zero, thick ones and finer ones between them,
/// bent by a second field, with beads and gaps (after pictures of Hubble; made up, unverified).
fn crab_cage(seed: u64, x: f64, y: f64) -> [f64; 2] {
    let mut sum = [0.0; 2];
    let far = (x / CRAB_AXES.0).hypot(y / CRAB_AXES.1);
    if far > 1.35 {
        return sum;
    }
    for shell in 0..5u32 {
        let k = u64::from(shell);
        let base = 0.60 + 0.095 * f64::from(shell);
        for side in [-1.0, 1.0] {
            let at = v(x, y, side * (1.0 + f64::from(shell)));
            // Bays and lobes, and tufts that stick out.
            let ragged = 1.0
                + 0.17 * noise(seed + 60 + k, at * 1.2, 2)
                + 0.10 * noise(seed + 70 + k, at * 5.0, 3);
            let cos2 = 1.0 - (far / (base * ragged)).powi(2);
            if cos2 <= 0.0 {
                continue;
            }
            let cos = cos2.sqrt();
            let edge = (cos / 0.30).min(1.0);
            let slant = edge * edge * (3.0 - 2.0 * edge) / (cos + 0.40);
            let p = v(x, y, side * cos * CRAB_AXES.1 * base);
            let bend = |s: u64, f: f64| {
                v(
                    noise(seed + s, p * f, 2),
                    noise(seed + s + 1, p * f, 2),
                    noise(seed + s + 2, p * f, 2),
                )
            };
            let w = p + bend(11, 1.8) * 0.26 + bend(14, 7.0) * 0.045;
            let much = |s: u64, f: f64| (0.5 + 1.5 * noise(seed + s + k, p * f, 2)).clamp(0.0, 1.5);
            let mut gas = 0.0;
            for (j, often, thin, amount) in [
                (0u64, 1.25, 0.018, 1.0),
                (1, 2.6, 0.022, 0.8),
                (2, 5.5, 0.034, 0.5),
                (3, 12.0, 0.060, 0.22),
            ] {
                let field = noise(seed + 20 + 10 * k + j, w * often, 2);
                let q = field / (thin * (0.45 + 0.9 * much(80 + 7 * j, 3.0)));
                gas += amount * much(110 + 7 * j, 1.6).powi(2) * (1.0 + q * q).powf(-1.4);
            }
            let beads = (2.3 * noise(seed + 150 + k, p * 9.0, 3)).exp();
            let gas = gas * beads * slant;
            // Oxygen loses two electrons nearer to the pulsar and in the thinner gas.
            let high = (0.36
                + 1.0 * noise(seed + 41, p * 2.4, 2)
                + 0.5 * noise(seed + 42, p * 13.0, 2)
                + 1.1 * (0.78 - base))
                .clamp(0.05, 0.92);
            sum[0] += gas * (1.0 - high);
            sum[1] += gas * high;
        }
    }
    sum
}

/// The Crab Nebula and its pulsar.
pub(super) fn pulsar(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let period = cx.si("cosmos.stellar.pulsar_period")?;
    let p_dot = cx.si("cosmos.stellar.pulsar_period_dot")?;
    let alpha = cx.si("cosmos.stellar.pulsar_inclination")?;
    let width = cx.si("cosmos.stellar.pulsar_beam_half_angle")?;
    // The line of sight 60° from the axis of rotation, near the inclination of the torus of the
    // Crab (Ng & Romani 2004; unverified), which lets both poles' beams cross it.
    let zeta = 60f64.to_radians();
    let spin = pulsar_luminosity_p_pdot(INERTIA, Time::new(period), p_dot)
        .map_err(text)?
        .value();
    let optical = CRAB_OPTICAL * spin;
    // Nothing in the nebula hides anything behind it, so the light along each line of sight is summed here.
    let (nx, ny) = (1200usize, 800usize);
    let cell = 0.0048;
    // Long axis 12° from the lower edge of the picture.
    let turn = 12f64.to_radians().sin_cos();
    // Coordinates along the axes of the nebula of a point of the picture, pc.
    let place = |i: f64, j: f64| {
        let (x, y) = ((i - 0.5 * nx as f64) * cell, (0.5 * ny as f64 - j) * cell);
        (turn.1 * x + turn.0 * y, -turn.0 * x + turn.1 * y)
    };
    let threads: Vec<[f64; 2]> = (0..nx * ny)
        .into_par_iter()
        .map(|i| {
            let (x, y) = place((i % nx) as f64 + 0.5, (i / nx) as f64 + 0.5);
            crab_cage(seed, x, y)
        })
        .collect();
    // The smooth light changes slowly: every fourth point is enough.
    let (mx, my) = (nx / 4 + 2, ny / 4 + 2);
    let coarse: Vec<f64> = (0..mx * my)
        .into_par_iter()
        .map(|i| {
            let (x, y) = place(4.0 * (i % mx) as f64, 4.0 * (i / mx) as f64);
            crab_glow(seed, x, y)
        })
        .collect();
    let smooth = |i: usize, j: usize| {
        let (x, y) = ((i as f64 + 0.5) / 4.0, (j as f64 + 0.5) / 4.0);
        let (a, b) = (x as usize, y as usize);
        let (u, w) = (x.fract(), y.fract());
        let at = |a: usize, b: usize| coarse[a + mx * b];
        (at(a, b) * (1.0 - u) + at(a + 1, b) * u) * (1.0 - w)
            + (at(a, b + 1) * (1.0 - u) + at(a + 1, b + 1) * u) * w
    };
    let mut texels: Vec<[f64; 3]> = threads
        .iter()
        .enumerate()
        .map(|(i, t)| [smooth(i % nx, i / nx), t[0], t[1]])
        .collect();
    // Power (W) of the three kinds of light. The lines give some half as much as the synchrotron light
    // (unverified).
    let powers = [optical, 0.30 * optical, 0.17 * optical];
    for (k, power) in powers.into_iter().enumerate() {
        let whole = texels.iter().map(|c| c[k]).sum::<f64>() * (cell * PC).powi(2);
        let scale = power / (4.0 * PI * whole.max(1e-300));
        texels.iter_mut().for_each(|c| c[k] *= scale);
    }
    // Lines of one kind of gas, their shares before the dust (after Hester 2008; unverified).
    let seen = |list: &[(f64, f64)]| {
        let list: Vec<(f64, f64)> = list
            .iter()
            .map(|&(nm, share)| (nm, share * crab_dust(nm * 1e-9)))
            .collect();
        lines(&list, 5.0)
    };
    let basis = [
        rgb::sampled(|l| crab_continuum(l.value()) * crab_dust(l.value())),
        // Hydrogen, [N II], [S II], [O I], He I.
        seen(&[
            (656.3, 0.27),
            (658.4, 0.22),
            (654.8, 0.07),
            (671.6, 0.12),
            (673.1, 0.13),
            (630.0, 0.07),
            (636.4, 0.02),
            (587.6, 0.03),
            (486.1, 0.07),
        ]),
        // [O III], He II.
        seen(&[(500.7, 0.70), (495.9, 0.235), (468.6, 0.065)]),
    ];
    let sky = super::sheet(
        &CRAB_VIEW,
        (v(0.0, 0.0, 0.0), cell * nx as f64 * PC),
        (nx, &texels),
        basis,
        [[0.3, 0.3, 0.3], [0.6, 0.2, 0.1], [0.05, 0.4, 0.3]],
    )?;
    // The pulsar: V of 16.5 on average (Percival et al. 1993; unverified), a flat spectrum in F_ν.
    let phase = pulse_phase(cx.time, period, 0.0).map_err(text)?;
    let now = pulse(phase, alpha, zeta, width);
    let m = 16.5;
    let eye = v(0.0, 0.0, CRAB_DISTANCE);
    let seeing = (0.5 * CRAB_VIEW.fov).to_radians() / 330.0;
    let mut primitives = vec![point(v(0.0, 0.0, 0.0), eye, seeing, move |l| {
        now * V_ZERO * 10f64.powf(-0.4 * m) * (550e-9 / l).powi(2)
    })];
    primitives.push(sky);
    primitives.extend(field_stars(cx, &CRAB_VIEW, -5.8, 18.0, 300, seed)?);
    Ok(primitives.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// At 1 kpc a nova of M = −8 peaks near +3 (−8 + 10 + 1 of dust) and is two magnitudes fainter
    /// t₂ after its peak.
    ///
    /// Terms: PH-18-045
    #[test]
    fn nova_peaks_and_fades_by_t2() {
        let cx = Cx::new(crate::library::params(), &[], &[], 0.0).unwrap();
        let peak = nova_brightness(&cx, QUIET_DAYS + RISE_DAYS).unwrap();
        assert!((peak - 3.0).abs() < 0.01, "{peak}");
        let later = nova_brightness(&cx, QUIET_DAYS + RISE_DAYS + 30.0).unwrap();
        assert!((later - peak - 2.0).abs() < 0.01, "{later}");
        let before = nova_brightness(&cx, 1.0).unwrap();
        assert!((before - 15.0).abs() < 0.01, "{before}");
    }

    /// The power of the spin-down behind the dust gives the nebula the brightness that it has on the sky,
    /// V = 8.4 (SIMBAD; unverified).
    ///
    /// Terms: PH-18-020
    #[test]
    fn the_crab_is_as_bright_as_on_the_sky() {
        let spin = pulsar_luminosity_p_pdot(INERTIA, Time::new(0.0335), 4.2e-13)
            .unwrap()
            .value();
        let l = 550e-9;
        let flux = CRAB_OPTICAL * spin * crab_continuum(l) * crab_dust(l)
            / (4.0 * PI * CRAB_DISTANCE.powi(2));
        let m = -2.5 * (flux / V_ZERO).log10();
        assert!((m - 8.4).abs() < 0.5, "{m}");
    }

    /// The Crab pulsar loses some 4.6e31 W of its rotation (Hester 2008, 5e31 W; unverified). With
    /// the line of sight at the inclination of the pole one beam sweeps across it once a turn; with
    /// both near the equator the other pole adds an interpulse half a turn later.
    ///
    /// Terms: PH-18-020, PH-18-019
    #[test]
    fn crab_spins_down_and_blinks() {
        let l = pulsar_luminosity_p_pdot(INERTIA, Time::new(0.0335), 4.2e-13)
            .unwrap()
            .value();
        assert!((l / 4.6e31 - 1.0).abs() < 0.05, "{l}");
        let (alpha, zeta, w) = (60f64.to_radians(), 60f64.to_radians(), 10f64.to_radians());
        let on = pulse(0.0, alpha, zeta, w);
        let other = pulse(PI, alpha, zeta, w);
        let off = pulse(0.5 * PI, alpha, zeta, w);
        assert!(
            on > 5.0 && off < 0.01 * on && other < 0.01 * on,
            "{on} {off} {other}"
        );
        let right = 90f64.to_radians();
        let main = pulse(0.0, right, right, w);
        let inter = pulse(PI, right, right, w);
        assert!((inter / main - 1.0).abs() < 1e-9, "{main} {inter}");
    }
}
