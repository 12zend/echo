//! Stars that flare and blink: a classical nova and the pulsar in the middle of the Crab Nebula.

use std::f64::consts::{PI, TAU};

use echo_core::units::{Length, Time};
use echo_cosmos::stellar::{
    apparent_magnitude, nova_magnitude, pulsar_luminosity_p_pdot, pulse_phase,
};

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
/// The nebula from the Earth, some eight minutes of arc.
pub(super) const CRAB_VIEW: View =
    View::new([0.0, 0.0, CRAB_DISTANCE], [0.0; 3], 0.135, Light::Void);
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
    // Optical synchrotron light: about 2.5 % of the spin-down power falls between 360 and 830 nm
    // (the optical luminosity of the Crab, some 1.3e30 W against 4.6e31 W; Hester 2008; unverified).
    // The spectrum F_ν ∝ ν^−0.8 is F_λ ∝ λ^−1.2.
    let optical = 0.025 * spin;
    let synchro = {
        let norm: f64 = (360..830)
            .map(|nm| ((f64::from(nm) + 0.5) * 1e-9 / 550e-9).powf(-1.2) * 1e-9)
            .sum();
        rgb::sampled(move |l| (l.value() / 550e-9).powf(-1.2) / norm)
    };
    // The nebula: an ellipsoid of 4.4 by 2.9 pc (Hester 2008; unverified), the synchrotron light
    // filling it, brighter towards the pulsar; filaments of gas on its outer shell glow in Hα,
    // [N II], [S II], [O I], He I and a little [O III] with some 0.3 of the optical synchrotron
    // power (unverified).
    let (a, b) = (2.2 * PC, 1.45 * PC);
    let turn = |p: V| -> V {
        // Long axis 125° from north on the sky.
        let (s, c) = (35f64).to_radians().sin_cos();
        v(c * p.x + s * p.y, -s * p.x + c * p.y, p.z)
    };
    let shape = |p: V| -> f64 {
        let q = turn(p);
        let wob = 1.0 + 0.08 * noise(seed + 2, q * (1.0 / PC), 3);
        (q.x / a).hypot(q.y / b).hypot(q.z / b) / wob
    };
    // Volume of the ellipsoid and the shell, for the normalisation.
    let vol = 4.0 / 3.0 * PI * a * b * b;
    let filament_power = 0.3 * optical;
    let e = 1.2 * a;
    let volumes = super::glowing(
        (v(-e, -e, -e), v(e, e, e)),
        161,
        4,
        |p| {
            let s = shape(p);
            if s > 1.15 {
                return [0.0; 2];
            }
            let inside = 1.0 / (1.0 + ((s - 0.95) / 0.03).exp());
            // Brighter towards the middle, where the electrons are fresh.
            let core = 0.6 + 2.0 * (-(s / 0.35).powi(2)).exp();
            let wisps = 1.0 + 0.25 * noise(seed + 4, turn(p) * (3.0 / PC), 3);
            let j_sync = optical / (4.0 * PI * vol) * inside * core * wisps / 1.25;
            let q = turn(p) * (1.0 / PC);
            let sheet = (1.0 - noise(seed + 9, q * 3.0, 3).abs()).powi(20);
            let rim = (-((s - 0.92) / 0.09).powi(2)).exp();
            let j_fil = filament_power / (4.0 * PI * vol * 0.035) * sheet * rim;
            [j_sync, j_fil]
        },
        [
            synchro,
            lines(
                &[
                    (656.3, 0.35),
                    (658.4, 0.2),
                    (654.8, 0.07),
                    (671.6, 0.1),
                    (673.1, 0.08),
                    (630.0, 0.08),
                    (587.6, 0.06),
                    (500.7, 0.05),
                    (495.9, 0.02),
                ],
                8.0,
            ),
        ],
    )?;
    // The pulsar: V of 16.5 on average (Percival et al. 1993; unverified), a flat spectrum in F_ν.
    let phase = pulse_phase(cx.time, period, 0.0).map_err(text)?;
    let now = pulse(phase, alpha, zeta, width);
    let m = 16.5;
    let eye = v(0.0, 0.0, CRAB_DISTANCE);
    let seeing = (0.5 * CRAB_VIEW.fov).to_radians() / 180.0;
    let mut primitives = vec![point(v(0.0, 0.0, 0.0), eye, seeing, move |l| {
        now * V_ZERO * 10f64.powf(-0.4 * m) * (550e-9 / l).powi(2)
    })];
    primitives.extend(field_stars(cx, &CRAB_VIEW, -5.8, 19.0, 300, seed)?);
    Ok(Parts {
        primitives,
        volumes,
        ..Parts::default()
    })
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
