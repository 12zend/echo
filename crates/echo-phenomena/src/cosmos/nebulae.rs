//! Shells of gas that a dying star throws off: a planetary nebula and the remnant of a supernova.

use echo_core::math::Mat3;
use echo_core::units::{Mass, Time, Velocity};
use echo_cosmos::stellar::{expands_radius, white_dwarf_radius};

use super::{M_H, PC, SUN_MASS, YEAR, constants, field_stars, lines, planck_with, point, text};
use crate::gallery::{Light, View};
use crate::shapes::{V, noise, v};
use crate::{Cx, Parts};

/// Distance of the planetary nebula, like the Ring Nebula (about 790 pc; unverified).
const PN_DISTANCE: f64 = 790.0 * PC;
/// Distance of the remnant, like the Cygnus Loop (735 pc, Fesen et al. 2021; unverified).
const SNR_DISTANCE: f64 = 735.0 * PC;

pub(super) const PN_VIEW: View = View::new([0.0, 0.0, PN_DISTANCE], [0.0; 3], 0.075, Light::Void);
pub(super) const SNR_VIEW: View = View::new([0.0, 0.0, SNR_DISTANCE], [0.0; 3], 2.4, Light::Void);

/// Effective recombination coefficient of Hβ times its photon energy, 4π j / (n_e n_p) at 10⁴ K:
/// 1.24e-25 erg cm³ s⁻¹ (Osterbrock & Ferland 2006, Table 4.4, case B), W m³.
const HBETA: f64 = 1.24e-38;

/// Radius of a white dwarf, m.
pub(super) fn dwarf_radius(cx: &Cx, mass: f64) -> Result<f64, String> {
    let mu_e = cx.si("cosmos.stellar.mean_molecular_weight_electrons")?;
    let r_sun = cx.si("astro.sun.radius")?;
    Ok(
        white_dwarf_radius(Mass::new(mass * SUN_MASS), mu_e, SUN_MASS, r_sun)
            .map_err(text)?
            .value(),
    )
}

/// Planetary nebula.
pub(super) fn planetary_nebula(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let age = (cx.get("age") + 100.0 * cx.time) * YEAR;
    let speed = Velocity::new(cx.get("speed") * 1e3);
    let r = expands_radius(speed, Time::new(age)).map_err(text)?.value();
    // About 0.2 M☉ of ionised gas in the shell (Osterbrock & Ferland 2006, §11; unverified), spread
    // over a shell that holds most of it within ±15 % of its radius.
    let mass = 0.2 * SUN_MASS;
    let n_shell = mass / (1.4 * M_H) / (4.0 * std::f64::consts::PI * r * r * 0.3 * r);
    // A barrel along an axis 30° from the line of sight, like the Ring Nebula.
    let (s, c) = (-60f64).to_radians().sin_cos();
    let turn = Mat3::from_rows([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]);
    // Place in the shell: 1 at the middle of the rim.
    let place = |p: V| -> (f64, f64) {
        let q = turn.mul_vec(p) * (1.0 / r);
        let flat = q.x.hypot(q.z);
        // Ellipsoid 1.5 times longer along the axis, open at its ends.
        let s = flat.hypot(q.y / 1.5);
        let clumps = 1.0 + 0.8 * noise(seed + 3, q * 6.0, 3);
        // Most of the gas lies around the waist of the barrel; its ends are thin.
        let along = (q.y / 1.5) / s.max(1e-9);
        let waist = 0.12 + 0.88 * (1.0 - along * along).powi(2);
        (s / 0.88, clumps.max(0.15) * waist)
    };
    let density = |(s, clumps): (f64, f64)| -> f64 {
        let rim = (-((s - 1.0) / 0.13).powi(2)).exp();
        let inside = if s < 1.0 { 0.05 } else { 0.0 };
        let halo = 0.04 * (-(s - 1.0).max(0.0) / 0.4).exp() * f64::from(u8::from(s > 1.0));
        n_shell * (rim * clumps + inside + halo)
    };
    // Twice ionised oxygen near the star, singly ionised nitrogen at the ionisation front.
    let o3 = |s: f64| 1.0 / (1.0 + ((s - 1.0) / 0.05).exp());
    let n2 = |s: f64| (-((s - 1.05) / 0.08).powi(2)).exp();
    let e = 1.7 * r;
    // Lines relative to Hβ (drawn 8 nm wide, which keeps their colour and spares the noise of narrow
    // lines): Balmer decrement of case B, [O III] 5007/Hβ near 10 and [N II] 6584/Hα
    // near 1 in such nebulae (Osterbrock & Ferland 2006; unverified).
    let volumes = super::glowing(
        (v(-e, -e, -e), v(e, e, e)),
        141,
        5,
        |p| {
            let at = place(p);
            let (s, d) = (at.0, density(at));
            let j = HBETA / (4.0 * std::f64::consts::PI) * d * d;
            [j, j * o3(s), j * n2(s)]
        },
        [
            lines(&[(656.3, 2.86), (486.1, 1.0), (434.0, 0.47)], 8.0),
            lines(&[(500.7, 11.0), (495.9, 3.7), (468.6, 0.4)], 8.0),
            lines(
                &[(658.4, 4.5), (654.8, 1.5), (671.6, 0.6), (673.1, 0.5)],
                8.0,
            ),
        ],
    )?;
    // The white dwarf: a point with its real flux.
    let (h, c, k) = constants(cx)?;
    let rad = dwarf_radius(cx, cx.get("mass"))?;
    let t = cx.get("temperature");
    let eye = v(0.0, 0.0, PN_DISTANCE);
    let solid = std::f64::consts::PI * (rad / PN_DISTANCE).powi(2);
    let seeing = (0.5 * PN_VIEW.fov).to_radians() / 200.0;
    let mut primitives = vec![point(v(0.0, 0.0, 0.0), eye, seeing, |l| {
        solid * planck_with(h, c, k, l, t)
    })];
    primitives.extend(field_stars(cx, &PN_VIEW, 14.0, 21.0, 200, seed)?);
    Ok(Parts {
        primitives,
        volumes,
        ..Parts::default()
    })
}

/// Radius of the blast, m, at `t` (s) after the explosion of the energy `e` (J) with the ejecta of
/// the mass `m` (kg) into gas of the density `rho` (kg/m³). Free expansion at `√(2E/M)` first and the
/// self-similar blast of Sedov and Taylor, `1.15 (E t²/ρ)^⅕` for γ = 5/3, once the swept-up mass
/// passes that of the ejecta; the two are joined smoothly.
pub(super) fn blast_radius(e: f64, m: f64, rho: f64, t: f64) -> Result<f64, String> {
    let free = expands_radius(Velocity::new((2.0 * e / m).sqrt()), Time::new(t))
        .map_err(text)?
        .value();
    let sedov = 1.15 * (e * t * t / rho).powf(0.2);
    Ok((free.powi(-3) + sedov.powi(-3)).powf(-1.0 / 3.0))
}

/// Remnant of a supernova.
pub(super) fn supernova_remnant(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let e = cx.get("energy") * 1e44;
    let n0 = cx.get("density") * 1e6;
    let rho = 1.4 * M_H * n0;
    let t = (cx.get("age") + 500.0 * cx.time) * YEAR;
    let r = blast_radius(e, cx.get("ejecta") * SUN_MASS, rho, t)?;
    // A strong shock packs the gas four times: the swept-up sphere fits into a shell of R/12. It is
    // wrinkled, and dense clouds of the interstellar gas make the bright filaments.
    let wrinkle = |d: V| 1.0 + 0.035 * noise(seed + 5, d * 4.0, 4);
    // Sheets where the shock meets denser gas: the ridges of a noise, seen edge-on as filaments.
    let clouds = |p: V| {
        let q = p * (1.0 / r);
        let sheet = (1.0 - noise(seed + 9, q * 2.5, 3).abs()).powi(12);
        let patch = (0.5 + 0.6 * noise(seed + 13, q * 1.5, 2)).max(0.0);
        0.08 * patch + sheet * patch
    };
    let shell = |p: V, ahead: f64, width: f64| {
        let q = p.norm().max(1e-9 * r);
        let edge = r * wrinkle(p * (1.0 / q)) * (1.0 + ahead);
        let x = (q - edge) / (width * r);
        if x > 1.0 { 0.0 } else { (-(x * x)).exp() }
    };
    // Optical lines of radiative shocks: some 1e-35 W m³ per pair of particles (unverified).
    let shine_of = 1e-35 / (4.0 * std::f64::consts::PI) * (4.0 * n0).powi(2);
    let e = 1.15 * r;
    let volumes = super::glowing(
        (v(-e, -e, -e), v(e, e, e)),
        201,
        6,
        |p| {
            let c = clouds(p);
            if c <= 0.0 {
                return [0.0; 2];
            }
            [
                shine_of * shell(p, -0.01, 1.0 / 30.0) * c,
                // [O III] lies a little further out, where the gas behind the shock is still hot.
                0.6 * shine_of * shell(p, 0.0, 1.0 / 60.0) * c,
            ]
        },
        [
            lines(
                &[
                    (656.3, 1.0),
                    (658.4, 0.5),
                    (654.8, 0.17),
                    (671.6, 0.45),
                    (673.1, 0.35),
                    (486.1, 0.35),
                ],
                8.0,
            ),
            lines(&[(500.7, 1.0), (495.9, 0.33)], 8.0),
        ],
    )?;
    Ok(Parts {
        primitives: field_stars(cx, &SNR_VIEW, -8.6, 15.0, 700, seed)?,
        volumes,
        ..Parts::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sirius B, 1.018 M☉, has 0.0081 R☉ (Bond et al. 2017); the mass-radius law of Nauenberg gives
    /// it within a few per cent, and a typical white dwarf of 0.6 M☉ is near the size of the Earth.
    ///
    /// Terms: PH-18-044
    #[test]
    fn white_dwarfs_are_as_large_as_the_earth() {
        let cx = Cx::new(crate::library::params(), &[], &[], 0.0).unwrap();
        let sirius = dwarf_radius(&cx, 1.018).unwrap() / 6.957e8;
        assert!((sirius / 0.0081 - 1.0).abs() < 0.08, "{sirius}");
        let typical = dwarf_radius(&cx, 0.6).unwrap();
        assert!((typical / 6.371e6 - 1.0).abs() < 0.5, "{typical}");
    }

    /// The Sedov–Taylor radius of 10⁴⁴ J in gas of 1 cm⁻³ after 10⁴ years is about 12.5 pc, it grows
    /// as t^⅖, and early on the ejecta coast at √(2E/M).
    ///
    /// Terms: PH-18-018
    #[test]
    fn blast_follows_sedov_and_taylor() {
        let rho = 1.4 * M_H * 1e6;
        let m = 1.4 * SUN_MASS;
        let late = blast_radius(1e44, m, rho, 1e4 * YEAR).unwrap();
        let sedov = 1.15 * (1e44 * (1e4 * YEAR).powi(2) / rho).powf(0.2);
        assert!((late / sedov - 1.0).abs() < 0.02, "{late} {sedov}");
        assert!((late / PC - 12.5).abs() < 1.0, "{}", late / PC);
        let later = blast_radius(1e44, m, rho, 2e4 * YEAR).unwrap();
        assert!((later / late - 2f64.powf(0.4)).abs() < 0.01);
        let early = blast_radius(1e44, m, rho, 20.0 * YEAR).unwrap();
        let coast = (2.0 * 1e44 / m).sqrt() * 20.0 * YEAR;
        assert!((early / coast - 1.0).abs() < 0.02, "{early} {coast}");
    }

    /// A shell of 25 km/s after 7000 years has 0.18 pc, as the Ring Nebula (about 0.2 pc at 790 pc).
    #[test]
    fn shell_grows_with_its_speed() {
        let r = expands_radius(Velocity::new(25e3), Time::new(7000.0 * YEAR))
            .unwrap()
            .value();
        assert!((r / PC - 0.179).abs() < 0.005, "{}", r / PC);
    }
}
