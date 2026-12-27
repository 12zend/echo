//! A cluster of galaxies whose dark matter bends the light of a galaxy far behind it into arcs.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::math::Mat3;
use echo_core::rng::Rng;
use echo_core::units::{Frequency, Mass};
use echo_cosmos::cosmology::{critical_density, hubble_e2, nfw_from_mass_concentration};
use echo_light::integrator::extended::{Bender, VolumeEmission};

use super::galaxies::{distances, redshifted};
use super::{PC, SUN_MASS, constants, glowing, grid, planck_with, text};
use crate::fields::{cloud, tabulate};
use crate::gallery::{Light, View};
use crate::shapes::{V, noise, v};
use crate::{Cx, Parts, flat, phases, rgb};

const KPC: f64 = 1e3 * PC;
const MPC: f64 = 1e6 * PC;
/// Luminosity of the Sun, W (IAU 2015 B3).
const SUN_LUMINOSITY: f64 = 3.828e26;

/// Looking along −z from the origin, 1.6′ high.
pub(super) const VIEW: View = View::new([0.0; 3], [0.0, 0.0, -MPC], 0.027, Light::Void);

/// Halo of the cluster: `(rho_s, r_s)` of the NFW profile at the redshift `zl`.
pub(super) fn halo(cx: &Cx, mass: f64, c200: f64, zl: f64) -> Result<(f64, f64), String> {
    let g = cx.si("const.G")?;
    let h0 = Frequency::new(cx.si("cosmos.cosmology.h0")?);
    let e2 = hubble_e2(
        1.0 / (1.0 + zl),
        cx.si("cosmos.cosmology.omega_m")?,
        cx.si("cosmos.cosmology.w0")?,
        cx.si("cosmos.cosmology.wa")?,
    )
    .map_err(text)?;
    let rho = critical_density(h0, g).map_err(text)?.value() * e2;
    nfw_from_mass_concentration(Mass::new(mass), c200, rho).map_err(text)
}

/// Potential of an NFW halo, `−4π G ρ_s r_s³ ln(1 + r/r_s)/r` (J/kg).
pub(super) fn potential(g: f64, (rho_s, r_s): (f64, f64), r: f64) -> f64 {
    let x = (r / r_s).max(1e-6);
    -4.0 * PI * g * rho_s * r_s * r_s * (1.0 + x).ln() / x
}

/// Distances of the lens: `(D_l, D_s, D_ls)`, angular diameter distances of a flat universe.
pub(super) fn lens_distances(cx: &Cx, zl: f64, zs: f64) -> Result<(f64, f64, f64), String> {
    let (ml, dl) = distances(cx, zl)?;
    let (ms, ds) = distances(cx, zs)?;
    Ok((dl, ds, (ms - ml) / (1.0 + zs)))
}

/// Lensing cluster.
pub(super) fn lensed_arcs(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let g = cx.si("const.G")?;
    let c = cx.si("const.c")?;
    let (zl, zs) = (cx.get("zl"), cx.get("zs").max(cx.get("zl") + 0.1));
    let nfw = halo(
        cx,
        cx.get("mass") * 1e15 * SUN_MASS,
        cx.get("concentration"),
        zl,
    )?;
    let (dl, ds, dls) = lens_distances(cx, zl, zs)?;
    // In the flat scene the source stands where the ratio D_ls/D_s, and with it every angle, is kept.
    let far = dl / (1.0 - dls / ds);
    let stretch = far / ds;
    // Weak gravity bends light as a medium of the index n = 1 − 2Φ/c² does.
    // Along the line of sight the field ends at ±1.5 Mpc, near the virial radius; the bending from
    // beyond is left out (some per cent).
    let (side, deep) = (0.45 * MPC, 1.5 * MPC);
    let middle = v(0.0, 0.0, -dl);
    let base = -2.0 * potential(g, nfw, 3.0 * deep) / (c * c);
    let (field, map) = grid(
        (middle - v(side, side, deep), middle + v(side, side, deep)),
        [161, 161, 41],
        |p| -2.0 * potential(g, nfw, (p - middle).norm()) / (c * c) - base,
    )?;
    let bender = Bender::Index {
        to_local: map,
        field: Arc::new(field),
    };
    let (h, cc, k) = constants(cx)?;
    let rng = Rng::new(seed, 0x1E45);
    // Galaxies of the cluster: old stars, a giant in the middle and members around it within some
    // 250 kpc (unverified), with Hernquist profiles.
    let old =
        move |l: f64| planck_with(h, cc, k, l, 4500.0) / planck_with(h, cc, k, 550e-9, 4500.0);
    let members: Vec<(V, f64, f64)> = std::iter::once((middle, 25.0 * KPC, 4e11))
        .chain((0..18u32).map(|i| {
            let u = |j| rng.uniform_f64(i, 0, j);
            let (r, a) = (250.0 * KPC * u(0).sqrt(), 2.0 * PI * u(1));
            let p = middle + v(r * a.cos(), r * a.sin(), (u(2) - 0.5) * 200.0 * KPC);
            (p, (2.0 + 4.0 * u(3)) * KPC, 2e10 * (1.0 + 4.0 * u(4)))
        }))
        .collect();
    let cluster_light = rgb::sampled(move |l| redshifted(old, zl, l.value()) / 400e-9);
    let mut volumes = Vec::new();
    for (p, a, l) in &members {
        let e = 6.0 * a;
        let (lo, hi) = (*p - v(e, e, e), *p + v(e, e, e));
        let f = tabulate(lo, hi, 41, |q| {
            let s = (q - *p).norm().max(0.02 * a);
            // The light is cut off smoothly before the edge of the box.
            let edge = (1.0 - (s / e).powi(2)).max(0.0).powi(2);
            l * SUN_LUMINOSITY * a / (2.0 * PI * s * (s + a).powi(3)) / (4.0 * PI) * edge
        })?;
        volumes.push(
            cloud(f.clone(), flat(0.0), flat(0.0), phases::hg(0.0)?)?
                .with_emission(VolumeEmission::Field(Arc::new(f), cluster_light.clone())),
        );
    }
    // The source: a young disc of 3 kpc full of clumps of new stars, 1e11 L☉ like a luminous
    // starburst, turned 40° (unverified).
    let offset = cx.get("offset") / 206_265.0 * far;
    let centre = v(offset, 0.4 * offset, -far);
    let rd = 3.0 * KPC * stretch;
    let (s4, c4) = 40f64.to_radians().sin_cos();
    let turn = Mat3::from_rows([[1.0, 0.0, 0.0], [0.0, c4, -s4], [0.0, s4, c4]]);
    let young =
        move |l: f64| planck_with(h, cc, k, l, 15000.0) / planck_with(h, cc, k, 550e-9, 15000.0);
    let source_light = rgb::sampled(move |l| redshifted(young, zs, l.value()) / 400e-9);
    let e = 4.0 * rd;
    volumes.extend(glowing(
        (centre - v(e, e, e), centre + v(e, e, e)),
        81,
        2,
        |q| {
            let p = turn.mul_vec(q - centre);
            let r = p.x.hypot(p.y);
            let z0 = 0.1 * rd;
            let clumps = (0.4 + 0.8 * noise(seed + 31, p * (2.5 / rd), 2))
                .max(0.0)
                .powi(2);
            let disc =
                (-r / rd).exp() / (2.0 * PI * rd * rd) / (2.0 * z0 * (p.z / z0).cosh().powi(2));
            [1e11 * SUN_LUMINOSITY * disc * clumps / (4.0 * PI) / stretch]
        },
        [source_light],
    )?);
    Ok(Parts {
        volumes,
        benders: vec![bender],
        ..Parts::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bending by the gradient of the potential along the line of sight equals the bending of the
    /// projected mass inside the impact parameter, `4 G M(<b) / (c² b)`; the Einstein radius it gives
    /// is that of `echo-cosmos` for that mass, and for a cluster of 1e15 M☉ at z = 0.3 some ten to
    /// forty arcseconds, as the arcs of real clusters show.
    ///
    /// Terms: PH-18-025, PH-18-006
    #[test]
    fn einstein_radius_of_a_cluster() {
        let cx = Cx::new(crate::library::params(), &[], &[], 0.0).unwrap();
        let (g, c) = (6.674_30e-11, 299_792_458.0);
        let nfw = halo(&cx, 1e15 * SUN_MASS, 6.0, 0.3).unwrap();
        let (dl, ds, dls) = lens_distances(&cx, 0.3, 1.5).unwrap();
        // Deflection from the field, along a straight line out to 20 Mpc on both sides.
        let bend = |b: f64| {
            let dz = 2.0 * KPC;
            (-10_000..10_000)
                .map(|i| {
                    let z = (f64::from(i) + 0.5) * dz;
                    let e = 1e-3 * b;
                    let grad = (potential(g, nfw, (b + e).hypot(z))
                        - potential(g, nfw, (b - e).hypot(z)))
                        / (2.0 * e);
                    2.0 / (c * c) * grad * dz
                })
                .sum::<f64>()
        };
        // Einstein radius: θ = α(θ D_l) D_ls / D_s.
        let mut theta = 1e-4;
        for _ in 0..200 {
            theta = 0.5 * theta + 0.5 * bend(theta * dl) * dls / ds;
        }
        let arcsec = theta * 206_265.0;
        assert!((8.0..45.0).contains(&arcsec), "{arcsec}");
        // Mass in the cylinder of that radius, from the density.
        let b = theta * dl;
        let (rho_s, r_s) = nfw;
        let mut mass = 0.0;
        let n = 400;
        for i in 0..n {
            let rr = (f64::from(i) + 0.5) / f64::from(n) * b;
            let column: f64 = (-20_000..20_000)
                .map(|j| {
                    let z = (f64::from(j) + 0.5) * 1.0 * KPC;
                    let x = rr.hypot(z) / r_s;
                    rho_s / (x * (1.0 + x).powi(2)) * KPC
                })
                .sum();
            mass += column * 2.0 * PI * rr * b / f64::from(n);
        }
        let check = echo_cosmos::cosmology::einstein_radius(
            Mass::new(mass),
            echo_core::units::Length::new(dl),
            echo_core::units::Length::new(ds),
            echo_core::units::Length::new(dls),
            g,
            c,
        )
        .unwrap();
        assert!((check / theta - 1.0).abs() < 0.05, "{check} {theta}");
    }
}
