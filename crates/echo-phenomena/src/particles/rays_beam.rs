//! Fine beam tube between Helmholtz coils.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::units::{Length, Time, Velocity};
use echo_em::discharges::spectra::{Line, line_spectrum};
use echo_em::plasma::particle::{ParticleState, Species, UniformField, boris_push};
use echo_em::plasma::{ElectricField, MagneticFluxDensity};
use echo_light::integrator::extended::VolumeEmission;
use echo_micro::radiation::beta::speed_over_c;
use echo_micro::radiation::{ELEMENTARY_CHARGE, SPEED_OF_LIGHT};

use super::{Grid, forward, lamp, thin_glass};
use crate::fields::cloud;
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, v};
use crate::{Cx, Group, Parts, Phenomenon, flat, input, phases, rgb};

/// Lines of helium struck by electrons of some 100 eV: wavelengths in nm (NIST), relative power
/// (unverified; the green line of the singlets leads at these energies).
const HELIUM: &[Line] = &[
    (388.86, 0.30),
    (447.15, 0.35),
    (471.31, 0.15),
    (492.19, 0.45),
    (501.57, 1.00),
    (587.56, 0.35),
    (667.82, 0.20),
];

/// Field in the middle of a pair of Helmholtz coils, T: `(4/5)^(3/2) μ0 N I / R`.
fn helmholtz(turns: f64, ampere: f64, radius: f64) -> f64 {
    0.8f64.powf(1.5) * 4e-7 * PI * turns * ampere / radius
}

/// Path of an electron that has passed `volts`, in the plane `x`, `y` from the origin along `+y`, turned
/// by `tilt` out of the plane, in the field `tesla` along `−z`. Ends after `length` metres.
///
/// Terms: PH-07-034, PH-21-005
fn path(volts: f64, tesla: f64, tilt: f64, length: f64, n: usize) -> Vec<V> {
    let c = SPEED_OF_LIGHT.value();
    let speed = c * speed_over_c(echo_core::units::Energy::new(volts * ELEMENTARY_CHARGE));
    let zero = MagneticFluxDensity::new(0.0);
    let field = UniformField {
        e: [ElectricField::new(0.0); 3],
        b: [zero, zero, MagneticFluxDensity::new(-tesla)],
    };
    let mut s = ParticleState {
        position: [Length::new(0.0); 3],
        velocity: [0.0, speed * tilt.cos(), speed * tilt.sin()].map(Velocity::new),
    };
    let dt = Time::new(length / speed / n as f64);
    let electron = Species::electron();
    let place = |s: &ParticleState| {
        let p = s.position.map(|x| x.value());
        v(p[0], p[1], p[2])
    };
    let mut out = vec![place(&s)];
    for _ in 0..n {
        s = boris_push(&electron, s, &field, dt);
        out.push(place(&s));
    }
    out
}

fn electron_beam_ring(cx: &Cx) -> Result<Parts, String> {
    let (bulb, coil, turns) = (0.085, 0.15, 130.0);
    let middle = v(0.0, 0.215, 0.0);
    let (volts, amp) = (cx.get("voltage"), cx.get("current"));
    let tesla = helmholtz(turns, amp, coil);
    // The gun stands left of the middle of the bulb and shoots upwards.
    let muzzle = middle + v(-0.047, 0.0, 0.0);
    let mut grid = Grid::new(
        middle - v(1.0, 1.0, 1.0) * bulb,
        middle + v(1.0, 1.0, 1.0) * bulb,
        9e-4,
    );
    // Light per metre: atoms per m³ at the pressure and 20 °C × cross-section for visible light × electrons
    // per second. The cross-section, 2e-22 m² at 200 eV, falls about as 1/U (unverified).
    let gas = cx.get("pressure") / (1.380_649e-23 * 293.15);
    let photons = cx.get("beam") * 1e-6 / ELEMENTARY_CHARGE * gas * 2e-22 * (200.0 / volts);
    let watts = photons * 6.626_07e-34 * 2.997_9e8 / 505e-9;
    let (n, long) = (3000, 0.9);
    let ds = long / n as f64;
    for (i, p) in path(volts, tesla, cx.get("tilt").to_radians(), long, n)
        .iter()
        .enumerate()
    {
        let at = muzzle + *p;
        let way = i as f64 * ds;
        // It ends on the glass or on the back of the gun.
        let gun = (at.x - muzzle.x).hypot(at.z - muzzle.z) < 0.0075
            && (-0.045..-0.002).contains(&(at.y - muzzle.y));
        if (at - middle).norm() > bulb - 0.002 || gun {
            break;
        }
        // Collisions with the gas spread the beam on its way (about 1 mm on a turn, unverified).
        grid.blob(at, watts * ds / (4.0 * PI), 9.5e-4 + 3e-3 * way);
    }
    let total: f64 = (360..=830)
        .map(|nm| line_spectrum(HELIUM, 2.0, f64::from(nm)))
        .sum::<f64>()
        * 1e-9;
    let field = Arc::new(grid.lattice()?);
    let glow = cloud((*field).clone(), flat(0.0), flat(0.0), phases::hg(0.0)?)?.with_emission(
        VolumeEmission::Field(
            field,
            rgb::sampled(|l| line_spectrum(HELIUM, 2.0, l.value() * 1e9) / total),
        ),
    );

    // Bulb with a neck below, in a black socket.
    let neck = 0.021;
    let low = -(neck / bulb).acos();
    let mut profile = vec![(neck, middle.y - bulb - 0.035)];
    profile.extend((0..=64).map(|i| {
        let a = low + (0.5 * PI - low) * f64::from(i) / 64.0;
        ((bulb * a.cos()).max(0.0), middle.y + bulb * a.sin())
    }));
    let glass = Surf::lathe(&profile, 128);
    let socket = Surf::lathe(
        &[
            (0.0, 0.03),
            (0.034, 0.03),
            (0.034, 0.075),
            (0.027, 0.099),
            (0.0, 0.099),
        ],
        64,
    );
    // Coils: enamelled wire between two rims, the axis along z.
    let (mut wire, mut rims) = (Surf::default(), Surf::default());
    let ring = |r0: f64, r1: f64, z0: f64, z1: f64| {
        let c = 1e-3;
        Surf::lathe(
            &[
                (r0, z0),
                (r1 - c, z0),
                (r1, z0 + c),
                (r1, z1 - c),
                (r1 - c, z1),
                (r0, z1),
                (r0, z0),
            ],
            160,
        )
    };
    for side in [-1.0, 1.0] {
        let z = side * 0.5 * coil;
        // Turns of 1.5 mm wire side by side.
        for k in 0..9 {
            let at = z + (f64::from(k) - 4.0) * 1.5e-3;
            for row in 0..4 {
                let r = coil + 7.5e-4 + f64::from(row) * 1.5e-3;
                let turn: Vec<(f64, f64)> = (0..=8)
                    .map(|i| {
                        let a = 2.0 * PI * f64::from(i) / 8.0;
                        (r + 7.5e-4 * a.cos(), at + 7.5e-4 * a.sin())
                    })
                    .collect();
                wire.add(Surf::lathe(&turn, 160));
            }
        }
        rims.add(ring(coil - 0.008, coil, z - 0.0085, z + 0.0085));
        for edge in [-1.0, 1.0] {
            let at = z + edge * 0.0085;
            rims.add(ring(coil - 0.008, coil + 0.0025, at - 0.0015, at + 0.0015));
        }
    }
    let place = |s: Surf| {
        let mut s = forward(s);
        s.map(|p| p + middle);
        s
    };
    let mut feet = Surf::default();
    for z in [-0.075, 0.075] {
        feet.add(Surf::block(
            v(-0.05, 0.03, z - 0.014),
            v(0.05, 0.062, z + 0.014),
            0.002,
        ));
    }
    let board = Surf::block(v(-0.19, 0.0, -0.125), v(0.19, 0.03, 0.125), 0.003);
    // Gun: a can with a hole, on two rods from the neck.
    let can = |r: f64, a: f64, b: f64| {
        let mut s = Surf::lathe(
            &[
                (0.0, a),
                (r, a),
                (r, b - 1e-3),
                (r - 1e-3, b),
                (0.0015, b),
                (0.0015, b - 0.004),
            ],
            48,
        );
        s.map(|p| p + muzzle);
        s
    };
    let mut gun = can(0.0065, -0.028, -0.002);
    gun.add(can(0.0065, -0.045, -0.0315));
    for x in [-0.004, 0.004] {
        gun.add(Surf::tube(
            &[
                v(x, 0.10, 0.0),
                v(x, 0.125, 0.0),
                muzzle + v(x, -0.07, 0.0),
                muzzle + v(x, -0.04, 0.0),
            ],
            12,
            |_| 9e-4,
        ));
    }
    Ok(Parts {
        primitives: vec![
            glass.round(thin_glass()?)?,
            socket.with(crate::stuff::glaze([0.02; 3], 0.2, 81)?)?,
            place(wire).round(crate::stuff::glaze([0.36, 0.09, 0.03], 0.12, 82)?)?,
            place(rims).with(crate::stuff::glaze([0.05; 3], 0.25, 83)?)?,
            feet.with(crate::stuff::glaze([0.05; 3], 0.25, 84)?)?,
            board.with(crate::stuff::walnut(0.6, 85)?)?,
            gun.with(crate::stuff::glaze([0.10; 3], 0.25, 86)?)?,
            lamp(v(-1.0, 1.2, 1.1), middle, 0.2, cx.get("lamp") * 1e-3)?,
        ],
        volumes: vec![glow],
        ..Parts::default()
    })
}

pub(in super::super) const ELECTRON_BEAM_RING: Phenomenon = Phenomenon {
    id: "electron_beam_ring",
    label: "磁場で輪になる電子線",
    group: Group::Electric,
    terms: &["PH-07-034", "PH-21-005", "PH-02-006"],
    about: "薄いヘリウムを入れた球の中の電子線が、二つのコイルの磁場で円を描き、当たった気体が青緑に光る。道筋は電子の運動方程式を解いたもの。線の強さの比、光る割合、線の広がりは照合していない値。部屋はほぼ真っ暗で、弱い灯りを一つ置いた",
    inputs: &[
        input("voltage", "加速電圧", "V", 200.0, 50.0, 500.0),
        input("current", "コイルの電流", "A", 1.3, 0.5, 4.0),
        input("tilt", "磁場に対する傾き", "°", 0.0, 0.0, 30.0),
        input("beam", "電子線の電流", "µA", 100.0, 1.0, 1000.0),
        input("pressure", "気体の圧力", "Pa", 1.0, 0.05, 5.0),
        input("lamp", "部屋の灯りの明るさ", "mW/(m² sr)", 1.2, 0.0, 1e6),
    ],
    duration: None,
    view: View::new([0.14, 0.30, 0.66], [0.0, 0.195, 0.0], 30.5, Light::Dark),
    build: electron_beam_ring,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// The circle has the radius `√(2 m U / e) / B` = 3.372e-6 √U / B; 130 turns of 15 cm give 0.78 mT/A.
    #[test]
    fn the_ring_has_the_radius_of_the_lorentz_force() {
        let b = helmholtz(130.0, 1.0, 0.15);
        assert!((b - 7.79e-4).abs() < 2e-6, "{b}");
        let p = path(200.0, 1e-3, 0.0, 0.4, 4000);
        let wide = p.iter().map(|q| q.x).fold(0.0, f64::max);
        let r = 3.3723e-6 * 200f64.sqrt() / 1e-3;
        assert!((0.5 * wide / r - 1.0).abs() < 2e-3, "{wide} {r}");
    }
}
