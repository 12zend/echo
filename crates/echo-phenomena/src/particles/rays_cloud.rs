//! Diffusion cloud chamber.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::{Density, Energy, Mass};
use echo_micro::radiation::alpha::alpha_energy_nonrel;
use echo_micro::radiation::beta::{beta_spectrum_density, electron_rest_energy};
use echo_micro::radiation::compton::{klein_nishina_differential, recoil_energy};
use echo_micro::radiation::stopping::{Medium, bethe_bloch};
use echo_micro::radiation::{ATOMIC_MASS_UNIT, ELECTRON_MASS, ELEMENTARY_CHARGE, MEV_IN_J};

use super::{Grid, thin_glass};
use crate::fields::cloud;
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, noise, perpendicular, v};
use crate::surfaces::{matte, metal};
use crate::{Cx, Group, Parts, Phenomenon, flat, input, phases, rgb};

/// Energy per ion pair in air, J: 34 eV (ICRU 31; unverified).
const PER_PAIR: f64 = 34.0 * ELEMENTARY_CHARGE;
/// Diffusion of alcohol vapour in air, m² s⁻¹ (about 1e-5; unverified).
const VAPOUR_DIFFUSION: f64 = 1.0e-5;
/// Diffusion of ions in air, m² s⁻¹, and the time until they are caught in drops, s (unverified).
const ION_DIFFUSION: (f64, f64) = (3.0e-6, 0.02);
/// Density of liquid isopropanol near −25 °C, kg m⁻³ (unverified).
const ALCOHOL: f64 = 820.0;
/// Radiation length of air, kg m⁻² (Particle Data Group).
const RADIATION_LENGTH: f64 = 366.2;

/// Air at the temperature `kelvin` and 1 atm. Mean excitation energy 85.7 eV (NIST ESTAR).
fn cold_air(kelvin: f64) -> Medium {
    Medium {
        z: 7.226,
        a_g_per_mol: 14.475,
        i_mean: Energy::new(85.7 * ELEMENTARY_CHARGE),
        density: Density::new(101_325.0 * 0.028_96 / (8.314_46 * kelvin)),
    }
}

/// Energy lost per metre, J/m. Bethe's formula ends where the particle is as slow as the electrons of the
/// atoms: the loss of alpha particles in air is greatest near 0.75 MeV (NIST ASTAR; unverified), 0.19 MeV
/// per nucleon. Below that it goes with the speed (Lindhard).
fn loss(energy: f64, mass: Mass, charge: f64, air: &Medium) -> f64 {
    let floor = 0.19 * MEV_IN_J * mass.value() / ATOMIC_MASS_UNIT.value();
    // For electrons the formula holds down to about 1 keV.
    let floor = floor.max(1.0e-3 * MEV_IN_J);
    let at = |e: f64| bethe_bloch(Energy::new(e), mass, charge, air) * air.density.value();
    if energy >= floor {
        at(energy)
    } else {
        at(floor) * (energy / floor).max(0.0).sqrt()
    }
}

/// Energy that an alpha particle leaves on each step of `ds` until it stops.
fn alpha_steps(start: f64, air: &Medium, ds: f64) -> Vec<f64> {
    let mass = Mass::new(4.0015 * ATOMIC_MASS_UNIT.value());
    let mut e = start;
    let mut out = Vec::new();
    while e > 1e-3 * MEV_IN_J && out.len() < 100_000 {
        let d = (loss(e, mass, 2.0, air) * ds).min(e);
        out.push(d);
        e -= d;
    }
    out
}

/// Vapour above saturation, kg m⁻³, at the supersaturation `s` over isopropanol at `celsius`. Vapour
/// pressure by Antoine's equation (Lange's Handbook constants; used below their range, unverified).
///
/// Terms: PH-06-044
fn excess(s: f64, celsius: f64) -> f64 {
    let p = 133.322 * 10f64.powf(8.117_78 - 1580.92 / (219.61 + celsius));
    (s - 1.0) * p * 0.060_1 / (8.314_46 * (celsius + 273.15))
}

/// Radius (m) of the drops `age` seconds after the particle, with `ions` per metre of track. Each takes the
/// vapour that diffuses to it, `r² = 2 D Δρ t / ρ`, but together they cannot take more than there is
/// within the reach `√(4 D t)` of the track.
///
/// Terms: PH-06-044
fn drop_radius(age: f64, ions: f64, excess: f64) -> f64 {
    let alone = (2.0 * VAPOUR_DIFFUSION * excess * age / ALCOHOL).powf(1.5);
    let share = excess * 4.0 * PI * VAPOUR_DIFFUSION * age / ions * 3.0 / (4.0 * PI * ALCOHOL);
    (alone * share / (alone + share)).cbrt()
}

/// Way that drops have fallen: Stokes' speed `2 ρ g r² / 9 μ` with `r²` growing evenly.
fn fallen(age: f64, radius: f64, gravity: f64) -> f64 {
    2.0 * ALCOHOL * gravity * radius * radius / (9.0 * 1.6e-5) * 0.5 * age
}

struct Mist<'a> {
    grid: Grid,
    rng: Rng,
    excess: f64,
    gravity: f64,
    top: f64,
    drift: f64,
    seed: u64,
    air: &'a Medium,
}

impl Mist<'_> {
    /// Drops of a piece of track at `p` that got `energy` over `ds`.
    fn wet(&mut self, p: V, energy: f64, ds: f64, age: f64) {
        if p.y < 0.0 || p.y > self.top || age <= 0.0 {
            return;
        }
        let ions = energy / PER_PAIR;
        let r = drop_radius(age, (ions / ds).max(1.0), self.excess);
        // The air creeps: slow whirls, random.
        let q = p * 14.0;
        let s = self.seed + 7;
        let creep = v(noise(s, q, 2), 0.0, noise(s + 1, q, 2)) * (self.drift * age);
        let at = p + creep - v(0.0, fallen(age, r, self.gravity), 0.0);
        if at.y < 0.0 {
            return;
        }
        let (d, t) = ION_DIFFUSION;
        let sigma = (2.0 * d * t.min(age)).sqrt().max(0.9 * self.grid.step);
        // A drop much larger than the wavelength takes twice its area out of the light.
        self.grid.blob(at, ions * 2.0 * PI * r * r, sigma);
    }

    /// Track of an electron: bent again and again by nuclei (Highland's formula), with its ions in
    /// clusters.
    fn electron(&mut self, key: u32, from: V, along: V, energy: f64, age: f64) {
        let ds = 5e-4;
        let (mut p, mut d, mut e) = (from, along, energy);
        for i in 0..4000u32 {
            let rng = self.rng;
            let u = |k| rng.uniform_f64(key, i, k);
            let lost = (loss(e, ELECTRON_MASS, 1.0, self.air) * ds).min(e);
            // Few collisions with many ions each: the number of a cluster falls as 1/n².
            let cluster = (1.0 / u(0).max(0.01)) / 5.6;
            self.wet(p, lost * cluster, ds, age);
            e -= lost;
            if e < 1e-3 * MEV_IN_J
                || p.x.abs() > 0.2
                || p.z.abs() > 0.2
                || !(-0.02..0.05).contains(&p.y)
            {
                return;
            }
            let mc2 = electron_rest_energy();
            let pv = e * (e + 2.0 * mc2) / (e + mc2);
            let x = ds * self.air.density.value() / RADIATION_LENGTH;
            let theta = 13.6 * MEV_IN_J / pv * x.sqrt() * (1.0 + 0.038 * x.ln());
            let (r, a) = ((-2.0 * (1.0 - u(1)).ln()).sqrt(), 2.0 * PI * u(2));
            let side = perpendicular(d);
            d = (d + (side * a.cos() + d.cross(side) * a.sin()) * (theta * r)).normalized();
            p = p + d * ds;
        }
    }
}

fn anywhere(u: f64, w: f64) -> V {
    let y = 2.0 * u - 1.0;
    let (s, c) = (2.0 * PI * w).sin_cos();
    let q = (1.0 - y * y).sqrt();
    v(q * c, y, q * s)
}

/// Value below which the share `u` of the density `f` on `[0, 1]` lies.
fn draw(u: f64, f: impl Fn(f64) -> f64) -> f64 {
    let n = 400;
    let at = |i: usize| (i as f64 + 0.5) / f64::from(n as u32);
    let sum: f64 = (0..n).map(|i| f(at(i))).sum();
    let mut left = u * sum;
    for i in 0..n {
        left -= f(at(i));
        if left <= 0.0 {
            return at(i);
        }
    }
    1.0
}

fn cloud_chamber(cx: &Cx) -> Result<Parts, String> {
    let (hx, hz, high) = (0.115, 0.085, 0.09);
    let celsius = -25.0;
    let air = cold_air(celsius + 273.15);
    let top = 1e-3 * cx.get("layer");
    let seed = cx.count("seed") as u64;
    let plate = 0.018;
    let tip = v(-0.02, 0.45 * top, 0.012);
    let mut mist = Mist {
        grid: Grid::new(v(-hx, 0.0, -hz), v(hx, top, hz), 3.5e-4),
        rng: Rng::new(seed, 0xC10D),
        excess: excess(cx.get("supersaturation"), celsius),
        gravity: cx.si("env.planet.surface_gravity")?,
        top,
        drift: 0.0025,
        seed,
        air: &air,
    };
    // Events come at random times with a constant chance; the drops of older ones have fallen down.
    let memory = 3.0;
    let events = |kind: u32, rate: f64, rng: &Rng| -> Vec<(u32, f64)> {
        // Whole seconds hold their events, so that a later picture has the same ones.
        let now = cx.time + 100.0;
        let first = (now - memory).floor() as u32;
        let mut out = Vec::new();
        for second in first..=now as u32 {
            let mut t = f64::from(second);
            for k in 0..2000 {
                t -= (1.0 - rng.uniform_f64(kind, second, k)).ln() / rate.max(1e-9);
                if t >= f64::from(second + 1) || t > now {
                    break;
                }
                out.push((kind << 24 | second << 12 | k, now - t));
            }
        }
        out
    };
    let rng = Rng::new(seed, 0xDECA);
    // Alpha particles of the source on the tip of the needle: all with the same energy.
    let q = Energy::new(cx.si("micro.radiation.alpha.q_value")?);
    let ds = 2e-4;
    let steps = alpha_steps(alpha_energy_nonrel(q, 222.0).value(), &air, ds);
    for (key, age) in events(1, cx.get("alpha"), &rng) {
        let d = anywhere(rng.uniform_f64(key, 1, 0), rng.uniform_f64(key, 1, 1));
        for (i, e) in steps.iter().enumerate() {
            mist.wet(tip + d * (0.0015 + i as f64 * ds), *e, ds, age);
        }
    }
    // Electrons of a beta source at the same place: every energy up to Q.
    let q = cx.si("micro.radiation.beta.q_value")?;
    for (key, age) in events(2, cx.get("beta"), &rng) {
        let u = |k| rng.uniform_f64(key, 2, k);
        let e = q * draw(u(0), |x| {
            beta_spectrum_density(Energy::new(q), Energy::new(x * q), 7.0)
        });
        mist.electron(key, tip, anywhere(u(1), u(2)), e, age);
    }
    // Electrons that gamma rays of potassium in the walls (1.461 MeV) knock out of the air and the glass.
    let photon = Energy::new(1.461 * MEV_IN_J);
    for (key, age) in events(3, cx.get("gamma"), &rng) {
        let u = |k| rng.uniform_f64(key, 3, k);
        let theta = PI
            * draw(u(0), |x| {
                klein_nishina_differential(photon, PI * x) * (PI * x).sin()
            });
        let e = recoil_energy(photon, theta).value();
        let at = v(hx * (2.0 * u(1) - 1.0), top * u(2), hz * (2.0 * u(3) - 1.0));
        mist.electron(key, at, anywhere(u(4), u(5)), e, age);
    }
    // Muons of the cosmic rays: 1 per cm² and minute, falling off as cos² from the zenith (Particle Data
    // Group). They hardly bend: 4 GeV.
    let wide = 0.35;
    let muons = cx.get("muons") * 1e4 / 60.0 * (2.0 * wide) * (2.0 * wide);
    let mass = Mass::new(1.883_531_6e-28);
    let lost = loss(4000.0 * MEV_IN_J, mass, 1.0, &air);
    for (key, age) in events(4, muons, &rng) {
        let u = |k| rng.uniform_f64(key, 4, k);
        // Through a level surface the angles go as cos³θ sinθ.
        let c = u(0).powf(0.25).max(0.02);
        let (s, a) = ((1.0 - c * c).sqrt(), 2.0 * PI * u(1));
        let d = v(s * a.cos(), c, s * a.sin());
        let foot = v(wide * (2.0 * u(2) - 1.0), 0.0, wide * (2.0 * u(3) - 1.0));
        let ds = 4e-4;
        for i in 0..(top / c / ds) as u32 {
            let p = foot + d * (f64::from(i) * ds);
            if p.x.abs() < hx && p.z.abs() < hz {
                let cluster = 1.0 / rng.uniform_f64(key, 100 + i, 0).max(0.01) / 5.6;
                mist.wet(p, lost * ds * cluster, ds, age);
            }
        }
    }
    let lift = |p: V| p + v(0.0, plate, 0.0);
    mist.grid.lo = lift(mist.grid.lo);
    let drops = cloud(
        mist.grid.lattice()?,
        flat(0.0),
        flat(1.0),
        phases::drops(8e-6, 0.3)?,
    )?;

    // Black flock (reflects 0.4 %, unverified) on a cold metal plate, a box of glass, a strip of light along the far wall under a hood.
    let black = Surf::cuboid(v(-hx, 0.0, -hz), v(hx, plate, hz));
    let mut walls = Surf::default();
    let (a, b) = (plate, plate + high);
    for (p, u, w) in [
        (v(-hx, a, hz), v(2.0 * hx, 0.0, 0.0), v(0.0, b - a, 0.0)),
        (v(hx, a, hz), v(0.0, 0.0, -2.0 * hz), v(0.0, b - a, 0.0)),
        (v(-hx, a, -hz), v(0.0, 0.0, 2.0 * hz), v(0.0, b - a, 0.0)),
        (v(hx, a, -hz), v(-2.0 * hx, 0.0, 0.0), v(0.0, b - a, 0.0)),
        (v(-hx, b, hz), v(2.0 * hx, 0.0, 0.0), v(0.0, 0.0, -2.0 * hz)),
    ] {
        walls.add(Surf::grid(1, 1, false, |s, t| p + u * s + w * t));
    }
    let mut rim = Surf::default();
    let e = 0.004;
    for (x0, x1, z0, z1) in [
        (-hx - e, hx + e, hz, hz + e),
        (-hx - e, hx + e, -hz - e, -hz),
        (-hx - e, -hx, -hz, hz),
        (hx, hx + e, -hz, hz),
    ] {
        rim.add(Surf::block(v(x0, 0.0, z0), v(x1, plate + 0.006, z1), 8e-4));
    }
    let z = -hz + 0.006;
    let strip = Surf::grid(1, 1, false, |u, w| {
        v(0.95 * hx * (2.0 * u - 1.0), plate + 0.002 + 0.008 * w, z)
    });
    let hood = Surf::block(
        v(-0.99 * hx, plate + 0.0108, -hz + 0.001),
        v(0.99 * hx, plate + 0.012, z + 0.019),
        3e-4,
    );
    // Needle through the wall with the source on its tip.
    let from = lift(v(-hx - 0.012, tip.y + 0.012, 0.03));
    let needle = Surf::tube(
        &[from, lift(tip)],
        20,
        |i| if i == 0 { 7e-4 } else { 3.5e-4 },
    );
    let cork = Surf::tube(&[from, from + (lift(tip) - from) * 0.16], 32, |_| 0.004);
    Ok(Parts {
        primitives: vec![
            black.with(matte([0.004; 3]))?,
            walls.with(thin_glass()?)?,
            rim.with(crate::stuff::glaze([0.03; 3], 0.3, 92)?)?,
            strip.with(
                matte([0.5; 3])
                    .with_emission_spectrum(rgb::sampled(|l| 3.0e9 * rgb::d65(l) / 100.0)),
            )?,
            hood.with(matte([0.03; 3]))?,
            needle.round(metal("Fe", 0.15)?)?,
            cork.with(matte([0.35, 0.2, 0.1]))?,
        ],
        volumes: vec![drops],
        ..Parts::default()
    })
}

pub(in super::super) const CLOUD_CHAMBER: Phenomenon = Phenomenon {
    id: "cloud_chamber",
    label: "霧箱",
    group: Group::Electric,
    terms: &["PH-02-023", "PH-02-024", "PH-02-051", "PH-06-044"],
    about: "冷えた黒い板の上の過飽和なアルコールの蒸気が、粒子の通り道のイオンに集まって滴の筋になる。針の先の線源からアルファ線（同じ長さの太い筋）とベータ線（曲がる細い筋）が出て、壁のガンマ線がはじいた電子と宇宙線のミュー粒子が混じるが、アルファ線よりずっと淡く、明るく写さないとほとんど見えない。筋の濃さは失ったエネルギー、滴の大きさは蒸気の拡散、消え方は滴の落下で決まる。起きる時刻・向きと空気のゆるい流れは乱数。箱の寸法と線源の強さは決めた値。滴の光り方は水の滴のもの",
    inputs: &[
        input("alpha", "アルファ線の数", "1/s", 14.0, 0.0, 100.0),
        input("beta", "ベータ線の数", "1/s", 12.0, 0.0, 100.0),
        input("gamma", "ガンマ線がはじく電子の数", "1/s", 12.0, 0.0, 100.0),
        input("muons", "宇宙線の数", "1/(cm² min)", 1.0, 0.0, 100.0),
        input(
            "supersaturation",
            "過飽和度（蒸気圧の比）",
            "1",
            4.0,
            1.5,
            8.0,
        ),
        input("layer", "過飽和の層の厚さ", "mm", 16.0, 5.0, 25.0),
        input("seed", "乱れの種", "1", 1.0, 0.0, 999.0),
    ],
    duration: Some(10.0),
    view: View::new(
        [0.015, 0.215, 0.165],
        [0.0, 0.018, 0.016],
        27.0,
        Light::Dark,
    ),
    build: cloud_chamber,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Geiger's rule for the range of alpha particles in air at 15 °C, `R = 0.318 cm (E/MeV)^1.5` for 4 to
    /// 7 MeV.
    #[test]
    fn alpha_tracks_have_the_known_range() {
        let air = cold_air(288.15);
        for mev in [4.78f64, 5.49, 6.0] {
            let long = alpha_steps(mev * MEV_IN_J, &air, 1e-5).len() as f64 * 1e-5;
            let geiger = 0.318e-2 * mev.powf(1.5);
            assert!((long / geiger - 1.0).abs() < 0.07, "{mev}: {long} {geiger}");
        }
    }

    /// Minimum ionising muons leave about 2.2 keV on a centimetre of air, alpha particles hundreds of times
    /// more, and all the energy of an alpha stays on its track.
    #[test]
    fn tracks_differ_in_ions() {
        let air = cold_air(293.15);
        let muon = loss(300.0 * MEV_IN_J, Mass::new(1.883_531_6e-28), 1.0, &air) * 0.01 / MEV_IN_J;
        assert!((2.0e-3..2.6e-3).contains(&muon), "{muon}");
        let steps = alpha_steps(4.78 * MEV_IN_J, &air, 1e-4);
        let sum: f64 = steps.iter().sum::<f64>() / MEV_IN_J;
        assert!((sum - 4.78).abs() < 0.01, "{sum}");
        assert!(steps[0] * 100.0 / MEV_IN_J > 200.0 * muon);
    }
}
