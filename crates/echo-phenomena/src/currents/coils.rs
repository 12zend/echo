//! Eddy currents: steel that glows in a coil, and a magnet that sinks through copper rings.
//!
//! Terms: PH-07-013, PH-07-016, PH-07-036, PH-07-038

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::math::Mat3;
use echo_core::spectral::cie1931_2deg;
use echo_core::units::{ElectricCurrent, Frequency, Length, Quantity, Temperature};
use echo_em::circuits::eddy::{
    cylinder_current_density, cylinder_power_per_length, plate_current_density,
    plate_surface_power, skin_depth,
};
use echo_em::magnetism::dipole::circular_loop_axial_field;
use echo_em::magnetism::thermal::MeanFieldFerromagnet;
use echo_light::geometry::HerdCopy;
use echo_light::integrator::extended::ScalarField;
use echo_optmat::emission::planck::spectral_radiance;

use super::text;
use crate::fields::tabulate;
use crate::places::{herd, shared};
use crate::shapes::{Surf, v};
use crate::surfaces::{glow, matte, metal};
use crate::{Cx, Parts, rgb, stuff};

const MU_0: f64 = 4e-7 * PI;

/// Resistivity of carbon steel at `kelvin`, Ω m (rounded handbook values; unverified).
fn resistivity(kelvin: f64) -> f64 {
    let t = [
        (293.0, 1.7e-7),
        (673.0, 5.2e-7),
        (1073.0, 1.1e-6),
        (1573.0, 1.25e-6),
    ];
    if kelvin <= t[0].0 {
        return t[0].1;
    }
    t.windows(2).find(|w| kelvin <= w[1].0).map_or(t[3].1, |w| {
        w[0].1 + (w[1].1 - w[0].1) * (kelvin - w[0].0) / (w[1].0 - w[0].0)
    })
}

/// Round steel block in a coil: temperatures over radius and height.
struct Billet {
    radius: f64,
    high: f64,
    nr: usize,
    nz: usize,
    kelvin: Vec<f64>,
    /// Heat taken up so far, J, and lost, J.
    gained: f64,
    lost: f64,
}

/// Coil and its current.
struct Coil {
    radius: f64,
    pitch: f64,
    turns: usize,
    /// Peak, A.
    current: f64,
    /// Hz.
    frequency: f64,
}

impl Coil {
    /// Field strength on the axis at `z` from the middle, A/m.
    fn strength(&self, z: f64) -> Result<f64, String> {
        (0..self.turns)
            .map(|i| {
                let at = (i as f64 - 0.5 * (self.turns as f64 - 1.0)) * self.pitch;
                circular_loop_axial_field(
                    ElectricCurrent::new(self.current),
                    Length::new(self.radius),
                    Length::new(z - at),
                )
                .map(|b| b.value() / MU_0)
                .map_err(text)
            })
            .sum()
    }
}

impl Billet {
    fn new(radius: f64, high: f64) -> Self {
        let (nr, nz) = (20, 12);
        Self {
            radius,
            high,
            nr,
            nz,
            kelvin: vec![293.15; nr * nz],
            gained: 0.0,
            lost: 0.0,
        }
    }

    /// Conductivity 30 W/(m K), density 7800 kg/m³, heat 650 J/(kg K), as for `hot_bar`.
    fn heat(&mut self, coil: &Coil, seconds: f64, sigma_sb: f64) -> Result<(), String> {
        let (k, rho_c) = (30.0, 7800.0 * 650.0);
        let (nr, nz) = (self.nr, self.nz);
        let (dr, dz) = (self.radius / nr as f64, self.high / nz as f64);
        // Iron: 2.2 magnetons per atom and a Curie point of 1043 K.
        let (n, j) = (8.49e28, 1.1);
        let unit = MeanFieldFerromagnet::new(Quantity::new(n), 2.0, j, 1.0).map_err(text)?;
        let iron = MeanFieldFerromagnet::new(
            Quantity::new(n),
            2.0,
            j,
            1043.0 / unit.curie_temperature().value(),
        )
        .map_err(text)?;
        let strength = (0..nz)
            .map(|i| coil.strength((i as f64 + 0.5) * dz - 0.5 * self.high))
            .collect::<Result<Vec<f64>, _>>()?;
        // The explicit step must stay below a quarter of the time in which heat crosses a cell.
        let longest = (0.2 * dr.min(dz).powi(2) * rho_c / k).min(0.03);
        let steps = (seconds / longest).ceil() as usize;
        let dt = seconds / steps.max(1) as f64;
        let volume = |i: usize| PI * dr * dr * ((i + 1) * (i + 1) - i * i) as f64 * dz;
        // Heat of the currents changes slowly: it is worked out again when the surface has warmed by 10 K.
        let mut power = vec![0.0; nr * nz];
        let mut known = vec![f64::NAN; nz];
        for _ in 0..steps {
            if self.kelvin.iter().any(|&t| t > 1720.0) {
                return Err("鋼が溶ける。電流か時刻を小さくする".into());
            }
            for z in 0..nz {
                let hot = self.kelvin[z * nr + nr - 1];
                if (hot - known[z]).abs() < 10.0 {
                    continue;
                }
                known[z] = hot;
                let h = strength[z];
                let sigma = Quantity::new(1.0 / resistivity(hot));
                let omega = Frequency::new(2.0 * PI * coil.frequency);
                // The strong field saturates the steel: `μ = 1 + M/H`.
                let m = iron.magnetization(Temperature::new(hot)).map_err(text)?;
                let mu = 1.0 + m.value() / h;
                let a = Length::new(self.radius);
                let h0 = Quantity::new(h);
                // Where the currents keep to a skin far thinner than the radius, the block is as good as
                // flat (the series of the round one ends there).
                let depth = skin_depth(sigma, omega, mu).map_err(text)?.value();
                let flat = self.radius > 8.0 * depth;
                let total = if flat {
                    plate_surface_power(h0, a, sigma, omega, mu)
                        .map(|p| p.value() * PI * self.radius)
                } else {
                    cylinder_power_per_length(h0, a, sigma, omega, mu).map(|p| p.value())
                }
                .map_err(text)?
                    * dz;
                let current = if flat {
                    plate_current_density
                } else {
                    cylinder_current_density
                };
                let share = (0..nr)
                    .map(|i| {
                        // Mean of the square of the current over the ring.
                        (0..4)
                            .map(|q| {
                                let r = Length::new((i as f64 + (f64::from(q) + 0.5) / 4.0) * dr);
                                current(h0, a, sigma, omega, mu, r)
                                    .map(|j| (j.re * j.re + j.im * j.im) * volume(i))
                                    .map_err(text)
                            })
                            .sum::<Result<f64, String>>()
                    })
                    .collect::<Result<Vec<f64>, _>>()?;
                let sum: f64 = share.iter().sum();
                for i in 0..nr {
                    power[z * nr + i] = total * share[i] / sum;
                }
            }
            let old = self.kelvin.clone();
            let leaves =
                |t: f64| 0.85 * sigma_sb * (t.powi(4) - 293.15f64.powi(4)) + 15.0 * (t - 293.15);
            for z in 0..nz {
                for i in 0..nr {
                    let at = z * nr + i;
                    let t = old[at];
                    let mut flow = power[at];
                    self.gained += power[at] * dt;
                    let ring = |r: usize| 2.0 * PI * r as f64 * dr * dz;
                    if i > 0 {
                        flow += k * ring(i) * (old[at - 1] - t) / dr;
                    }
                    let mut away = 0.0;
                    if i + 1 < nr {
                        flow += k * ring(i + 1) * (old[at + 1] - t) / dr;
                    } else {
                        away += leaves(t) * ring(nr);
                    }
                    let floor = volume(i) / dz;
                    if z > 0 {
                        flow += k * floor * (old[at - nr] - t) / dz;
                    }
                    if z + 1 < nz {
                        flow += k * floor * (old[at + nr] - t) / dz;
                    } else {
                        away += leaves(t) * floor;
                    }
                    self.lost += away * dt;
                    self.kelvin[at] += dt * (flow - away) / (rho_c * volume(i));
                }
            }
        }
        Ok(())
    }

    /// Temperature at the height `z` above the foot and the distance `r` from the axis.
    fn at(&self, r: f64, z: f64) -> f64 {
        let place = |x: f64, n: usize| {
            let x = (x * n as f64 - 0.5).clamp(0.0, (n - 1) as f64);
            let i = (x as usize).min(n - 2);
            (i, x - i as f64)
        };
        let ((i, a), (j, b)) = (
            place(r / self.radius, self.nr),
            place(z / self.high, self.nz),
        );
        let t = |i: usize, j: usize| self.kelvin[j * self.nr + i];
        (1.0 - b) * ((1.0 - a) * t(i, j) + a * t(i + 1, j))
            + b * ((1.0 - a) * t(i, j + 1) + a * t(i + 1, j + 1))
    }
}

pub(super) fn induction_heating(cx: &Cx) -> Result<Parts, String> {
    let (radius, high) = (0.5e-3 * cx.get("diameter"), 0.018);
    let coil = Coil {
        radius: radius + 0.011,
        pitch: 0.0115,
        turns: 3,
        current: cx.get("current"),
        frequency: 1e3 * cx.get("frequency"),
    };
    let mut billet = Billet::new(radius, high);
    billet.heat(&coil, cx.time, cx.si("const.sigma_SB")?)?;
    let foot = 0.075;
    let e = 8e-4;
    let steel = Surf::lathe(
        &[
            (0.0, foot),
            (radius - e, foot),
            (radius, foot + e),
            (radius, foot + high - e),
            (radius - e, foot + high),
            (0.0, foot + high),
        ],
        160,
    );
    let far = radius + 2e-3;
    let field = tabulate(
        v(-far, foot - 1e-3, -far),
        v(far, foot + high + 1e-3, far),
        81,
        |p| billet.at(p.x.hypot(p.z), p.y - foot),
    )?;
    let hot = glow(cx, ScalarField::Grid(Arc::new(field)))?;
    // Turns of copper tube with water in it; both ends go back to the generator.
    let (wire, middle) = (0.004, foot + 0.5 * high);
    let turns = coil.turns as f64;
    let mut path = Vec::new();
    let back = -(coil.radius + 0.085);
    let gap = 0.007;
    let low = middle - 0.5 * turns * coil.pitch;
    path.push(v(-gap, low, back));
    path.push(v(-gap, low, -coil.radius - 0.012));
    let n = 72 * coil.turns;
    // From the lead at the back once around for every turn, clockwise seen from above.
    let open = gap / coil.radius;
    for i in 0..=n {
        let q = i as f64 / n as f64;
        let a = -0.5 * PI - open - (2.0 * PI * turns - 2.0 * open) * q;
        path.push(v(
            coil.radius * a.cos(),
            low + turns * coil.pitch * q,
            coil.radius * a.sin(),
        ));
    }
    path.push(v(gap, low + turns * coil.pitch, -coil.radius - 0.012));
    path.push(v(gap, low + turns * coil.pitch, back));
    let tube = Surf::tube(&path, 28, |_| wire);
    let mut nuts = Surf::default();
    for (x, y) in [(-gap, low), (gap, low + turns * coil.pitch)] {
        nuts.add(Surf::tube(
            &[v(x, y, back + 0.001), v(x, y, back + 0.013)],
            6,
            |_| 0.0066,
        ));
    }
    let front = back + 0.002;
    let generator = Surf::block(v(-0.085, 0.0, front - 0.16), v(0.085, 0.15, front), 0.003);
    // Fire brick with a post under the steel.
    let brick = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.03, 0.0),
            (0.03, 0.012),
            (0.013, 0.014),
            (0.013, foot),
            (0.0, foot),
        ],
        96,
    );
    // A work lamp above on the left, out of the picture: a panel of 700 cd/m² of warm light.
    let lamp = Surf::grid(1, 1, false, |u, w| {
        v(-0.45 + 0.24 * (u - 0.5), 0.55, 0.15 + 0.24 * (w - 0.5))
    });
    let planck = cx.planck()?;
    let warm = |l: Length| spectral_radiance(&planck, l, Temperature::new(3000.0)).value();
    let lumen: f64 = (360..=830)
        .map(|nm| {
            let l = Length::new(f64::from(nm) * 1e-9);
            683.0 * warm(l) * cie1931_2deg().eval(l)[1] * 1e-9
        })
        .sum();
    let bulb = rgb::sampled(|l| 700.0 / lumen * warm(l));
    Ok(vec![
        lamp.with(matte([0.0; 3]).with_emission_spectrum(bulb))?,
        steel.with(matte([0.15; 3]).with_thermal(hot))?,
        tube.round(metal("Cu", 0.14)?)?,
        nuts.with(metal("Cu", 0.25)?)?,
        generator.with(stuff::glaze([0.10, 0.13, 0.17], 0.35, 911)?)?,
        brick.with(stuff::plaster([0.78, 0.74, 0.66], 912)?)?,
    ]
    .into())
}

/// Loop with the radius `a` and the resistance `ohm`, `z` from a small magnet of the moment `m` (A m²)
/// that moves along the axis: braking force per speed, N s/m. The flux is
/// `μ0 m a² / 2(a² + z²)^{3/2}`, the voltage its change (Faraday), the force follows from the heat.
fn drag(m: f64, a: f64, z: f64, ohm: f64) -> f64 {
    let change = 1.5 * MU_0 * m * a * a * z / (a * a + z * z).powf(2.5);
    change * change / ohm
}

/// Copper rings around the way of the magnet.
struct Rings {
    inner: f64,
    outer: f64,
    high: f64,
    pitch: f64,
    /// Highest ring below the start of the magnet, m, and their number.
    first: f64,
    count: usize,
    moment: f64,
    conductivity: f64,
}

impl Rings {
    /// Braking per speed at the depth `y` of the magnet.
    fn brake(&self, y: f64) -> f64 {
        // Every ring in thin loops, side by side.
        let (n, k) = (4, 3);
        let (dr, dy) = (
            (self.outer - self.inner) / f64::from(n),
            self.high / f64::from(k),
        );
        let mut sum = 0.0;
        for i in 0..self.count {
            let top = self.first + self.pitch * i as f64;
            if (top - y).abs() > 6.0 * self.outer {
                continue;
            }
            for p in 0..n {
                let a = self.inner + (f64::from(p) + 0.5) * dr;
                let ohm = 2.0 * PI * a / (self.conductivity * dr * dy);
                for q in 0..k {
                    sum += drag(self.moment, a, top + (f64::from(q) + 0.5) * dy - y, ohm);
                }
            }
        }
        sum
    }

    /// Depths at the times `k · every` for `mass`, down to `floor`, and the speeds.
    fn fall(&self, mass: f64, gravity: f64, every: f64, until: f64, floor: f64) -> Vec<(f64, f64)> {
        let (mut y, mut u) = (0.0f64, 0.0f64);
        let steps = 80;
        let dt = every / f64::from(steps);
        let mut out = vec![(0.0, 0.0)];
        for _ in 0..(until / every) as usize {
            for _ in 0..steps {
                if y >= floor {
                    (y, u) = (floor, 0.0);
                    break;
                }
                // The braking is taken at the new speed, so that a strong one stays stable.
                u = (u + gravity * dt) / (1.0 + self.brake(y) * dt / mass);
                y += u * dt;
            }
            out.push((y.min(floor), u));
        }
        out
    }
}

pub(super) fn eddy_brake(cx: &Cx) -> Result<Parts, String> {
    let gravity = cx.si("env.planet.surface_gravity")?;
    // Painted magnet of neodymium iron boron with a hole, on a straight rod of plastic.
    let (r, hole, h) = (0.011, 0.0026, 0.012);
    let volume = PI * (r * r - hole * hole) * h;
    let mass = 7500.0 * volume;
    let (top, stop) = (0.33, 0.03);
    let rings = Rings {
        inner: 0.0140,
        outer: 0.0140 + 1e-3 * cx.get("wall"),
        high: 0.0025,
        pitch: 0.014,
        first: 0.02,
        count: 20,
        moment: cx.get("remanence") / MU_0 * volume,
        conductivity: 5.8e7,
    };
    let bare = Rings { count: 0, ..rings };
    let floor = top - stop - 0.5 * h;
    let every = 1e-3 * cx.get("flash");
    let aside = 0.042;
    let mut magnets = Vec::new();
    for (x, way) in [(-aside, &bare), (aside, &rings)] {
        let mut last = f64::NAN;
        for (y, _) in way.fall(mass, gravity, every, cx.time, floor) {
            // At rest on the bottom it is one body, whatever the number of flashes.
            if y != last {
                magnets.push(HerdCopy {
                    mesh: 0,
                    rotation: Mat3::identity(),
                    scale: 1.0,
                    position: v(x, top - y, 0.0),
                });
            }
            last = y;
        }
    }
    let e = 6e-4;
    let body = Surf::lathe(
        &[
            (hole, -0.5 * h),
            (r - e, -0.5 * h),
            (r, -0.5 * h + e),
            (r, 0.5 * h - e),
            (r - e, 0.5 * h),
            (hole, 0.5 * h),
            (hole, -0.5 * h),
        ],
        64,
    );
    let long = top + 0.03;
    let mut rods = Surf::default();
    let mut felt = Surf::default();
    for x in [-aside, aside] {
        rods.add(Surf::tube(&[v(x, 0.02, 0.0), v(x, long, 0.0)], 32, |_| {
            0.0020
        }));
        let mut f = Surf::lathe(
            &[(0.0, 0.021), (0.012, 0.021), (0.012, stop), (0.0, stop)],
            48,
        );
        f.map(|p| p + v(x, 0.0, 0.0));
        felt.add(f);
    }
    // Three thin posts carry the rings from outside.
    for turn in [0.0, 0.5 * PI, PI] {
        let (s, c) = turn.sin_cos();
        let q = rings.outer + 0.0012;
        let at = v(aside + q * c, 0.0, -q * s);
        rods.add(Surf::tube(
            &[at + v(0.0, 0.02, 0.0), at + v(0.0, top - 0.012, 0.0)],
            20,
            |_| 0.0014,
        ));
    }
    let e = 4e-4;
    let ring = Surf::lathe(
        &[
            (rings.inner, e),
            (rings.inner + e, 0.0),
            (rings.outer - e, 0.0),
            (rings.outer, e),
            (rings.outer, rings.high - e),
            (rings.outer - e, rings.high),
            (rings.inner + e, rings.high),
            (rings.inner, rings.high - e),
            (rings.inner, e),
        ],
        96,
    );
    let copies = (0..rings.count)
        .map(|i| HerdCopy {
            mesh: 0,
            rotation: Mat3::identity(),
            scale: 1.0,
            position: v(
                aside,
                top - rings.first - rings.pitch * i as f64 - rings.high,
                0.0,
            ),
        })
        .collect();
    let wood = Surf::block(v(-0.085, 0.0, -0.04), v(0.085, 0.021, 0.04), 0.002);
    Ok(vec![
        herd(
            vec![shared(body, false)?],
            magnets,
            stuff::glaze([0.02, 0.10, 0.42], 0.12, 915)?,
        ),
        herd(vec![shared(ring, false)?], copies, metal("Cu", 0.2)?),
        rods.round(stuff::glaze([0.72, 0.71, 0.66], 0.25, 914)?)?,
        felt.with(matte([0.12, 0.03, 0.03]))?,
        wood.with(stuff::walnut(0.5, 913)?)?,
    ]
    .into())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rings without gaps are a pipe: `F/v = 45 μ0² m² σ w / 1024 a⁴` for a thin wall `w`.
    #[test]
    fn rings_without_gaps_brake_like_a_pipe() {
        let r = Rings {
            inner: 0.00999,
            outer: 0.01001,
            high: 0.002,
            pitch: 0.002,
            first: 0.0,
            count: 200,
            moment: 1.4,
            conductivity: 5.8e7,
        };
        let pipe = 45.0 / 1024.0 * (MU_0 * 1.4f64).powi(2) * 5.8e7 * 2e-5 / 0.01f64.powi(4);
        let ours = r.brake(0.2);
        assert!((ours / pipe - 1.0).abs() < 0.01, "{ours} {pipe}");
        // Terminal speed: the braking carries the weight.
        let (mass, g) = (0.01, 9.81);
        let end = r.fall(mass, g, 0.01, 0.4, 0.3).last().unwrap().1;
        assert!(
            (end * pipe / (mass * g) - 1.0).abs() < 0.02 || end == 0.0,
            "{end}"
        );
        // Without rings it falls freely.
        let free = Rings { count: 0, ..r };
        let (y, u) = free.fall(mass, g, 0.05, 0.2, 1.0)[4];
        assert!((u - g * 0.2).abs() < 1e-9 && (y / (0.5 * g * 0.04) - 1.0).abs() < 0.02);
    }

    #[test]
    fn heat_is_kept_and_starts_at_the_skin() {
        let coil = Coil {
            radius: 0.031,
            pitch: 0.0115,
            turns: 3,
            current: 1500.0,
            frequency: 3e4,
        };
        let mut b = Billet::new(0.02, 0.022);
        b.heat(&coil, 3.0, 5.67e-8).unwrap();
        let stored: f64 = (0..b.nr * b.nz)
            .map(|k| {
                let i = (k % b.nr) as f64;
                let v = PI * (0.02 / 20.0f64).powi(2) * (2.0 * i + 1.0) * 0.022 / 12.0;
                v * 7800.0 * 650.0 * (b.kelvin[k] - 293.15)
            })
            .sum();
        let kept = b.gained - b.lost;
        assert!((stored / kept - 1.0).abs() < 1e-6, "{stored} {kept}");
        assert!(b.at(0.02, 0.011) > b.at(0.0, 0.011) + 150.0);
        // A thin one keeps smooth: no cell runs away from its neighbours.
        let mut thin = Billet::new(0.01, 0.018);
        thin.heat(&coil, 1.0, 5.67e-8).unwrap();
        assert!(thin.kelvin.iter().all(|t| (293.0..1500.0).contains(t)));
        assert!((0..18).all(|i| {
            let r = |i: i32| f64::from(i) * 0.01 / 20.0;
            thin.at(r(i + 1), 0.009) >= thin.at(r(i), 0.009) - 0.5
        }));
        // Long coil: the field in the middle is close to the turns per length times the current.
        let long = Coil { turns: 200, ..coil };
        assert!((long.strength(0.0).unwrap() * 0.0115 / 1500.0 - 1.0).abs() < 1e-3);
    }
}
