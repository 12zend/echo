//! Liquids of two densities in glass tanks, solved in three dimensions or in a slice.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::Length;
use echo_fluid::incompressible::{Grid, KinematicViscosity, PeriodicFlow};
use echo_light::integrator::Primitive;
use echo_light::integrator::extended::Volume;
use rayon::prelude::*;

use super::tools::{light_pad, plain_glass, tank, text, tint};
use crate::fields::stretched;
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, noise, v};
use crate::{Cx, Group, Parts, Phenomenon, flat, input, phases, rgb, stuff};

/// Water at 20 °C.
const WATER_NU: f64 = 1.004e-6;

/// Two liquids that mix, one heavier by the share `heavier`, in a box with a floor and a lid.
///
/// The share `c` of the heavy one is carried with the flow; its weight drives it (Boussinesq). Sideways the
/// box repeats itself. Motions finer than a cell are lost to the limited transport of the solver.
struct Mixing {
    n: [usize; 3],
    cell: f64,
    heavier: f64,
    gravity: f64,
    /// Slope of the tank about `z`, rad.
    tilt: f64,
}

impl Mixing {
    fn place(&self, i: usize) -> V {
        let n = self.n;
        v(
            (i % n[0]) as f64 + 0.5,
            (i / n[0] % n[1]) as f64 + 0.5,
            (i / (n[0] * n[1])) as f64 + 0.5,
        ) * self.cell
    }

    /// Runs for `time` seconds from the shares `c` and the upward speeds `up`.
    fn run(
        &self,
        time: f64,
        c: impl Fn(V) -> f64,
        up: impl Fn(V) -> f64,
        fastest: f64,
        marks: &mut [V],
    ) -> Result<Vec<f64>, String> {
        let grid =
            Grid::new(self.n, [Length::new(self.cell); 3], [true, false, true]).map_err(text)?;
        let nu = KinematicViscosity::new(WATER_NU);
        // Dye spreads a thousand times slower than motion; the grid decides here.
        let mut flow =
            PeriodicFlow::new(&grid, nu, KinematicViscosity::new(1e-9), 1).map_err(text)?;
        let all = grid.cell_count();
        flow.scalars[0] = (0..all).map(|i| c(self.place(i))).collect();
        flow.velocity[1] = (0..all)
            .map(|i| {
                let p = self.place(i);
                if p.y < self.cell { 0.0 } else { up(p) }
            })
            .collect();
        let pull = self.gravity * self.heavier;
        let row = self.n[0];
        let mut now = 0.0;
        while now < time - 1e-9 {
            let speed = flow
                .velocity
                .iter()
                .flatten()
                .fold(fastest, |m, u| m.max(u.abs()));
            let dt = (0.45 * self.cell / speed).min(time - now);
            let s = &flow.scalars[0];
            let zero = vec![0.0; all];
            let along: Vec<f64> = if self.tilt == 0.0 {
                zero.clone()
            } else {
                s.iter()
                    .map(|c| pull * self.tilt.sin() * (c - 0.5))
                    .collect()
            };
            let down = (0..all)
                .map(|i| {
                    if i / row % self.n[1] == 0 {
                        0.0
                    } else {
                        -pull * self.tilt.cos() * 0.5 * (s[i] + s[i - row])
                    }
                })
                .collect();
            flow.step(dt, &[along, down, zero]);
            self.carry(&flow.velocity, dt, marks);
            now += dt;
        }
        Ok(std::mem::take(&mut flow.scalars[0]))
    }

    /// Moves points with the flow for `dt` seconds: the middle point rule in the velocities on the faces.
    fn carry(&self, u: &[Vec<f64>; 3], dt: f64, marks: &mut [V]) {
        let n = self.n;
        let speed = |p: V| {
            let q = [p.x, p.y, p.z].map(|x| x / self.cell);
            let one = |c: usize| {
                let (mut base, mut part) = ([0usize; 3], [0.0; 3]);
                for a in 0..3 {
                    let x = q[a] - if a == c { 0.0 } else { 0.5 };
                    let x = if a == 1 {
                        x.clamp(0.0, n[1] as f64 - 1.001)
                    } else {
                        x.rem_euclid(n[a] as f64)
                    };
                    base[a] = (x as usize).min(n[a] - 1);
                    part[a] = x - base[a] as f64;
                }
                let mut sum = 0.0;
                for k in 0..8usize {
                    let (mut w, mut i) = (1.0, [0usize; 3]);
                    for a in 0..3 {
                        let up = k >> a & 1;
                        w *= if up == 1 { part[a] } else { 1.0 - part[a] };
                        i[a] = base[a] + up;
                        i[a] = if a == 1 {
                            i[a].min(n[1] - 1)
                        } else {
                            i[a] % n[a]
                        };
                    }
                    sum += w * u[c][(i[2] * n[1] + i[1]) * n[0] + i[0]];
                }
                sum
            };
            v(one(0), one(1), one(2))
        };
        let high = n[1] as f64 * self.cell;
        marks.par_iter_mut().for_each(|p| {
            let half = *p + speed(*p) * (0.5 * dt);
            let q = *p + speed(half) * dt;
            *p = v(q.x, q.y.clamp(0.0, high), q.z);
        });
    }

    /// Dye in the box `lo..hi` of the scene, as the shares at the middles of the cells.
    fn dyed(
        &self,
        c: &[f64],
        (lo, hi): (V, V),
        absorption: echo_core::spectral::Spectrum,
    ) -> Result<Volume, String> {
        let n = self.n;
        let s = hi - lo;
        let f = |p: V| {
            let q = [
                (p.x - lo.x) / s.x * n[0] as f64,
                (p.y - lo.y) / s.y * n[1] as f64,
                (p.z - lo.z) / s.z * n[2] as f64,
            ];
            let k: [usize; 3] = std::array::from_fn(|a| (q[a] as usize).min(n[a] - 1));
            c[(k[2] * n[1] + k[1]) * n[0] + k[0]].clamp(0.0, 1.0)
        };
        // The lattice has its nodes at the walls: take the cell that a node touches.
        stretched(
            (lo, hi),
            [n[0].max(2), n[1], n[2].max(2)],
            f,
            absorption,
            flat(0.0),
            phases::hg(0.0)?,
        )
    }
}

/// Light pad that stands behind a tank.
fn card(half: f64, high: f64, z: f64) -> Result<Primitive, String> {
    light_pad(v(-half, 0.0, z - 0.008), v(half, high, z))
}

fn heavy(cx: &Cx) -> Result<Parts, String> {
    let n = [64usize, 100, 12];
    let cell = 1.7e-3;
    let m = Mixing {
        n,
        cell,
        heavier: 0.01 * cx.get("salt"),
        gravity: cx.si("env.planet.surface_gravity")?,
        tilt: 0.0,
    };
    let size = v(n[0] as f64, n[1] as f64, n[2] as f64) * cell;
    let seed = cx.count("seed") as u64;
    let level = 0.62 * size.y;
    // A plate between the liquids has been pulled out: it leaves small eddies.
    let c = m.run(
        cx.time,
        |p| {
            let edge = level + 1.2e-3 * noise(seed, v(p.x, 0.0, p.z) * 170.0, 3);
            ((p.y - edge) / cell + 0.5).clamp(0.0, 1.0)
        },
        |p| {
            let near = (-((p.y - level) / 0.006).powi(2)).exp();
            2.5e-3 * near * noise(seed + 1, v(p.x, 0.0, p.z) * 240.0, 2)
        },
        0.01,
        &mut [],
    )?;
    // The solver smears the edge over a few cells; salt itself spreads by less than 0.1 mm in this time.
    let c: Vec<f64> = c
        .iter()
        .map(|c| ((c - 0.5) * 1.7 + 0.5).clamp(0.0, 1.0))
        .collect();
    let wall = 0.005;
    let lo = v(-0.5 * size.x, wall, -0.5 * size.z);
    let hi = lo + size;
    let mut parts = tank(lo, hi + v(0.0, 0.02, 0.0), wall, hi.y)?;
    parts.push(card(0.10, 0.23, -0.06)?);
    // Red food colour, about 0.1 g/L (by eye).
    let dye = rgb::sampled(tint([0.80, 0.035, 0.05], 0.03));
    Ok(Parts {
        primitives: parts,
        volumes: vec![m.dyed(&c, (lo, hi), dye)?],
        ..Parts::default()
    })
}

fn billows(cx: &Cx) -> Result<Parts, String> {
    let n = [360usize, 72, 1];
    let cell = 1.0e-3;
    let tilt = cx.get("tilt").to_radians();
    let m = Mixing {
        n,
        cell,
        heavier: 0.01 * cx.get("salt"),
        gravity: cx.si("env.planet.surface_gravity")?,
        tilt,
    };
    let (long, high) = (n[0] as f64 * cell, n[1] as f64 * cell);
    let seed = cx.count("seed") as u64;
    let level = 0.5 * high;
    let blur = 1e-3 * cx.get("blur");
    // The heavy liquid lies below: `c = 1` there. The waves in the start repeat along the tank.
    let start = |p: V| {
        let a = 2.0 * PI * p.x / long;
        let push = 4.0e-4 * noise(seed, v(2.6 * a.cos(), 2.6 * a.sin(), 0.0), 4);
        0.5 * (1.0 - ((p.y - level - push) / (0.5 * blur)).tanh())
    };
    let c = m.run(cx.time, start, |_| 0.0, 0.01, &mut [])?;
    let deep = 0.05;
    let wall = 0.006;
    let lo = v(-0.5 * long, wall, -0.5 * deep);
    let hi = v(0.5 * long, wall + high, 0.5 * deep);
    let mut parts = tank(lo, hi, wall, hi.y - 2e-5)?;
    let mut lid = Surf::block(
        v(lo.x - wall, hi.y + 2e-5, lo.z - wall),
        v(hi.x + wall, hi.y + wall, hi.z + wall),
        0.0008,
    );
    lid.map(|p| p);
    parts.push(lid.with(plain_glass()?)?);
    // Block of wood under the raised end.
    let dye = rgb::sampled(tint([0.02, 0.22, 0.62], 0.05));
    let volume = m.dyed(&c, (lo, hi), dye)?;
    let whole = Parts {
        primitives: parts,
        volumes: vec![volume],
        ..Parts::default()
    };
    // The heavy liquid runs down towards +x.
    let (s, k) = tilt.sin_cos();
    let rotation = echo_core::math::Mat3::from_rows([[k, s, 0.0], [-s, k, 0.0], [0.0, 0.0, 1.0]]);
    let reach = 0.5 * long + wall;
    let mut whole = whole.placed(&crate::Placement {
        position: v(0.0, reach * s, 0.0),
        rotation,
        scale: 1.0,
    })?;
    let top = 2.0 * reach * s;
    whole
        .primitives
        .push(card(reach + 0.02, top + high + 0.05, -0.5 * deep - 0.05)?);
    if top > 0.004 {
        whole.primitives.push(
            Surf::block(
                v(-reach + 0.004, 0.0, -0.5 * deep - 0.004),
                v(-reach + 0.050, top - 0.052 * s, 0.5 * deep + 0.004),
                0.0015,
            )
            .with(stuff::pine(0.2, 843)?)?,
        );
    }
    Ok(whole)
}

fn ink(cx: &Cx) -> Result<Parts, String> {
    let n = [40usize, 66, 40];
    let cell = 1.45e-3;
    let m = Mixing {
        n,
        cell,
        heavier: 0.01 * cx.get("heavier"),
        gravity: cx.si("env.planet.surface_gravity")?,
        tilt: 0.0,
    };
    let size = v(n[0] as f64, n[1] as f64, n[2] as f64) * cell;
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x114B);
    // Drops from a pipette, let go just above the water one after the other: here all start at once at
    // different depths.
    let count = cx.count("count").max(1);
    let radius = 0.5e-3 * cx.get("drop");
    let drops: Vec<(V, f64)> = (0..count as u32)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, 0, k) - 0.5;
            let spread = if i == 0 { 0.006 } else { 0.028 };
            (
                v(
                    0.5 * size.x + spread * u(0),
                    size.y - 1.4 * radius - 0.012 * f64::from(i),
                    0.5 * size.z + 0.7 * spread * u(1),
                ),
                radius * (1.0 + 0.3 * u(2)),
            )
        })
        .collect();
    let speed = 0.05;
    let inside = |p: V| {
        drops
            .iter()
            .map(|(c, r)| {
                let q = p - *c;
                let far = q.norm() + 0.10 * r * noise(seed, p * 420.0, 2);
                ((r - far) / cell + 0.5).clamp(0.0, 1.0)
            })
            .fold(0.0, f64::max)
    };
    // The dye itself follows as points, so that its threads can be finer than the cells of the flow.
    let mut marks = Vec::new();
    let each = 420_000 / drops.len() as u32;
    for (k, (c, r)) in drops.iter().enumerate() {
        let mut found = 0;
        for i in 0..4 * each {
            let u = |j| 2.0 * rng.uniform_f64(i, 1 + k as u32, j) - 1.0;
            let q = v(u(0), u(1), u(2));
            if q.norm() < 1.0 {
                marks.push(*c + q * *r);
                found += 1;
                if found == each {
                    break;
                }
            }
        }
    }
    m.run(cx.time, inside, |p| -speed * inside(p), 0.02, &mut marks)?;
    let fine = 0.55e-3;
    let k = [size.x, size.y, size.z].map(|s| (s / fine).round() as usize + 1);
    let mut grid = vec![0.0f64; k[0] * k[1] * k[2]];
    // Volume of dye per point over the volume of a node.
    let whole: f64 = drops.iter().map(|d| 4.0 / 3.0 * PI * d.1.powi(3)).sum();
    let weight = whole / marks.len() as f64 / fine.powi(3);
    for p in &marks {
        let q = [
            p.x.rem_euclid(size.x) / fine,
            p.y / fine,
            p.z.rem_euclid(size.z) / fine,
        ];
        for b in 0..8usize {
            let (mut w, mut i) = (weight, [0usize; 3]);
            for a in 0..3 {
                let f = q[a] - q[a].floor();
                let up = b >> a & 1;
                w *= if up == 1 { f } else { 1.0 - f };
                i[a] = (q[a] as usize + up).min(k[a] - 1);
            }
            grid[(i[2] * k[1] + i[1]) * k[0] + i[0]] += w;
        }
    }
    let wall = 0.004;
    let lo = v(-0.5 * size.x, wall, -0.5 * size.z);
    let hi = lo + size;
    let mut parts = tank(lo, hi + v(0.0, 0.014, 0.0), wall, hi.y)?;
    parts.push(card(0.085, 0.17, -0.065)?);
    // Blue-black writing ink.
    let dye = rgb::sampled(tint([0.035, 0.06, 0.24], 0.006));
    let volume = stretched(
        (lo, hi),
        k,
        |p| {
            let q = (p - lo) * (1.0 / fine);
            let i = [q.x, q.y, q.z].map(|x| x.round() as usize);
            let i: [usize; 3] = std::array::from_fn(|a| i[a].min(k[a] - 1));
            grid[(i[2] * k[1] + i[1]) * k[0] + i[0]]
        },
        dye,
        flat(0.0),
        phases::hg(0.0)?,
    )?;
    Ok(Parts {
        primitives: parts,
        volumes: vec![volume],
        ..Parts::default()
    })
}

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

pub(super) const HEAVY: Phenomenon = Phenomenon {
    id: "rayleigh_taylor",
    label: "沈む赤い塩水の指",
    group: Group::Water,
    terms: &["PH-05-056", "PH-05-026"],
    about: "真水の上に置いた重い色水が指になって沈む。三次元の流れを解く。仕切りを抜いたときの小さな乱れは乱数。横は繰り返しの箱で、ガラスの壁との摩擦は扱わない",
    inputs: &[input("salt", "塩水の重さの差", "%", 2.0, 0.1, 10.0), SEED],
    duration: Some(5.0),
    view: View::new([0.03, 0.115, 0.46], [0.0, 0.09, 0.0], 26.0, Light::Studio),
    build: heavy,
};

pub(super) const BILLOWS: Phenomenon = Phenomenon {
    id: "kelvin_helmholtz",
    label: "二層の境目の巻き波",
    group: Group::Water,
    terms: &["PH-05-057", "PH-05-026"],
    about: "重い青い水と真水を入れた細長い水槽を傾ける（Thorpe の実験）。層が逆向きに滑り、境目が巻く。奥行きの方向には一様とした二次元の計算",
    inputs: &[
        input("tilt", "傾き", "°", 11.0, 1.0, 20.0),
        input("salt", "重さの差", "%", 1.5, 0.1, 10.0),
        input("blur", "境目の厚さ", "mm", 4.0, 1.0, 20.0),
        SEED,
    ],
    duration: Some(13.0),
    view: View::new([0.0, 0.105, 0.42], [0.0, 0.082, 0.0], 23.0, Light::Studio),
    build: billows,
};

pub(super) const INK: Phenomenon = Phenomenon {
    id: "ink_in_water",
    label: "水に落ちたインク",
    group: Group::Water,
    terms: &["PH-05-025", "PH-05-026", "PH-05-056"],
    about: "水よりわずかに重いインクの滴が輪になって沈み、輪がまた分かれる。三次元の流れを解く。インクは流れに乗る点の群れで描く。滴の位置は乱数",
    inputs: &[
        input("heavier", "インクの重さの差", "%", 3.0, 0.0, 10.0),
        input("drop", "滴の直径", "mm", 9.0, 4.0, 14.0),
        input("count", "滴の数", "1", 2.0, 1.0, 5.0),
        SEED,
    ],
    duration: Some(2.0),
    view: View::new(
        [0.02, 0.085, 0.31],
        [-0.004, 0.056, 0.0],
        14.0,
        Light::Studio,
    ),
    build: ink,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn small(tilt: f64) -> Mixing {
        Mixing {
            n: [32, 32, 4],
            cell: 2e-3,
            heavier: 0.02,
            gravity: 9.8,
            tilt,
        }
    }

    /// Heavy liquid on top turns over: its centre falls, and none of it is lost.
    #[test]
    fn heavy_liquid_sinks_and_stays_whole() {
        let m = small(0.0);
        let half = 0.032;
        let start = |p: V| {
            let edge = half + 1.5e-3 * (2.0 * PI * p.x / 0.064).cos();
            ((p.y - edge) / 2e-3 + 0.5).clamp(0.0, 1.0)
        };
        let height = |c: &[f64]| {
            let all: f64 = c.iter().sum();
            let y: f64 = c.iter().enumerate().map(|(i, c)| c * m.place(i).y).sum();
            (all, y / all)
        };
        let a = height(&m.run(0.0, start, |_| 0.0, 0.01, &mut []).unwrap());
        let b = height(&m.run(1.5, start, |_| 0.0, 0.01, &mut []).unwrap());
        assert!((b.0 / a.0 - 1.0).abs() < 1e-3, "{} {}", a.0, b.0);
        assert!(b.1 < a.1 - 1e-3, "{} {}", a.1, b.1);
        // No more than free fall under the reduced weight g A, A = 0.02 / 2.
        assert!(a.1 - b.1 < 0.5 * 9.8 * 0.02 * 1.5 * 1.5);
    }

    /// Thorpe (1968): in a tilted tank the layers speed up by g' sin(tilt) apart.
    #[test]
    fn marks_ride_with_the_layers_of_a_tilted_tank() {
        let m = small(0.1);
        let mut marks = vec![v(0.01, 0.012, 0.004), v(0.01, 0.052, 0.004)];
        let t = 1.0;
        m.run(
            t,
            |p| f64::from(u8::from(p.y < 0.032)),
            |_| 0.0,
            0.01,
            &mut marks,
        )
        .unwrap();
        let apart = marks[0].x - marks[1].x;
        let want = 0.5 * 9.8 * 0.02 * 0.1f64.sin() * t * t;
        assert!((apart / want - 1.0).abs() < 0.15, "{apart} {want}");
    }
}
