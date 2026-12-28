//! Rain on a window pane: drops that stick, grow by merging, run down and leave beads behind.
//!
//! Terms: PH-04-022, PH-05-042, PH-05-085

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::Length;
use echo_optmat::dispersion::Glass;

use super::street;
use crate::shapes::{Surf, noise, v};
use crate::surfaces::{bare, layer};
use crate::{Cx, Parts, library};

/// Surface tension (N/m), viscosity (Pa s) and density (kg/m³) of water at 15 °C (IAPWS, rounded).
const TENSION: f64 = 0.0735;
const VISCOSITY: f64 = 1.14e-3;
const DENSITY: f64 = 999.1;
/// Part of the pane that is followed: half the width and the reach below and above the middle, m.
const HALF: f64 = 0.130;
const LOW: f64 = -0.095;
const HIGH: f64 = 0.170;
/// Height of the middle of the picture on the pane, m.
pub(super) const MIDDLE: f64 = 1.5;

/// How water sits on the pane.
#[derive(Debug, Clone, Copy)]
pub(super) struct Wetting {
    /// Tangents of the angles at which the edge of a drop goes forward and back.
    pub(super) advance: f64,
    pub(super) recede: f64,
    pub(super) gravity: f64,
}

impl Wetting {
    /// Tangent of the angle of a drop at rest that is too small to feel its weight.
    fn rest(&self) -> f64 {
        0.5 * (self.advance + self.recede)
    }

    /// Radius of the largest drop that sticks. For small slopes the Young-Laplace equation of a drop with
    /// a round foot on a wall, `γ ∇²h = −p − ρ g s` (`s` downwards), has the solution
    /// `h = (R² − r²) (p / 4γ + ρ g s / 8γ)`, so the slopes at the lowest and the highest point of its edge
    /// differ by `ρ g R² / 2γ`; the drop runs when that is more than the two angles allow.
    pub(super) fn largest(&self) -> f64 {
        (2.0 * TENSION * (self.advance - self.recede) / (DENSITY * self.gravity)).sqrt()
    }

    /// Radius of the foot of a drop with the volume `m3`: `V = π R³ tan θ / 4` by the shape above.
    pub(super) fn foot(&self, m3: f64) -> f64 {
        (4.0 * m3 / (PI * self.rest())).cbrt()
    }

    fn volume(&self, r: f64) -> f64 {
        0.25 * PI * r.powi(3) * self.rest()
    }

    /// Height of the drop with the foot `r` at the place `(x, s)` in units of `r`, `s` downwards.
    pub(super) fn height(&self, r: f64, x: f64, s: f64) -> f64 {
        let lean = DENSITY * self.gravity * r * r / (8.0 * TENSION);
        let q = 1.0 - x * x - s * s;
        r * q * (0.5 * self.rest() + lean * s).max(0.03)
    }

    /// Speed of a running drop: what is left of its weight against the drag in the two wedges at its front
    /// and its back, `3 η U L / θ` on each metre of the edge (de Gennes; `L = 10` for the logarithm of the
    /// lengths is unverified).
    pub(super) fn speed(&self, r: f64) -> f64 {
        let pull =
            DENSITY * self.gravity * self.volume(r) * (1.0 - (self.largest() / r).powi(2)).max(0.0);
        pull * self.rest().atan() / (2.0 * 2.0 * r * 3.0 * VISCOSITY * 10.0)
    }
}

/// Thickness (m) of the film that a retreating edge leaves on a wall at the speed `u`:
/// `0.94 l (η U / γ)^(2/3)` with the capillary length `l` (Landau & Levich).
pub(super) fn film(u: f64, gravity: f64) -> f64 {
    let l = (TENSION / (DENSITY * gravity)).sqrt();
    0.94 * l * (VISCOSITY * u / TENSION).powf(2.0 / 3.0)
}

/// Drop on the pane.
#[derive(Debug, Clone, Copy)]
pub(super) struct Drop {
    pub(super) x: f64,
    pub(super) y: f64,
    pub(super) volume: f64,
    /// Radius of its foot, m.
    foot: f64,
    /// Speed downwards, m/s.
    pub(super) speed: f64,
    /// Water of the film behind it that has not yet drawn together, m³, and the length of that film, m.
    wake: (f64, f64),
    name: u32,
}

impl Drop {
    /// Water of the drop and of the film behind it, m³.
    pub(super) fn water(&self) -> f64 {
        self.volume + self.wake.0
    }
}

/// Rain that has fallen on the pane for a while.
pub(super) struct Shower {
    pub(super) wet: Wetting,
    /// Drops per second and square metre.
    pub(super) rate: f64,
    /// Slope of the exponential distribution of the diameters, 1/m.
    pub(super) slope: f64,
    pub(super) seed: u64,
}

/// Smallest drop of the rain that is followed, m.
const FINEST: f64 = 0.16e-3;

impl Shower {
    /// Drops on the pane after `seconds`, and all water that has arrived and that has run out below.
    pub(super) fn after(&self, seconds: f64) -> (Vec<Drop>, f64, f64) {
        let rng = Rng::new(self.seed, 0x5085);
        let area = 2.0 * HALF * (HIGH - LOW);
        let every = 1.0 / (self.rate * area);
        let dt = 0.01;
        let big = self.wet.largest();
        let mut drops: Vec<Drop> = Vec::new();
        let (mut came, mut gone, mut next, mut count) = (0.0, 0.0, 0.0, 0u32);
        let steps = (seconds / dt).round() as u32;
        for k in 0..steps {
            let now = f64::from(k) * dt;
            while next <= now {
                let u = |i| rng.uniform_f64(count, 0, i);
                let d = FINEST - (1.0 - u(0)).ln() / self.slope;
                let volume = PI / 6.0 * d.min(5e-3).powi(3);
                came += volume;
                drops.push(Drop {
                    x: HALF * (2.0 * u(1) - 1.0),
                    y: LOW + (HIGH - LOW) * u(2),
                    volume,
                    foot: self.wet.foot(volume),
                    speed: 0.0,
                    wake: (0.0, 0.0),
                    name: count,
                });
                let last = drops.len() - 1;
                self.join(&mut drops, last);
                // Waiting times of independent arrivals.
                next += -every * (1.0 - u(3)).ln();
                count += 1;
            }
            let mut i = 0;
            while i < drops.len() {
                let r = drops[i].foot;
                // A drop that runs has a smaller angle to overcome and stops a little later (unverified).
                let holds = if drops[i].speed > 0.0 {
                    0.96 * big
                } else {
                    big
                };
                if r <= holds {
                    drops[i].speed = 0.0;
                    drops[i].volume += drops[i].wake.0;
                    drops[i].foot = self.wet.foot(drops[i].volume);
                    drops[i].wake = (0.0, 0.0);
                    i += 1;
                    continue;
                }
                let u = self.wet.speed(r.max(1.01 * big)).min(0.5);
                let step = u * dt;
                let lost = (film(u, self.wet.gravity) * 0.4 * r * step).min(0.2 * drops[i].volume);
                let top = drops[i].y + r;
                let d = &mut drops[i];
                d.speed = u;
                d.y -= step;
                d.volume -= lost;
                d.foot = self.wet.foot(d.volume);
                d.wake.0 += lost;
                d.wake.1 += step;
                // The film draws together into beads some of its own widths apart, unevenly.
                let gap = 2.4e-3 * (0.3 - (1.0 - rng.uniform_f64(d.name, count, 0)).ln());
                if d.wake.1 > gap + 0.5 * r {
                    let side = 2.0 * rng.uniform_f64(d.name, 1 + k, 1) - 1.0;
                    let bead = Drop {
                        x: d.x + 0.12 * r * side,
                        y: top + 0.35 * r,
                        volume: d.wake.0,
                        foot: self.wet.foot(d.wake.0),
                        speed: 0.0,
                        wake: (0.0, 0.0),
                        name: count.wrapping_add(k.wrapping_mul(7919)),
                    };
                    d.wake = (0.0, 0.0);
                    drops.push(bead);
                }
                let left = self.join(&mut drops, i);
                if drops[left].y < LOW - 2.0 * r {
                    gone += drops[left].water();
                    drops.swap_remove(left);
                }
                i += 1;
            }
        }
        (drops, came, gone)
    }

    /// Lets the drop `i` swallow all that it touches; gives its new place in the list.
    fn join(&self, drops: &mut Vec<Drop>, mut i: usize) -> usize {
        loop {
            let me = drops[i];
            let r = me.foot;
            let hit = drops.iter().enumerate().position(|(j, o)| {
                let reach = r + o.foot;
                j != i && (o.x - me.x).powi(2) + (o.y - me.y).powi(2) < (0.93 * reach).powi(2)
            });
            let Some(j) = hit else { return i };
            let o = drops[j];
            let all = me.volume + o.volume;
            let runs = me.speed.max(o.speed);
            let lead = if me.volume >= o.volume { me } else { o };
            drops[i] = Drop {
                x: (me.x * me.volume + o.x * o.volume) / all,
                y: (me.y * me.volume + o.y * o.volume) / all,
                volume: all,
                foot: self.wet.foot(all),
                speed: runs,
                wake: (me.wake.0 + o.wake.0, me.wake.1.max(o.wake.1)),
                name: lead.name,
            };
            drops.swap_remove(j);
            if i == drops.len() {
                i = j;
            }
        }
    }
}

/// Body of a drop on the outer face `z = 0` of the pane; the outside is at `−z`.
fn body(wet: &Wetting, d: &Drop, seed: u64) -> Surf {
    let r = d.foot;
    let (rings, sides) = match r {
        r if r < 0.3e-3 => (4, 14),
        r if r < 0.9e-3 => (7, 26),
        r if r < 2.2e-3 => (11, 44),
        _ => (18, 72),
    };
    let size = r / wet.largest();
    // Feet are pinned on dirt here and there, larger ones more; running drops have a tail.
    let rough = 0.05 + 0.13 * size.min(1.0);
    let tail = if d.speed > 0.0 {
        0.9 + 2.0 * d.speed
    } else {
        // Those that crept down before have a point above; most do not.
        let crept = noise(seed + 1, v(f64::from(d.name % 8191) * 5.3, 0.0, 0.0), 1);
        (0.15 + 0.8 * crept).max(0.0) * size.min(1.0)
    };
    let own = v(
        f64::from(d.name % 4096) * 3.7,
        f64::from(d.name / 4096),
        0.0,
    );
    let place = |rho: f64, a: f64| {
        let (s, c) = a.sin_cos();
        let q = 1.0 + rough * noise(seed, own + v(1.3 * c, 1.3 * s, 0.0), 2);
        let up = (rho * s).max(0.0);
        let x = rho * c * q * (1.0 - 0.32 * tail.min(1.0) * up);
        let y = rho * s * q + tail * 0.55 * up * up;
        (d.x + r * x, MIDDLE + d.y + r * y)
    };
    let mut cap = Surf::grid(sides, rings, true, |u, w| {
        let a = -2.0 * PI * u;
        let rho = 1.0 - w;
        let (x, y) = place(rho, a);
        let h = wet.height(r, rho * a.cos(), -rho * a.sin());
        v(x, y, -h - 1e-6)
    });
    let foot = Surf::grid(sides, 1, true, |u, w| {
        let (x, y) = place(1.0 - w, 2.0 * PI * u);
        v(x, y, -1e-6)
    });
    cap.add(foot);
    cap
}

pub(super) fn rain_on_window(cx: &Cx) -> Result<Parts, String> {
    let tan = |k: &str| cx.get(k).to_radians().tan();
    let wet = Wetting {
        advance: tan("advancing"),
        recede: tan("receding").min(0.95 * tan("advancing")),
        gravity: cx.si("env.planet.surface_gravity")?,
    };
    // Sizes of rain drops: N(D) = 8000 /m³/mm · exp(−Λ D), Λ = 4.1 R^−0.21 /mm (Marshall & Palmer 1948).
    let slope = 4.1e3 * cx.get("rain").powf(-0.21);
    let share = 0.1; // of the drops in the wind that reach a pane below the eaves (unverified)
    let rate = 8.0e6 / slope * (-slope * FINEST).exp() * cx.get("wind") * share;
    let seed = cx.count("seed") as u64;
    let shower = Shower {
        wet,
        rate,
        slope,
        seed,
    };
    let (drops, ..) = shower.after(cx.get("seconds") + cx.time);
    let mut water = Surf::default();
    for d in &drops {
        water.add(body(&wet, d, 5080 + seed));
    }
    let n = library::clear("water")?
        .refractive_index(Length::new(550e-9))
        .map_err(|e| format!("{e:?}"))?;
    let still = Glass::from_function("water", [0.3, 0.9], move |_| n);
    let mut out = street::street(cx)?;
    out.push(water.round(street::clear_body(still))?);
    // The faces of a pane are parallel and turn no ray, so the pane is a sheet just inside the drops.
    let g = library::clear("N-BK7")?;
    let sheet = Surf::grid(1, 1, false, |a, b| {
        v(0.6 * (a - 0.5), MIDDLE + 0.6 * (b - 0.5), 0.0)
    });
    out.push(sheet.with(bare(vec![layer(
        move |l| g.refractive_index(l).unwrap_or(f64::NAN),
        echo_light::integrator::extended::ScalarField::Uniform(5e-3),
    )]))?);
    Ok(out.into())
}
