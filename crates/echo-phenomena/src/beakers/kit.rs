//! Glassware, liquids, stands and the bench of the class.
//!
//! A vessel is the inner profile of its wall and a thickness. Liquids lie in it in layers that touch the
//! glass and each other without air between them, and the uppermost climbs at the wall.

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::spectral::Spectrum;
use echo_core::units::Length;
use echo_light::geometry::{ConvexSolid, HerdCopy};
use echo_light::integrator::extended::grain::{Grain, Term};
use echo_light::integrator::extended::{Phase, Volume};
use echo_light::integrator::texture::{Image, Mask, Placement, SpectralMap, Wrap};
use echo_light::integrator::{Material, Primitive, Scattering, SpectralSurface};
use echo_light::volume::{HenyeyGreenstein, MediumSpec};
use echo_optmat::dispersion::Glass;
use rayon::prelude::*;

use crate::fields::{cloud, tabulate};
use crate::gallery::Light;
use crate::places::{boards, herd, shared, upright};
use crate::shapes::{Surf, V, v};
use crate::stuff::{self, Kit, fractal, grain};
use crate::surfaces::metal;
use crate::{Cx, Parts, library, rgb};

pub(super) const SEED: crate::Input = crate::input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);
/// Choice of the surroundings.
pub(super) const BACKDROP: crate::Input =
    crate::input("backdrop", "実験台と壁（0 か 1）", "1", 1.0, 0.0, 1.0);
/// Light of a cloudy day from the windows of the class.
pub(super) const CLOUDY: Light = Light::Overcast;
/// Height of the worktop of [`bench`].
pub(super) const TOP: f64 = 0.03;
/// Molar gas constant, J/(mol K).
pub(super) const R: f64 = 8.314_462_618;

pub(super) fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

pub(super) fn mix(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    let t = t.clamp(0.0, 1.0);
    std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t)
}

pub(super) fn smooth(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

// ---------------------------------------------------------------- light in liquids

/// Clear body of the same index at all wavelengths: a beaker shows no visible dispersion, and the tracer can
/// then follow several wavelengths along one path.
pub(super) fn plain(n: f64) -> Glass {
    Glass::from_function("clear", [0.3, 0.9], move |_| n)
}

/// Index of a clear medium of the library at 550 nm.
pub(super) fn index(id: &str) -> Result<f64, String> {
    library::clear(id)?
        .refractive_index(Length::new(550e-9))
        .map_err(text)
}

pub(super) const WATER: f64 = 1.3347;

/// Smooth boundary: `inside` lies behind the normal, `outside` on its side (1: air).
pub(super) fn face(inside: f64, outside: f64) -> Material {
    Material::surface(SpectralSurface::Dielectric {
        glass: plain(inside),
        alpha: 0.0,
        exterior: (outside > 1.0).then(|| plain(outside)),
        scattering: Scattering::Single,
    })
}

/// Absorption and scattering coefficients (1/m) against the wavelength in nm.
pub(super) fn medium(
    a: impl Fn(f64) -> f64,
    s: impl Fn(f64) -> f64,
    g: f64,
) -> Result<MediumSpec, String> {
    MediumSpec::new(per_nm(a), per_nm(s), g).map_err(text)
}

pub(super) fn per_nm(f: impl Fn(f64) -> f64) -> Spectrum {
    rgb::sampled(|l| f(l.value() * 1e9))
}

/// Absorption (1/m) of a dye of `molar` mol/L with Gaussian bands: strength (L/mol/cm, decadic), centre and
/// width (nm).
pub(super) fn bands(list: &[(f64, f64, f64)], molar: f64) -> impl Fn(f64) -> f64 + use<> {
    let list = list.to_vec();
    move |l| {
        list.iter()
            .map(|(e, c, w)| e * (-0.5 * ((l - c) / w).powi(2)).exp())
            .sum::<f64>()
            * molar
            * 100.0
            * std::f64::consts::LN_10
    }
}

/// Reflectance of a thick layer with the absorption `k` and the scattering `s` (Kubelka & Munk 1931).
pub(super) fn thick(k: f64, s: f64) -> f64 {
    let q = (k / s).max(0.0);
    1.0 + q - (q * q + 2.0 * q).sqrt()
}

/// Linear sRGB of a reflectance over the wavelength (nm) under D65.
pub(super) fn colour(r: impl Fn(f64) -> f64) -> [f64; 3] {
    let (mut xyz, mut y) = ([0.0; 3], 0.0);
    for nm in (380..=780).step_by(5) {
        let l = Length::new(f64::from(nm) * 1e-9);
        let (c, e) = (echo_core::spectral::cie1931_2deg().eval(l), rgb::d65(l));
        y += c[1] * e;
        for k in 0..3 {
            xyz[k] += c[k] * e * r(f64::from(nm));
        }
    }
    echo_observer::output::xyz_to_linear_srgb(xyz.map(|x| x / y)).map(|x| x.clamp(0.0, 1.0))
}

// ---------------------------------------------------------------- vessels

/// Liquid (or gas) in a vessel up to the height `to`.
#[derive(Clone)]
pub(super) struct Fill {
    pub(super) to: f64,
    pub(super) index: f64,
    pub(super) medium: Option<MediumSpec>,
    /// Matte body that light does not cross: thick suspensions and pastes.
    pub(super) paint: Option<Material>,
}

/// Suspension or paste whose reflectance (nm) is known.
pub(super) fn opaque(to: f64, r: impl Fn(f64) -> f64) -> Fill {
    Fill {
        to,
        index: WATER,
        medium: None,
        paint: Some(Material::lambertian(per_nm(r))),
    }
}

/// Water with a dye up to `to`.
pub(super) fn dyed(to: f64, a: impl Fn(f64) -> f64) -> Result<Fill, String> {
    Ok(Fill {
        to,
        index: WATER,
        medium: Some(medium(a, |_| 0.0, 0.0)?),
        paint: None,
    })
}

pub(super) fn water(to: f64) -> Fill {
    Fill {
        to,
        index: WATER,
        medium: None,
        paint: None,
    }
}

/// Body of revolution of glass: inner profile `(r, y)` from the middle of the bottom to the rim (or to a
/// closed top at `r = 0`), heights never falling.
pub(super) struct Vessel {
    pub(super) inner: Vec<(f64, f64)>,
    pub(super) wall: f64,
    /// Radius of a body on the axis that stands in the liquid and breaks its surface.
    pub(super) hole: f64,
    /// Height up to which the vessel itself stands in water.
    pub(super) sunk: Option<f64>,
    /// Ice that floats in the uppermost liquid.
    pub(super) ice: Vec<ConvexSolid>,
}

/// Quarter turns between straight pieces: replaces each corner of a polyline by an arc-like curve that starts
/// `cut` before it.
fn rounded(points: &[(f64, f64, f64)]) -> Vec<(f64, f64)> {
    let mut out = Vec::new();
    for (i, &(r, y, cut)) in points.iter().enumerate() {
        if cut <= 0.0 || i == 0 || i + 1 == points.len() {
            out.push((r, y));
            continue;
        }
        let toward = |q: (f64, f64, f64)| {
            let d = (q.0 - r).hypot(q.1 - y).max(1e-12);
            let c = cut.min(0.5 * d) / d;
            (r + (q.0 - r) * c, y + (q.1 - y) * c)
        };
        let (a, b) = (toward(points[i - 1]), toward(points[i + 1]));
        for k in 0..=10 {
            let t = f64::from(k) / 10.0;
            let w = [(1.0 - t) * (1.0 - t), 2.0 * t * (1.0 - t), t * t];
            out.push((
                w[0] * a.0 + w[1] * r + w[2] * b.0,
                w[0] * a.1 + w[1] * y + w[2] * b.1,
            ));
        }
    }
    out
}

/// Capillary length of water, m, and the climb of its edge at a contact angle of 20°.
const CAPILLARY: f64 = 2.7e-3;

fn climb() -> f64 {
    CAPILLARY * (2.0 * (1.0 - 20f64.to_radians().sin())).sqrt()
}

impl Vessel {
    /// Corners `(r, y, rounding)`.
    pub(super) fn new(corners: &[(f64, f64, f64)], wall: f64) -> Self {
        Self {
            inner: rounded(corners),
            wall,
            hole: 0.0,
            sunk: None,
            ice: Vec::new(),
        }
    }

    pub(super) fn beaker(r: f64, high: f64) -> Self {
        let wall = 0.0016;
        Self::new(
            &[
                (0.0, wall, 0.0),
                (r, wall, 0.005),
                (r, high - 0.004, 0.003),
                (r + 0.0018, high, 0.0),
            ],
            wall,
        )
    }

    /// Test tube with a round bottom.
    pub(super) fn tube(r: f64, high: f64, wall: f64) -> Self {
        let mut inner: Vec<(f64, f64)> = (0..=12)
            .map(|i| {
                let (s, c) = (0.5 * PI * f64::from(i) / 12.0).sin_cos();
                (r * s, wall + r - r * c)
            })
            .collect();
        inner[0].0 = 0.0;
        inner.push((r, high - 0.002));
        inner.push((r + 0.0008, high));
        Self {
            inner,
            wall,
            hole: 0.0,
            sunk: None,
            ice: Vec::new(),
        }
    }

    /// Conical flask: radius of the bottom, of the neck, height of the shoulder and the whole.
    pub(super) fn conical(r: f64, neck: f64, shoulder: f64, high: f64) -> Self {
        let wall = 0.0017;
        Self::new(
            &[
                (0.0, wall, 0.0),
                (r, wall, 0.012),
                (neck, shoulder, 0.012),
                (neck, high - 0.004, 0.003),
                (neck + 0.0022, high, 0.0),
            ],
            wall,
        )
    }

    /// Radius inside at the height `y`.
    pub(super) fn radius(&self, y: f64) -> f64 {
        let p = &self.inner;
        if y <= p[0].1 {
            return 0.0;
        }
        for w in p.windows(2) {
            if y <= w[1].1 && w[1].1 > w[0].1 {
                return w[0].0 + (w[1].0 - w[0].0) * (y - w[0].1) / (w[1].1 - w[0].1);
            }
        }
        p[p.len() - 1].0
    }

    /// Volume inside below `y`, m³.
    pub(super) fn holds(&self, y: f64) -> f64 {
        self.slice(f64::NEG_INFINITY, y)
            .windows(2)
            .map(|w| {
                let (a, b) = (w[0].0, w[1].0);
                PI / 3.0 * (a * a + a * b + b * b) * (w[1].1 - w[0].1)
            })
            .sum()
    }

    /// Height up to which `volume` m³ fill it.
    pub(super) fn level(&self, volume: f64) -> f64 {
        let (mut a, mut b) = (self.inner[0].1, self.inner[self.inner.len() - 1].1);
        for _ in 0..60 {
            let m = 0.5 * (a + b);
            if self.holds(m) < volume {
                a = m;
            } else {
                b = m;
            }
        }
        0.5 * (a + b)
    }

    /// Part of the profile between two heights.
    fn slice(&self, from: f64, to: f64) -> Vec<(f64, f64)> {
        let mut out = Vec::new();
        for (i, &(r, y)) in self.inner.iter().enumerate() {
            if i > 0 {
                let (a, b) = (self.inner[i - 1], (r, y));
                for cut in [from, to] {
                    if a.1 < cut && cut < b.1 {
                        let t = (cut - a.1) / (b.1 - a.1);
                        out.push((a.0 + (b.0 - a.0) * t, cut));
                    }
                }
            }
            if (from..=to).contains(&y) {
                out.push((r, y));
            }
        }
        out
    }

    pub(super) fn outer(&self) -> Vec<(f64, f64)> {
        let p = &self.inner;
        let n = p.len();
        (0..n)
            .map(|i| {
                let dir = |a: (f64, f64), b: (f64, f64)| {
                    let l = (b.0 - a.0).hypot(b.1 - a.1).max(1e-12);
                    ((b.0 - a.0) / l, (b.1 - a.1) / l)
                };
                let a = if i == 0 {
                    (1.0, 0.0)
                } else {
                    dir(p[i - 1], p[i])
                };
                let b = if i + 1 == n {
                    if p[i].0 < 1e-9 { (-1.0, 0.0) } else { a }
                } else {
                    dir(p[i], p[i + 1])
                };
                let (x, y) = (a.0 + b.0, a.1 + b.1);
                let l = x.hypot(y).max(1e-9);
                let r = if p[i].0 < 1e-9 {
                    0.0
                } else {
                    p[i].0 + self.wall * y / l
                };
                (r, p[i].1 - self.wall * x / l)
            })
            .collect()
    }

    /// Glass and what is in it, from below.
    pub(super) fn filled(&self, fills: &[Fill]) -> Result<Vec<Primitive>, String> {
        let glass = index("N-BK7")?;
        let segments = 144;
        let closed = self.inner[self.inner.len() - 1].0 < 1e-9;
        let top = self.inner[self.inner.len() - 1].1;
        let edge = |i: usize| {
            if i + 1 < fills.len() || fills[i].to >= top || fills[i].index < 1.1 {
                fills[i].to.min(top)
            } else {
                (fills[i].to + climb()).min(top - 1e-4)
            }
        };
        let wet = if fills.is_empty() {
            f64::NEG_INFINITY
        } else {
            edge(fills.len() - 1)
        };
        let mut shell = self.outer();
        let mut out = Vec::new();
        let dry = if wet >= top {
            Vec::new()
        } else {
            self.slice(wet, top)
        };
        if closed {
            let whole = Surf::lathe(&shell, segments);
            match self.sunk {
                None => out.push(whole.round(face(glass, 1.0))?),
                Some(y) => out.extend(halves(&whole, (glass, None), y, true)?),
            }
            if dry.len() > 1 {
                let d: Vec<_> = dry.into_iter().rev().collect();
                out.push(Surf::lathe(&d, segments).round(face(glass, 1.0))?);
            }
        } else {
            let (a, b) = (shell[shell.len() - 1], self.inner[self.inner.len() - 1]);
            let (m, h) = (
                (0.5 * (a.0 + b.0), 0.5 * (a.1 + b.1)),
                (0.5 * (a.0 - b.0), 0.5 * (a.1 - b.1)),
            );
            shell.extend((1..8).map(|i| {
                let (s, c) = (PI * f64::from(i) / 8.0).sin_cos();
                (m.0 + h.0 * c - h.1 * s, m.1 + h.1 * c + h.0 * s)
            }));
            shell.extend(dry.into_iter().rev());
            out.push(Surf::lathe(&shell, segments).round(face(glass, 1.0))?);
        }
        let mut from = f64::NEG_INFINITY;
        for (i, f) in fills.iter().enumerate() {
            let e = edge(i);
            let side = self.slice(from, e);
            from = e;
            let filled = |m: Material| match &f.medium {
                Some(s) => m.with_interior(s.clone()),
                None => m,
            };
            out.push(match &f.paint {
                // The matte side looks at the glass.
                Some(p) => Surf::lathe(&side, segments).round(p.clone())?,
                None => Surf::lathe(&side, segments).round(filled(face(f.index, glass)))?,
            });
            if e >= top {
                continue;
            }
            let r = side[side.len() - 1].0;
            let up = e - f.to;
            let lid: Vec<(f64, f64)> = (0..=40)
                .map(|k| {
                    let q = r - (r - self.hole) * (f64::from(k) / 40.0).powi(2);
                    (q, f.to + up * (-(r - q) / CAPILLARY).exp())
                })
                .collect();
            let over = fills.get(i + 1);
            let mut m = filled(face(f.index, over.map_or(1.0, |o| o.index)));
            if let Some(s) = over.and_then(|o| o.medium.clone()) {
                m = m.with_exterior(s);
            }
            if let Some(p) = &f.paint {
                m = p.clone();
            }
            if self.ice.is_empty() || over.is_some() {
                out.push(Surf::lathe(&lid, segments).round(m)?);
                continue;
            }
            // Open water between the wall and the ice.
            let height = |q: f64| f.to + up * (-(r - q).max(0.0) / CAPILLARY).exp();
            let open = image([1400, 1400], |a, b| {
                let p = v(r * (2.0 * a - 1.0), f.to, r * (1.0 - 2.0 * b));
                let free = p.x.hypot(p.z) < r && self.ice.iter().all(|s| !s.contains_strictly(p));
                [0.0, 0.0, 0.0, f64::from(u8::from(free))]
            })?;
            let lid = Sheet::new([160, 160], |a, b| {
                let (x, z) = (r * (2.0 * a - 1.0), r * (1.0 - 2.0 * b));
                v(x, height(x.hypot(z)), z)
            });
            out.push(lid.cut(&open, m, 3, (0.5, 2.0))?);
            // Air caught in the ice makes it cloudy (strength unverified).
            let cloudy = medium(|_| 0.0, |_| 45.0, 0.0)?;
            for s in &self.ice {
                let s = s.mesh();
                let s = Surf {
                    v: s.vertices,
                    t: s.triangles,
                };
                out.extend(halves(&s, (index("ice")?, Some(&cloudy)), f.to, false)?);
            }
        }
        Ok(out)
    }

    /// Substance spread unevenly in the liquid between two heights: `f` times the coefficients (1/m).
    pub(super) fn murk(
        &self,
        (lo, hi): (f64, f64),
        n: usize,
        f: impl Fn(V) -> f64 + Sync,
        a: impl Fn(f64) -> f64,
        s: impl Fn(f64) -> f64,
        g: f64,
    ) -> Result<Volume, String> {
        let r = self.inner.iter().map(|p| p.0).fold(0.0, f64::max);
        let pad = 0.0004;
        let field = tabulate(v(-r, lo, -r), v(r, hi, r), n, |p| {
            if p.y < lo + pad || p.y > hi - pad || p.x.hypot(p.z) > self.radius(p.y) - pad {
                0.0
            } else {
                f(p).max(0.0)
            }
        })?;
        cloud(
            field,
            per_nm(a),
            per_nm(s),
            Phase::HenyeyGreenstein(HenyeyGreenstein::new(g).map_err(text)?),
        )
    }

    /// White lines of a scale on the outside, facing the camera: from `lo` to `hi`, every fifth one longer.
    pub(super) fn scale(
        &self,
        lo: f64,
        hi: f64,
        count: u32,
        turn: f64,
    ) -> Result<Primitive, String> {
        let mut s = Surf::default();
        for i in 0..count {
            let y = lo + (hi - lo) * f64::from(i) / f64::from(count - 1);
            let r = self.radius(y) + self.wall + 6e-5;
            let half = if i % 5 == 0 { 0.0070 } else { 0.0042 } / r;
            s.add(Surf::grid(14, 1, false, |a, b| {
                let t = turn + 0.5 * PI - half * (2.0 * a - 1.0)
                    + if i % 5 == 0 { 0.0 } else { 0.0028 / r };
                v(r * t.cos(), y + 0.0007 * (b - 0.5), r * t.sin())
            }));
        }
        s.with(stuff::glaze([0.86, 0.86, 0.84], 0.35, 811)?)
    }
}

/// Cuts a surface at the height `y`: what lies above, and what lies below.
///
/// A clip plane or an excluded solid of the tracer would not move with an entry that is placed in a scene.
pub(super) fn split(s: &Surf, y: f64) -> [Surf; 2] {
    let mut out = [Surf::default(), Surf::default()];
    for t in &s.t {
        let p = t.map(|i| s.v[i as usize]);
        for (side, o) in [1.0, -1.0].into_iter().zip(&mut out) {
            let mut kept: Vec<V> = Vec::new();
            for i in 0..3 {
                let (a, b) = (p[i], p[(i + 1) % 3]);
                let (da, db) = (side * (a.y - y), side * (b.y - y));
                if da >= 0.0 {
                    kept.push(a);
                }
                if (da > 0.0 && db < 0.0) || (da < 0.0 && db > 0.0) {
                    let mut c = a + (b - a) * (da / (da - db));
                    c.y = y;
                    kept.push(c);
                }
            }
            if kept.len() >= 3 {
                let k = o.v.len() as u32;
                o.v.extend(&kept);
                for i in 1..kept.len() as u32 - 1 {
                    o.push(k, k + i, k + i + 1);
                }
            }
        }
    }
    out
}

/// Clear body of the index `n` that stands in water up to the height `y`.
pub(super) fn halves(
    s: &Surf,
    (n, inside): (f64, Option<&MediumSpec>),
    y: f64,
    smooth: bool,
) -> Result<Vec<Primitive>, String> {
    split(s, y)
        .into_iter()
        .zip([1.0, WATER])
        .filter(|(s, _)| !s.t.is_empty())
        .map(|(s, outside)| {
            let mut m = face(n, outside);
            if let Some(i) = inside {
                m = m.with_interior(i.clone());
            }
            if smooth { s.round(m) } else { s.with(m) }
        })
        .collect()
}

/// Parts moved by `to` and turned about `y`.
pub(super) fn moved(parts: impl Into<Parts>, to: V, turn: f64) -> Result<Parts, String> {
    parts.into().placed(&crate::Placement {
        position: to,
        rotation: upright(v(0.0, 1.0, 0.0), 0.0).transpose() * upright(v(0.0, 1.0, 0.0), turn),
        scale: 1.0,
    })
}

/// Adds everything of `b` to `a`.
pub(super) fn join(a: &mut Parts, b: impl Into<Parts>) {
    let b = b.into();
    a.primitives.extend(b.primitives);
    a.volumes.extend(b.volumes);
    a.benders.extend(b.benders);
    a.portals.extend(b.portals);
    a.sources.extend(b.sources);
    a.obstacles.extend(b.obstacles);
}

/// Tipped about `x` by `tip`, turned about `y` by `turn`, and moved.
pub(super) fn put(mut s: Surf, turn: f64, tip: f64, to: V) -> Surf {
    let ((a, b), (c, d)) = (turn.sin_cos(), tip.sin_cos());
    s.map(|p| {
        let q = v(p.x, p.y * d - p.z * c, p.y * c + p.z * d);
        to + v(q.x * b + q.z * a, q.y, q.z * b - q.x * a)
    });
    s
}

/// Ball stretched to the half axes `h` around `c`.
pub(super) fn ball(c: V, h: V, n: usize) -> Surf {
    let profile: Vec<_> = (0..=n)
        .map(|i| {
            let (s, c) = (PI * (i as f64 / n as f64 - 0.5)).sin_cos();
            (if i % n == 0 { 0.0 } else { c }, s)
        })
        .collect();
    let mut s = Surf::lathe(&profile, 2 * n);
    s.map(|p| c + v(p.x * h.x, p.y * h.y, p.z * h.z));
    s
}

// ---------------------------------------------------------------- curves

/// Smooth curve through the points, `n` steps between two of them (Catmull and Rom).
pub(super) fn curve(p: &[V], n: usize) -> Vec<V> {
    let mut out = Vec::new();
    for w in 0..p.len() - 1 {
        let (a, b, c, d) = (
            p[w.saturating_sub(1)],
            p[w],
            p[w + 1],
            p[(w + 2).min(p.len() - 1)],
        );
        for i in 0..n {
            let t = i as f64 / n as f64;
            out.push(
                (b * 2.0
                    + (c - a) * t
                    + (a * 2.0 - b * 5.0 + c * 4.0 - d) * (t * t)
                    + (b * 3.0 - a - c * 3.0 + d) * (t * t * t))
                    * 0.5,
            );
        }
    }
    out.push(p[p.len() - 1]);
    out
}

/// Bends a body that stands along `y` from 0 so that its axis follows `path`.
pub(super) fn bent(mut s: Surf, path: &[V]) -> Surf {
    let n = path.len();
    let tangent = |i: usize| (path[(i + 1).min(n - 1)] - path[i.saturating_sub(1)]).normalized();
    let mut side = crate::shapes::perpendicular(tangent(0));
    let mut frames = Vec::with_capacity(n);
    let mut run = 0.0;
    for i in 0..n {
        let t = tangent(i);
        side = (side - t * side.dot(t)).normalized();
        if i > 0 {
            run += (path[i] - path[i - 1]).norm();
        }
        frames.push((run, path[i], side, t));
    }
    s.map(|p| {
        let k = frames.partition_point(|f| f.0 <= p.y).clamp(1, n - 1);
        let (a, b) = (frames[k - 1], frames[k]);
        let q = ((p.y - a.0) / (b.0 - a.0).max(1e-12)).clamp(0.0, 1.0);
        let over = p.y - p.y.clamp(0.0, run);
        let t = (a.3 + (b.3 - a.3) * q).normalized();
        let e = (a.2 + (b.2 - a.2) * q).normalized();
        a.1 + (b.1 - a.1) * q + t * over + e * p.x + e.cross(t) * p.z
    });
    s
}

fn length(path: &[V]) -> f64 {
    path.windows(2).map(|w| (w[1] - w[0]).norm()).sum()
}

/// Glass tube with open ends along `path`, outer and inner radius.
pub(super) fn pipe(path: &[V], outer: f64, inner: f64) -> Result<Primitive, String> {
    let (l, n) = (length(path), (2 * path.len()).max(8));
    let mut p: Vec<(f64, f64)> = (0..=n).map(|i| (outer, l * i as f64 / n as f64)).collect();
    p.extend((0..=n).rev().map(|i| (inner, l * i as f64 / n as f64)));
    p.push((outer, 0.0));
    bent(Surf::lathe(&p, 40), path).round(face(index("N-BK7")?, 1.0))
}

// ---------------------------------------------------------------- pictures on sheets

/// Picture of `n` texels from a colour over the unit square; the fourth number is free for masks.
pub(super) fn image(
    n: [usize; 2],
    f: impl Fn(f64, f64) -> [f64; 4] + Sync,
) -> Result<Arc<Image>, String> {
    let texels = (0..n[0] * n[1])
        .into_par_iter()
        .map(|i| {
            let at = |i: usize, n: usize| (i as f64 + 0.5) / n as f64;
            f(at(i % n[0], n[0]), at(i / n[0], n[1])).map(|x| x.clamp(0.0, 1.0) as f32)
        })
        .collect();
    Ok(Arc::new(Image::new(n[0], n[1], texels).ok_or("image")?))
}

/// Sheet `f(u, w)` of `n` cells with places on a picture.
pub(super) struct Sheet {
    pub(super) s: Surf,
    uvs: Arc<Vec<[[f32; 2]; 3]>>,
}

impl Sheet {
    pub(super) fn new(n: [usize; 2], f: impl Fn(f64, f64) -> V) -> Self {
        let s = Surf::grid(n[0], n[1], false, f);
        let place = |i: u32| {
            let i = i as usize;
            [
                (i % (n[0] + 1)) as f32 / n[0] as f32,
                (i / (n[0] + 1)) as f32 / n[1] as f32,
            ]
        };
        let uvs = Arc::new(s.t.iter().map(|t| t.map(place)).collect());
        Self { s, uvs }
    }

    fn placement(&self, image: &Arc<Image>) -> Placement {
        Placement {
            image: image.clone(),
            uvs: self.uvs.clone(),
            transform: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            wrap: [Wrap::Clamp; 2],
        }
    }

    /// The colours of the picture on the material.
    pub(super) fn shown(self, image: &Arc<Image>, material: Material) -> Result<Primitive, String> {
        static BASIS: std::sync::OnceLock<Arc<[Spectrum; 3]>> = std::sync::OnceLock::new();
        let basis = BASIS.get_or_init(|| {
            Arc::new(std::array::from_fn(|k| {
                rgb::sampled(|l| rgb::basis_at(l)[k])
            }))
        });
        let map = SpectralMap {
            placement: self.placement(image),
            basis: basis.clone(),
        };
        Ok(Primitive::new(
            self.s.mesh(true)?,
            material.with_reflectance_map(map),
        ))
    }

    /// The colours of the picture, only where its fourth number is at least a half.
    pub(super) fn cut_out(
        self,
        image: &Arc<Image>,
        material: Material,
    ) -> Result<Primitive, String> {
        let placement = self.placement(image);
        Ok(self.shown(image, material)?.masked(Mask {
            placement,
            channel: 3,
            min: 0.5,
            max: 2.0,
        }))
    }

    /// Only where the component `channel` of the picture lies in `min..max`.
    pub(super) fn cut(
        self,
        image: &Arc<Image>,
        material: Material,
        channel: usize,
        (min, max): (f64, f64),
    ) -> Result<Primitive, String> {
        let placement = self.placement(image);
        Ok(Primitive::new(self.s.mesh(true)?, material).masked(Mask {
            placement,
            channel,
            min,
            max,
        }))
    }
}

/// Nearly white ground for a picture: a clear face of the index `n` and the roughness `alpha`.
pub(super) fn ground(n: f64, alpha: f64, relief: Vec<Term>, seed: u32) -> Kit {
    Kit {
        tones: vec![rgb::reflectance([0.93; 3]), rgb::reflectance([0.995; 3])],
        tone: grain(0.6, (0.0, 1.0), vec![fractal([0.004; 3], 4, 0.5, seed)]),
        index: n,
        alpha: Grain::even(alpha),
        relief: (!relief.is_empty()).then(|| grain(0.0, (-1.0, 1.0), relief)),
        through: 0.0,
        lying: false,
    }
}

// ---------------------------------------------------------------- tools

/// Many copies of one body: place, size and turn.
pub(super) fn many(
    s: Surf,
    smooth: bool,
    at: impl IntoIterator<Item = (V, f64, V, f64)>,
    m: Material,
) -> Result<Primitive, String> {
    let copies = at
        .into_iter()
        .map(|(position, scale, up, spin)| HerdCopy {
            mesh: 0,
            rotation: upright(up, spin),
            scale,
            position,
        })
        .collect();
    Ok(herd(vec![shared(s, smooth)?], copies, m))
}

/// Bubbles of gas in water: places and radii.
pub(super) fn bubbles(list: &[(V, f64)]) -> Result<Vec<Primitive>, String> {
    if list.is_empty() {
        return Ok(Vec::new());
    }
    let one = ball(v(0.0, 0.0, 0.0), v(1.0, 1.0, 1.0), 12);
    let up = v(0.0, 1.0, 0.0);
    Ok(vec![many(
        one,
        true,
        list.iter().map(|&(p, a)| (p, a, up, 0.0)),
        face(1.000_45, WATER),
    )?])
}

/// Thermometer of 20 cm with red spirit that shows `celsius` (−10 to 110), its bulb at the origin, along `y`.
pub(super) fn thermometer(celsius: f64) -> Result<Vec<(Surf, Material)>, String> {
    let (r, long) = (0.0030, 0.20);
    let glass = Surf::lathe(
        &rounded(&[
            (0.0, 0.0, 0.0),
            (r, 0.0, 0.003),
            (r, long, 0.003),
            (0.0, long, 0.0),
        ]),
        36,
    );
    let mark = |t: f64| 0.022 + (long - 0.034) * (t + 10.0) / 120.0;
    let top = mark(celsius.clamp(-10.0, 110.0));
    // The front of the glass is a lens that widens the thread.
    let thread = Surf::lathe(
        &rounded(&[
            (0.0, 0.0012, 0.0),
            (0.0021, 0.0012, 0.0015),
            (0.0021, 0.0120, 0.0015),
            (0.0006, 0.0140, 0.0006),
            (0.0006, top, 0.0),
            (0.0, top + 0.0003, 0.0),
        ]),
        24,
    );
    let mut lines = Surf::default();
    for i in 0..=60 {
        let y = mark(-10.0 + 2.0 * f64::from(i));
        let half = if i % 5 == 0 { 0.75 } else { 0.42 };
        lines.add(Surf::grid(8, 1, false, |a, b| {
            let t = 0.5 * PI - half * (2.0 * a - 1.0);
            let q = r + 3e-5;
            v(q * t.cos(), y + 0.00022 * (b - 0.5), q * t.sin())
        }));
    }
    Ok(vec![
        (glass, face(index("N-BK7")?, 1.0)),
        (thread, stuff::glaze([0.62, 0.02, 0.02], 0.2, 821)?),
        (lines, stuff::glaze([0.03, 0.03, 0.03], 0.5, 822)?),
    ])
}

/// Bodies turned, tipped and moved together.
pub(super) fn set(
    list: Vec<(Surf, Material)>,
    turn: f64,
    tip: f64,
    to: V,
) -> Result<Vec<Primitive>, String> {
    list.into_iter()
        .map(|(s, m)| put(s, turn, tip, to).round(m))
        .collect()
}

/// Iron stand: foot, rod at `(x, z)` of the height `high`, and arms to the points `to` that end in a ring or
/// jaw of the radius given.
pub(super) fn stand(
    (x, z): (f64, f64),
    high: f64,
    arms: &[(V, f64)],
) -> Result<Vec<Primitive>, String> {
    let foot = Surf::block(
        v(x - 0.05, 0.0, z - 0.075),
        v(x + 0.05, 0.011, z + 0.075),
        0.003,
    );
    let mut rod = Surf::tube(&[v(x, 0.010, z), v(x, high, z)], 24, |_| 0.005);
    rod.add(ball(v(x, high, z), v(0.005, 0.002, 0.005), 8));
    let mut cast = Surf::default();
    for &(p, r) in arms {
        let at = v(x, p.y, z);
        let d = (p - at).normalized();
        rod.add(Surf::tube(&[at, p - d * r], 16, |_| 0.0032));
        cast.add(Surf::block(
            at - v(0.010, 0.012, 0.010),
            at + v(0.010, 0.012, 0.010),
            0.003,
        ));
        let screw = d.cross(v(0.0, 1.0, 0.0));
        rod.add(Surf::tube(&[at, at + screw * 0.026], 12, |_| 0.0025));
        cast.add(Surf::tube(
            &[at + screw * 0.024, at + screw * 0.030],
            14,
            |_| 0.007,
        ));
        let ring: Vec<V> = (0..=48)
            .map(|i| {
                let (s, c) = (2.0 * PI * f64::from(i) / 48.0).sin_cos();
                p + v(r * c, 0.0, r * s)
            })
            .collect();
        rod.add(Surf::tube(&ring, 12, |_| 0.0028));
    }
    Ok(vec![
        foot.with(stuff::glaze([0.05, 0.07, 0.09], 0.35, 831)?)?,
        cast.with(stuff::glaze([0.10, 0.11, 0.12], 0.4, 832)?)?,
        rod.round(metal("Cr", 0.12)?)?,
    ])
}

/// Stopper of rubber or cork: radius below and above, height, its lower face at `y`.
pub(super) fn stopper(r: (f64, f64), h: f64, y: f64) -> Surf {
    Surf::lathe(
        &rounded(&[
            (0.0, y, 0.0),
            (r.0, y, 0.001),
            (r.1, y + h, 0.0015),
            (0.0, y + h, 0.0),
        ]),
        60,
    )
}

/// Rack of wood for `n` test tubes with the outer radius `r` in a row, and the places of the tubes.
pub(super) fn rack(n: u32, gap: f64, r: f64, seed: u32) -> Result<(Primitive, Vec<V>), String> {
    let wide = 0.5 * gap * f64::from(n) + 0.006;
    let deep = r + 0.012;
    let mut s = Surf::block(v(-wide, 0.0, -deep), v(wide, 0.012, deep), 0.0015);
    for side in [-1.0, 1.0] {
        let c = side * (r + 0.0045);
        s.add(Surf::block(
            v(-wide, 0.062, c - 0.004),
            v(wide, 0.069, c + 0.004),
            0.001,
        ));
        s.add(Surf::block(
            v(side * (wide + 0.004) - 0.004, 0.0, -deep),
            v(side * (wide + 0.004) + 0.004, 0.078, deep),
            0.0015,
        ));
    }
    let at = (0..n)
        .map(|i| v(gap * (f64::from(i) - 0.5 * f64::from(n - 1)), 0.0122, 0.0))
        .collect();
    Ok((s.with(stuff::pine(0.3, seed)?)?, at))
}

/// What the bench is made of.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Bench {
    /// Black resin and a pale wall.
    Black,
    /// Pale laminate and a white wall.
    White,
    /// Old boards and a green wall.
    Wood,
}

/// Bottle for reagents with a ground stopper, of clear (0) or brown (1) glass, on the worktop.
fn bottle(high: f64, brown: bool, seed: u32) -> Result<Vec<Primitive>, String> {
    let r = 0.33 * high;
    let mut b = Vessel::new(
        &[
            (0.0, 0.003, 0.0),
            (r, 0.003, 0.004),
            (r, 0.60 * high, 0.3 * r),
            (0.36 * r, 0.74 * high, 0.2 * r),
            (0.36 * r, 0.86 * high, 0.003),
            (0.44 * r, 0.875 * high, 0.0),
        ],
        0.0022,
    );
    let mut out = Vec::new();
    if brown {
        // Brown bottle glass: iron and sulphur take the blue (band shape unverified). Its wall is drawn as
        // paint under a gloss, for the light inside is lost anyway.
        let s = b.outer();
        out.push(Surf::lathe(&s, 96).round(stuff::glaze([0.075, 0.026, 0.006], 0.05, seed)?)?);
    } else {
        b.wall = 0.002;
        out.extend(b.filled(&[water(0.45 * high)])?);
    }
    let cap = Surf::lathe(
        &rounded(&[
            (0.0, 0.84 * high, 0.0),
            (0.33 * r, 0.84 * high, 0.0),
            (0.36 * r, 0.885 * high, 0.001),
            (0.52 * r, 0.90 * high, 0.002),
            (0.52 * r, 0.955 * high, 0.003),
            (0.0, 0.96 * high, 0.0),
        ]),
        60,
    );
    out.push(cap.round(stuff::glaze([0.02, 0.02, 0.022], 0.25, seed + 1)?)?);
    let q = r + 0.0022 + 2e-4;
    let label = Surf::grid(30, 6, false, |a, w| {
        let t = 0.5 * PI + 0.75 * (1.0 - 2.0 * a);
        v(q * t.cos(), high * (0.17 + 0.30 * w), q * t.sin())
    });
    out.push(label.round(stuff::leaf_of_paper([0.72, 0.70, 0.62], seed + 2)?)?);
    Ok(out)
}

/// Puts the parts on the bench of a class in front of a wall. Light comes from the whole sky on the side of
/// the camera, as from a row of windows; the wall at the right keeps some of it off.
pub(super) fn bench(cx: &Cx, parts: impl Into<Parts>, kind: Bench) -> Result<Parts, String> {
    let parts = parts.into();
    if cx.get("backdrop") < 0.5 {
        return Ok(parts);
    }
    let mut parts = parts.placed(&crate::Placement {
        position: v(0.0, TOP, 0.0),
        ..crate::Placement::default()
    })?;
    let back = -0.30;
    match kind {
        Bench::Wood => {
            let rng = echo_core::rng::Rng::new(11, 0xBEA);
            let (m, c) = boards(
                &rng,
                5,
                ([-1.1, back], [1.0, 0.45]),
                TOP,
                (0.11, 9.0, 0.028),
            )?;
            parts.primitives.push(herd(m, c, stuff::walnut(0.45, 841)?));
        }
        _ => {
            let top = Surf::block(v(-1.1, TOP - 0.028, back), v(1.0, TOP, 0.45), 0.003);
            let m = if kind == Bench::Black {
                stuff::glaze([0.030, 0.032, 0.035], 0.26, 842)?
            } else {
                stuff::glaze([0.60, 0.60, 0.57], 0.22, 843)?
            };
            parts.primitives.push(top.with(m)?);
        }
    }
    let paint = match kind {
        Bench::Black => [0.56, 0.57, 0.55],
        Bench::White => [0.66, 0.65, 0.61],
        Bench::Wood => [0.40, 0.45, 0.40],
    };
    let mut wall = Surf::cuboid(v(-1.6, -0.2, back - 0.1), v(1.4, 1.3, back));
    wall.add(Surf::cuboid(v(0.9, -0.2, back), v(1.0, 1.3, 0.9)));
    parts
        .primitives
        .push(wall.with(stuff::plaster(paint, 844)?)?);
    // Upstand at the back edge.
    let strip = Surf::block(v(-1.1, TOP, back), v(0.9, TOP + 0.045, back + 0.012), 0.002);
    parts.primitives.push(strip.with(match kind {
        Bench::Black => stuff::glaze([0.030, 0.032, 0.035], 0.26, 845)?,
        Bench::White => stuff::glaze([0.60, 0.60, 0.57], 0.22, 846)?,
        Bench::Wood => stuff::walnut(0.45, 847)?,
    })?);
    Ok(parts)
}

/// Bottles that stand at the back of the bench at the places `x`, higher ones first.
pub(super) fn bottles(at: &[(f64, f64, bool)]) -> Result<Parts, String> {
    let mut out = Parts::default();
    for (i, &(x, high, brown)) in at.iter().enumerate() {
        let b = bottle(high, brown, 851 + 4 * i as u32)?;
        join(
            &mut out,
            moved(
                b,
                v(x, 0.0, -0.215 + 0.012 * (i % 2) as f64),
                0.3 * i as f64,
            )?,
        );
    }
    Ok(out)
}
