//! Specular manifold search: the chains of smooth mirror and refracting vertices that carry the
//! light of the Sun to a diffuse point `x_D` (ADR-0004, correction of 2026-12-23; PH-08-051).
//!
//! # Problem
//!
//! The Sun is at infinity in the direction `ω` (unit, from the scene toward the Sun). The light
//! travels in the direction `d_0 = -ω`. It meets smooth vertices `x_1, …, x_m`, each on a surface
//! of the scene, and then travels from `x_m` to `x_D`. Each vertex either reflects or refracts.
//! The unknowns are the `m` vertices (two degrees of freedom each), and the equations are the
//! law of each vertex (two equations each), so the system is square.
//!
//! # Vertex law
//!
//! For a vertex with incoming direction `d_in`, outgoing direction `d_out`, and outward normal `n`,
//! the generalized half vector is `h = a d_in - b d_out`, with `(a, b) = (n_i, n_t)` for a
//! refraction (`n_i` on the side the light comes from) and `(a, b) = (1, 1)` for a reflection.
//! The law says that `h` is parallel to `n`, that is, the tangential residual `P h` vanishes
//! (`P = 1 - n nᵀ`). For a refraction this is Snell's law `n_i sin θ_i = n_t sin θ_t` in vector
//! form. For a reflection it is the mirror law. A solution of the tangential equations has the
//! wrong branch when the normal component is wrong, so every candidate is checked against the
//! explicit reflection and refraction formulas (`validate`).
//!
//! # Newton iteration
//!
//! The unknowns are tangent coordinates `δ_k ∈ R²` at each vertex: `x_k ← Π_k(x_k + E_k δ_k)`,
//! where `E_k` is an orthonormal tangent frame and `Π_k` projects back onto the surface. The
//! analytic Jacobian of the residual `r_k = (h·e_1, h·e_2)` is built from `∂d/∂x = (1 - d dᵀ)/|Δx|`
//! and from `∂n/∂x`. The steps are halved until the residual decreases.
//!
//! # Jacobian of the map `ω ↦ ω_D`
//!
//! With `x(ω)` the solution, `ω_D = -d_m` is the direction at `x_D` toward the Sun (the
//! outgoing direction of the last vertex, reversed). Its derivative with respect to the Sun
//! direction is `∂ω_D/∂ω = (1 - d_m d_mᵀ)/|x_D - x_m| · ∂x_m/∂ω`, with `∂x/∂ω = -J_x⁻¹ J_ω`.
//! `J_D = |det ∂ω_D/∂ω|` is the solid-angle ratio `dω_D / dω` (sr per sr).
//!
//! # Irradiance at the diffuse point
//!
//! A Sun bundle of radiance `L` and solid angle `dω` reaches `x_D` through a chain from the
//! directions `dω_D = J dω`, seen from `x_D`. Radiance changes at a refraction by the square of
//! the index ratio (`L / n²` is invariant along a ray), and is kept by a reflection. The
//! radiance of the bundle at `x_D` is therefore `L · Π T_j · Π η_j²` with `η_j = n_t / n_i` at
//! refraction `j` and `T_j = 1 − R_j` the Fresnel transmittance. The irradiance it gives on a
//! surface with normal cosine `cos θ_D` is
//!
//! `E_D = Σ_s (L dω cos θ_D) · J_s · Π_j T_j · Π_j η_j²`,
//!
//! summed over the chains `s`. The factor `L dω cos θ_D` is the next-event weight of the direct
//! Sun, so the chain multiplies it by three factors: the solid-angle ratio, the Fresnel
//! product and the index product. For a chain that returns to the medium of the Sun (the glass
//! ball, the parallel plate) the index product is one. For a point under water it is
//! `(n_w / 1)² = n²` for one interface, which is why the flat-water test is checked with `J`
//! alone and the radiance factor is left to the caller.
//!
//! Terms: PH-08-051
//!
//! # Multiple solutions
//!
//! A point can receive the Sun through several chains. The unbiased estimator of their sum
//! (Zeltner, Georgiev, Jakob, Specular manifold sampling, 2020, unbiased variant) draws an
//! initial guess, finds a solution `s`, and then counts the draws needed until `s` is found
//! again. Its expectation is `Σ_s g_s`, because the number of draws until a repeat has mean
//! `1 / P_s` where `P_s` is the probability that a guess converges to `s`. The count is capped
//! by `max_draws`: a solution whose probability is below about `1 / max_draws` is then
//! under-counted (bias `≈ exp(-P_s max_draws)`).
//!
//! Terms: PH-08-051

use std::sync::atomic::{AtomicU64, Ordering};

use echo_core::math::Vec3;
use echo_core::rng::Rng;

use crate::geometry::uniform_sphere_direction;

type V3 = Vec3<f64>;

/// Unbiased estimates made by [`Manifold::estimate_sum_with`] in this process.
static ESTIMATES: AtomicU64 = AtomicU64::new(0);
/// Estimates whose first solution was found but never recaptured within `max_draws`. Each of
/// them under-counts its solution by the factor `≈ exp(−P_s max_draws)` (the bias bound).
static CAPPED: AtomicU64 = AtomicU64::new(0);

/// `(estimates, capped)` counted since the process started. Counters are global, so only the
/// difference over a single-threaded measurement is meaningful.
///
/// Terms: PH-08-051
pub fn estimate_counts() -> (u64, u64) {
    (
        ESTIMATES.load(Ordering::Relaxed),
        CAPPED.load(Ordering::Relaxed),
    )
}
/// Row-major 3×3 matrix: `m[i][j] = ∂(component i)/∂(component j)`.
type M3 = [[f64; 3]; 3];

/// Tolerance on the residual (dimensionless: it is built from unit vectors).
const RESIDUAL_TOL: f64 = 1e-11;
/// Newton iterations before giving up.
const MAX_ITER: usize = 100;
/// Halvings of the step before giving up on a Newton iteration.
const MAX_HALVINGS: usize = 40;
/// Tolerance on the explicit reflection and refraction check (dimensionless).
const LAW_TOL: f64 = 1e-8;
/// Two solutions are the same when every vertex agrees within this distance in metres.
pub const SAME_SOLUTION_TOL: f64 = 1e-8;
/// Smallest pivot accepted by the linear solver.
const PIVOT_TOL: f64 = 1e-14;

/// Shape of a smooth surface, in metres.
///
/// Terms: PH-08-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SmoothShape {
    /// Sphere; the normal points outward.
    Sphere {
        /// Centre in metres.
        center: V3,
        /// Radius in metres (`> 0`).
        radius: f64,
    },
    /// Plane; the normal is the stored unit vector (the outward side).
    Plane {
        /// A point on the plane in metres.
        point: V3,
        /// Unit normal (dimensionless).
        normal: V3,
    },
    /// Infinite circular cylinder; the normal points away from the axis.
    Cylinder {
        /// A point on the axis, in metres.
        point: V3,
        /// Unit axis (dimensionless).
        axis: V3,
        /// Radius in metres (`> 0`).
        radius: f64,
    },
}

/// What a vertex does to the light.
///
/// Terms: PH-08-051
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Interaction {
    /// Perfect specular reflection.
    Reflect,
    /// Refraction between two media. `outside` is the index on the side the outward normal
    /// points to, `inside` the index on the other side (dimensionless, `> 0`).
    Refract {
        /// Index on the outward side.
        outside: f64,
        /// Index on the inward side.
        inside: f64,
    },
}

/// A smooth vertex of a chain: a surface and its interaction.
///
/// Terms: PH-08-051
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpecularElement {
    /// The surface.
    pub shape: SmoothShape,
    /// The interaction of the light at the surface.
    pub interaction: Interaction,
}

/// A solved chain: one point per element and the Jacobian `dω_D / dω`.
///
/// Terms: PH-08-051
#[derive(Debug, Clone, PartialEq)]
pub struct Solution {
    /// Vertex positions in metres, in the order of the elements.
    pub vertices: Vec<V3>,
    /// Solid-angle ratio `|det ∂ω_D/∂ω|` (dimensionless).
    pub jacobian: f64,
}

/// A caustic problem: the chain of elements, the diffuse target and the Sun direction.
///
/// Terms: PH-08-051
#[derive(Debug, Clone)]
pub struct Manifold<'a> {
    elements: &'a [SpecularElement],
    target: V3,
    omega: V3,
    domain_radius: f64,
}

/// Per-vertex data at a given chain.
#[derive(Debug, Clone, Copy)]
struct Local {
    d_in: V3,
    d_out: V3,
    /// `1 / |x_k - x_{k-1}|`, zero for the first vertex (its incoming direction is fixed).
    inv_in: f64,
    /// `1 / |x_{k+1} - x_k|` (or to the target for the last vertex).
    inv_out: f64,
    n: V3,
    a: f64,
    b: f64,
    h: V3,
    lam: f64,
    e: [V3; 2],
}

/// Residual, Jacobian pieces and local data of a chain at one point.
struct Linear {
    locals: Vec<Local>,
    /// `2m × 2m` Jacobian with respect to the tangent coordinates of the vertices.
    jx: Vec<Vec<f64>>,
    /// `2m × 2` Jacobian with respect to the tangent coordinates of the Sun direction.
    jw: Vec<Vec<f64>>,
}

impl<'a> Manifold<'a> {
    /// Creates a problem. `omega` is normalized. `domain_radius` (metres) sets the region of the
    /// random initial guesses on planes and cylinders.
    ///
    /// # Panics
    /// Panics if `elements` is empty or `domain_radius` is not positive.
    ///
    /// Terms: PH-08-051
    pub fn new(elements: &'a [SpecularElement], target: V3, omega: V3, domain_radius: f64) -> Self {
        assert!(!elements.is_empty(), "a chain needs at least one element");
        assert!(domain_radius > 0.0, "domain radius must be positive");
        Self {
            elements,
            target,
            omega: omega.normalized(),
            domain_radius,
        }
    }

    /// Solves the chain from one initial guess (one point per element). Returns `None` when the
    /// Newton iteration does not converge or the converged chain fails the explicit laws.
    ///
    /// Terms: PH-08-051
    pub fn solve_from(&self, guess: &[V3]) -> Option<Solution> {
        assert_eq!(guess.len(), self.elements.len(), "one guess per element");
        let x = self.newton(guess.to_vec())?;
        let locals = self.locals(&x)?;
        if !validate(self.elements, &locals) {
            return None;
        }
        let jacobian = self.solid_angle_ratio(&x)?;
        Some(Solution {
            vertices: x,
            jacobian,
        })
    }

    /// Random initial guess number `draw` of the stream `key`, uniform on each surface within
    /// the domain. Dimensions `2k, 2k+1` of the draw are used by element `k`.
    ///
    /// Terms: PH-08-051
    pub fn random_guess(&self, rng: &Rng, key: u32, draw: u32) -> Vec<V3> {
        self.random_guess_with(|k| {
            (
                rng.uniform_f64(key, draw, 2 * k as u32),
                rng.uniform_f64(key, draw, 2 * k as u32 + 1),
            )
        })
    }

    /// Initial guess whose two uniform numbers for element `k` come from `uniform(k)`. The
    /// caller owns the random stream; the guess is uniform on each surface within the domain.
    ///
    /// Terms: PH-08-051
    pub fn random_guess_with(&self, uniform: impl Fn(usize) -> (f64, f64)) -> Vec<V3> {
        let target = self.target;
        self.elements
            .iter()
            .enumerate()
            .map(|(k, element)| {
                let (u1, u2) = uniform(k);
                match element.shape {
                    SmoothShape::Sphere { center, radius } => {
                        center + uniform_sphere_direction(u1, u2) * radius
                    }
                    SmoothShape::Plane { point, normal } => {
                        let base = target - normal * (target - point).dot(normal);
                        let [e1, e2] = frame(normal);
                        let r = self.domain_radius * u1.sqrt();
                        let phi = std::f64::consts::TAU * u2;
                        base + e1 * (r * phi.cos()) + e2 * (r * phi.sin())
                    }
                    SmoothShape::Cylinder {
                        point,
                        axis,
                        radius,
                    } => {
                        let along = (target - point).dot(axis);
                        let base = point + axis * along;
                        let [e1, e2] = frame(axis);
                        let phi = std::f64::consts::TAU * u1;
                        let z = self.domain_radius * (2.0 * u2 - 1.0);
                        base + axis * z + (e1 * phi.cos() + e2 * phi.sin()) * radius
                    }
                }
            })
            .collect()
    }

    /// Unbiased estimate of `Σ_s weight(s)` over all solutions `s` of the chain, from random
    /// initial guesses of the stream `key` (see the module documentation). `max_draws` caps the
    /// number of recapture draws; the cap is the only source of bias.
    ///
    /// Terms: PH-08-051
    pub fn estimate_sum<G: Fn(&Solution) -> f64>(
        &self,
        weight: G,
        rng: &Rng,
        key: u32,
        max_draws: u32,
    ) -> f64 {
        let Some(first) = self.solve_from(&self.random_guess(rng, key, 0)) else {
            return 0.0;
        };
        let g = weight(&first);
        for k in 1..=max_draws {
            let guess = self.random_guess(rng, key, k);
            if let Some(s) = self.solve_from(&guess)
                && same_solution(&s.vertices, &first.vertices)
            {
                return g * f64::from(k);
            }
        }
        0.0
    }

    /// Fresnel weight of the refractions of a solution: the product of `1 − R` over the
    /// refracting vertices (unpolarized `R`). Reflecting vertices are perfect mirrors (weight 1).
    ///
    /// Terms: PH-08-051
    pub fn fresnel_weight(&self, solution: &Solution) -> f64 {
        let Some(locals) = self.locals(&solution.vertices) else {
            return 0.0;
        };
        self.elements
            .iter()
            .zip(&locals)
            .map(|(element, l)| match element.interaction {
                Interaction::Reflect => 1.0,
                Interaction::Refract { .. } => {
                    1.0 - unpolarized_reflectance(l.a, l.b, l.d_in.dot(l.n).abs())
                }
            })
            .product()
    }

    /// Unbiased estimate of `Σ_s weight(s)` as an array (one entry per wavelength), with the
    /// initial guesses supplied by `guess(draw)`. Draw 0 is the first guess; draws `1..=max_draws`
    /// look for a recapture. The same estimator as [`Self::estimate_sum`], for weights that
    /// depend on the wavelength and for callers that own the random stream.
    ///
    /// Terms: PH-08-051
    pub fn estimate_sum_with<const N: usize, W, G>(
        &self,
        weight: W,
        guess: G,
        max_draws: u32,
    ) -> [f64; N]
    where
        W: Fn(&Solution) -> [f64; N],
        G: Fn(u32) -> Vec<V3>,
    {
        ESTIMATES.fetch_add(1, Ordering::Relaxed);
        let Some(first) = self.solve_from(&guess(0)) else {
            return [0.0; N];
        };
        let g = weight(&first);
        for k in 1..=max_draws {
            if let Some(s) = self.solve_from(&guess(k))
                && same_solution(&s.vertices, &first.vertices)
            {
                return g.map(|v| v * f64::from(k));
            }
        }
        CAPPED.fetch_add(1, Ordering::Relaxed);
        [0.0; N]
    }

    /// Fresnel and index factor of a solution, without the Jacobian. Element `k` has the
    /// interface `(outside, inside)` (indices on the outward and the inward side) and is a
    /// reflection when `reflect[k]`. A reflection gives the unpolarized reflectance `R` at the
    /// incidence of the solution, and a refraction gives `(1 − R)(n_t/n_i)²`. Both use the
    /// incidence and the sides of the solution, so the same interface works for either
    /// direction of travel.
    ///
    /// Terms: PH-08-051
    pub fn chain_fresnel(
        &self,
        solution: &Solution,
        interfaces: &[(f64, f64)],
        reflect: &[bool],
    ) -> f64 {
        let x = &solution.vertices;
        let mut weight = 1.0;
        for k in 0..x.len() {
            let d_in = if k == 0 {
                -self.omega
            } else {
                (x[k] - x[k - 1]).normalized()
            };
            let n = self.elements[k].shape.normal(x[k]);
            let cos_i = d_in.dot(n);
            let (outside, inside) = interfaces[k];
            let (a, b) = if cos_i < 0.0 {
                (outside, inside)
            } else {
                (inside, outside)
            };
            let r = unpolarized_reflectance(a, b, cos_i.abs());
            weight *= if reflect[k] {
                r
            } else {
                (1.0 - r) * (b / a) * (b / a)
            };
        }
        weight
    }

    /// Per-vertex data at the chain `x`, or `None` for a zero-length segment.
    fn locals(&self, x: &[V3]) -> Option<Vec<Local>> {
        let m = x.len();
        let mut out = Vec::with_capacity(m);
        for k in 0..m {
            let (d_in, inv_in) = if k == 0 {
                (-self.omega, 0.0)
            } else {
                let seg = x[k] - x[k - 1];
                let len = seg.norm();
                if !len.is_finite() || len <= 0.0 {
                    return None;
                }
                (seg * (1.0 / len), 1.0 / len)
            };
            let end = if k + 1 == m { self.target } else { x[k + 1] };
            let seg = end - x[k];
            let len = seg.norm();
            if !len.is_finite() || len <= 0.0 {
                return None;
            }
            let d_out = seg * (1.0 / len);
            let inv_out = 1.0 / len;
            let n = self.elements[k].shape.normal(x[k]);
            let (a, b) = match self.elements[k].interaction {
                Interaction::Reflect => (1.0, 1.0),
                Interaction::Refract { outside, inside } => {
                    if d_in.dot(n) < 0.0 {
                        (outside, inside)
                    } else {
                        (inside, outside)
                    }
                }
            };
            let h = d_in * a - d_out * b;
            out.push(Local {
                d_in,
                d_out,
                inv_in,
                inv_out,
                n,
                a,
                b,
                h,
                lam: h.dot(n),
                e: frame(n),
            });
        }
        Some(out)
    }

    /// Stacked tangential residual `(h·e_1, h·e_2)` of every vertex.
    fn residual(&self, x: &[V3]) -> Option<Vec<f64>> {
        let locals = self.locals(x)?;
        Some(
            locals
                .iter()
                .flat_map(|l| [l.h.dot(l.e[0]), l.h.dot(l.e[1])])
                .collect(),
        )
    }

    /// Residual, Jacobian and locals at `x`.
    fn linearize(&self, x: &[V3]) -> Option<Linear> {
        let locals = self.locals(x)?;
        let m = x.len();
        let n_dim = 2 * m;
        let mut jx = vec![vec![0.0; n_dim]; n_dim];
        let mut jw = vec![vec![0.0; 2]; n_dim];
        let frame_w = frame(self.omega);
        for k in 0..m {
            let l = &locals[k];
            let a = l.a;
            let b = l.b;
            let q_in = if k > 0 {
                projector(l.d_in, l.inv_in)
            } else {
                zero3()
            };
            let q_out = projector(l.d_out, l.inv_out);
            let dn = self.elements[k].shape.normal_jacobian(x[k]);
            // ∂R_k/∂x_k = E_kᵀ (a Q_in + b Q_out − λ ∂n/∂x) E_k.
            let diag = m3_add(
                &m3_add(&m3_scale(&q_in, a), &m3_scale(&q_out, b)),
                &m3_scale(&dn, -l.lam),
            );
            put_block(&mut jx, k, k, &sandwich(l.e, &diag, l.e));
            if k > 0 {
                put_block(
                    &mut jx,
                    k,
                    k - 1,
                    &sandwich(l.e, &m3_scale(&q_in, -a), locals[k - 1].e),
                );
            }
            if k + 1 < m {
                put_block(
                    &mut jx,
                    k,
                    k + 1,
                    &sandwich(l.e, &m3_scale(&q_out, -b), locals[k + 1].e),
                );
            }
            if k == 0 {
                // d_in = -ω, so ∂h/∂ω = −a I: the Sun direction enters vertex 0 only.
                let block = sandwich(l.e, &m3_scale(&identity(), -a), frame_w);
                for i in 0..2 {
                    jw[2 * k + i] = vec![block[i][0], block[i][1]];
                }
            }
        }
        Some(Linear { locals, jx, jw })
    }

    /// Newton iteration on the tangent coordinates, with step halving.
    fn newton(&self, mut x: Vec<V3>) -> Option<Vec<V3>> {
        let mut r = self.residual(&x)?;
        let mut norm = max_abs(&r);
        for _ in 0..MAX_ITER {
            if norm <= RESIDUAL_TOL {
                return Some(x);
            }
            let lin = self.linearize(&x)?;
            let rhs: Vec<Vec<f64>> = r.iter().map(|v| vec![-v]).collect();
            let delta: Vec<f64> = solve_linear(lin.jx, rhs)?
                .into_iter()
                .map(|row| row[0])
                .collect();
            let mut s = 1.0;
            let mut accepted = false;
            for _ in 0..MAX_HALVINGS {
                if let Some(trial) = self.step(&x, &delta, s)
                    && let Some(rt) = self.residual(&trial)
                {
                    let nt = max_abs(&rt);
                    if nt < norm {
                        x = trial;
                        r = rt;
                        norm = nt;
                        accepted = true;
                        break;
                    }
                }
                s *= 0.5;
            }
            if !accepted {
                return None;
            }
        }
        (norm <= RESIDUAL_TOL).then_some(x)
    }

    /// `x_k ← Π_k(x_k + s E_k δ_k)` for all vertices.
    fn step(&self, x: &[V3], delta: &[f64], s: f64) -> Option<Vec<V3>> {
        let mut out = Vec::with_capacity(x.len());
        for (k, xk) in x.iter().enumerate() {
            let [e1, e2] = frame(self.elements[k].shape.normal(*xk));
            let moved = *xk + e1 * (s * delta[2 * k]) + e2 * (s * delta[2 * k + 1]);
            let projected = self.elements[k].shape.project(moved);
            if !(projected.x.is_finite() && projected.y.is_finite() && projected.z.is_finite()) {
                return None;
            }
            out.push(projected);
        }
        Some(out)
    }

    /// `|det ∂ω_D/∂ω|` at the converged chain `x`.
    fn solid_angle_ratio(&self, x: &[V3]) -> Option<f64> {
        let lin = self.linearize(x)?;
        let m = x.len();
        // ∂x/∂δ_ω = −J_x⁻¹ J_ω, a 2m × 2 matrix.
        let sol = solve_linear(lin.jx.clone(), lin.jw.clone())?;
        let last = &lin.locals[m - 1];
        // ω_D = −d_out(last), so ∂ω_D/∂x_m = (1 − d dᵀ)/|x_D − x_m| (the sign cancels).
        let q = projector(last.d_out, last.inv_out);
        let e_d = frame(-last.d_out);
        let mid = sandwich(e_d, &q, last.e);
        // Rows of the last vertex in `sol`, with the minus sign of ∂x/∂δ_ω.
        let rows = [2 * (m - 1), 2 * (m - 1) + 1];
        let mut mat = [[0.0; 2]; 2];
        for (i, row_mat) in mat.iter_mut().enumerate() {
            for (j, cell) in row_mat.iter_mut().enumerate() {
                *cell = -(0..2).map(|t| mid[i][t] * sol[rows[t]][j]).sum::<f64>();
            }
        }
        let det = mat[0][0] * mat[1][1] - mat[0][1] * mat[1][0];
        det.is_finite().then_some(det.abs())
    }
}

impl SmoothShape {
    /// Nearest point of the surface to `p`, in metres.
    fn project(&self, p: V3) -> V3 {
        match *self {
            SmoothShape::Sphere { center, radius } => center + (p - center).normalized() * radius,
            SmoothShape::Plane { point, normal } => p - normal * (p - point).dot(normal),
            SmoothShape::Cylinder {
                point,
                axis,
                radius,
            } => {
                let w = p - point;
                let along = w.dot(axis);
                let radial = w - axis * along;
                point + axis * along + radial.normalized() * radius
            }
        }
    }

    /// Outward unit normal at the surface point `p`.
    pub(crate) fn normal(&self, p: V3) -> V3 {
        match *self {
            SmoothShape::Sphere { center, .. } => (p - center).normalized(),
            SmoothShape::Plane { normal, .. } => normal,
            SmoothShape::Cylinder { point, axis, .. } => {
                let w = p - point;
                (w - axis * w.dot(axis)).normalized()
            }
        }
    }

    /// Derivative `∂n/∂p` of the normal with respect to the point (3×3, row-major).
    fn normal_jacobian(&self, p: V3) -> M3 {
        match *self {
            SmoothShape::Sphere { center, radius } => {
                let n = (p - center).normalized();
                projector(n, 1.0 / radius)
            }
            SmoothShape::Plane { .. } => zero3(),
            SmoothShape::Cylinder { point, axis, .. } => {
                let w = p - point;
                let radial = w - axis * w.dot(axis);
                let rho = radial.norm();
                let n = radial * (1.0 / rho);
                // (I − a aᵀ − n nᵀ) / ρ, from n = P w / |P w| with P = I − a aᵀ.
                let perp = projector(axis, 1.0);
                m3_scale(&m3_add(&perp, &m3_scale(&outer(n, n), -1.0)), 1.0 / rho)
            }
        }
    }
}

/// Tangent frame `(e_1, e_2)` of a unit vector `n`: orthonormal and orthogonal to `n`.
fn frame(n: V3) -> [V3; 2] {
    let reference = if n.x.abs() < 0.9 {
        V3::new(1.0, 0.0, 0.0)
    } else {
        V3::new(0.0, 1.0, 0.0)
    };
    let e1 = n.cross(reference).normalized();
    let e2 = n.cross(e1);
    [e1, e2]
}

/// `(I − d dᵀ) · scale`.
fn projector(d: V3, scale: f64) -> M3 {
    let mut m = m3_scale(&outer(d, d), -1.0);
    for (i, row) in m.iter_mut().enumerate() {
        row[i] += 1.0;
    }
    m3_scale(&m, scale)
}

fn outer(a: V3, b: V3) -> M3 {
    let (a, b) = ([a.x, a.y, a.z], [b.x, b.y, b.z]);
    let mut m = [[0.0; 3]; 3];
    for (i, row) in m.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = a[i] * b[j];
        }
    }
    m
}

fn identity() -> M3 {
    let mut m = zero3();
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    m
}

fn zero3() -> M3 {
    [[0.0; 3]; 3]
}

fn m3_add(a: &M3, b: &M3) -> M3 {
    let mut m = zero3();
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = a[i][j] + b[i][j];
        }
    }
    m
}

fn m3_scale(a: &M3, s: f64) -> M3 {
    let mut m = zero3();
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = a[i][j] * s;
        }
    }
    m
}

fn m3_apply(m: &M3, v: V3) -> V3 {
    let v = [v.x, v.y, v.z];
    let mut out = [0.0; 3];
    for (i, o) in out.iter_mut().enumerate() {
        *o = (0..3).map(|j| m[i][j] * v[j]).sum();
    }
    V3::new(out[0], out[1], out[2])
}

/// `out[i][j] = row[i]ᵀ M col[j]`, the restriction of a 3×3 map to two tangent frames.
fn sandwich(row: [V3; 2], m: &M3, col: [V3; 2]) -> [[f64; 2]; 2] {
    let mut out = [[0.0; 2]; 2];
    for (i, out_row) in out.iter_mut().enumerate() {
        for (j, cell) in out_row.iter_mut().enumerate() {
            *cell = row[i].dot(m3_apply(m, col[j]));
        }
    }
    out
}

/// Writes the 2×2 block `(k, l)` of a `2m × 2m` matrix.
fn put_block(jx: &mut [Vec<f64>], k: usize, l: usize, block: &[[f64; 2]; 2]) {
    for i in 0..2 {
        for j in 0..2 {
            jx[2 * k + i][2 * l + j] = block[i][j];
        }
    }
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

/// Gaussian elimination with partial pivoting: solves `a X = b` for the matrix `b` (rows of `b`
/// are the equations). Returns `None` for a singular or non-finite system.
fn solve_linear(mut a: Vec<Vec<f64>>, mut b: Vec<Vec<f64>>) -> Option<Vec<Vec<f64>>> {
    let n = a.len();
    for col in 0..n {
        let pivot = (col..n).max_by(|&p, &q| a[p][col].abs().total_cmp(&a[q][col].abs()))?;
        if a[pivot][col].abs() < PIVOT_TOL {
            return None;
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        for row in col + 1..n {
            let f = a[row][col] / a[col][col];
            if f != 0.0 {
                let pivot_row = a[col].clone();
                for (x, p) in a[row][col..].iter_mut().zip(&pivot_row[col..]) {
                    *x -= f * p;
                }
                let pivot_b = b[col].clone();
                for (x, p) in b[row].iter_mut().zip(&pivot_b) {
                    *x -= f * p;
                }
            }
        }
    }
    let k = b.first()?.len();
    let mut x = vec![vec![0.0; k]; n];
    for row in (0..n).rev() {
        for c in 0..k {
            let mut s = b[row][c];
            for j in row + 1..n {
                s -= a[row][j] * x[j][c];
            }
            x[row][c] = s / a[row][row];
        }
    }
    x.iter()
        .all(|r| r.iter().all(|v| v.is_finite()))
        .then_some(x)
}

/// Checks each vertex against the explicit reflection or refraction formula, with the side
/// given by the incoming direction. A candidate of the wrong branch fails here.
fn validate(elements: &[SpecularElement], locals: &[Local]) -> bool {
    elements.iter().zip(locals).all(|(element, l)| {
        let cos_i = l.d_in.dot(l.n);
        match element.interaction {
            Interaction::Reflect => {
                let expect = l.d_in - l.n * (2.0 * cos_i);
                (l.d_out - expect).norm() < LAW_TOL
            }
            Interaction::Refract { .. } => {
                // Refraction from the side of the incoming ray: `nf` faces the incident ray.
                let nf = if cos_i < 0.0 { l.n } else { -l.n };
                let c = -(l.d_in.dot(nf));
                let eta = l.a / l.b;
                let k = 1.0 - eta * eta * (1.0 - c * c);
                if k < 0.0 {
                    return false;
                }
                let expect = l.d_in * eta + nf * (eta * c - k.sqrt());
                (l.d_out - expect).norm() < LAW_TOL
            }
        }
    })
}

/// Whether two chains are the same solution (see [`SAME_SOLUTION_TOL`]).
pub fn same_solution(a: &[V3], b: &[V3]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(p, q)| (*p - *q).norm() < SAME_SOLUTION_TOL)
}

/// Unpolarized Fresnel reflectance of an interface from index `n1` to `n2` at incidence cosine
/// `cos_i` (the average of the `s` and `p` reflectances; total reflection gives 1).
///
/// Terms: PH-08-051
pub fn unpolarized_reflectance(n1: f64, n2: f64, cos_i: f64) -> f64 {
    let sin_i2 = (1.0 - cos_i * cos_i).max(0.0);
    let sin_t = n1 / n2 * sin_i2.sqrt();
    if sin_t >= 1.0 {
        return 1.0;
    }
    let cos_t = (1.0 - sin_t * sin_t).sqrt();
    let rs = ((n1 * cos_i - n2 * cos_t) / (n1 * cos_i + n2 * cos_t)).powi(2);
    let rp = ((n2 * cos_i - n1 * cos_t) / (n2 * cos_i + n1 * cos_t)).powi(2);
    0.5 * (rs + rp)
}
