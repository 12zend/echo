//! Polarized path tracer (Stokes/Mueller, T-0052, ADR-0005 §4).
//!
//! The tracer follows [`super::path::trace_path`] step for step: the same sampling, the same
//! MIS for the solar disk, the same dispersion rule, the same media and the same roulette.
//! The scalar weights `beta` are carried exactly as in the scalar tracer. In addition, each
//! wavelength carries a 4×4 Mueller chain that describes its polarization.
//!
//! Chain (ADR-0005 §4). Let `M_k` be the unit-response shape of vertex `k`, and `R_k` the
//! change of frame between the exitant frame of vertex `k` and the incident frame of vertex
//! `k − 1`. The camera-side light is `L_camera = M₁ R₁ M₂ R₂ … M_n L_source`. The tracer keeps
//! `pending = P_{k−1} M_{k−1}`, which maps the incident frame of the last vertex to the camera
//! frame. A source is unpolarized, so its Stokes vector is `e₀` in every frame. The
//! contribution of an escape is therefore `beta · L · pending · e₀`.
//!
//! Shapes (ADR-0005 §2–3). Every shape has unit unpolarized response. Its polarization comes
//! from the Fresnel amplitudes at the vertex, and the scalar weight multiplies it. For a
//! reflection the shape is `normalized_jones(r_p, r_s)`. For a transmission it is
//! `normalized_jones(t_p, t_s)`, and the flux and `η²` factors are in the scalar weight. Rough
//! interfaces use the microfacet normal `h` for the angle of incidence. A Lambert surface and a
//! medium scattering event depolarize completely.
//!
//! Media are depolarized (ADR-0005 §4): a scattering event applies `ideal_depolarizer`, and
//! absorption is a scalar factor. The solar disk and a uniform environment are unpolarized. An
//! environment map (T-0080) gives the sky its own Stokes vector, which is carried through the
//! chain like the light of a vertex.
//!
//! Multiple scattering (T-0068, PH-08-084), an approximation. A rough surface with
//! `Scattering::Multiple` samples the random walk of `echo_optmat::bsdf::multiscatter`.
//! - A sampled walk with exactly one microfacet event has the Mueller shape of that event
//!   ([`surface_shape`] at the sampled direction). A walk with two or more events is depolarized
//!   (`ideal_depolarizer`). The Mueller chain of the second and later microfacet events is not
//!   applied.
//! - The next-event estimate splits the stochastic BSDF into its one-event term (Mueller shape)
//!   and the rest (depolarized), with the split of `Multiscatter::eval_split`.
//! - The unpolarized column (`S0`) is unaffected: every shape has unit unpolarized response, so
//!   the expectation of `S0` agrees with the scalar tracer. Only the polarization of multiple
//!   scattering is approximate.
//!
//! Camera frame: the output is expressed in the frame with propagation `−ray.dir` and S1 axis
//! `camera_reference` (projected onto the image plane). Rotating the reference by `θ` rotates
//! `(S1, S2)` by `2θ` and leaves `(S0, S3)` unchanged.
//!
//! Units: the Stokes components use the SI value of [`SpectralRadiance`]
//! (`SpectralRadiance::value`), so `S0` is the same radiance as the scalar tracer reports.
//!
//! Not implemented: the caustic split (`PathConfig::light_split` is rejected).
//!
//! Terms: PH-08-033, PH-08-079, PH-08-007, PH-08-085, PH-08-038, PH-08-087, PH-08-021, PH-08-022, PH-08-093

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::spectral::SampledWavelengths;
use echo_core::units::Length;
use echo_optmat::fresnel::ComplexIor;

use super::lobe::{Draws, Kind, Vertex};
use super::path::{
    Frame as ShadingFrame, PathConfig, SunSampling, bsdf_hit_weight, is_dispersive,
    is_index_matched_boundary, medium_after, nee_weight, shadow_transmittance,
};
use super::scene::Scene;
use super::surface::SpectralSurface;
use crate::geometry::{Ray, offset_ray_origin};
use crate::polarization::vertex::{exitant_frame, frame_change, incident_frame, interface_shape};
use crate::polarization::{Frame, Mueller, Stokes};
use crate::volume::{MediumSpec, attenuation};

// Dimension layout of the scalar tracer (see `path.rs`). Equal values give the same random
// numbers as the scalar tracer for the same pixel and sample.
/// Dimension index of the first bounce's random numbers.
const FIRST_BOUNCE_DIM: u32 = 3;
/// Random numbers consumed per bounce: three for the BSDF, one for roulette.
const DIMS_PER_BOUNCE: u32 = 4;
/// First dimension of the solar disk samples.
const SUN_FIRST_DIM: u32 = 1 << 24;
/// First dimension of the medium events.
const FIRST_MEDIUM_DIM: u32 = 1 << 25;
/// Random numbers per medium event: component, distance, two phase numbers, roulette.
const DIMS_PER_MEDIUM_EVENT: u32 = 8;

/// Adds `scale · M e₀` (the response to unpolarized light) to a Stokes accumulator.
fn add_unpolarized(acc: &mut [f64; 4], m: &Mueller, scale: f64) {
    for (r, a) in acc.iter_mut().enumerate() {
        *a += scale * m.m[r][0];
    }
}

/// Maps the frames of a vertex: returns `P_k = pending · change(exitant → incident_prev)` for
/// each wavelength, and the exitant frame of this vertex.
fn vertex_map<const N: usize>(
    pending: &[Mueller; N],
    incident_prev: &Frame,
    wo: Vec3<f64>,
    wi: Vec3<f64>,
) -> ([Mueller; N], Frame) {
    let exitant = exitant_frame(wo, wi);
    let change = frame_change(&exitant, incident_prev);
    (pending.map(|p| p.matmul(&change)), exitant)
}

/// Contribution of a next-event sample: `p_k · change(exitant_nee → exitant_k) · shape`.
/// Only its unpolarized column matters, since the solar disk and the environment are
/// unpolarized.
fn nee_map(
    p_k: &Mueller,
    exitant_k: &Frame,
    wo: Vec3<f64>,
    wi_nee: Vec3<f64>,
    shape: &Mueller,
) -> Mueller {
    let nee_exitant = exitant_frame(wo, wi_nee);
    p_k.matmul(&frame_change(&nee_exitant, exitant_k))
        .matmul(shape)
}

/// Mueller shape of a surface vertex for the direction `wi` (world frame).
///
/// `normal` is the outward geometric normal of the hit, and `smooth` selects the specular case (the microfacet normal is then `normal`).
/// The result has unit unpolarized response and is expressed in the frames of
/// [`incident_frame`] and [`exitant_frame`] for the same `wo` and `wi`.
pub(crate) fn surface_shape(
    surface: &SpectralSurface,
    lambda: Length,
    normal: Vec3<f64>,
    wo: Vec3<f64>,
    wi: Vec3<f64>,
    smooth: bool,
) -> Mueller {
    match surface {
        SpectralSurface::Lambert { .. } | SpectralSurface::Extended(_) => {
            Mueller::ideal_depolarizer()
        }
        SpectralSurface::Conductor { n, k, .. } => {
            let ior = ComplexIor::new(n.eval(lambda), k.eval(lambda));
            let h = microfacet_normal(normal, wo, wi, smooth, true, 1.0, 1.0);
            interface_shape(ComplexIor::real(1.0), ior, wi.dot(h).abs(), false)
        }
        SpectralSurface::Dielectric { .. } => {
            let n_in = surface
                .dielectric_index(lambda)
                .expect("dielectric surface has an index");
            let n_out = surface
                .exterior_index(lambda)
                .expect("dielectric surface has an index");
            // Index on the side of `v`. `normal` always points outwards (`Hit::normal`), so the
            // side does not depend on which face the path arrived at.
            let side = |v: Vec3<f64>| -> f64 { if v.dot(normal) > 0.0 { n_out } else { n_in } };
            let reflected = wi.dot(normal) * wo.dot(normal) > 0.0;
            let (n_incident, n_second) = if reflected {
                (side(wi), side(-wi))
            } else {
                (side(wi), side(wo))
            };
            let h = microfacet_normal(normal, wo, wi, smooth, reflected, n_incident, n_second);
            interface_shape(
                ComplexIor::real(n_incident),
                ComplexIor::real(n_second),
                wi.dot(h).abs(),
                !reflected,
            )
        }
    }
}

/// Microfacet normal of the sampled pair `(wo, wi)`.
///
/// Smooth interfaces use the geometric normal. A rough reflection uses `wo + wi`. A rough
/// transmission uses the generalized half vector `−(η_i wi + η_o wo)` (Walter et al. 2007,
/// Eq. 16), with `η_i = n_incident` on the side of `wi` and `η_o = n_second` on the side of
/// `wo`. Only `|wi · h|` is used, so the sign does not matter.
fn microfacet_normal(
    normal: Vec3<f64>,
    wo: Vec3<f64>,
    wi: Vec3<f64>,
    smooth: bool,
    reflected: bool,
    n_incident: f64,
    n_second: f64,
) -> Vec3<f64> {
    if smooth {
        normal
    } else if reflected {
        (wo + wi).normalized()
    } else {
        // Refraction: η_i on the side of wi, η_o on the side of wo.
        (-(wi * n_incident + wo * n_second)).normalized()
    }
}

/// Polarized radiance estimate of one path, one Stokes vector per sampled wavelength.
///
/// Same sampling as [`super::path::trace_path`]. `camera_reference` sets the S1 axis of the
/// output frame (projected onto the plane perpendicular to the camera ray).
///
/// # Panics
/// Panics if `config.light_split` is set, because the caustic split is not implemented for
/// polarized light.
///
/// Terms: PH-08-033, PH-08-079, PH-08-085, PH-08-087, PH-08-021
#[allow(clippy::too_many_arguments)]
pub fn trace_path_polarized<const N: usize>(
    scene: &Scene,
    mut ray: Ray,
    wavelengths: &SampledWavelengths<N>,
    rng: &Rng,
    pixel: u32,
    sample: u32,
    config: &PathConfig,
    camera_reference: Vec3<f64>,
) -> [Stokes; N] {
    if scene.is_extended() {
        let camera = Frame::new(-ray.dir, camera_reference);
        let mut config = *config;
        config.light_split = false;
        return super::extended::trace::<N, true>(
            scene,
            ray,
            wavelengths,
            rng,
            pixel,
            sample,
            &config,
            camera_reference,
        )
        .map(|s| Stokes::new(s, camera));
    }
    assert!(
        !config.light_split,
        "the caustic split is not implemented for polarized light"
    );
    let lambdas: [Length; N] = wavelengths.wavelengths();
    let camera = Frame::new(-ray.dir, camera_reference);
    let mut out = [[0.0_f64; 4]; N];
    let mut beta = [1.0_f64; N];
    // Chain from the incident frame of the last vertex to the camera (identity before the
    // first vertex, where the incident frame is the camera frame).
    let mut pending = [Mueller::identity(); N];
    let mut incident = camera;
    let mut hero_only = false;
    let mut sun_mis_prev: Option<f64> = None;
    let mut medium: Option<&MediumSpec> = scene.ambient_medium();
    let depolarizer = Mueller::ideal_depolarizer();

    for depth in 0..config.max_depth {
        let hit_pair = scene.intersect(&ray);
        let wo = -ray.dir.normalized();

        if let Some(spec) = medium {
            let coeffs = spec.at(&lambdas);
            let d = hit_pair.as_ref().map_or(f64::INFINITY, |(h, _)| h.t);
            let dm = FIRST_MEDIUM_DIM + DIMS_PER_MEDIUM_EVENT * depth;
            let mixture = !hero_only;
            let pick = if mixture {
                let u = rng.uniform_f64(pixel, sample, dm);
                ((u * N as f64) as usize).min(N - 1)
            } else {
                0
            };
            let u_t = rng.uniform_f64(pixel, sample, dm + 1);
            let collision = coeffs.sample_free_path(pick, u_t).filter(|t| t.value() < d);

            if let Some(t) = collision {
                let pdf = if mixture {
                    coeffs.mixture_pdf(t)
                } else {
                    coeffs.component_pdf(0, t)
                };
                if pdf <= 0.0 {
                    break;
                }
                let sigma_s = coeffs.sigma_s().map(|s| s.value());
                let sigma_t = coeffs.sigma_t().map(|s| s.value());
                let weight: [f64; N] =
                    std::array::from_fn(|i| sigma_s[i] * attenuation(sigma_t[i], t.value()) / pdf);
                for (b, w) in beta.iter_mut().zip(weight) {
                    *b *= w;
                }
                if beta.iter().all(|&b| b == 0.0) {
                    break;
                }

                let pos = ray.at(t.value());
                let phase = spec.phase();
                let new_dir = phase.sample_direction(
                    ray.dir,
                    rng.uniform_f64(pixel, sample, dm + 2),
                    rng.uniform_f64(pixel, sample, dm + 3),
                );
                let (p_k, exitant) = vertex_map(&pending, &incident, wo, new_dir);

                // Next-event estimation of the Sun from the scattering point (depolarized).
                let mut nee_ran = false;
                if let Some(sun) = scene
                    .sun()
                    .filter(|_| config.sun_sampling != SunSampling::BsdfOnly)
                {
                    nee_ran = true;
                    let sun_dim = SUN_FIRST_DIM + 2 * depth;
                    let light = sun.sample_direction(
                        rng.uniform_f64(pixel, sample, sun_dim),
                        rng.uniform_f64(pixel, sample, sun_dim + 1),
                    );
                    let p_phase = phase.value(ray.dir.dot(light.dir));
                    let w = nee_weight(config.sun_sampling, p_phase, light.pdf);
                    let (tr, _) = shadow_transmittance(scene, pos, light.dir, Some(spec), &lambdas);
                    for i in 0..N {
                        if beta[i] == 0.0 || tr[i] == 0.0 {
                            continue;
                        }
                        let le = sun.radiance(lambdas[i], light.dir).value();
                        let m = nee_map(&p_k[i], &exitant, wo, light.dir, &depolarizer);
                        add_unpolarized(
                            &mut out[i],
                            &m,
                            le * beta[i] * p_phase * w * tr[i] / light.pdf,
                        );
                    }
                }
                sun_mis_prev = if nee_ran {
                    Some(phase.value(ray.dir.dot(new_dir)))
                } else {
                    None
                };

                pending = p_k.map(|p| p.matmul(&depolarizer));
                incident = incident_frame(wo, new_dir);
                ray = Ray::new(pos, new_dir);

                if depth >= config.rr_start_depth {
                    let survive = beta.iter().fold(0.0_f64, |m, &b| m.max(b)).min(1.0);
                    if survive <= 0.0 || rng.uniform_f64(pixel, sample, dm + 4) >= survive {
                        break;
                    }
                    for b in beta.iter_mut() {
                        *b /= survive;
                    }
                }
                continue;
            }

            // No collision before the surface (or to infinity): survival weight.
            let p_survive = if mixture {
                coeffs.mixture_survival(d)
            } else {
                coeffs.component_survival(0, d)
            };
            if p_survive <= 0.0 {
                break;
            }
            let sigma_t = coeffs.sigma_t().map(|s| s.value());
            for (b, s) in beta.iter_mut().zip(sigma_t) {
                *b *= attenuation(s, d) / p_survive;
            }
            if beta.iter().all(|&b| b == 0.0) {
                break;
            }
        }

        let Some((hit, primitive)) = hit_pair else {
            // Escape: the environment and the Sun disk. The Sun is unpolarized. The environment is
            // unpolarized unless a map gives it Stokes components (T-0080): then its vector is
            // mapped from the sky frame into the incident frame of the last vertex, which is
            // the frame `pending` starts from.
            for i in 0..N {
                match scene.environment_map() {
                    None => {
                        let env = scene.environment_at(lambdas[i]).value();
                        add_unpolarized(&mut out[i], &pending[i], beta[i] * env);
                    }
                    Some(map) => {
                        let sky = map.radiance_stokes(lambdas[i], ray.dir).map(|s| s.value());
                        let sky_to_incident = frame_change(&map.stokes_frame(ray.dir), &incident);
                        let chain = pending[i].matmul(&sky_to_incident);
                        let s = chain.apply_components(&[sky[0], sky[1], sky[2], 0.0]);
                        for (o, v) in out[i].iter_mut().zip(s) {
                            *o += beta[i] * v;
                        }
                    }
                }
            }
            if let Some(sun) = scene.sun() {
                if sun.contains(ray.dir) {
                    let p_light = sun.solid_angle_pdf(ray.dir);
                    let w = bsdf_hit_weight(config.sun_sampling, sun_mis_prev, p_light);
                    if w > 0.0 {
                        for i in 0..N {
                            let le = sun.radiance(lambdas[i], ray.dir).value();
                            add_unpolarized(&mut out[i], &pending[i], beta[i] * le * w);
                        }
                    }
                }
            }
            break;
        };

        // Self-emission (unpolarized, so the chain before this vertex gives its polarization).
        let emission = primitive.material.emission.value();
        if emission != 0.0 {
            let c = primitive
                .material
                .emission_map
                .as_ref()
                .map(|m| m.eval(&primitive.shape, hit.point, ray.dir, &lambdas));
            for i in 0..N {
                let e = c.map_or(emission, |c| emission * c[i]);
                add_unpolarized(&mut out[i], &pending[i], beta[i] * e);
            }
        }
        // As in the scalar tracer (T-0300).
        if let Some(c) = primitive.reflectance_factor(hit.point, ray.dir, &lambdas) {
            for (b, c) in beta.iter_mut().zip(c) {
                *b *= c;
            }
            if beta.iter().all(|&b| b == 0.0) {
                break;
            }
        }

        let front_face = hit.front_face;
        let arrival_normal = if front_face { hit.normal } else { -hit.normal };
        let frame = ShadingFrame::new(arrival_normal);
        let wo_local = frame.to_local(wo);

        let dim = FIRST_BOUNCE_DIM + DIMS_PER_BOUNCE * depth;
        let u = [
            rng.uniform_f64(pixel, sample, dim),
            rng.uniform_f64(pixel, sample, dim + 1),
            rng.uniform_f64(pixel, sample, dim + 2),
        ];

        let surface = &primitive.material.surface;
        let dispersive = !hero_only && is_dispersive(surface, &lambdas);
        let draws = Draws {
            rng,
            pixel,
            sample,
            depth,
        };
        // Rough surfaces with multiple scattering sample their random walk (T-0068); other
        // surfaces use the single-scattering lobe.
        let vertex = Vertex::new(surface, &lambdas, front_face);
        let sampled = vertex.sample(wo_local, u, &draws);
        let Some(s) = sampled else {
            break;
        };
        let wi_world = frame.to_world(s.wi);
        let (p_k, exitant) = vertex_map(&pending, &incident, wo, wi_world);

        // Next-event estimation of the solar disk, as in the scalar tracer.
        let sun_nee = scene
            .sun()
            .filter(|_| config.sun_sampling != SunSampling::BsdfOnly && !dispersive && !s.is_delta);
        if !(s.is_delta && is_index_matched_boundary(primitive, &lambdas)) {
            sun_mis_prev = None;
        }
        if let Some(sun) = sun_nee {
            let sun_dim = SUN_FIRST_DIM + 2 * depth;
            let light = sun.sample_direction(
                rng.uniform_f64(pixel, sample, sun_dim),
                rng.uniform_f64(pixel, sample, sun_dim + 1),
            );
            let wi = frame.to_local(light.dir);
            let p_bsdf = vertex.mis_pdf(wo_local, wi);
            let w = nee_weight(config.sun_sampling, p_bsdf, light.pdf);

            let mut contribution = [[0.0_f64; 4]; N];
            let mut any = false;
            for i in 0..N {
                let b = beta[i];
                if b == 0.0 {
                    continue;
                }
                // Single-scattering lobes have only `f_single`. A walk gives its one-event term
                // (Mueller shape of that event) and the rest (depolarized, see the module docs).
                let (f_single, f_rest) = vertex.eval_split(i, wi, wo_local, &draws, Kind::SunNee);
                if f_single == 0.0 && f_rest == 0.0 {
                    continue;
                }
                let le = sun.radiance(lambdas[i], light.dir).value();
                if f_single != 0.0 {
                    let shape =
                        surface_shape(surface, lambdas[i], hit.normal, wo, light.dir, false);
                    let m = nee_map(&p_k[i], &exitant, wo, light.dir, &shape);
                    add_unpolarized(
                        &mut contribution[i],
                        &m,
                        le * (b * f_single * wi.z.abs() * w / light.pdf),
                    );
                }
                if f_rest != 0.0 {
                    let m = nee_map(&p_k[i], &exitant, wo, light.dir, &depolarizer);
                    add_unpolarized(
                        &mut contribution[i],
                        &m,
                        le * (b * f_rest * wi.z.abs() * w / light.pdf),
                    );
                }
                any = true;
            }
            if any {
                let leave_normal = if light.dir.dot(hit.normal) >= 0.0 {
                    hit.normal
                } else {
                    -hit.normal
                };
                let nee_medium = medium_after(scene, primitive, front_face, wi.z < 0.0, medium);
                let origin = offset_ray_origin(hit.point, leave_normal);
                let (tr, _) = shadow_transmittance(scene, origin, light.dir, nee_medium, &lambdas);
                for ((o, c), t) in out.iter_mut().zip(contribution).zip(tr) {
                    for (ov, cv) in o.iter_mut().zip(c) {
                        *ov += cv * t;
                    }
                }
            }
            sun_mis_prev = Some(s.pdf);
        }

        // Scalar factors (as in the scalar tracer) and the Mueller shapes of the sampled
        // direction.
        // A walk with one microfacet event is the single-scattering event (its Mueller shape).
        // A walk with more events is depolarized, as the medium events are (T-0068 note in the
        // module docs). Single-scattering lobes always have one event.
        let sample_shape = |i: usize| -> Mueller {
            if vertex.is_multiple() && s.events != 1 {
                depolarizer
            } else {
                surface_shape(surface, lambdas[i], hit.normal, wo, wi_world, s.is_delta)
            }
        };
        let mut factor = [0.0_f64; N];
        let mut shape: [Mueller; N] = [Mueller::identity(); N];
        if dispersive || hero_only {
            hero_only = true;
            factor[0] = if dispersive {
                s.value * N as f64
            } else {
                s.value
            };
            shape[0] = sample_shape(0);
        } else {
            factor[0] = s.value;
            shape[0] = sample_shape(0);
            for i in 1..N {
                factor[i] = match s.channels {
                    Some(channels) => channels[i],
                    None => {
                        let bsdf_i = surface.bsdf_at(lambdas[i], front_face);
                        if s.is_delta {
                            bsdf_i.sample(wo_local, u).map_or(0.0, |x| x.value)
                        } else {
                            bsdf_i.eval(s.wi, wo_local) * s.wi.z.abs() / s.pdf
                        }
                    }
                };
                shape[i] = sample_shape(i);
            }
        }
        for (b, f) in beta.iter_mut().zip(factor) {
            *b *= f;
        }
        pending = std::array::from_fn(|i| p_k[i].matmul(&shape[i]));
        incident = incident_frame(wo, wi_world);

        if depth >= config.rr_start_depth {
            let survive = beta.iter().fold(0.0_f64, |m, &b| m.max(b)).min(1.0);
            if survive <= 0.0 || rng.uniform_f64(pixel, sample, dim + 3) >= survive {
                break;
            }
            for b in beta.iter_mut() {
                *b /= survive;
            }
        }

        // The next ray leaves on the side of the sampled direction.
        let leave_normal = if wi_world.dot(hit.normal) >= 0.0 {
            hit.normal
        } else {
            -hit.normal
        };
        medium = medium_after(scene, primitive, front_face, s.wi.z < 0.0, medium);
        ray = Ray::new(offset_ray_origin(hit.point, leave_normal), wi_world);
    }

    std::array::from_fn(|i| Stokes::new(out[i], camera))
}
