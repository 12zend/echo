//! Phenomena and finishes of `echo-phenomena` in scene files, and the list of them.
//!
//! Terms: PH-08-001

use std::collections::BTreeMap;
use std::fmt::Write;

use echo_atmos::air::{Obstacle, Source};
use echo_core::math::{Mat3, Vec3};
use echo_light::integrator::{Material, Scene};
use echo_params::ParamSet;
use echo_phenomena::air::{self, Setup, Shared, open_water};
use echo_phenomena::surfaces::{self, Body};
use echo_phenomena::{Group, Input, Placement};

use crate::CliError;
use crate::config::{AirSection, CupSection, FinishSection, PhenomenonSection, SceneFile};

/// Whether the scene has anything of the catalogue.
pub(crate) fn used(file: &SceneFile) -> bool {
    !file.phenomena.is_empty()
        || !file.screens.is_empty()
        || file.air.is_some()
        || file.ground.finish.is_some()
        || file.spheres.iter().any(|s| s.finish.is_some())
        || file.boxes.iter().any(|b| b.finish.is_some())
        || file.quads.iter().any(|q| q.finish.is_some())
}

fn pairs(inputs: &BTreeMap<String, f64>) -> Vec<(String, f64)> {
    inputs.iter().map(|(k, &v)| (k.clone(), v)).collect()
}

/// Inputs in effect, for the metadata.
fn record(inputs: &[Input], given: &[(String, f64)]) -> String {
    inputs
        .iter()
        .map(|i| {
            let v = given
                .iter()
                .find(|g| g.0 == i.key)
                .map_or(i.default, |g| g.1.clamp(i.min, i.max));
            format!("{} = {v} {}", i.key, i.unit)
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Material of a finish on a body with the corners `lo` and `hi`.
pub(crate) fn finish(
    section: &FinishSection,
    params: &ParamSet,
    (lo, hi): (Vec3<f64>, Vec3<f64>),
    materials: &mut Vec<String>,
) -> Result<Material, CliError> {
    let f = surfaces::find(&section.id)
        .ok_or_else(|| CliError(format!("unknown finish: {}", section.id)))?;
    let given = pairs(&section.inputs);
    materials.push(format!("finish: {} ({})", f.id, record(f.inputs, &given)));
    f.build(params, &given, 0.0, &Body { lo, hi })
        .map_err(CliError)
}

/// The one air of a scene while the things are put into it.
pub(crate) struct SharedAir<'a> {
    section: &'a AirSection,
    setup: Setup,
    sources: Vec<Source>,
    obstacles: Vec<Obstacle>,
}

/// Light of the Sun and of the sky on level ground, W/m² over all wavelengths.
pub(crate) struct Daylight {
    pub(crate) direction: Vec3<f64>,
    pub(crate) direct: f64,
    pub(crate) sky: f64,
}

impl<'a> SharedAir<'a> {
    /// Air of the section, still empty.
    pub(crate) fn new(section: &'a AirSection) -> Result<Self, CliError> {
        let bad = |what: &str| Err(CliError(format!("[air] {what}")));
        let open = match section.sides.as_str() {
            "open" => true,
            "repeat" => false,
            other => return bad(&format!("sides must be open or repeat, got {other}")),
        };
        if section.min.is_some() != section.max.is_some() {
            return bad("needs both min and max, or none of them");
        }
        if !(0.0..=100.0).contains(&section.humidity_percent) {
            return bad("humidity_percent must be between 0 and 100");
        }
        if !(0.0..=1.0).contains(&section.ground_wet) {
            return bad("ground_wet must be between 0 and 1");
        }
        if section.time_s.is_some_and(|t| !(t >= 0.0 && t.is_finite())) {
            return bad("time_s must not be negative");
        }
        Ok(Self {
            section,
            setup: Setup {
                cells: section.cells,
                open,
                celsius: section.temperature_c,
                humidity: section.humidity_percent / 100.0,
                pressure: section.pressure_pa,
                wind: section.wind_m_s,
                layers: (section.mixed_height_m, section.stability_k_per_km * 1e-3),
                roughness: section.roughness_m,
                haze: section.haze,
                start: (section.seed, 0.05),
                ..Setup::default()
            },
            sources: Vec::new(),
            obstacles: Vec::new(),
        })
    }

    /// Solid thing in the scene, with its finish if it has one, its surface (m²) and size (m).
    pub(crate) fn body(
        &mut self,
        body: Obstacle,
        finish: Option<&FinishSection>,
        size: (f64, f64),
        params: &ParamSet,
    ) -> Result<(), CliError> {
        self.obstacles.push(body);
        if let Some(section) = finish
            && let Some(f) = surfaces::find(&section.id)
        {
            let source = f
                .warms(
                    params,
                    &pairs(&section.inputs),
                    body,
                    size,
                    self.setup.celsius,
                )
                .map_err(CliError)?;
            self.sources.extend(source);
        }
        Ok(())
    }

    /// Glass cup, and the water in it, which steams when it is hot.
    pub(crate) fn cup(&mut self, c: &CupSection) {
        let up = |y: f64| [c.base[0], c.base[1] + y, c.base[2]];
        self.obstacles.push(Obstacle::Can(
            c.base,
            [0.0, c.height_m, 0.0],
            c.outer_radius_m,
        ));
        if let Some(w) = &c.water {
            self.sources.push(open_water(
                up(c.height_m),
                c.inner_radius_m,
                w.temperature_c,
                self.setup.celsius,
                self.setup.humidity,
            ));
        }
    }

    /// Runs the air and puts what can be seen of it into the scene.
    pub(crate) fn blow(
        self,
        params: &ParamSet,
        ground: Option<f64>,
        day: &Daylight,
        scene: &mut Scene,
        materials: &mut Vec<String>,
    ) -> Result<(), CliError> {
        let s = self.section;
        let d = day.direction;
        let shared = Shared {
            range: s.min.zip(s.max),
            time: s.time_s,
            nuclei: s.nuclei_per_m3,
            heat: s.ground_heat_w_m2,
            day: ground.filter(|_| s.sun_warms).map(|albedo| air::Daylight {
                direction: [d.x, d.y, d.z],
                direct: day.direct,
                sky: day.sky,
                albedo,
                wet: s.ground_wet,
            }),
            setup: self.setup,
        };
        let (parts, notes) = shared
            .blow(params, &self.sources, &self.obstacles)
            .map_err(CliError)?;
        parts.add_to(scene);
        materials.extend(notes);
        Ok(())
    }
}

/// Computes a phenomenon and puts it into the scene. What it gives to a shared air goes there.
pub(crate) fn add(
    section: &PhenomenonSection,
    params: &ParamSet,
    air: Option<&mut SharedAir>,
    scene: &mut Scene,
    materials: &mut Vec<String>,
) -> Result<(), CliError> {
    let entry = echo_phenomena::find(&section.kind)
        .ok_or_else(|| CliError(format!("unknown phenomenon: {}", section.kind)))?;
    let given = pairs(&section.inputs);
    let [x, y, z] = section.position;
    let at = Placement {
        position: Vec3::new(x, y, z),
        rotation: rotation(section.rotation_deg),
        scale: section.scale,
    };
    let shared = air.as_ref().map(|a| (&a.setup, &at));
    let mut parts = entry
        .build_in(params, &given, section.time_s, shared)
        .and_then(|parts| parts.placed(&at))
        .map_err(CliError)?;
    if let Some(air) = air {
        air.sources.append(&mut parts.sources);
        air.obstacles.append(&mut parts.obstacles);
    }
    parts.add_to(scene);
    materials.push(format!(
        "phenomenon: {} at {} s ({}), scale {} [{}]",
        entry.id,
        section.time_s,
        record(entry.inputs, &given),
        section.scale,
        entry.terms.join(" ")
    ));
    Ok(())
}

/// Rotation about x, then y, then z.
pub(crate) fn rotation(deg: [f64; 3]) -> Mat3<f64> {
    let [(sx, cx), (sy, cy), (sz, cz)] = deg.map(|d| d.to_radians().sin_cos());
    let x = Mat3::from_rows([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]]);
    let y = Mat3::from_rows([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]]);
    let z = Mat3::from_rows([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]]);
    z * y * x
}

/// The catalogue as text; with an id, the inputs of that entry.
///
/// # Errors
/// Fails for an unknown id.
pub fn list(id: Option<&str>) -> Result<String, CliError> {
    let mut out = String::new();
    let inputs = |out: &mut String, list: &[Input]| {
        for i in list {
            let _ = writeln!(
                out,
                "  {} = {}  # {} [{}] {}..{}",
                i.key, i.default, i.label, i.unit, i.min, i.max
            );
        }
    };
    if let Some(id) = id {
        if let Some(p) = echo_phenomena::find(id) {
            let _ = writeln!(
                out,
                "{} {}\n{}\n{}",
                p.id,
                p.label,
                p.about,
                p.terms.join(" ")
            );
            if let Some(d) = p.duration {
                let _ = writeln!(out, "  time_s = 0..{d}");
            }
            inputs(&mut out, p.inputs);
        } else if let Some(f) = surfaces::find(id) {
            let _ = writeln!(
                out,
                "{} {}\n{}\n{}",
                f.id,
                f.label,
                f.about,
                f.terms.join(" ")
            );
            inputs(&mut out, f.inputs);
        } else {
            return Err(CliError(format!("no phenomenon or finish `{id}`")));
        }
        return Ok(out);
    }
    for g in Group::ALL {
        let mut head = true;
        for p in echo_phenomena::entries().filter(|p| p.group == g) {
            if std::mem::take(&mut head) {
                let _ = writeln!(out, "[{}]", g.label());
            }
            let _ = writeln!(out, "  {:<20} {}", p.id, p.label);
        }
    }
    let _ = writeln!(out, "[仕上げ (finish)]");
    for f in surfaces::FINISHES {
        let _ = writeln!(out, "  {:<20} {}", f.id, f.label);
    }
    Ok(out)
}

/// Time (UTC) on the equator on 2026-03-20 at which the Sun stands `elevation` degrees high in the afternoon,
/// and the direction of north that brings it to `azimuth` (degrees from `+x` towards `+z`). `None` when
/// it does not stand so high or so low on that day.
fn sun_stands((elevation, azimuth): (f64, f64)) -> Option<(String, f64)> {
    let earth =
        echo_cosmos::earth::EarthModel::from_params(echo_phenomena::library::params()).ok()?;
    let start = crate::atmos::parse_utc("2026-03-20T12:10:00Z").ok()?;
    let sun = |minutes: u32| {
        let place = crate::atmos::Place {
            latitude_deg: 0.0,
            longitude_east_deg: 0.0,
            height_m: 0.0,
            utc_seconds_j2000: start + 60.0 * f64::from(minutes),
            delta_t_s: 69.2,
            north_azimuth_deg: 0.0,
        };
        Some(crate::atmos::sun_geometry(&place, &earth).ok()?.direction)
    };
    let (minutes, direction) = (0..350)
        .filter_map(|m| Some((m, sun(m)?)))
        .min_by(|a, b| {
            let off = |d: Vec3<f64>| (d.y.asin().to_degrees() - elevation).abs();
            off(a.1).total_cmp(&off(b.1))
        })
        .filter(|(_, d)| (d.y.asin().to_degrees() - elevation).abs() < 1.0)?;
    let clock = 12 * 60 + 10 + minutes;
    let found = direction.z.atan2(direction.x).to_degrees();
    Some((
        format!("2026-03-20T{:02}:{:02}:00Z", clock / 60, clock % 60),
        (azimuth - found).rem_euclid(360.0),
    ))
}

/// Scene file that shows an entry in its suggested view.
///
/// # Errors
/// Fails for an unknown id.
pub fn example(id: &str) -> Result<String, CliError> {
    use echo_phenomena::gallery::{Light, Setting};
    let p = echo_phenomena::find(id).ok_or_else(|| CliError(format!("no phenomenon `{id}`")))?;
    let v = p.view;
    let (sun, sky, ground, rule) = match v.light {
        Light::Day(e, a) => (Some((e, a)), 0.15, Some(0.25), "sunny16"),
        Light::Sky(e, a) | Light::Bare(e, a) => (Some((e, a)), 0.15, None, "sunny16"),
        Light::Space(e, a) => (Some((e, a)), 0.0, None, "auto"),
        Light::Overcast | Light::Studio => (None, 0.15, Some(0.25), "auto"),
        Light::Dark => (None, 0.0, Some(0.05), "auto"),
        Light::Void => (None, 0.0, None, "auto"),
    };
    // Real surroundings replace the plain ones; only the dark stays dark.
    let setting = echo_phenomena::gallery::setting(p.id);
    let place = match setting {
        Some(Setting::Place(id)) => echo_phenomena::find(id),
        _ => None,
    };
    let (sun, sky, rule) = match (setting, v.light) {
        (None, _) | (_, Light::Dark | Light::Void) => (sun, sky, rule),
        _ => {
            let own = match place.map(|p| p.view.light) {
                Some(Light::Bare(e, a)) if sun.is_none() => (e, a),
                _ => sun.unwrap_or((45.0, 130.0)),
            };
            (Some(own), 0.15, "auto")
        }
    };
    let ground = match setting {
        Some(Setting::Place(_)) => None,
        Some(Setting::Ground(_)) => Some(0.2),
        None => ground,
    };
    let (e, a) = sun.unwrap_or((45.0, 0.0));
    // The sky of the real atmosphere, wherever there is one.
    let place_of_sun = match sun {
        Some(at) if sky > 0.0 => sun_stands(at),
        _ => None,
    };
    let distance = (0..3)
        .map(|k| (v.eye[k] - v.target[k]).powi(2))
        .sum::<f64>()
        .sqrt();
    let focal = 0.012 / (0.5 * v.fov.to_radians()).tan();
    let mut s = String::new();
    let _ = write!(
        s,
        r#"[meta]
title = "{}"

[render]
width = 480
height = 320
spp = 64
seed = 1

[camera]
eye = {:?}
target = {:?}
up = [0.0, {:.1}, {:.1}]
model = "thin_lens"
focal_length_m = {focal:.6}
f_number = {}
focus_distance_m = {:?}
sensor_width_m = 0.036
sensor_height_m = 0.024

[sun]
{}enabled = {}

[ground]
albedo = {:?}
enabled = {}
"#,
        p.label,
        v.eye,
        v.target,
        if (v.eye[0] - v.target[0]).hypot(v.eye[2] - v.target[2]) < 1e-3 * distance {
            0.0
        } else {
            1.0
        },
        if (v.eye[0] - v.target[0]).hypot(v.eye[2] - v.target[2]) < 1e-3 * distance {
            -1.0
        } else {
            0.0
        },
        // Close things need a small opening to be sharp.
        if distance < 1.0 { 22.0 } else { 8.0 },
        distance.max(1.1 * focal),
        if place_of_sun.is_some() {
            String::new()
        } else {
            format!(
                "zenith_deg = {:?}\nazimuth_deg = {a:?}\n",
                (90.0 - e).clamp(0.5, 89.5)
            )
        },
        sun.is_some(),
        ground.unwrap_or(0.25),
        ground.is_some(),
    );
    if let Some(Setting::Ground(finish)) = setting {
        let _ = writeln!(s, "finish = {{ id = \"{finish}\" }}");
    }
    if let Some((utc, north)) = place_of_sun {
        let _ = write!(
            s,
            "\n# A place on the equator at the equinox, at the hour at which the Sun stands so high.\n\
             [place_time]\nlatitude_deg = 0.0\nlongitude_deg = 0.0\nutc = \"{utc}\"\n\
             delta_t_s = 69.2\nnorth_azimuth_deg = {north:.3}\n\n\
             # Computed once (about half a minute), then kept.\n\
             [atmosphere]\nmodel = \"us1976\"\nground_albedo = 0.2\npaths = 4000\nseed = 1\n"
        );
        if matches!(v.light, Light::Bare(..)) && distance > 5.0 {
            s.push_str("visibility_km = 40.0\n");
        }
    } else if sky > 0.0 {
        let _ = write!(
            s,
            "\n[sky]\ntemperature_k = 5772.0\nhorizontal_ratio = {sky}\n"
        );
    }
    if let Some(place) = place {
        let _ = write!(s, "\n[[phenomenon]]\nkind = \"{}\"\n", place.id);
    }
    let _ = write!(s, "\n[[phenomenon]]\nkind = \"{}\"\n", p.id);
    if let Some(d) = p.duration {
        let _ = writeln!(s, "time_s = {:?}", 0.5 * d);
    }
    if !p.inputs.is_empty() {
        s.push_str("[phenomenon.inputs]\n");
        for i in p.inputs {
            let _ = writeln!(s, "{} = {:?} # {} [{}]", i.key, i.default, i.label, i.unit);
        }
    }
    let _ = write!(
        s,
        r#"
[sensor]
qe = 0.5
gain_e_per_dn = 2.0
full_well_e = 30000.0
read_noise_e_rms = 3.0
dark_rate_e_per_s = 0.1
black_level_dn = 512
adc_bits = 14

[exposure]
rule = "{rule}"
iso = 100.0

# photo.png: developed like a camera does it.
[photo]
"#
    );
    // Nothing in the black sky tells the camera what is white, so it stays at daylight, and the exposure
    // keeps the colours of the bright middle.
    if matches!(v.light, Light::Void | Light::Space(..)) {
        s.push_str("white_k = 6500.0\n");
        if matches!(v.light, Light::Void) {
            s.push_str("stops = -1.0\n");
        }
    }
    Ok(s)
}
