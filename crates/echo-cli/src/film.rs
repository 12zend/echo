//! A photograph: the picture developed as a camera does it, over a shutter that stays open for a while.
//!
//! With `[motion]` the light is gathered at several moments while the shutter is open, so moving things
//! and a moving camera smear. A sensor that reads its rows one after the other sees each row a little
//! later, which bends fast things.
//!
//! Terms: PH-28-002, PH-28-003, PH-28-004, PH-28-011

use std::f64::consts::PI;
use std::fs;
use std::path::Path;

use echo_core::math::Vec3;
use echo_core::units::Time;
use echo_observer::output::denoise::{Look, Parts};
use echo_observer::output::xyz_to_linear_srgb;
use echo_params::{Overrides, ParamSet, Registry};
use serde_json::json;

use crate::config::{MotionSection, PhotoSection, SceneFile};
use crate::develop::{self, Develop, Exposure, Negative};
use crate::render::{self, Estimate, Frame};
use crate::setup::{self, RenderSetup};
use crate::{CliError, err, eye};

/// File name of the photograph.
pub const PHOTO_FILE: &str = "photo.png";
/// File name of the compressed photograph.
pub const JPEG_FILE: &str = "photo.jpg";
/// File name of what an eye sees.
pub const EYE_FILE: &str = "eye.png";
/// File name of the record of the eye.
pub const EYE_RECORD_FILE: &str = "eye.json";
/// File name of the record of the development.
pub const PHOTO_RECORD_FILE: &str = "photo.json";

/// Independent pictures from which the removal of the grain learns how much is grain.
const PARTS: u32 = 6;

/// Developed picture.
#[derive(Debug, Clone, PartialEq)]
pub struct Photo {
    /// Width, px.
    pub width: usize,
    /// Height, px.
    pub height: usize,
    /// sRGB, 8 bit, rows from the top.
    pub rgb: Vec<u8>,
    /// Settings.
    pub develop: Develop,
    /// Shutter time that the development stands for, s.
    pub shutter_s: f64,
}

/// The scene `dt` seconds later: the phenomena go on, and what has a speed has moved.
///
/// Terms: PH-01-003
pub fn later(file: &SceneFile, dt: f64) -> SceneFile {
    let mut file = file.clone();
    for p in &mut file.phenomena {
        p.time_s += dt;
        for k in 0..3 {
            p.position[k] += p.velocity_m_s[k] * dt;
            p.rotation_deg[k] += p.spin_deg_s[k] * dt;
        }
    }
    if let Some(t) = file.air.as_mut().and_then(|a| a.time_s.as_mut()) {
        *t += dt;
    }
    if let Some(m) = &file.motion {
        let v3 = |a: [f64; 3]| Vec3::new(a[0], a[1], a[2]);
        let c = &mut file.camera;
        let forward = v3(c.target) - v3(c.eye);
        let right = forward.cross(v3(c.up)).normalized();
        let up = right.cross(forward).normalized();
        let [pan, tilt, roll] = m.camera_turn_deg_s.map(|w| (w * dt).to_radians());
        let turned = |v: Vec3<f64>| {
            let v = about(v, up, -pan);
            let v = about(v, right, tilt);
            about(v, forward.normalized(), roll)
        };
        let eye = v3(c.eye) + v3(m.camera_velocity_m_s) * dt;
        let target = eye + turned(forward);
        let up = turned(up);
        c.eye = [eye.x, eye.y, eye.z];
        c.target = [target.x, target.y, target.z];
        c.up = [up.x, up.y, up.z];
    }
    file
}

/// The scene from a place `aside` metres to the right, turned to the same point in focus: the view of the
/// other eye. Only the eye is asked for.
///
/// Terms: PH-16-009, PH-16-028
pub fn beside(file: &SceneFile, aside: f64) -> SceneFile {
    let mut file = file.clone();
    let v3 = |a: [f64; 3]| Vec3::new(a[0], a[1], a[2]);
    let c = &mut file.camera;
    let forward = (v3(c.target) - v3(c.eye)).normalized();
    let right = forward.cross(v3(c.up)).normalized();
    let target = v3(c.eye) + forward * c.focus_distance_m;
    let eye = v3(c.eye) + right * aside;
    c.eye = [eye.x, eye.y, eye.z];
    c.target = [target.x, target.y, target.z];
    file.photo = None;
    file
}

/// `v` turned by `angle` about the unit vector `axis`.
fn about(v: Vec3<f64>, axis: Vec3<f64>, angle: f64) -> Vec3<f64> {
    if angle == 0.0 {
        return v;
    }
    let (s, c) = angle.sin_cos();
    v * c + axis.cross(v) * s + axis * (axis.dot(v) * (1.0 - c))
}

/// Moments at which the light is gathered (s after the first row opens), and for each row the moments
/// that fall into its own exposure.
///
/// Terms: PH-28-002, PH-28-003
pub fn moments(
    slices: usize,
    shutter: f64,
    readout: f64,
    rows: usize,
) -> (Vec<f64>, Vec<Vec<usize>>) {
    let whole = shutter + readout;
    // Every row must see a moment.
    let least = if shutter > 0.0 {
        (whole / shutter).ceil().min(256.0) as usize
    } else {
        1
    };
    let n = slices.max(least).max(1);
    let times: Vec<f64> = (0..n)
        .map(|k| (k as f64 + 0.5) / n as f64 * whole)
        .collect();
    let rows = (0..rows)
        .map(|r| {
            let open = readout * r as f64 / rows as f64;
            let inside: Vec<usize> = (0..n)
                .filter(|&k| (open..open + shutter).contains(&times[k]))
                .collect();
            if inside.is_empty() {
                let mid = (open + 0.5 * shutter) / whole.max(f64::MIN_POSITIVE);
                return vec![((mid * n as f64) as usize).min(n - 1)];
            }
            inside
        })
        .collect();
    (times, rows)
}

/// What [`take`] returns.
pub struct Taken {
    /// Setup at the moment the shutter opens.
    pub setup: RenderSetup,
    /// Parameters in effect.
    pub params: ParamSet,
    /// RAW, preview and the spectral picture.
    pub frame: Frame,
    /// Photograph, with `[photo]`.
    pub photo: Option<Photo>,
    /// What a person sees (sRGB, 8 bit), with `[eye]`.
    pub eye: Option<(Vec<u8>, eye::Report)>,
}

/// Renders the scene, with a photograph and a moving world when the scene file asks for them. Without
/// `[photo]` and `[motion]` this is [`render::render`].
///
/// Terms: PH-28-002, PH-28-003, PH-28-004
pub fn take(
    file: &SceneFile,
    base: &Path,
    registry: &Registry,
    extra: &Overrides,
    threads: usize,
) -> Result<Taken, CliError> {
    let build = |f: &SceneFile| setup::build_file_in_world(f, base, registry, extra);
    let (mut setup, params) = build(file)?;
    if file.photo.is_none() && file.motion.is_none() && file.eye.is_none() {
        let frame = render::render(&setup, threads)?;
        return Ok(Taken {
            setup,
            params,
            frame,
            photo: None,
            eye: None,
        });
    }
    if let Some(m) = &file.motion {
        check(m)?;
    }
    let shutter = setup.sensor.exposure.value();
    let (slices, readout) = file
        .motion
        .as_ref()
        .map_or((1, 0.0), |m| (m.slices, m.readout_s));
    let (times, rows) = moments(slices, shutter, readout, setup.height);
    let per_row = rows.iter().map(Vec::len).min().unwrap_or(1).max(1) as u32;
    let parts = PARTS.min(setup.spp.div_ceil(per_row)).max(1);
    let spp = setup.spp.div_ceil(parts * per_row).max(1);
    let (seed, asked) = (setup.seed, setup.spp);

    let total = setup.width * setup.height;
    let bins = setup.spectral.as_ref().map_or(0, |s| s.bins.len()).max(1);
    let mut sum: Estimate = (
        vec![[0.0; 3]; total],
        vec![[0.0; 3]; total],
        vec![0.0; total * bins],
    );
    let mut pictures = vec![vec![[0.0_f64; 3]; total]; parts as usize];
    // What the pixels look at, over the same moments.
    let mut looks = vec![Look::default(); total];
    let world_moves = file.phenomena.iter().any(|p| {
        p.velocity_m_s != [0.0; 3]
            || p.spin_deg_s != [0.0; 3]
            || echo_phenomena::find(&p.kind).is_some_and(|e| e.duration.is_some())
    });
    for (k, &t) in times.iter().enumerate() {
        if times.len() > 1 {
            let mut now = later(file, t);
            // The meter has set the shutter once.
            now.exposure.rule = "manual".into();
            now.exposure.time_s = Some(shutter);
            if world_moves {
                let (rule, sunny16) = (setup.exposure_rule.clone(), setup.sunny16);
                setup = build(&now)?.0;
                (setup.exposure_rule, setup.sunny16) = (rule, sunny16);
            } else {
                (setup.eye, setup.axes) = setup::camera_axes(&now.camera);
            }
        }
        setup.sensor.exposure = Time::new(shutter);
        setup.spp = spp;
        setup.rows = Some(rows.iter().map(|r| r.contains(&k)).collect());
        if file.photo.is_some() || file.eye.is_some() {
            let samples = 8u32.div_ceil(per_row);
            for (i, l) in render::looks(&setup, samples, threads).iter().enumerate() {
                let own = &rows[i / setup.width];
                if own.contains(&k) {
                    let share = 1.0 / own.len() as f32;
                    for c in 0..3 {
                        looks[i].albedo[c] += share * l.albedo[c];
                        looks[i].normal[c] += share * l.normal[c];
                    }
                    looks[i].depth += share * l.depth;
                }
            }
        }
        for (p, picture) in pictures.iter_mut().enumerate() {
            let pass = (k as u64) << 8 | p as u64;
            setup.seed = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (pass + 1);
            let one = render::gather(&setup, threads)?;
            for i in 0..total {
                let own = &rows[i / setup.width];
                if !own.contains(&k) {
                    continue;
                }
                let share = 1.0 / own.len() as f64;
                let all = share / f64::from(parts);
                let add = |to: &mut [f64; 3], light: [f64; 3], share: f64| {
                    to.iter_mut().zip(light).for_each(|(a, b)| *a += share * b);
                };
                add(&mut sum.0[i], one.0[i], all);
                add(&mut sum.1[i], one.1[i], all);
                add(&mut picture[i], one.1[i], share);
                for b in 0..bins {
                    sum.2[i * bins + b] += all * one.2[i * bins + b];
                }
            }
        }
    }
    setup.rows = None;
    (setup.seed, setup.spp) = (seed, asked);
    let (mut photo, mut eye) = (None, None);
    if file.photo.is_some() || file.eye.is_some() {
        let mut independent = Parts::default();
        for picture in &pictures {
            let rgb: Vec<[f32; 3]> = picture
                .iter()
                .map(|&c| xyz_to_linear_srgb(c).map(|v| v as f32))
                .collect();
            independent.add(&rgb, spp * per_row, parts as usize);
        }
        let xyz: Vec<[f32; 3]> = sum.1.iter().map(|c| c.map(|v| v as f32)).collect();
        let negative = Negative {
            size: (setup.width, setup.height),
            xyz: &xyz,
            parts: (parts > 1).then_some((&independent, &looks[..])),
            pixel_area: setup.sensor.pixel_area.value(),
        };
        if let Some(p) = &file.photo {
            let settings = settings(p, &setup)?;
            let lit = if setup.overflow == (false, 0.0) {
                develop::exposed(&negative, &settings)
            } else {
                // The charge runs over in the sensor, before any processing.
                let flat = Develop {
                    local: 0.0,
                    ..settings
                };
                let lit = run_over(&setup, &flat, develop::exposed(&negative, &flat));
                develop::compressed(&lit, negative.size, &settings)
            };
            photo = Some(Photo {
                width: setup.width,
                height: setup.height,
                rgb: develop::rgba8(&lit, &settings)
                    .chunks_exact(4)
                    .flat_map(|c| [c[0], c[1], c[2]])
                    .collect(),
                shutter_s: develop::shutter(&lit, &settings),
                develop: settings,
            });
        }
        if let Some(e) = &file.eye {
            // The eye takes the place of the lens and the sensor: only the grain of the computation goes.
            let clean = develop::exposed(
                &negative,
                &Develop {
                    glare: 0.0,
                    local: 0.0,
                    grain: false,
                    ..settings(&PhotoSection::default(), &setup)?
                },
            );
            let cam = &setup.camera;
            let v = cam.sensor_distance().value();
            // Inverse of the camera equation: luminance from the illuminance on the sensor.
            let opening = 4.0 * (cam.f_number() * (1.0 + cam.magnification())).powi(2) / PI;
            let (px, py) = (setup.pitch.0.value(), setup.pitch.1.value());
            let (w, h) = (setup.width, setup.height);
            let light: Vec<[f64; 3]> = clean
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    let x = ((i % w) as f64 + 0.5 - 0.5 * w as f64) * px;
                    let y = ((i / w) as f64 + 0.5 - 0.5 * h as f64) * py;
                    let cos2 = v * v / (v * v + x * x + y * y);
                    c.map(|c| f64::from(c) * develop::K_M * opening / (cos2 * cos2))
                })
                .collect();
            eye = Some(eye::seen(&light, (w, h), (px / v).atan().to_degrees(), e)?);
        }
    }
    let frame = render::expose(&setup, sum)?;
    Ok(Taken {
        setup,
        params,
        frame,
        photo,
        eye,
    })
}

/// The picture (XYZ) of a sensor whose charge runs over. A pixel is full at the exposure `78/S` lx·s, the
/// saturation-based speed of ISO 12232, whatever its size. What comes from the neighbours fills all
/// colours alike.
///
/// Terms: PH-28-005
fn run_over(setup: &RenderSetup, d: &Develop, mut lit: Vec<[f32; 3]>) -> Vec<[f32; 3]> {
    let full = 78.0 / d.iso / develop::shutter(&lit, d) / develop::K_M;
    let before: Vec<f64> = lit.iter().map(|c| f64::from(c[1]).max(0.0)).collect();
    let after = render::overflow(setup.overflow, setup.width, full, before.clone());
    for ((c, a), b) in lit.iter_mut().zip(&after).zip(&before) {
        // The light itself stays above white; only its surplus has gone to the neighbours.
        if a > b {
            for (v, w) in c.iter_mut().zip(develop::D65) {
                *v += ((a - b) * w) as f32;
            }
        }
    }
    lit
}

fn check(m: &MotionSection) -> Result<(), CliError> {
    if !(1..=256).contains(&m.slices) {
        return Err(CliError("[motion] slices must be between 1 and 256".into()));
    }
    if !(m.readout_s >= 0.0 && m.readout_s.is_finite()) {
        return Err(CliError("[motion] readout_s must not be negative".into()));
    }
    Ok(())
}

fn settings(p: &PhotoSection, setup: &RenderSetup) -> Result<Develop, CliError> {
    for (what, v, most) in [
        ("glare_percent", p.glare_percent, 100.0),
        ("denoise", p.denoise, 2.0),
        ("local", p.local, 1.0),
    ] {
        if !(0.0..=most).contains(&v) {
            return Err(CliError(format!(
                "[photo] {what} must be between 0 and {most}"
            )));
        }
    }
    Ok(Develop {
        iso: setup.iso,
        // The meter of the scene and that of the development look at the same light.
        exposure: if setup.exposure_rule == "auto" {
            Exposure::Auto(p.stops)
        } else {
            Exposure::Manual(setup.sensor.exposure.value() * p.stops.exp2())
        },
        white_k: p.white_k,
        auto_white: p.auto_white && p.white_k.is_none(),
        glare: p.glare_percent,
        denoise: p.denoise,
        local: p.local,
        grain: p.grain,
        tone: p.tone,
    })
}

/// Writes what the eye sees into `dir`.
///
/// Terms: PH-16-010
pub fn write_eye(
    dir: &Path,
    size: (usize, usize),
    (rgb, report): &(Vec<u8>, eye::Report),
    name: &str,
) -> Result<(), CliError> {
    fs::create_dir_all(dir).map_err(err)?;
    image::RgbImage::from_raw(size.0 as u32, size.1 as u32, rgb.clone())
        .ok_or_else(|| CliError("the picture has the wrong size".into()))?
        .save(dir.join(name))
        .map_err(err)?;
    let text = serde_json::to_string_pretty(report).map_err(err)?;
    fs::write(dir.join(EYE_RECORD_FILE), text + "\n").map_err(err)
}

/// Writes the photograph into `dir`: PNG, the record of its development, and JPEG when a quality is given.
///
/// Terms: PH-28-011
pub fn write_photo(dir: &Path, photo: &Photo, jpeg_quality: Option<u8>) -> Result<(), CliError> {
    fs::create_dir_all(dir).map_err(err)?;
    let image =
        image::RgbImage::from_raw(photo.width as u32, photo.height as u32, photo.rgb.clone())
            .ok_or_else(|| CliError("the photograph has the wrong size".into()))?;
    image.save(dir.join(PHOTO_FILE)).map_err(err)?;
    if let Some(quality) = jpeg_quality {
        if !(1..=100).contains(&quality) {
            return Err(CliError(
                "[photo] jpeg_quality must be between 1 and 100".into(),
            ));
        }
        let mut out = fs::File::create(dir.join(JPEG_FILE)).map_err(err)?;
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality)
            .encode_image(&image)
            .map_err(err)?;
    }
    let record = json!({
        "develop": photo.develop,
        "shutter_s": photo.shutter_s,
        "jpeg_quality": jpeg_quality,
        "note": "glare is that of a lens; denoise, local, tone and jpeg are processing, not physics",
    });
    let text = serde_json::to_string_pretty(&record).map_err(err)?;
    fs::write(dir.join(PHOTO_RECORD_FILE), text + "\n").map_err(err)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_global_shutter_shows_every_row_all_moments() {
        let (times, rows) = moments(4, 0.1, 0.0, 10);
        assert_eq!(times.len(), 4);
        assert!((times[0] - 0.0125).abs() < 1e-12 && (times[3] - 0.0875).abs() < 1e-12);
        assert!(rows.iter().all(|r| r == &[0, 1, 2, 3]));
    }

    /// The mean moment of a row lags behind that of the first by the time its turn takes.
    #[test]
    fn a_rolling_shutter_reads_the_rows_in_turn() {
        let (shutter, readout) = (0.002, 0.020);
        let (times, rows) = moments(44, shutter, readout, 200);
        for (r, own) in rows.iter().enumerate() {
            let mean = own.iter().map(|&k| times[k]).sum::<f64>() / own.len() as f64;
            let expected = readout * r as f64 / 200.0 + 0.5 * shutter;
            assert!(
                (mean - expected).abs() < 0.0006,
                "row {r}: {mean} {expected}"
            );
        }
        // Too few slices are raised until no row is left without light.
        let (times, rows) = moments(1, shutter, readout, 200);
        assert!(times.len() >= 11 && rows.iter().all(|r| !r.is_empty()));
    }

    #[test]
    fn a_quarter_turn_of_the_camera() {
        let turned = about(
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            90f64.to_radians(),
        );
        assert!((turned - Vec3::new(0.0, 0.0, -1.0)).norm() < 1e-12);
    }
}
