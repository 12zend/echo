//! `[[screen]]`: a monitor in the scene that shows the result of a lab or a picture from a file.
//!
//! The labs compute what an instrument would show of things that no eye can see: a tunnel current, the
//! potential of a nerve, the bands of a crystal. The monitor makes them part of a rendered scene.
//!
//! Terms: PH-20-007, PH-28-013, PH-31-017

use std::path::Path;

use echo_core::math::{Mat3, Vec3};
use echo_light::integrator::Scene;
use echo_params::ParamSet;
use echo_phenomena::Placement;
use echo_phenomena::screen::{Shown, monitor};
use echo_phenomena::sounds::{RATE, Voice};

use crate::config::ScreenSection;
use crate::{CliError, err, lab};

/// Width, height and linear sRGB pixels.
pub type Picture = (usize, usize, Vec<[f32; 3]>);

fn at(s: &ScreenSection) -> Placement {
    let [x, y, z] = s.position;
    let (sin, cos) = s.turn_deg.to_radians().sin_cos();
    Placement {
        position: Vec3::new(x, y, z),
        rotation: Mat3::from_rows([[cos, 0.0, sin], [0.0, 1.0, 0.0], [-sin, 0.0, cos]]),
        scale: 1.0,
    }
}

fn find(id: &str) -> Result<echo_lab::Lab, CliError> {
    lab::all_labs()
        .into_iter()
        .find(|l| l.id == id)
        .ok_or_else(|| CliError(format!("[[screen]] no lab `{id}`; see `echo-cli lab list`")))
}

/// What the monitor shows.
///
/// # Errors
/// Fails for an unknown lab, a picture that it does not have, or a file that cannot be read.
///
/// Terms: PH-20-007
pub fn picture(s: &ScreenSection, params: &ParamSet, base: &Path) -> Result<Picture, CliError> {
    match (&s.lab, &s.file) {
        (Some(id), None) => {
            let result = (find(id)?.run)(params).map_err(err)?;
            // The curves follow the images.
            let n = result.images.len();
            if let Some(curve) = s.image.checked_sub(n).and_then(|i| result.series.get(i)) {
                return Ok(trace(&curve.points));
            }
            let count = n + result.series.len();
            let image = result.images.into_iter().nth(s.image).ok_or_else(|| {
                CliError(format!(
                    "[[screen]] lab `{id}` has {count} pictures and curves, no {}",
                    s.image
                ))
            })?;
            Ok((image.width, image.height, image.pixels))
        }
        (None, Some(file)) => {
            let image = image::open(base.join(file)).map_err(err)?.to_rgb8();
            let linear = |c: u8| {
                let x = f64::from(c) / 255.0;
                (if x <= 0.040_45 {
                    x / 12.92
                } else {
                    ((x + 0.055) / 1.055).powf(2.4)
                }) as f32
            };
            let pixels = image.pixels().map(|p| p.0.map(linear)).collect();
            Ok((image.width() as usize, image.height() as usize, pixels))
        }
        _ => Err(CliError("[[screen]] needs either lab or file".into())),
    }
}

/// Digits, 3 × 5 dots, rows from the top, the left dot in the highest bit.
const DIGITS: [(char, [u8; 5]); 13] = [
    ('0', [7, 5, 5, 5, 7]),
    ('1', [2, 6, 2, 2, 7]),
    ('2', [7, 1, 7, 4, 7]),
    ('3', [7, 1, 7, 1, 7]),
    ('4', [5, 5, 7, 1, 1]),
    ('5', [7, 4, 7, 1, 7]),
    ('6', [7, 4, 7, 5, 7]),
    ('7', [7, 1, 1, 1, 1]),
    ('8', [7, 5, 7, 5, 7]),
    ('9', [7, 5, 7, 1, 7]),
    ('-', [0, 0, 7, 0, 0]),
    ('.', [0, 0, 0, 0, 2]),
    ('e', [0, 7, 7, 4, 7]),
];

/// A curve as an oscilloscope shows it: a green trace over a grid of 10 × 8 fields, with the ends of both
/// axes in figures.
///
/// Terms: PH-20-007
fn trace(points: &[(f64, f64)]) -> Picture {
    let (w, h) = (800usize, 500usize);
    let mut out = vec![[0.004f32, 0.007, 0.009]; w * h];
    let (left, right, top, bottom) = (70.0, 780.0, 20.0, 460.0);
    for i in 0..=10 {
        let x = (left + (right - left) * f64::from(i) / 10.0) as usize;
        (top as usize..=bottom as usize).for_each(|y| out[y * w + x] = [0.03, 0.045, 0.05]);
    }
    for i in 0..=8 {
        let y = (top + (bottom - top) * f64::from(i) / 8.0) as usize;
        (left as usize..=right as usize).for_each(|x| out[y * w + x] = [0.03, 0.045, 0.05]);
    }
    let good: Vec<(f64, f64)> = points
        .iter()
        .copied()
        .filter(|p| p.0.is_finite() && p.1.is_finite())
        .collect();
    let range = |f: fn(&(f64, f64)) -> f64| {
        let (lo, hi) = good
            .iter()
            .map(f)
            .fold((f64::MAX, f64::MIN), |(a, b), v| (a.min(v), b.max(v)));
        if good.is_empty() {
            (0.0, 1.0)
        } else if hi > lo {
            (lo, hi)
        } else {
            (lo - 0.5, lo + 0.5)
        }
    };
    let ((x0, x1), (y0, y1)) = (range(|p| p.0), range(|p| p.1));
    let place = |p: (f64, f64)| {
        (
            left + (right - left) * (p.0 - x0) / (x1 - x0),
            bottom - (bottom - top) * (p.1 - y0) / (y1 - y0),
        )
    };
    let mut dot = |x: f64, y: f64| {
        for dy in -2..=2i64 {
            for dx in -2..=2i64 {
                let (px, py) = (x.floor() as i64 + dx, y.floor() as i64 + dy);
                if px < 0 || py < 0 || px >= w as i64 || py >= h as i64 {
                    continue;
                }
                let far = (px as f64 + 0.5 - x).hypot(py as f64 + 0.5 - y);
                let level = (1.6 - far).clamp(0.0, 1.0) as f32;
                let pixel = &mut out[py as usize * w + px as usize];
                for (c, full) in pixel.iter_mut().zip([0.12f32, 0.95, 0.35]) {
                    *c = c.max(full * level);
                }
            }
        }
    };
    if let [only] = good[..] {
        let (x, y) = place(only);
        dot(x, y);
    }
    for p in good.windows(2) {
        let (a, b) = (place(p[0]), place(p[1]));
        let steps = (2.0 * (b.0 - a.0).hypot(b.1 - a.1))
            .ceil()
            .clamp(1.0, 4000.0);
        for i in 0..=steps as usize {
            let t = i as f64 / steps;
            dot(a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
        }
    }
    let mut write = |text: &str, x: usize, y: usize| {
        for (n, c) in text.chars().enumerate() {
            let Some((_, rows)) = DIGITS.iter().find(|d| d.0 == c) else {
                continue;
            };
            for (r, bits) in rows.iter().enumerate() {
                for k in (0..3).filter(|k| bits >> (2 - k) & 1 == 1) {
                    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let (px, py) = (x + 8 * n + 2 * k + dx, y + 2 * r + dy);
                        if px < w && py < h {
                            out[py * w + px] = [0.35, 0.4, 0.42];
                        }
                    }
                }
            }
        }
    };
    let figure = |v: f64| {
        let short = format!("{v:.3}");
        if v == 0.0 || ((0.01..1e4).contains(&v.abs()) && short.len() < 9) {
            short
        } else {
            format!("{v:.1e}")
        }
    };
    write(&figure(y1), 2, top as usize);
    write(&figure(y0), 2, bottom as usize - 10);
    write(&figure(x0), left as usize, bottom as usize + 10);
    let last = figure(x1);
    write(&last, right as usize - 8 * last.len(), bottom as usize + 10);
    (w, h, out)
}

/// Puts the monitor into the scene.
///
/// Terms: PH-28-013
pub(crate) fn add(
    s: &ScreenSection,
    params: &ParamSet,
    base: &Path,
    scene: &mut Scene,
    materials: &mut Vec<String>,
) -> Result<(), CliError> {
    let (width, height, pixels) = picture(s, params, base)?;
    let shown = Shown {
        width,
        height,
        pixels: &pixels,
    };
    monitor(&shown, s.width_m, s.white_cd_m2)
        .and_then(|p| p.placed(&at(s)))
        .map_err(CliError)?
        .add_to(scene);
    materials.push(match (&s.lab, &s.file) {
        (Some(id), _) => {
            let lab = find(id)?;
            format!(
                "screen: a monitor that shows the lab {id} ({}) [{}]; the picture is data, not part of the scene",
                lab.title,
                lab.terms.join(" ")
            )
        }
        (_, file) => format!("screen: a monitor that shows {file:?}"),
    });
    Ok(())
}

/// Sound of the lab from the loudspeaker of the monitor, at one metre as loud as at the microphone.
///
/// Terms: PH-17-001
pub(crate) fn voices(s: &ScreenSection, params: &ParamSet) -> Result<Vec<Voice>, CliError> {
    let Some(id) = &s.lab else {
        return Ok(Vec::new());
    };
    let result = (find(id)?.run)(params).map_err(err)?;
    let place = at(s).point(Vec3::new(0.0, 0.1, 0.03));
    let mut start = 0.0;
    let mut out = Vec::new();
    for a in result.audio {
        let rate = f64::from(a.sample_rate);
        let n = (a.pressure_pa.len() as f64 / rate * RATE) as usize;
        let pressure: Vec<f32> = (0..n)
            .map(|i| {
                let x = i as f64 / RATE * rate;
                let (k, f) = (x as usize, x.fract() as f32);
                let next = a.pressure_pa.get(k + 1).copied().unwrap_or(0.0);
                a.pressure_pa[k] * (1.0 - f) + next * f
            })
            .collect();
        out.push(Voice {
            path: vec![(0.0, place)],
            start,
            pressure,
        });
        // One after the other.
        start += n as f64 / RATE + 0.3;
    }
    Ok(out)
}

/// Scene file of a monitor on the table of the room.
///
/// # Errors
/// Fails for an unknown lab.
pub fn example(id: &str) -> Result<String, CliError> {
    let lab = find(id)?;
    let room = crate::phenomena::example("hanging_chain")?;
    let (head, rest) = room
        .split_once("[[phenomenon]]")
        .ok_or_else(|| CliError("the sample scene has no phenomenon".into()))?;
    let tail = rest
        .find("[sensor]")
        .map(|i| &rest[i..])
        .ok_or_else(|| CliError("the sample scene has no sensor".into()))?;
    let head: String = head
        .lines()
        .map(|l| {
            let l = match l.split(" =").next() {
                Some("title") => format!("title = \"{}\"", lab.title),
                Some("eye") => "eye = [0.12, 0.40, 1.05]".into(),
                Some("target") => "target = [0.0, 0.27, 0.0]".into(),
                Some("up") => "up = [0.0, 1.0, 0.0]".into(),
                Some("focal_length_m") => "focal_length_m = 0.032".into(),
                Some("focus_distance_m") => "focus_distance_m = 1.04".into(),
                _ => l.to_string(),
            };
            l + "\n"
        })
        .collect();
    Ok(format!(
        "{head}[[phenomenon]]\nkind = \"room\"\n\n[[screen]]\nlab = \"{id}\"\n\n{tail}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A rising line starts at the lower left and ends at the upper right of the grid.
    #[test]
    fn the_trace_follows_the_points() {
        let (w, _, p) = trace(&[(0.0, 0.0), (2.0, 4.0)]);
        let green = |x: usize, y: usize| p[y * w + x][1] > 0.5;
        assert!(green(70, 460) && green(780, 20) && green(425, 240));
        assert!(!green(100, 100) && !green(700, 400));
        // Nothing to draw is no reason to fail.
        assert_eq!(trace(&[]).2.len(), 800 * 500);
        assert_eq!(trace(&[(1.0, f64::NAN), (1.0, 1.0)]).2.len(), 800 * 500);
    }
}
