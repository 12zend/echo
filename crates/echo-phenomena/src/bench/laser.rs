//! A laser pointer on a breadboard, something in its beam and a white card where it lands.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::Length;
use echo_light::integrator::{Material, Primitive, Scattering, SpectralSurface};
use echo_optmat::wave_optics::aperture::{airy_intensity, single_slit_intensity};

use super::kit::{breadboard, ceiling, fft2, line, lit_card, post, rod};
use crate::gallery::{Light, View};
use crate::shapes::{Surf, v};
use crate::surfaces::{matte, metal};
use crate::{Cx, Group, Parts, Phenomenon, input, library};

/// Height of the beam above the breadboard, m.
const BEAM: f64 = 0.12;

/// Light of the room around the bench, cd/m²: a dimmed room, so that the spot is seen.
const ROOM: f64 = 0.5;

/// Breadboard, laser on its post and the card at `screen` (m along the beam), with the part in the
/// beam at `x = 0`.
fn bench(screen: f64, holder: Vec<Primitive>) -> Result<Vec<Primitive>, String> {
    let mut p = breadboard((-0.4, screen + 0.2), (-0.3, 0.3))?;
    // Laser module: black tube with a ring of brushed aluminium at the front.
    let tube = rod(v(-0.23, BEAM, 0.0), v(-0.05, BEAM, 0.0), 0.011);
    p.push(tube.round(matte([0.02; 3]))?);
    p.push(rod(v(-0.05, BEAM, 0.0), v(-0.04, BEAM, 0.0), 0.009).round(metal("Al", 0.15)?)?);
    // V clamp on its post.
    p.push(
        Surf::block(
            v(-0.17, BEAM - 0.028, -0.016),
            v(-0.11, BEAM - 0.009, 0.016),
            0.002,
        )
        .with(matte([0.03; 3]))?,
    );
    p.extend(post(v(-0.14, 0.0, 0.0), BEAM - 0.028)?);
    // Cable to the back.
    let cable: Vec<_> = (0..=24)
        .map(|i| {
            let t = f64::from(i) / 24.0;
            v(
                -0.23 - 0.15 * t,
                BEAM * (1.0 - t).powi(2) + 0.003,
                0.05 * t * t,
            )
        })
        .collect();
    p.push(Surf::tube(&cable, 12, |_| 0.0022).round(matte([0.015; 3]))?);
    // Holder of the part in the beam.
    p.extend(holder);
    p.extend(post(v(0.0, 0.0, 0.0), BEAM - 0.032)?);
    // White board of foam on a post, the card on its front.
    p.push(
        Surf::block(
            v(screen + 0.001, BEAM - 0.08, -0.11),
            v(screen + 0.006, BEAM + 0.08, 0.11),
            0.001,
        )
        .with(matte([0.82, 0.82, 0.8]))?,
    );
    p.extend(post(v(screen + 0.02, 0.0, 0.0), BEAM - 0.08)?);
    p.push(ceiling(2.4, 3.0, ROOM)?);
    Ok(p)
}

/// Metal plate across the beam at `x = 0`, with a window for the part.
fn plate() -> Result<Vec<Primitive>, String> {
    let (h, t) = (0.032, 0.0015);
    let mut s = Surf::default();
    let w = 0.006;
    // Frame around a window of `2w`.
    for (z0, z1, y0, y1) in [
        (-0.025, -w, -h, h),
        (w, 0.025, -h, h),
        (-w, w, w, h),
        (-w, w, -h, -w),
    ] {
        s.add(Surf::block(
            v(-t, BEAM + y0, z0),
            v(t, BEAM + y1, z1),
            0.0004,
        ));
    }
    Ok(vec![s.with(metal("Al", 0.3)?)?])
}

/// Error function (Abramowitz and Stegun 7.1.26, error below 1.5·10⁻⁷).
fn erf(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
    let y = 1.0
        - t * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))))
            * (-x * x).exp();
    y.copysign(x)
}

/// Irradiance (W/m²) on the card at the distance `screen` behind a slit of the width `a` (or a
/// round hole of the diameter `a`), at `(z, y)` from the axis. The beam has the 1/e² radius `w0`
/// at the slit and the far-field half angle `div`; Fraunhofer diffraction.
///
/// Terms: PH-08-032, PH-08-050
fn diffracted(
    (power, nm, w0, div): (f64, f64, f64, f64),
    a: f64,
    round: bool,
    screen: f64,
    (z, y): (f64, f64),
) -> f64 {
    let lambda = nm * 1e-9;
    let theta = |r: f64| (r / screen).atan();
    if round {
        let through = power * (1.0 - (-0.5 * a * a / (w0 * w0)).exp());
        let area = 0.25 * PI * a * a;
        let i =
            airy_intensity(Length::new(a), Length::new(lambda), theta(z.hypot(y))).unwrap_or(0.0);
        through * area / (lambda * screen).powi(2) * i
    } else {
        // The strip of the Gaussian beam that the slit lets through.
        let through = power * erf(a / (2f64.sqrt() * w0));
        let w = w0.hypot(div * screen);
        let height = (2.0 / PI).sqrt() / w * (-2.0 * y * y / (w * w)).exp();
        let i = single_slit_intensity(Length::new(a), Length::new(lambda), theta(z)).unwrap_or(0.0);
        through * height * a / (lambda * screen) * i
    }
}

fn slit(cx: &Cx) -> Result<Parts, String> {
    let nm = cx.get("wavelength");
    let beam = (
        cx.get("power") * 1e-3,
        nm,
        0.5e-3 * cx.get("beam"),
        1e-3 * cx.get("divergence"),
    );
    let (a, screen) = (cx.get("width") * 1e-3, cx.get("distance"));
    let round = cx.get("hole") >= 0.5;
    let mut p = bench(screen, plate()?)?;
    // The pattern of a hole depends on the radius alone: a table of it.
    let (rings, step) = (8192, 0.2 / 8192.0);
    let airy: Vec<f64> = (0..=rings)
        .map(|i| diffracted(beam, a, true, screen, (f64::from(i) * step, 0.0)))
        .collect();
    // A4 sheet of paper, reflectance about 0.85 (unverified).
    let (wide, high) = (0.20, 0.14);
    p.push(lit_card(
        v(screen, BEAM - 0.5 * high, -0.5 * wide),
        (v(0.0, 0.0, wide), v(0.0, high, 0.0)),
        (1000, 700),
        0.85,
        line(nm, 4.0),
        |u, w| {
            let (z, y) = (wide * (u - 0.5), high * (w - 0.5));
            if round {
                let x = z.hypot(y) / step;
                let i = (x as usize).min(rings as usize - 1);
                let f = x - i as f64;
                airy[i] * (1.0 - f) + airy[i + 1] * f
            } else {
                diffracted(beam, a, false, screen, (z, y))
            }
        },
    )?);
    Ok(p.into())
}

/// Phase screen of ground glass with the correlation length `corr` and the r.m.s. phase `rms`
/// (rad) on `n × n` points of the pitch `dx`, lit by a Gaussian beam of the 1/e² radius `w0`, and
/// the irradiance of its far field: `n × n` values on the pitch `λ L / (n dx)`, rows of `y`, the
/// axis in the middle. The total is the power `power`.
///
/// Terms: PH-08-103
pub(super) fn speckle_field(
    (n, dx): (usize, f64),
    (corr, rms): (f64, f64),
    w0: f64,
    power: f64,
    seed: u64,
) -> Vec<f64> {
    let rng = Rng::new(seed, 0x5BEC);
    // White noise, smoothed by a Gaussian of `corr` in the frequency domain.
    let mut re: Vec<f64> = (0..n * n)
        .map(|i| {
            let (a, b) = (
                rng.uniform_f64(i as u32, 0, 0).max(1e-300),
                rng.uniform_f64(i as u32, 1, 0),
            );
            (-2.0 * a.ln()).sqrt() * (2.0 * PI * b).cos()
        })
        .collect();
    let mut im = vec![0.0; n * n];
    fft2(&mut re, &mut im, n);
    let f = |k: usize| {
        let k = if k > n / 2 {
            k as f64 - n as f64
        } else {
            k as f64
        };
        k / (n as f64 * dx)
    };
    for r in 0..n {
        for c in 0..n {
            let q = (f(r).powi(2) + f(c).powi(2)) * (PI * corr).powi(2);
            let g = (-q).exp();
            re[r * n + c] *= g;
            im[r * n + c] *= g;
        }
    }
    // Inverse transform by the conjugate trick.
    im.iter_mut().for_each(|x| *x = -*x);
    fft2(&mut re, &mut im, n);
    let mean_sq = re.iter().map(|x| x * x).sum::<f64>() / (n * n) as f64;
    let scale = rms / mean_sq.sqrt().max(1e-300);
    let half = 0.5 * n as f64;
    let (mut fr, mut fi) = (vec![0.0; n * n], vec![0.0; n * n]);
    for i in 0..n * n {
        let (x, y) = (((i % n) as f64 - half) * dx, ((i / n) as f64 - half) * dx);
        let amp = (-(x * x + y * y) / (w0 * w0)).exp();
        let (s, c) = (re[i] * scale).sin_cos();
        // A checkerboard of signs puts the axis of the far field in the middle.
        let sign = if (i % n + i / n) % 2 == 0 { 1.0 } else { -1.0 };
        fr[i] = sign * amp * c;
        fi[i] = sign * amp * s;
    }
    fft2(&mut fr, &mut fi, n);
    let mut out: Vec<f64> = fr.iter().zip(&fi).map(|(a, b)| a * a + b * b).collect();
    let sum: f64 = out.iter().sum();
    out.iter_mut().for_each(|x| *x *= power / sum.max(1e-300));
    out
}

fn speckle(cx: &Cx) -> Result<Parts, String> {
    let nm = cx.get("wavelength");
    let screen = cx.get("distance");
    let w0 = 0.5e-3 * cx.get("beam");
    let lambda = nm * 1e-9;
    // Window of the card that the far field covers.
    let n = 1024;
    let window = 0.14;
    let dx = lambda * screen / window;
    // Phase of the ground face: (n − 1) times its height, height r.m.s. given.
    let n_glass = library::clear("N-BK7")?
        .refractive_index(Length::new(lambda))
        .map_err(|e| e.to_string())?;
    let rms = 2.0 * PI * (n_glass - 1.0) * cx.get("roughness") * 1e-6 / lambda;
    // Two faces lose about 8 % by reflection.
    let power = 0.92 * cx.get("power") * 1e-3;
    let field = speckle_field(
        (n, dx),
        (cx.get("grain") * 1e-6, rms),
        w0,
        power,
        cx.count("seed") as u64,
    );
    let pitch = window / n as f64;
    // Ground glass in the holder.
    let mut holder = plate()?;
    let glass = library::clear("N-BK7")?;
    holder.push(
        Surf::block(
            v(0.002, BEAM - 0.025, -0.025),
            v(0.004, BEAM + 0.025, 0.025),
            0.0003,
        )
        .with(Material::surface(SpectralSurface::Dielectric {
            glass,
            alpha: 0.35,
            exterior: None,
            scattering: Scattering::Single,
        }))?,
    );
    let mut p = bench(screen, holder)?;
    p.push(lit_card(
        v(screen - 2e-4, BEAM - 0.5 * window, -0.5 * window),
        (v(0.0, 0.0, window), v(0.0, window, 0.0)),
        (n, n),
        0.85,
        line(nm, 4.0),
        |u, w| {
            // `u` runs along `z`, `w` along `y`; the field is on the same grid.
            let (c, r) = (
                ((u * n as f64) as usize).min(n - 1),
                ((w * n as f64) as usize).min(n - 1),
            );
            field[r * n + c] / (pitch * pitch)
        },
    )?);
    Ok(p.into())
}

pub(super) const SLIT: Phenomenon = Phenomenon {
    id: "slit_diffraction",
    label: "スリットと小さな穴の回折",
    group: Group::Light,
    terms: &["PH-08-032", "PH-08-050"],
    about: "レーザーポインターの光が細いスリット（または丸い穴）を通り、紙に縞（または輪）を作る。\
            明るさはフラウンホーファー回折の式 sinc²（穴ではエアリーの (2J₁/v)²）で、ビームのうちスリットを\
            通る分から計算する。ビームの太さと広がり角は市販のポインターの典型値（unverified）。\
            部屋の明かりは 0.5 cd/m² の天井だけ。レーザーの線幅は 4 nm に広げてある",
    inputs: &[
        input("wavelength", "波長", "nm", 650.0, 400.0, 700.0),
        input("power", "出力", "mW", 1.0, 0.1, 5.0),
        input("beam", "ビームの直径（1/e²）", "mm", 2.0, 0.5, 5.0),
        input("divergence", "広がり（半角）", "mrad", 0.6, 0.1, 3.0),
        input("width", "スリットの幅（穴の直径）", "mm", 0.1, 0.02, 1.0),
        input("distance", "紙までの距離", "m", 1.0, 0.3, 1.2),
        input("hole", "丸い穴（0 か 1）", "1", 0.0, 0.0, 1.0),
    ],
    duration: None,
    view: View::new([0.62, 0.17, 0.14], [1.0, 0.12, 0.0], 22.0, Light::Dark),
    build: slit,
};

pub(super) const SPECKLE: Phenomenon = Phenomenon {
    id: "speckle",
    label: "すりガラスを通したレーザーのスペックル",
    group: Group::Light,
    terms: &["PH-08-103"],
    about: "レーザーの光がすりガラスで乱され、紙の上でざらざらの粒になる。すりガラスの面は\
            相関長と高さのばらつきを持つ乱数の位相（乱数）で、紙の上の明るさはその遠方場（FFT、\
            フラウンホーファー）。粒の大きさは λL/(πw) 程度、明暗の比（コントラスト）は 1。\
            面の粗さと相関長は #220 程度のすりガラスの見積もり（unverified）。カメラ自身の\
            スペックル（主観スペックル）は入れていない",
    inputs: &[
        input("wavelength", "波長", "nm", 532.0, 400.0, 700.0),
        input("power", "出力", "mW", 1.0, 0.1, 5.0),
        input("beam", "ビームの直径（1/e²）", "mm", 0.8, 0.3, 2.0),
        input("roughness", "すり面の高さのばらつき", "µm", 0.5, 0.05, 2.0),
        input("grain", "すり面の相関長", "µm", 20.0, 10.0, 60.0),
        input("distance", "紙までの距離", "m", 1.0, 0.3, 1.2),
        input("seed", "乱れの種", "1", 1.0, 0.0, 999.0),
    ],
    duration: None,
    view: View::new([0.55, 0.22, 0.22], [1.0, 0.12, 0.0], 26.0, Light::Dark),
    build: speckle,
};

#[cfg(test)]
mod tests {
    use super::*;

    const BEAM_IN: (f64, f64, f64, f64) = (1e-3, 650.0, 1e-3, 0.6e-3);

    /// Dark bands of a slit at `z = m λ L / a`, rings of a hole at 1.22 λ L / D, and the power on
    /// the card is the power that passes.
    #[test]
    fn minima_lie_where_the_path_difference_is_a_wavelength() {
        let (a, l) = (1e-4, 1.0);
        let lambda = 650e-9;
        let at = |z: f64| diffracted(BEAM_IN, a, false, l, (z, 0.0));
        let centre = at(0.0);
        for m in 1..=3 {
            let z = f64::from(m) * lambda * l / a;
            assert!(at(z) < 1e-4 * centre, "{m}");
            // A side maximum near (m + 1/2) λ L / a holds about 4/((2m+1)π)² of the centre.
            let side = at((f64::from(m) + 0.5) * lambda * l / a) / centre;
            let expect = (2.0 / ((2.0 * f64::from(m) + 1.0) * PI)).powi(2);
            assert!((side / expect - 1.0).abs() < 0.05, "{side} {expect}");
        }
        let ring = 1.21967 * lambda * l / a;
        let hole = |r: f64| diffracted(BEAM_IN, a, true, l, (r, 0.0));
        assert!(hole(ring) < 1e-5 * hole(0.0));
        // Integral over the card: the strip of the beam that the slit lets through.
        let (n, half) = (4000, 0.1);
        let h = 2.0 * half / f64::from(n);
        let mut sum = 0.0;
        for i in 0..n {
            for j in 0..200 {
                let (z, y) = (
                    -half + (f64::from(i) + 0.5) * h,
                    -0.01 + 1e-4 * (f64::from(j) + 0.5),
                );
                sum += diffracted(BEAM_IN, a, false, l, (z, y)) * h * 1e-4;
            }
        }
        let through = 1e-3 * erf(a / (2f64.sqrt() * 1e-3));
        // Beyond 10 cm the side bands hold about λL/(π² a · 0.1 m) of it.
        assert!((sum / through - 1.0).abs() < 0.01, "{sum} {through}");
    }

    /// Fully developed speckle has a contrast of 1 and grains of `λ L / (π w)`.
    #[test]
    fn speckle_has_contrast_one_and_the_grain_of_the_beam() {
        let (n, lambda, l, w0) = (512, 532e-9, 1.0, 0.4e-3);
        let window = 0.06;
        let dx = lambda * l / window;
        let field = speckle_field((n, dx), (20e-6, 6.0), w0, 1.0, 3);
        assert!((field.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        // Middle, where the envelope is flat within a few per cent.
        let m = 60;
        let at = |r: usize, c: usize| field[(n / 2 - m + r) * n + n / 2 - m + c];
        let values: Vec<f64> = (0..2 * m)
            .flat_map(|r| (0..2 * m).map(move |c| (r, c)))
            .map(|(r, c)| at(r, c))
            .collect();
        let c = echo_optmat::wave_optics::speckle::contrast(&values).unwrap();
        assert!((c - 1.0).abs() < 0.12, "{c}");
        // Covariance at the lag `λ L / (π w)` falls to 1/e.
        let pitch = window / n as f64;
        let lag = (lambda * l / (PI * w0) / pitch).round() as usize;
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        let cov = |d: usize| {
            let mut s = 0.0;
            let mut k = 0.0;
            for r in 0..2 * m {
                for c in 0..2 * m - d {
                    s += (at(r, c) - mean) * (at(r, c + d) - mean);
                    k += 1.0;
                }
            }
            s / k
        };
        let ratio = cov(lag) / cov(0);
        assert!((ratio - (-1f64).exp()).abs() < 0.12, "{ratio} at {lag}");
    }

    #[test]
    fn the_error_function_is_right() {
        assert!((erf(0.5) - 0.520_499_877_8).abs() < 2e-7);
        assert!((erf(-1.5) + 0.966_105_146_5).abs() < 2e-7);
    }
}
