//! Labs of T-0432: interference, diffraction, polarised light, lenses, caustics, clouds and the
//! rainbow, on the models `wave_optics`, `thinfilm`, `crystals_plasmon`, `dispersion` and
//! `droplet_optics`.

use core::f64::consts::PI;

use echo_core::math::complex::Complex64;
use echo_core::rng::Rng;
use echo_core::units::Quantity as Q;
use echo_lab::color::{planck, xyz_of};
use echo_lab::quick::{
    analytic, at_pixels, converged, curve, fail, integrate, invariant, luminance, measured,
};
use echo_lab::{Lab, LabError, LabImage, LabOutput};
use echo_params::ParamSet;

use crate::crystals_plasmon::birefringence;
use crate::dispersion::Glass;
use crate::droplet_optics::geometric;
use crate::fresnel::{self, ComplexIor};
use crate::thinfilm::{Layer, Polarization, Stack, response};
use crate::wave_optics::aperture;

fn sun(nm: f64) -> f64 {
    planck(nm, 5772.0)
}

fn real(n: f64) -> Complex64 {
    Complex64 { re: n, im: 0.0 }
}

fn film(p: &ParamSet) -> Result<LabOutput, LabError> {
    const I: &[&str] = &["PH-08-031"];
    const F: &[&str] = &["PH-08-052"];
    let thick = p.si_value("optmat.existing_s08_b.film_thickness")?;
    let soap = |thick: f64, nm: f64, angle: f64| {
        let stack = Stack {
            incident: real(1.0),
            layers: vec![Layer {
                index: real(1.33),
                thickness: Q::new(thick),
            }],
            substrate: real(1.0),
        };
        response(&stack, angle, Q::new(nm * 1e-9), Polarization::S)
    };
    // Film that has run down: thin at the top, `thick` at the bottom.
    let h = 192;
    let rows: Vec<[f64; 3]> = (0..h)
        .map(|j| {
            let d = thick * (f64::from(j) + 0.5) / f64::from(h);
            xyz_of(|nm| sun(nm) * soap(d.max(1e-10), nm, 0.0).map_or(f64::NAN, |r| r.reflectance))
        })
        .collect();
    let white = xyz_of(|nm| 0.08 * sun(nm));
    let picture = LabImage::from_xyz_balanced(
        "soap_film",
        "黒い背景の前のせっけん膜が反射する太陽の光。上は薄くて黒く、下へ行くほど厚い（反射率 8 % が白）",
        128,
        h as usize,
        &at_pixels(128, h as usize, |_, y| {
            rows[(((1.0 - y) * f64::from(h)) as usize).min(h as usize - 1)]
        }),
        white,
    )?;
    let top = luminance(picture.pixels[64]);
    // Sum of all echoes for one face reflectance r^2, against the matrix model.
    let echoes = |thick: f64, nm: f64| {
        let r2 = (0.33_f64 / 2.33).powi(2);
        let phase = 4.0 * PI * 1.33 * thick / (nm * 1e-9);
        let (mut re, mut im) = (0.0, 0.0);
        // First face: -r (outside to denser); then t t' r at the back, r^2 per round trip.
        let r = r2.sqrt();
        re -= r;
        for k in 1..60 {
            let a = (1.0 - r2) * r * r2.powi(k - 1);
            let f = phase * f64::from(k);
            re += a * f.cos();
            im += a * f.sin();
        }
        re * re + im * im
    };
    let here = soap(3.1e-7, 550.0, 0.0).map_err(fail)?;
    let two =
        |x: f64| crate::scattering::dispersion::two_beam_intensity(1.0, 1.0, x).unwrap_or(f64::NAN);
    Ok(LabOutput {
        images: vec![picture],
        series: vec![
            curve(
                "reflectance",
                "wavelength (nm)",
                "reflected share at the bottom (1)",
                (380.0, 740.0, 90),
                |nm| soap(thick, nm, 0.0).map_or(f64::NAN, |r| r.reflectance),
            ),
            curve(
                "two_beams",
                "phase (rad)",
                "brightness (1)",
                (0.0, 4.0 * PI, 60),
                two,
            ),
        ],
        checks: vec![
            converged(
                "light reflected by a film of 310 nm at 550 nm (1)",
                F,
                "sum of sixty echoes between its faces",
                here.reflectance,
                echoes(3.1e-7, 550.0),
                1e-9,
            ),
            invariant(
                "reflected plus transmitted light (1)",
                F,
                "a clear film keeps nothing",
                here.reflectance + here.transmittance,
                1.0,
                1e-12,
            ),
            invariant(
                "brightness of the film where it is thinnest (1)",
                F,
                "both faces cancel: the black film; read back from the picture",
                top,
                0.0,
                0.02,
            ),
            invariant(
                "mean of two beams over all phases (1)",
                I,
                "interference moves light, it does not make any",
                integrate(0.0, 2.0 * PI, 1000, two) / (2.0 * PI),
                2.0,
                1e-9,
            ),
            analytic(
                "brightest over single beam (1)",
                I,
                "amplitudes add: 4 times",
                two(0.0),
                4.0,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

fn diffraction(p: &ParamSet) -> Result<LabOutput, LabError> {
    const D: &[&str] = &["PH-08-032"];
    const L: &[&str] = &["PH-08-050"];
    let width = p.si_value("optmat.existing_s08_b.aperture")?;
    let airy = |d: f64, nm: f64, a: f64| {
        aperture::airy_intensity(Q::new(d), Q::new(nm * 1e-9), a).unwrap_or(f64::NAN)
    };
    // Two stars of the same brightness 1.4 arc seconds apart; picture 4 seconds wide.
    let second = PI / 648_000.0;
    let rings: Vec<[f64; 3]> = (0..=400)
        .map(|i| {
            let a = 5.0 * second * f64::from(i) / 400.0;
            // The bigger the opening the more light in a smaller spot: as the fourth power, here
            // shown with the exposure set by the peak.
            xyz_of(|nm| sun(nm) * (550.0 / nm).powi(2) * airy(width, nm, a))
        })
        .collect();
    let peak = rings[0][1];
    let star = |x: f64, y: f64| rings[((f64::hypot(x, y) / 5.0 * 400.0) as usize).min(400)];
    let xyz: Vec<[f64; 3]> = at_pixels(192, 192, |x, y| {
        let (u, v) = (4.0 * (x - 0.5), 4.0 * (y - 0.5));
        let (a, b) = (star(u - 0.7, v), star(u + 0.7, v));
        core::array::from_fn(|i| 0.9 * (a[i] + b[i]) / peak)
    });
    let picture = LabImage::from_xyz(
        "double_star",
        "1.4 秒角はなれた 2 つの星。望遠鏡の口が小さいと回折で 1 つに見える（大気のゆらぎなし）",
        192,
        192,
        &xyz,
        1.0,
    )?;
    // First dark ring by adding the wavelets of a round opening.
    let sum = |v: f64| {
        integrate(0.0, 1.0, 400, |r| {
            r * integrate(0.0, PI, 200, |f| (v * r * f.cos()).cos())
        })
    };
    let dark = {
        let (mut lo, mut hi) = (3.0, 4.5);
        for _ in 0..50 {
            let mid = 0.5 * (lo + hi);
            if sum(mid) > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    };
    let slit =
        |t: f64| aperture::single_slit_intensity(Q::new(1e-4), Q::new(5e-7), t).unwrap_or(f64::NAN);
    Ok(LabOutput {
        images: vec![picture],
        series: vec![
            curve(
                "star_image",
                "angle (arc seconds)",
                "brightness (1)",
                (0.0, 5.0, 100),
                |a| airy(width, 550.0, a * second),
            ),
            curve(
                "behind_a_slit",
                "angle (mrad)",
                "brightness (1)",
                (-15.0, 15.0, 121),
                |t| slit(t * 1e-3),
            ),
        ],
        checks: vec![
            converged(
                "angle of the first dark ring over wavelength and width (1)",
                L,
                "wavelets over a round opening: 1.21967",
                dark / PI,
                1.219_67,
                1e-4,
            ),
            measured(
                "smallest angle told apart by a 100 mm telescope at 550 nm (arc seconds)",
                L,
                "1.38 (Rayleigh); Dawes found 1.16 with the eye",
                aperture::AIRY_FIRST_DARK_FACTOR * 5.5e-7 / 0.1 / second,
                1.38,
                0.01,
            ),
            measured(
                "share of the light inside the first dark ring (%)",
                D,
                "83.8 %",
                100.0 * aperture::encircled_energy(dark),
                83.8,
                0.05,
            ),
            invariant(
                "brightness behind a slit 0.1 mm wide at 5 mrad (1)",
                D,
                "first dark line at wavelength over width",
                slit(5e-3_f64.asin()),
                0.0,
                1e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

fn polarised(p: &ParamSet) -> Result<LabOutput, LabError> {
    const M: &[&str] = &["PH-08-033"];
    const C: &[&str] = &["PH-08-036"];
    const E: &[&str] = &["PH-08-037"];
    let shift = p.si_value("optmat.existing_s08_b.retarder")?;
    // Light at 45 degrees to the axis of the plate.
    let pass = |shift: f64| -> Result<[Complex64; 2], LabError> {
        let j = birefringence::retarder_jones(2.0 * PI * shift, 0.0, 0.0).map_err(fail)?;
        let r = core::f64::consts::FRAC_1_SQRT_2;
        Ok(birefringence::apply_jones(&j, [real(r), real(r)]))
    };
    // Stokes numbers from the two amplitudes.
    let stokes = |e: [Complex64; 2]| {
        let (a, b) = (e[0], e[1]);
        let cross = (a.re * b.re + a.im * b.im, a.im * b.re - a.re * b.im);
        let (x, y) = (a.re * a.re + a.im * a.im, b.re * b.re + b.im * b.im);
        [x + y, x - y, 2.0 * cross.0, 2.0 * cross.1]
    };
    // Light through a polariser at the angle `t` after the plate.
    let through = |e: [Complex64; 2], t: f64| {
        let (s, c) = t.sin_cos();
        let re = e[0].re * c + e[1].re * s;
        let im = e[0].im * c + e[1].im * s;
        re * re + im * im
    };
    let here = pass(shift)?;
    let quarter = pass(0.25)?;
    let none = pass(0.0)?;
    let eighth = stokes(pass(0.125)?);
    let field = |e: [Complex64; 2], f: f64| {
        let (s, c) = f.sin_cos();
        (e[0].re * c + e[0].im * s, e[1].re * c + e[1].im * s)
    };
    let round = (0..100)
        .map(|i| {
            let (x, y) = field(quarter, 2.0 * PI * f64::from(i) / 100.0);
            (f64::hypot(x, y) - core::f64::consts::FRAC_1_SQRT_2).abs()
        })
        .fold(0.0, f64::max);
    Ok(LabOutput {
        series: vec![
            curve(
                "path_of_the_field",
                "field along x (1)",
                "field along y (1)",
                (0.0, 2.0 * PI, 72),
                |f| field(here, f).1,
            ),
            curve(
                "through_a_second_polariser",
                "angle of the polariser (rad)",
                "light that passes (1)",
                (0.0, PI, 60),
                |t| through(here, t),
            ),
        ],
        checks: vec![
            converged(
                "linear light through a polariser turned by 60 degrees (1)",
                M,
                "Malus: cos^2",
                through(none, PI / 4.0 + PI / 3.0),
                0.25,
                1e-12,
            ),
            invariant(
                "change of the field strength over a turn behind a quarter-wave plate (1)",
                C,
                "circular light: the field turns with a fixed length",
                round,
                0.0,
                1e-12,
            ),
            invariant(
                "circular share of that light (1)",
                C,
                "all of it",
                stokes(quarter)[3].abs(),
                1.0,
                1e-12,
            ),
            analytic(
                "circular share behind an eighth-wave plate (1)",
                E,
                "sin(45 deg): an ellipse",
                eighth[3].abs(),
                (PI / 4.0).sin(),
                1e-12,
            ),
            invariant(
                "sum of the squares of the three shares over the whole (1)",
                E,
                "fully polarised light stays so",
                (eighth[1].powi(2) + eighth[2].powi(2) + eighth[3].powi(2)).sqrt() / eighth[0],
                1.0,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Meridional ray at the height `y` through a lens with one flat side; returns where it crosses
/// the axis, measured from the vertex of the second face. `curved_first` faces the light.
fn crossing(y: f64, n: f64, radius: f64, thickness: f64, curved_first: bool) -> f64 {
    let (mut x, mut h, mut a) = (-1.0, y, 0.0_f64);
    let faces = if curved_first {
        [(0.0, radius, 1.0, n), (thickness, f64::INFINITY, n, 1.0)]
    } else {
        [(0.0, f64::INFINITY, 1.0, n), (thickness, -radius, n, 1.0)]
    };
    for (v, r, n1, n2) in faces {
        // Straight on to the face, then Snell's law with the slope of the face.
        let normal = if r.is_infinite() {
            h += (v - x) * a.tan();
            x = v;
            0.0
        } else {
            let mut s = v;
            for _ in 0..60 {
                let yy = h + (s - x) * a.tan();
                s = v + r - r.signum() * (r * r - yy * yy).sqrt();
            }
            h += (s - x) * a.tan();
            x = s;
            -(h / r).asin()
        };
        let i = a - normal;
        a = normal + (n1 / n2 * i.sin()).asin();
    }
    x - h / a.tan() - thickness
}

fn lenses(p: &ParamSet) -> Result<LabOutput, LabError> {
    const D: &[&str] = &["PH-08-038"];
    const C: &[&str] = &["PH-08-041"];
    const S: &[&str] = &["PH-08-042"];
    const F: &[&str] = &["PH-08-047"];
    let height = p.si_value("optmat.existing_s08_b.lens_height")?;
    let glass = Glass::from_toml_str(include_str!("../../../../data/optics/glass/N-BK7.toml"))
        .map_err(fail)?;
    let index = |nm: f64| {
        glass
            .refractive_index(Q::new(nm * 1e-9))
            .unwrap_or(f64::NAN)
    };
    let focus = |nm: f64| crossing(1e-5, index(nm), 0.0517, 0.006, true);
    let (blue, yellow, red) = (focus(486.13), focus(587.56), focus(656.27));
    let abbe = (index(587.56) - 1.0) / (index(486.13) - index(656.27));
    // Third-order error of a thin lens of index 1.5 and focal length 0.1.
    let miss = |first: bool, y: f64| {
        let r = 0.05;
        (crossing(1e-6, 1.5, r, 1e-3, first) - crossing(y, 1.5, r, 1e-3, first)) * 0.1 / (y * y)
    };
    // Colours at the edge of an image: spot of white light in the plane of the yellow focus.
    let (w, h) = (192, 128);
    let plane = yellow;
    let spread: Vec<(f64, f64)> = (0..=94)
        .map(|i| {
            let nm = 360.0 + 5.0 * f64::from(i);
            let f = focus(nm);
            // Radius of the disc of this colour in the plane.
            (nm, (height * (plane - f) / f).abs())
        })
        .collect();
    let disc = |nm: f64| {
        let k = ((nm - 360.0) / 5.0).clamp(0.0, 93.999);
        let i = k as usize;
        spread[i].1 + (k - i as f64) * (spread[i + 1].1 - spread[i].1)
    };
    let half = 4e-4;
    let table: Vec<[f64; 3]> = (0..=150)
        .map(|i| {
            let r = 1.3 * half * f64::from(i) / 150.0;
            xyz_of(|nm| {
                let d = disc(nm).max(2e-5);
                if r < d {
                    sun(nm) * (1e-4 / d).powi(2)
                } else {
                    0.0
                }
            })
        })
        .collect();
    let white = xyz_of(|nm| 0.7 * sun(nm));
    let xyz: Vec<[f64; 3]> = at_pixels(w, h, |x, y| {
        let r = f64::hypot((x - 0.5) * 1.5, y - 0.5) * 2.0 * half;
        table[((r / (1.3 * half) * 150.0) as usize).min(150)]
    });
    Ok(LabOutput {
        images: vec![LabImage::from_xyz_balanced(
            "colour_fringe",
            "単レンズの黄色の焦点の位置で見た白い星の像（縦 0.8 mm）。青と赤の光がまわりににじむ",
            w,
            h,
            &xyz,
            white,
        )?],
        series: vec![
            curve(
                "index_of_glass",
                "wavelength (nm)",
                "refractive index (1)",
                (380.0, 740.0, 60),
                index,
            ),
            curve(
                "focus_over_colour",
                "wavelength (nm)",
                "distance of the focus (m)",
                (380.0, 740.0, 60),
                focus,
            ),
            curve(
                "focus_over_height",
                "height of the ray (m)",
                "distance of the focus (m)",
                (0.001, height, 30),
                |y| crossing(y, index(587.56), 0.0517, 0.006, true),
            ),
        ],
        checks: vec![
            measured(
                "index of N-BK7 at 587.6 nm (1)",
                D,
                "1.51680 (Schott data sheet)",
                index(587.56),
                1.516_80,
                2e-5,
            ),
            measured(
                "Abbe number of N-BK7 (1)",
                D,
                "64.17 (Schott data sheet)",
                abbe,
                64.17,
                0.02,
            ),
            converged(
                "focal shift from blue to red over the focal length, times the Abbe number (1)",
                C,
                "1 for a thin lens",
                (red - blue) / (yellow + 0.004) * abbe,
                1.0,
                0.02,
            ),
            converged(
                "error of a lens with its round side to the light, times f / y^2 (1)",
                S,
                "7/6 in third order for index 1.5",
                miss(true, 2e-3),
                7.0 / 6.0,
                0.03,
            ),
            converged(
                "the same with the flat side to the light (1)",
                S,
                "9/2: turn the round side to the distant object",
                miss(false, 2e-3),
                4.5,
                0.1,
            ),
            converged(
                "focus of a thin lens of index 1.5 with the radius 0.05 (m)",
                F,
                "R / (n - 1)",
                crossing(1e-6, 1.5, 0.05, 1e-6, true),
                0.1,
                1e-5,
            ),
        ],
        ..LabOutput::default()
    })
}

fn focusing(p: &ParamSet) -> Result<LabOutput, LabError> {
    const D: &[&str] = &["PH-08-048"];
    const B: &[&str] = &["PH-08-049"];
    let stop = p.si_value("optmat.existing_s08_b.f_number")?;
    // 50 mm lens focused at 2 m: diameter of the disc on the film of a point at `s`.
    let (f, near) = (0.05, 2.0);
    let disc = |s: f64, stop: f64| f / stop * f * (s - near).abs() / (s * (near - f));
    let limit = 3.0e-5;
    // Farthest and nearest point that still look sharp, by bisection on the disc.
    let sharp = |lo: f64, hi: f64, stop: f64| {
        let (mut a, mut b) = (lo, hi);
        for _ in 0..80 {
            let m = 0.5 * (a + b);
            if disc(m, stop) < limit {
                a = m;
            } else {
                b = m;
            }
        }
        a
    };
    let hyper = |stop: f64| f * f / (stop * limit) + f;
    let far = sharp(near, 1e4, 2.0);
    let close = sharp(near, 0.1, 2.0);
    // Street lamps at night behind a subject; every lamp becomes a disc of even light.
    let lamps = [
        (0.15, 0.7, 3.0),
        (0.38, 0.55, 5.0),
        (0.62, 0.72, 10.0),
        (0.86, 0.6, 50.0),
        (0.5, 0.2, 2.0),
    ];
    let film = 0.012;
    let lamp = xyz_of(|nm| planck(nm, 2700.0));
    let (w, h) = (256, 170);
    let light = |x: f64, y: f64| -> f64 {
        lamps
            .iter()
            .map(|(u, v, s)| {
                let r = 0.5 * disc(*s, stop).max(1.2e-4);
                let d = f64::hypot((x - u) * film, (y - v) * film * h as f64 / w as f64);
                if d < r {
                    (1.5e-4 / r).powi(2) * (2.0 / stop).powi(2)
                } else {
                    0.0
                }
            })
            .sum()
    };
    let xyz: Vec<[f64; 3]> = at_pixels(w, h, |x, y| {
        let l = light(x, y).max(0.003);
        lamp.map(|c| 4.0 * c / lamp[1] * l)
    });
    // Rays through the lens at random points of the pupil: share inside the disc.
    let rng = Rng::new(8_049, 0);
    let spread = {
        let image = 1.0 / (1.0 / f - 1.0 / 10.0);
        let plane = 1.0 / (1.0 / f - 1.0 / near);
        let r: Vec<f64> = (0..20_000)
            .map(|i| {
                let a = 0.5 * f / 2.0 * rng.uniform_f64(i, 0, 0).sqrt();
                a * (plane - image) / image
            })
            .collect();
        2.0 * r.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
    };
    Ok(LabOutput {
        images: vec![LabImage::from_xyz(
            "lamps_out_of_focus",
            "2 m にピントを合わせた 50 mm レンズで撮った電球。左から 3、5、10、50 m、下の中央が 2 m",
            w,
            h,
            &xyz,
            1.0,
        )?],
        series: vec![
            curve(
                "blur",
                "distance (m)",
                "diameter of the disc on the film (m)",
                (0.7, 20.0, 80),
                |s| disc(s, stop),
            ),
            curve(
                "sharp_range",
                "f-number",
                "farthest sharp point (m)",
                (1.0, 1.1 * stop, 20),
                |n| sharp(near, 1e4, n),
            ),
        ],
        checks: vec![
            converged(
                "farthest sharp point at f/2 (m)",
                D,
                "H s / (H - (s - f))",
                far,
                hyper(2.0) * near / (hyper(2.0) - (near - f)),
                0.01,
            ),
            converged(
                "nearest sharp point at f/2 (m)",
                D,
                "H s / (H + (s - f))",
                close,
                hyper(2.0) * near / (hyper(2.0) + (near - f)),
                0.01,
            ),
            converged(
                "disc of a lamp at 10 m by rays (um)",
                B,
                "thin-lens formula",
                spread * 1e6,
                disc(10.0, 2.0) * 1e6,
                1.0,
            ),
            invariant(
                "light of a lamp at 5 m spread over its disc, over that at 10 m (1)",
                B,
                "the disc keeps the light: brightness times area",
                {
                    let l = |s: f64| (1.5e-4 / (0.5 * disc(s, 2.0))).powi(2) * disc(s, 2.0).powi(2);
                    l(5.0) / l(10.0)
                },
                1.0,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

fn cup(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-08-051"];
    let tilt = p.si_value("optmat.existing_s08_b.cup_light")?;
    // Rays from the right side turned by `tilt`, one reflection at the round wall of radius 1.
    let size = 192_usize;
    let mut light = vec![0.0_f64; size * size];
    let ray = |b: f64, tilt: f64| -> ([f64; 2], [f64; 2]) {
        // Travels along -x before the turn, meets the far wall at (-sqrt(1-b^2), b).
        let (s, c) = tilt.sin_cos();
        let turn = |v: [f64; 2]| [c * v[0] - s * v[1], s * v[0] + c * v[1]];
        let hit = [-(1.0 - b * b).sqrt(), b];
        let d = [-1.0, 0.0];
        let k = 2.0 * (d[0] * hit[0] + d[1] * hit[1]);
        (turn(hit), turn([d[0] - k * hit[0], d[1] - k * hit[1]]))
    };
    let rays = 4000;
    for i in 0..rays {
        let b = 2.0 * (f64::from(i) + 0.5) / f64::from(rays) - 1.0;
        let (o, d) = ray(b, tilt);
        let far = -2.0 * (o[0] * d[0] + o[1] * d[1]);
        let steps = (far * size as f64 / 2.0) as usize;
        for k in 0..steps {
            let t = far * (k as f64 + 0.5) / steps as f64;
            let at = |v: f64| (((v + 1.0) * 0.5 * size as f64) as usize).min(size - 1);
            light[(size - 1 - at(o[1] + t * d[1])) * size + at(o[0] + t * d[0])] += 1.0;
        }
    }
    // Rays per pixel without the mirror: the count of the straight light.
    let even = f64::from(rays) / size as f64;
    let coffee = |nm: f64| 0.25 + 0.35 / (1.0 + (-(nm - 590.0) / 25.0).exp());
    let tint = xyz_of(|nm| sun(nm) * coffee(nm));
    let xyz: Vec<[f64; 3]> = (0..size * size)
        .map(|k| {
            let at = |v: usize| (v as f64 + 0.5) / size as f64 * 2.0 - 1.0;
            let r = f64::hypot(at(k % size), at(k / size));
            let l = if r < 1.0 {
                0.5 + 0.35 * light[k] / even
            } else {
                0.05
            };
            tint.map(|c| c * l)
        })
        .collect();
    // On the axis the light gathers where neighbouring rays cross.
    let axis = {
        let (o, d) = ray(1e-4, 0.0);
        o[0] - o[1] * d[0] / d[1]
    };
    // Edge of the bright line for a ray at b = sin a: point where two neighbours meet.
    let edge = |a: f64| {
        let ((o, d), (q, e)) = (ray(a.sin(), 0.0), ray((a + 1e-5).sin(), 0.0));
        let den = d[0] * e[1] - d[1] * e[0];
        let t = ((q[0] - o[0]) * e[1] - (q[1] - o[1]) * e[0]) / den;
        [o[0] + t * d[0], o[1] + t * d[1]]
    };
    let gap = (1..15)
        .map(|i| {
            let a = 0.1 * f64::from(i);
            let q = edge(a);
            // Nephroid: a circle of radius 1/4 rolling on one of radius 1/2.
            let exact = [
                -0.75 * a.cos() + 0.25 * (3.0 * a).cos(),
                0.75 * a.sin() - 0.25 * (3.0 * a).sin(),
            ];
            f64::hypot(q[0] - exact[0], q[1] - exact[1])
        })
        .fold(0.0, f64::max);
    Ok(LabOutput {
        images: vec![LabImage::from_xyz_balanced(
            "light_in_a_cup",
            "コーヒーカップの内側で 1 回反射した光が作る明るい曲線（真上から見た液面）",
            size,
            size,
            &xyz,
            xyz_of(sun),
        )?],
        series: vec![curve(
            "bright_line",
            "place along the light (1)",
            "distance from the axis (1)",
            (0.0, 1.5, 40),
            |a| {
                let q = edge(a.max(1e-3));
                q[1] * tilt.cos() + q[0] * tilt.sin()
            },
        )],
        checks: vec![
            converged(
                "place of the tip of the bright line (radii)",
                T,
                "half-way between the wall and the middle",
                axis,
                -0.5,
                1e-5,
            ),
            converged(
                "largest gap of the bright line to a nephroid (radii)",
                T,
                "rolling circles of 1/4 on 1/2 (Huygens 1678)",
                gap,
                0.0,
                1e-4,
            ),
        ],
        ..LabOutput::default()
    })
}

fn sky(p: &ParamSet) -> Result<LabOutput, LabError> {
    const O: &[&str] = &["PH-08-029"];
    const R: &[&str] = &["PH-08-053"];
    let height = p.si_value("optmat.existing_s08_b.sun_height")?;
    let depth = p.si_value("optmat.existing_s08_b.cloud_depth")?;
    // Water: index over the wavelength (rounded fit to IAPWS values, 1.3435 to 1.3300).
    let index = |nm: f64| 1.3246 + 3060.0 / (nm * nm);
    let rng = Rng::new(8_029, 0);
    let straight = |depth: f64| {
        let n = 200_000;
        (0..n)
            .filter(|i| -rng.uniform_f64(*i, 0, 0).max(1e-300).ln() > depth)
            .count() as f64
            / f64::from(n)
    };
    // Light of one drop: rays at all distances from its middle, one or two inner reflections.
    let bins = 900;
    let wave: Vec<f64> = (0..36).map(|i| 380.0 + 10.0 * f64::from(i)).collect();
    let bows: Vec<Vec<f64>> = wave
        .iter()
        .map(|nm| {
            let n = index(*nm);
            let mut b = vec![0.0; bins];
            let rays = 6000;
            for k in 1..=2_u32 {
                for i in 0..rays {
                    let x = (f64::from(i) + 0.5) / f64::from(rays);
                    let t = x.asin();
                    let r = fresnel::energy(ComplexIor::real(1.0), ComplexIor::real(n), t);
                    let light = 0.5
                        * [r.reflectance_s, r.reflectance_p]
                            .iter()
                            .map(|r| (1.0 - r).powi(2) * r.powi(k as i32))
                            .sum::<f64>();
                    if let Ok(a) = geometric::scattering_angle(n, k, t) {
                        // Angle from the point opposite to the sun.
                        let a = (PI - a.rem_euclid(2.0 * PI)).abs();
                        let j = ((a / PI * bins as f64) as usize).min(bins - 1);
                        b[j] += light * x / (a.sin().max(1e-3));
                    }
                }
            }
            // The sun is half a degree wide.
            (0..bins)
                .map(|i| {
                    let (lo, hi) = (i.saturating_sub(1), (i + 1).min(bins - 1));
                    (lo..=hi).map(|k| b[k]).sum::<f64>() / (hi - lo + 1) as f64
                })
                .collect()
        })
        .collect();
    let scale = bows
        .iter()
        .map(|b| b[200..215].iter().copied().fold(0.0, f64::max))
        .fold(0.0, f64::max);
    let ring: Vec<[f64; 3]> = (0..bins)
        .map(|i| {
            xyz_of(|nm| {
                let k = ((nm - 380.0) / 10.0).clamp(0.0, 34.999);
                let j = k as usize;
                let b = bows[j][i] + (k - j as f64) * (bows[j + 1][i] - bows[j][i]);
                // In front of a grey rain cloud.
                sun(nm) * (0.12 + 0.3 * b / scale)
            })
        })
        .collect();
    let (w, h) = (256, 160);
    let ground = xyz_of(|nm| 0.1 * sun(nm));
    let xyz: Vec<[f64; 3]> = at_pixels(w, h, |x, y| {
        // Camera looks away from the sun, 25 degrees up; picture 110 degrees wide.
        let (u, v) = (2.86 * (x - 0.5), 1.79 * (y - 0.5));
        let (s, c) = (25.0_f64.to_radians()).sin_cos();
        let d = [u, v * c + s, c - v * s];
        let n = d.iter().map(|a| a * a).sum::<f64>().sqrt();
        if d[1] < 0.0 {
            return ground;
        }
        let toward = (-d[1] * height.sin() + d[2] * height.cos()) / n;
        ring[((toward.clamp(-1.0, 1.0).acos() / PI * bins as f64) as usize).min(bins - 1)]
    });
    let picture = LabImage::from_xyz_balanced(
        "rainbow",
        "太陽を背にして見た虹（横の画角 110 度）。内側が主虹、外側が副虹、その間は暗い",
        w,
        h,
        &xyz,
        xyz_of(|nm| 0.6 * sun(nm)),
    )?;
    let bow = |nm: f64, k: u32| -> Result<f64, LabError> {
        let a = geometric::rainbow(index(nm), k)
            .map_err(fail)?
            .scattering_angle;
        Ok((PI - a.rem_euclid(2.0 * PI)).abs().to_degrees())
    };
    let near = |deg: f64| bows[18][(deg / 180.0 * bins as f64) as usize];
    Ok(LabOutput {
        images: vec![picture],
        series: vec![
            curve(
                "light_of_a_drop",
                "angle from the point opposite the sun (degrees)",
                "brightness at 560 nm (1)",
                (30.0, 60.0, 90),
                |a| near(a) / scale,
            ),
            curve(
                "light_through_a_cloud",
                "optical thickness (1)",
                "share that goes straight through (1)",
                (0.0, depth, 12),
                straight,
            ),
            curve(
                "height_of_the_bow",
                "height of the sun (degrees)",
                "top of the bow above the horizon (degrees)",
                (0.0, height.to_degrees(), 20),
                |s| 42.0 - s,
            ),
        ],
        checks: vec![
            converged(
                "light that crosses a cloud of optical thickness 2 unscattered (1)",
                O,
                "exp(-2)",
                straight(2.0),
                (-2.0_f64).exp(),
                3e-3,
            ),
            measured(
                "radius of the red edge of the first bow (degrees)",
                R,
                "42.4 (Descartes 1637; Newton 1704: 42 deg 2')",
                bow(700.0, 1)?,
                42.4,
                0.25,
            ),
            measured(
                "width of the first bow from violet to red (degrees)",
                R,
                "1.7-2.2 without the size of the sun (Newton: 1 deg 45')",
                bow(700.0, 1)? - bow(400.0, 1)?,
                1.9,
                0.3,
            ),
            measured(
                "radius of the second bow in yellow light (degrees)",
                R,
                "51 (textbooks)",
                bow(580.0, 2)?,
                51.0,
                0.6,
            ),
            invariant(
                "light between the two bows over that inside the first (1)",
                R,
                "Alexander's dark band: no ray leaves the drop there",
                near(46.5) / near(38.0),
                0.0,
                1e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "optmat.thin_film",
            title: "干渉と薄膜干渉（せっけん膜）",
            terms: &["PH-08-031", "PH-08-052"],
            params: &["optmat.existing_s08_b.film_thickness"],
            run: film,
        },
        Lab {
            id: "optmat.diffraction",
            title: "回折と回折限界（二重星）",
            terms: &["PH-08-032", "PH-08-050"],
            params: &["optmat.existing_s08_b.aperture"],
            run: diffraction,
        },
        Lab {
            id: "optmat.polarised_light",
            title: "偏光、円偏光、楕円偏光",
            terms: &["PH-08-033", "PH-08-036", "PH-08-037"],
            params: &["optmat.existing_s08_b.retarder"],
            run: polarised,
        },
        Lab {
            id: "optmat.lens",
            title: "分散、焦点、色収差、球面収差",
            terms: &["PH-08-038", "PH-08-041", "PH-08-042", "PH-08-047"],
            params: &["optmat.existing_s08_b.lens_height"],
            run: lenses,
        },
        Lab {
            id: "optmat.depth_of_field",
            title: "被写界深度とボケ",
            terms: &["PH-08-048", "PH-08-049"],
            params: &["optmat.existing_s08_b.f_number"],
            run: focusing,
        },
        Lab {
            id: "optmat.caustic",
            title: "コースティクス（カップの中の光）",
            terms: &["PH-08-051"],
            params: &["optmat.existing_s08_b.cup_light"],
            run: cup,
        },
        Lab {
            id: "optmat.rainbow",
            title: "光学的厚さと虹",
            terms: &["PH-08-029", "PH-08-053"],
            params: &[
                "optmat.existing_s08_b.sun_height",
                "optmat.existing_s08_b.cloud_depth",
            ],
            run: sky,
        },
    ]
}
