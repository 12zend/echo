//! Labs of T-0357: the errors of a simple lens, by real rays, and the glow of a discharge.

use core::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::Length;
use echo_lab::color::xyz_of;
use echo_lab::quick::{
    analytic, at_pixels, converged, curve, integrate, invariant, log_slope, luminance, measured,
    path_curve, root, solve, sunlit,
};
use echo_lab::{Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::lens::{Lens, Medium, Ray, Surface, TraceOutcome};

/// Focal length of all lenses here (m) and refractive index of the glass.
const F: f64 = 0.1;
const N: f64 = 1.5168;

/// A single lens of bending `q`, with the position of its paraxial focus.
struct Singlet {
    lens: Lens,
    n: f64,
    focus: f64,
}

impl Singlet {
    fn new(q: f64, thickness: f64, n: f64) -> Result<Self, LabError> {
        let radius = |c: f64| {
            if c.abs() < 1e-9 {
                0.0
            } else {
                2.0 * F * (n - 1.0) / c
            }
        };
        // The index is handed to the tracer directly, so the medium entry is not used.
        let face = |radius: f64, thickness: f64| Surface {
            radius: Length::new(radius),
            thickness: Length::new(thickness),
            medium_after: Medium::Air,
            semi_aperture: Length::new(0.035),
        };
        let lens = Lens::from_parts(
            "singlet",
            vec![face(radius(q + 1.0), thickness), face(radius(q - 1.0), 0.0)],
            0,
        )
        .map_err(lab_err)?;
        let mut s = Self {
            lens,
            n,
            focus: 0.0,
        };
        let ray = s
            .trace(0.0, 1e-6, 0.0, 0.0)
            .ok_or_else(|| lab_err("no axial ray"))?;
        s.focus = ray.0[2] - ray.0[1] * ray.1[2] / ray.1[1];
        Ok(s)
    }

    /// Ray of a point at infinity, `angle` off the axis, through (x, y) of a stop `ahead` of the
    /// lens. Returns origin and direction behind the lens.
    fn trace(&self, x: f64, y: f64, angle: f64, ahead: f64) -> Option<([f64; 3], [f64; 3])> {
        let d = [0.0, angle.sin(), angle.cos()];
        let back = 0.02;
        let start = [x, y - back * d[1], -ahead - back * d[2]];
        let ray = Ray {
            origin: start.map(Length::new),
            direction: d,
        };
        match self.lens.trace(&ray, &[1.0, self.n, 1.0]) {
            TraceOutcome::Transmitted(r) => Some((r.origin.map(|v| v.value()), r.direction)),
            _ => None,
        }
    }

    /// Where the ray meets the plane at `z`; not a number when it is lost.
    fn hit(&self, x: f64, y: f64, angle: f64, ahead: f64, z: f64) -> [f64; 2] {
        self.trace(x, y, angle, ahead)
            .map_or([f64::NAN; 2], |(o, d)| {
                let t = (z - o[2]) / d[2];
                [o[0] + t * d[0], o[1] + t * d[1]]
            })
    }

    /// Positions of the tangential and the sagittal focus of a narrow bundle.
    fn foci(&self, angle: f64) -> (f64, f64) {
        let e = 1e-5;
        let (z0, z1) = (self.focus - 0.01, self.focus);
        let zero = |f: &dyn Fn(f64) -> f64| z0 - f(z0) * (z1 - z0) / (f(z1) - f(z0));
        let tangential =
            |z: f64| self.hit(0.0, e, angle, 0.0, z)[1] - self.hit(0.0, -e, angle, 0.0, z)[1];
        let sagittal =
            |z: f64| self.hit(e, 0.0, angle, 0.0, z)[0] - self.hit(-e, 0.0, angle, 0.0, z)[0];
        (zero(&tangential), zero(&sagittal))
    }

    /// Tangential and sagittal coma for the pupil radius `a` (m).
    fn coma(&self, a: f64, angle: f64) -> (f64, f64) {
        let y = |px: f64, py: f64| self.hit(px, py, angle, 0.0, self.focus)[1];
        let centre = y(0.0, 0.0);
        (0.5 * (y(0.0, a) + y(0.0, -a)) - centre, y(a, 0.0) - centre)
    }

    /// Share by which the chief ray misses the height f tan(angle).
    fn distortion(&self, angle: f64, ahead: f64) -> f64 {
        let scale = self.hit(0.0, 0.0, 1e-4, ahead, self.focus)[1] / 1e-4_f64.tan();
        self.hit(0.0, 0.0, angle, ahead, self.focus)[1] / (scale * angle.tan()) - 1.0
    }
}

fn spots(p: &ParamSet) -> Result<LabOutput, LabError> {
    const C: &[&str] = &["PH-08-043"];
    const A: &[&str] = &["PH-08-044"];
    const K: &[&str] = &["PH-08-045"];
    let a = p.si_value("observer.aberrations.pupil_radius")?;
    let angle = p.si_value("observer.aberrations.field_angle")?;
    let q = p.si_value("observer.aberrations.shape_factor")?;
    let lens = Singlet::new(q, 4e-3, N)?;
    let (zt, zs) = lens.foci(angle);
    // Star images on three planes: tangential focus, half-way, sagittal focus.
    let size = 128_usize;
    let half = 3.0e-4;
    let rng = Rng::new(8_043, 0);
    let mut count = vec![0.0_f64; 3 * size * size];
    for (k, z) in [zt, 0.5 * (zt + zs), zs].into_iter().enumerate() {
        let centre = lens.hit(0.0, 0.0, angle, 0.0, z)[1];
        for i in 0..60_000 {
            let r = a * rng.uniform_f64(i, 0, 0).sqrt();
            let t = 2.0 * PI * rng.uniform_f64(i, 0, 1);
            let h = lens.hit(r * t.cos(), r * t.sin(), angle, 0.0, z);
            let bin = |v: f64| {
                let b = (v / half + 1.0) * 0.5 * size as f64;
                (b >= 0.0 && b < size as f64).then_some(b as usize)
            };
            if let (Some(x), Some(y)) = (bin(h[0]), bin(h[1] - centre)) {
                count[(size - 1 - y) * 3 * size + k * size + x] += 1.0;
            }
        }
    }
    let shown: Vec<f64> = count.iter().map(|c| (1.0 + c).log10()).collect();
    // A thin lens with the stop at the lens has simple third-order values.
    let thin = Singlet::new(0.0, 1e-7, 1.5)?;
    let (ct, cs) = Singlet::new(0.0, 1e-4, 1.5)?.coma(2e-3, 0.02);
    let none = root(0.0, 1.6, |q| {
        Singlet::new(q, 1e-4, 1.5).map_or(f64::NAN, |l| l.coma(2e-3, 0.02).1)
    })?;
    let t = 0.2_f64;
    let inner = (t.sin() / 1.5).asin();
    let power = (1.5 * inner.cos() - t.cos()) / 0.5 / F;
    let (tt, ts) = thin.foci(t);
    let (nt, ns) = thin.foci(0.02);
    let sag = |z: f64| (z - thin.focus) / ((0.02 * F).powi(2) / (2.0 * F));
    Ok(LabOutput {
        images: vec![LabImage::false_color(
            "star_off_axis",
            "画角の端の星の像（対数の光線数、0–2.5、一枚は 0.6 mm 四方）。左から接線方向の焦点、中間、放射方向の焦点",
            3 * size,
            size,
            &shown,
            (0.0, 2.5),
        )?],
        series: vec![
            curve(
                "coma",
                "field angle (rad)",
                "length of the coma (m)",
                (0.0, 0.3, 30),
                |t| lens.coma(a, t).0.abs(),
            ),
            curve(
                "tangential_focus",
                "field angle (rad)",
                "focus before the plane (m)",
                (0.0, 0.3, 30),
                |t| lens.focus - lens.foci(t).0,
            ),
            curve(
                "sagittal_focus",
                "field angle (rad)",
                "focus before the plane (m)",
                (0.0, 0.3, 30),
                |t| lens.focus - lens.foci(t).1,
            ),
            curve(
                "blur",
                "pupil radius (m)",
                "width of the line at the sagittal focus (m)",
                (0.1 * a, a, 20),
                |a| {
                    2.0 * lens.hit(0.0, a, angle, 0.0, zs)[1].abs()
                        - 2.0 * lens.hit(0.0, 0.0, angle, 0.0, zs)[1].abs()
                },
            ),
        ],
        checks: vec![
            converged(
                "tangential over sagittal coma (1)",
                C,
                "3 in third order (Seidel)",
                ct / cs,
                3.0,
                0.02,
            ),
            converged(
                "bending without coma for n = 1.5 (1)",
                C,
                "q = (2 n^2 - n - 1) / (n + 1) = 0.8 for a distant object",
                none,
                0.8,
                5e-3,
            ),
            converged(
                "sagittal focus of a tilted bundle (m)",
                A,
                "Coddington: power (n cos t' - cos t) / ((n - 1) f)",
                ts,
                t.cos() / power,
                1e-5,
            ),
            converged(
                "tangential focus of a tilted bundle (m)",
                A,
                "Coddington: the sagittal power over cos^2 t",
                tt,
                t.cos().powi(3) / power,
                1e-5,
            ),
            converged(
                "curvature of the image freed from astigmatism, in 1/f (1)",
                K,
                "Petzval sum 1 / n",
                -0.5 * (3.0 * sag(ns) - sag(nt)),
                1.0 / 1.5,
                0.01,
            ),
        ],
        ..LabOutput::default()
    })
}

fn distortion(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-08-046"];
    let ahead = p.si_value("observer.aberrations.stop_distance")?;
    let lens = Singlet::new(0.0, 4e-3, N)?;
    // Image height over the angle; the picture is computed backwards through this table.
    let top = 0.42;
    let table: Vec<(f64, f64)> = (0..=100)
        .map(|i| {
            let t = top * f64::from(i) / 100.0;
            (lens.hit(0.0, 0.0, t, ahead, lens.focus)[1], t.tan())
        })
        .filter(|v| v.0.is_finite())
        .collect();
    let scene = |r: f64| -> f64 {
        let k = table.partition_point(|v| v.0 < r).clamp(1, table.len() - 1);
        let (a, b) = (table[k - 1], table[k]);
        a.1 + (r - a.0) / (b.0 - a.0) * (b.1 - a.1)
    };
    // Tiled wall: 0.06 of the distance per tile, dark joints.
    let half = 0.03;
    let wall = |x: f64, y: f64| {
        let (u, v) = ((2.0 * x - 1.0) * half, (2.0 * y - 1.0) * half);
        let r = f64::hypot(u, v).max(1e-9);
        let s = scene(r) / r;
        let joint = |w: f64| ((w * s / 0.06 + 0.5).rem_euclid(1.0) - 0.5).abs() > 0.45;
        usize::from(joint(u) || joint(v))
    };
    let picture = sunlit(
        "tiled_wall",
        "単レンズで写したまっすぐなタイルの壁。絞りがレンズの手前にあると樽の形に曲がる",
        (256, 256),
        2,
        wall,
        |m, _| if m == 0 { 0.75 } else { 0.12 },
    )?;
    let tiles = wall(0.5, 0.5);
    let bright = luminance(picture.pixels[128 * 256 + 128]);
    let thin = Singlet::new(0.0, 1e-7, 1.5)?;
    Ok(LabOutput {
        images: vec![picture],
        series: vec![curve(
            "distortion",
            "field angle (rad)",
            "distortion (%)",
            (0.02, 0.4, 38),
            |t| 100.0 * lens.distortion(t, ahead),
        )],
        checks: vec![
            invariant(
                "distortion of a thin lens with the stop at the lens (1)",
                T,
                "the ray through the middle is not bent",
                thin.distortion(0.3, 0.0),
                0.0,
                1e-5,
            ),
            converged(
                "distortion for the stop in front plus behind (1)",
                T,
                "third order: opposite signs, barrel and pincushion",
                thin.distortion(0.05, 1e-3) / thin.distortion(0.05, -1e-3),
                -1.0,
                0.08,
            ),
            converged(
                "power of the field angle in the distortion (1)",
                T,
                "the error of the height grows with the third power, its share with the second",
                log_slope(&[
                    (0.02, -lens.distortion(0.02, 0.02)),
                    (0.06, -lens.distortion(0.06, 0.02)),
                ]),
                2.0,
                0.05,
            ),
            converged(
                "luminance of the tile in the middle (1)",
                T,
                "read back from the picture: white-balanced reflectance",
                bright,
                if tiles == 0 { 0.75 } else { 0.12 },
                0.01,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Strong neon lines: air wavelength (nm) and relative strength (after NIST, unverified).
const NEON: [(f64, f64); 16] = [
    (585.25, 1.0),
    (594.48, 0.5),
    (607.43, 0.6),
    (609.62, 0.7),
    (614.31, 0.9),
    (621.73, 0.4),
    (626.65, 0.6),
    (633.44, 0.7),
    (638.30, 0.8),
    (640.22, 1.6),
    (650.65, 1.0),
    (659.90, 0.6),
    (667.83, 0.7),
    (692.95, 0.6),
    (703.24, 1.2),
    (724.52, 0.4),
];

/// Bessel function J0 from its integral.
fn j0(x: f64) -> f64 {
    integrate(0.0, PI, 200, |t| (x * t.sin()).cos()) / PI
}

fn glow(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T: &[&str] = &["PH-08-056"];
    let current = p.si_value("observer.aberrations.tube_current")?;
    let mains = p.si_value("observer.aberrations.mains_frequency")?;
    // Two levels: electrons excite, the atoms decay at 5e7 per second or are de-excited.
    let (decay, excite, quench) = (5.0e7, 1.0e3, 2.0e4);
    let level = |j: f64| excite * j / (decay + (excite + quench) * j);
    let rise = solve([0.0], 1e-9, 400, move |_, y| {
        [excite * current * (1.0 - y[0]) - (decay + quench * current) * y[0]]
    });
    // Light over the mains cycle follows the size of the current.
    let wave = |t: f64| level(current * (2.0 * PI * mains * t).sin().abs()) * decay;
    let cycle = 1.0 / mains;
    let part = |k: f64| {
        let c = integrate(0.0, cycle, 4000, |t| {
            wave(t) * (2.0 * PI * k * mains * t).cos()
        });
        let s = integrate(0.0, cycle, 4000, |t| {
            wave(t) * (2.0 * PI * k * mains * t).sin()
        });
        2.0 * f64::hypot(c, s) / cycle
    };
    // Electron density of a diffusion-controlled column: J0(2.405 r / R); the eye sees chords.
    let chord = |x: f64| {
        let l = (1.0 - x * x).max(0.0).sqrt();
        2.0 * integrate(0.0, l, 40, |s| j0(2.404_826 * f64::hypot(x, s)))
    };
    let across: Vec<f64> = (0..=100).map(|i| chord(f64::from(i) / 100.0)).collect();
    let line = xyz_of(|nm| {
        NEON.iter()
            .map(|(l, s)| s * (-0.5 * ((nm - l) / 1.0).powi(2)).exp())
            .sum()
    });
    let colour = line.map(|v| v / line[1]);
    // A tube bent into a ring, in the dark. Exposure fixed for the rated current.
    let bright = level(current) / level(1.0);
    let (w, h) = (256, 256);
    let xyz: Vec<[f64; 3]> = at_pixels(w, h, |x, y| {
        let r = f64::hypot(x - 0.5, y - 0.5);
        let off = (r - 0.32).abs() / 0.045;
        let b = if off < 1.0 {
            across[(off * 100.0) as usize] / across[0]
        } else {
            0.0
        };
        colour.map(|c| c * (0.6 * b * bright + 0.002))
    });
    let picture = LabImage::from_xyz(
        "neon_ring",
        "暗闇のネオン管の輪。明るさは管の太さ方向の発光の重なり、色は発光線の和",
        w,
        h,
        &xyz,
        1.0,
    )?;
    let sum: f64 = colour.iter().sum();
    let air = |cm: f64| 1e7 / cm / 1.000_277;
    Ok(LabOutput {
        images: vec![picture],
        series: vec![
            path_curve(
                "switch_on",
                "time (s)",
                "share of excited atoms (1)",
                &rise,
                0,
            ),
            Series::new(
                "flicker",
                "time (s)",
                "light of the tube (1/s per atom)",
                (0..200)
                    .map(|i| {
                        let t = 0.04 * f64::from(i) / 200.0;
                        (t, wave(t))
                    })
                    .collect(),
            ),
        ],
        checks: vec![
            converged(
                "excited share after the start (1)",
                T,
                "steady balance of excitation and decay",
                rise[400].1[0],
                level(current),
                1e-9,
            ),
            measured(
                "wavelength of the yellow neon line (nm)",
                T,
                "585.249 nm in air; levels 152970.73 and 135888.72 per cm (NIST ASD)",
                air(152_970.733 - 135_888.717),
                585.249,
                0.01,
            ),
            measured(
                "wavelength of the strongest red neon line (nm)",
                T,
                "640.225 nm in air; levels 149657.04 and 134041.84 per cm (NIST ASD)",
                air(149_657.042 - 134_041.840),
                640.225,
                0.01,
            ),
            invariant(
                "light at the mains frequency over twice that frequency (1)",
                T,
                "both half waves light the tube: it flickers at twice the frequency",
                part(1.0) / part(2.0),
                0.0,
                1e-6,
            ),
            analytic(
                "depth of the flicker (1)",
                T,
                "Fourier series of |sin|: second harmonic over mean is 2/3",
                part(2.0) / integrate(0.0, cycle, 4000, wave) * cycle,
                2.0 / 3.0,
                2e-3,
            ),
            measured(
                "red chromaticity x of the glow (1)",
                T,
                "orange-red, x about 0.63-0.68 (unverified)",
                colour[0] / sum,
                0.65,
                0.03,
            ),
        ],
        warnings: vec!["発光線の相対強度は未照合の丸めた値".into()],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "observer.star_images",
            title: "コマ収差、非点収差、像面湾曲",
            terms: &["PH-08-043", "PH-08-044", "PH-08-045"],
            params: &[
                "observer.aberrations.pupil_radius",
                "observer.aberrations.field_angle",
                "observer.aberrations.shape_factor",
            ],
            run: spots,
        },
        Lab {
            id: "observer.distortion",
            title: "歪曲収差",
            terms: &["PH-08-046"],
            params: &["observer.aberrations.stop_distance"],
            run: distortion,
        },
        Lab {
            id: "observer.glow",
            title: "放電のグロー（ネオン管）",
            terms: &["PH-08-056"],
            params: &[
                "observer.aberrations.tube_current",
                "observer.aberrations.mains_frequency",
            ],
            run: glow,
        },
    ]
}
