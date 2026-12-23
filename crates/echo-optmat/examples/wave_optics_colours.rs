//! Colour samples of the wave-optics effects of T-0239, written to
//! `target/wave_optics/colours.png` (not committed).
//!
//! Panels (2 × 2, each 600 × 400 px):
//! - (a) top left: first-order diffraction of a CD-like grating (pitch 1.6 µm), sun at 60°,
//!   the colour of each viewing angle is the wavelength `λ = d (sin θ_v + sin θ_i)`.
//! - (b) top right: angle-dependent reflection of two multilayers, incidence 0–80° (columns).
//!   Upper half: TiO2/SiO2-like quarter-wave stack at 550 nm. Lower half: Morpho-like
//!   stack at 480 nm. All indices and thicknesses below are **unverified** placeholders and
//!   are given as arguments of the example, not as sourced material data.
//! - (c) bottom left: Newton's rings, white light, R = 0.5 m, a 3 mm field.
//! - (d) bottom right: fully developed speckle, red line at 650 nm.
//!
//! Illumination: the NNLSSI1 quiet-Sun visible table embedded in `echo-optmat`
//! (`SolarSpectrumTable::nnlssi1_quiet_sun_visible`), with the CIE 1931 2° observer from
//! `echo-core`. XYZ → linear sRGB uses the inverse of the sRGB matrix of
//! `echo-validate/src/photo.rs` (`SRGB_TO_XYZ`, IEC 61966-2-1, D65) with no chromatic
//! adaptation, followed by the sRGB transfer function. This is the same procedure as
//! `echo-cli` `dome`. The only display adjustment is one brightness factor per panel.
//!
//! Terms: PH-08-032, PH-08-077, PH-08-091, PH-08-092, PH-08-103, PH-08-105

use std::fs;
use std::path::Path;

use echo_core::math::complex::Complex64;
use echo_core::rng::Rng;
use echo_core::spectral::cie::cie1931_2deg;
use echo_core::units::Length;
use echo_optmat::emission::measured_sun::SolarSpectrumTable;
use echo_optmat::thinfilm::Polarization;
use echo_optmat::wave_optics::multilayer::{Film, Stack, respond};
use echo_optmat::wave_optics::newton::{gap_thickness, two_beam_intensity};
use echo_optmat::wave_optics::speckle::speckle_intensity;

const PANEL_W: usize = 600;
const PANEL_H: usize = 400;

/// SRGB_TO_XYZ of `echo-validate/src/photo.rs` (IEC 61966-2-1, D65), copied so this example
/// does not depend on `echo-validate`.
const SRGB_TO_XYZ: [[f64; 3]; 3] = [
    [0.4124, 0.3576, 0.1805],
    [0.2126, 0.7152, 0.0722],
    [0.0193, 0.1192, 0.9505],
];

/// Wavelength grid for the colour integrals: 380–780 nm in 5 nm steps.
fn grid_nm() -> Vec<f64> {
    (0..=80).map(|k| 380.0 + 5.0 * k as f64).collect()
}

const STEP_NM: f64 = 5.0;

/// Solar spectral irradiance, piecewise constant on the table bins.
struct Sun {
    edges: Vec<f64>,
    values: Vec<f64>,
}

impl Sun {
    fn load() -> Self {
        let table = SolarSpectrumTable::nnlssi1_quiet_sun_visible().expect("embedded solar table");
        let values = table.irradiance().iter().map(|q| q.value()).collect();
        Self {
            edges: table.edges_nm().to_vec(),
            values,
        }
    }

    /// Irradiance at `nm` (0 outside the table).
    fn at(&self, nm: f64) -> f64 {
        for i in 0..self.values.len() {
            if nm >= self.edges[i] && nm < self.edges[i + 1] {
                return self.values[i];
            }
        }
        0.0
    }
}

/// Inverse of a 3 × 3 matrix by cofactors.
fn invert3(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    // Adjugate (transposed cofactor matrix) divided by the determinant.
    let adj = [
        [
            m[1][1] * m[2][2] - m[1][2] * m[2][1],
            m[0][2] * m[2][1] - m[0][1] * m[2][2],
            m[0][1] * m[1][2] - m[0][2] * m[1][1],
        ],
        [
            m[1][2] * m[2][0] - m[1][0] * m[2][2],
            m[0][0] * m[2][2] - m[0][2] * m[2][0],
            m[0][2] * m[1][0] - m[0][0] * m[1][2],
        ],
        [
            m[1][0] * m[2][1] - m[1][1] * m[2][0],
            m[0][1] * m[2][0] - m[0][0] * m[2][1],
            m[0][0] * m[1][1] - m[0][1] * m[1][0],
        ],
    ];
    let out = adj.map(|row| row.map(|v| v / det));
    // Check M · M⁻¹ = I before use.
    for (i, m_row) in m.iter().enumerate() {
        for j in 0..3 {
            let s: f64 = m_row.iter().zip(&out).map(|(a, row)| a * row[j]).sum();
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!(
                (s - expected).abs() < 1e-12,
                "inverse check failed at ({i},{j}): {s}"
            );
        }
    }
    out
}

/// Colour-matching context: the sun's white reference and the XYZ → sRGB matrix.
struct Colour {
    sun: Sun,
    cmf_nm: Vec<[f64; 3]>,
    grid: Vec<f64>,
    xyz_to_rgb: [[f64; 3]; 3],
    white_y: f64,
}

impl Colour {
    fn new() -> Self {
        let sun = Sun::load();
        let cmf = cie1931_2deg();
        let grid = grid_nm();
        let cmf_nm: Vec<[f64; 3]> = grid
            .iter()
            .map(|&nm| cmf.eval(Length::new(nm * 1e-9)))
            .collect();
        let white_y: f64 = grid
            .iter()
            .zip(&cmf_nm)
            .map(|(&nm, c)| sun.at(nm) * c[1] * STEP_NM)
            .sum();
        Self {
            sun,
            cmf_nm,
            grid,
            xyz_to_rgb: invert3(SRGB_TO_XYZ),
            white_y,
        }
    }

    /// Accumulates `XYZ = Σ w(λ) x̄(λ) Δλ` over the grid for a spectral weight `w`.
    fn xyz(&self, weight: impl Fn(f64) -> f64) -> [f64; 3] {
        let mut xyz = [0.0; 3];
        for (&nm, c) in self.grid.iter().zip(&self.cmf_nm) {
            let w = weight(nm) * STEP_NM;
            for j in 0..3 {
                xyz[j] += w * c[j];
            }
        }
        xyz
    }

    /// Linear sRGB of XYZ, divided by the sun's white luminance (brightness only).
    fn linear_rgb(&self, xyz: [f64; 3]) -> [f64; 3] {
        let m = self.xyz_to_rgb;
        let mut rgb = [0.0; 3];
        for (i, out) in rgb.iter_mut().enumerate() {
            *out = (m[i][0] * xyz[0] + m[i][1] * xyz[1] + m[i][2] * xyz[2]) / self.white_y;
        }
        rgb
    }
}

fn srgb_encode(v: f64) -> f64 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// Scales a panel by one factor so that its brightest channel reaches 1 (brightness only).
fn normalize_panel(panel: &mut [[f64; 3]]) {
    let max = panel
        .iter()
        .flat_map(|p| p.iter().copied())
        .fold(0.0f64, f64::max);
    if max > 0.0 {
        for p in panel.iter_mut() {
            for c in p.iter_mut() {
                *c /= max;
            }
        }
    }
}

/// Panel (a): first-order colours of a CD-like grating lit by the sun at 60°.
fn panel_grating(col: &Colour) -> Vec<[f64; 3]> {
    let pitch = 1.6e-6;
    let sun_theta = 60f64.to_radians();
    let mut out = vec![[0.0; 3]; PANEL_W * PANEL_H];
    for y in 0..PANEL_H {
        for x in 0..PANEL_W {
            // Viewing angles from −50° to −10°, left to right.
            let theta_v = (-50.0 + 40.0 * x as f64 / (PANEL_W - 1) as f64).to_radians();
            // First-order grating equation with the sun at θ_i: sin θ_v + sin θ_i = λ / d.
            let nm = pitch * (theta_v.sin() + sun_theta.sin()) * 1e9;
            let rgb = if (380.0..=780.0).contains(&nm) {
                // One spectral line at λ, weighted by the sun at λ (one 5 nm bin of the grid).
                let c = col.cmf_nm[((nm - 380.0) / STEP_NM).round() as usize];
                let w = col.sun.at(nm);
                let line = [c[0] * w * STEP_NM, c[1] * w * STEP_NM, c[2] * w * STEP_NM];
                col.linear_rgb(line)
            } else {
                [0.0; 3]
            };
            out[y * PANEL_W + x] = rgb;
        }
    }
    // Brightness only: the single-line colours are dim against the white reference.
    normalize_panel(&mut out);
    out
}

/// Stack of `pairs` quarter-wave pairs at `design_nm` (indices given as arguments).
fn quarter_wave_stack(n_high: f64, n_low: f64, pairs: usize, design_nm: f64) -> Stack {
    let d_high = design_nm * 1e-9 / (4.0 * n_high);
    let d_low = design_nm * 1e-9 / (4.0 * n_low);
    let mut films = Vec::new();
    for _ in 0..pairs {
        films.push(Film {
            index: Complex64::real(n_high),
            thickness: Length::new(d_high),
        });
        films.push(Film {
            index: Complex64::real(n_low),
            thickness: Length::new(d_low),
        });
    }
    Stack {
        incident: Complex64::real(1.0),
        films,
        substrate: Complex64::real(1.52),
    }
}

/// Panel (b): unpolarized reflection colour against the incidence angle (0–80°).
fn panel_multilayer(col: &Colour) -> Vec<[f64; 3]> {
    let tio2_like = quarter_wave_stack(2.35, 1.46, 8, 550.0);
    let morpho_like = quarter_wave_stack(1.80, 1.40, 10, 480.0);
    let mut out = vec![[0.0; 3]; PANEL_W * PANEL_H];
    for x in 0..PANEL_W {
        let theta = (80.0 * x as f64 / (PANEL_W - 1) as f64).to_radians();
        for (half, stack) in [(0usize, &tio2_like), (1usize, &morpho_like)] {
            // Reflectance R(λ) at this angle, unpolarized (mean of s and p).
            let reflect: Vec<f64> = col
                .grid
                .iter()
                .map(|&nm| {
                    let lambda = Length::new(nm * 1e-9);
                    let s = respond(stack, theta, lambda, Polarization::S)
                        .unwrap()
                        .reflectance;
                    let p = respond(stack, theta, lambda, Polarization::P)
                        .unwrap()
                        .reflectance;
                    0.5 * (s + p)
                })
                .collect();
            let xyz = col.xyz(|nm| {
                let i = ((nm - 380.0) / STEP_NM).round() as usize;
                col.sun.at(nm) * reflect[i]
            });
            let rgb = col.linear_rgb(xyz);
            for y in (half * PANEL_H / 2)..((half + 1) * PANEL_H / 2) {
                out[y * PANEL_W + x] = rgb;
            }
        }
    }
    out
}

/// Panel (c): Newton's rings, white light, R = 0.5 m, field of 3 mm radius.
fn panel_newton(col: &Colour) -> Vec<[f64; 3]> {
    let radius_m = Length::new(0.5);
    let field_m = 3.0e-3;
    let mut out = vec![[0.0; 3]; PANEL_W * PANEL_H];
    for y in 0..PANEL_H {
        for x in 0..PANEL_W {
            let dx = (x as f64 + 0.5 - PANEL_W as f64 / 2.0) / PANEL_W as f64 * 2.0 * field_m;
            let dy = (y as f64 + 0.5 - PANEL_H as f64 / 2.0) / PANEL_W as f64 * 2.0 * field_m;
            let r = (dx * dx + dy * dy).sqrt();
            let d = gap_thickness(radius_m, Length::new(r)).unwrap();
            let xyz = col.xyz(|nm| {
                let lambda = Length::new(nm * 1e-9);
                col.sun.at(nm) * two_beam_intensity(d, lambda).unwrap()
            });
            out[y * PANEL_W + x] = col.linear_rgb(xyz);
        }
    }
    normalize_panel(&mut out);
    out
}

/// Panel (d): fully developed speckle, monochrome red at 650 nm.
fn panel_speckle(col: &Colour) -> Vec<[f64; 3]> {
    let rng = Rng::new(20261223, 9);
    let line = col.xyz(|nm| {
        if (nm - 650.0).abs() < 2.5 {
            col.sun.at(nm)
        } else {
            0.0
        }
    });
    let mut red = col.linear_rgb(line);
    // Brightness only: the hue of the 650 nm line scaled to its brightest channel.
    let red_max = red.iter().copied().fold(0.0f64, f64::max);
    for c in red.iter_mut() {
        *c /= red_max;
    }
    let intensity: Vec<f64> = (0..PANEL_W * PANEL_H)
        .map(|idx| speckle_intensity(&rng, idx as u32, 0, 60).unwrap())
        .collect();
    // Brightness only: the mean intensity maps to half of the red line's brightness.
    // Normalizing by the maximum would leave the pattern almost black.
    let mean = intensity.iter().sum::<f64>() / intensity.len() as f64;
    intensity
        .iter()
        .map(|&i| {
            let s = 0.5 * i / mean;
            [red[0] * s, red[1] * s, red[2] * s]
        })
        .collect()
}

/// CRC-32 (ISO 3309, as used by PNG).
fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &x in data {
        a = (a + u32::from(x)) % 65_521;
        b = (b + a) % 65_521;
    }
    (b << 16) | a
}

fn png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], body: &[u8]) {
    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    let mut crc_input = kind.to_vec();
    crc_input.extend_from_slice(body);
    out.extend_from_slice(&crc_input);
    out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
}

/// Encodes an 8-bit RGB image as PNG with stored (uncompressed) deflate blocks.
fn encode_png(width: usize, height: usize, rgb: &[u8]) -> Vec<u8> {
    let mut raw = Vec::with_capacity((width * 3 + 1) * height);
    for row in rgb.chunks(width * 3) {
        raw.push(0); // filter type 0
        raw.extend_from_slice(row);
    }
    let mut z = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = raw.chunks(65_535).collect();
    for (i, block) in blocks.iter().enumerate() {
        let last = u8::from(i + 1 == blocks.len());
        let len = block.len() as u16;
        z.push(last);
        z.extend_from_slice(&len.to_le_bytes());
        z.extend_from_slice(&(!len).to_le_bytes());
        z.extend_from_slice(block);
    }
    z.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut png = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&(width as u32).to_be_bytes());
    ihdr.extend_from_slice(&(height as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8 bit, RGB, no interlace
    png_chunk(&mut png, b"IHDR", &ihdr);
    png_chunk(&mut png, b"IDAT", &z);
    png_chunk(&mut png, b"IEND", &[]);
    png
}

fn main() {
    let col = Colour::new();
    println!(
        "sun white luminance (sum over 5 nm grid): {:e}",
        col.white_y
    );
    let panels = [
        ("a grating", panel_grating(&col)),
        ("b multilayer", panel_multilayer(&col)),
        ("c newton", panel_newton(&col)),
        ("d speckle", panel_speckle(&col)),
    ];
    let width = 2 * PANEL_W;
    let height = 2 * PANEL_H;
    let mut rgb = vec![0u8; width * height * 3];
    for (k, (name, panel)) in panels.iter().enumerate() {
        println!("panel {name}: {} pixels", panel.len());
        let (ox, oy) = ((k % 2) * PANEL_W, (k / 2) * PANEL_H);
        for y in 0..PANEL_H {
            for x in 0..PANEL_W {
                let p = panel[y * PANEL_W + x];
                let base = ((oy + y) * width + ox + x) * 3;
                for c in 0..3 {
                    rgb[base + c] = (srgb_encode(p[c]) * 255.0).round() as u8;
                }
            }
        }
    }
    let dir = Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../target/wave_optics"
    ));
    fs::create_dir_all(dir).expect("create target/wave_optics");
    let path = dir.join("colours.png");
    fs::write(&path, encode_png(width, height, &rgb)).expect("write colours.png");
    println!("wrote {}", path.display());
}
