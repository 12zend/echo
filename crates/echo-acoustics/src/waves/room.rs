//! Reverberation in a rectangular room: Sabine and Eyring formulas, and the
//! image-source method.
//!
//! Sabine: `T = 0.161 V / A` (SI units, `A = Σ S_i α_i`), from the diffuse-field
//! energy balance (Sabine, 1900; Kuttruff, *Room Acoustics*, 6th ed., 2016, §5 —
//! unverified: the section and edition were not checked against the book).
//! Eyring: `T = 0.161 V / (−S ln(1 − ᾱ))`, with the same balance but an exact
//! mean-free-path decay. The two agree to first order in `ᾱ` as `ᾱ → 0`.
//!
//! Image sources: a rectangular room with box `[0, Lx] × [0, Ly] × [0, Lz]` is
//! unfolded into a lattice of mirror images. Along one axis, a source at `x_s`
//! has images at `2nL + x_s` (with `2|n|` wall hits) and `2nL − x_s` (with
//! `|2n − 1|` wall hits). Each wall hit multiplies the energy by `1 − α`.
//!
//! Terms: PH-17-011, PH-17-012, PH-17-013, PH-17-014, PH-17-015

use echo_core::units::{Area, Dimensionless, Length, Time, Volume};

/// Sabine's constant 0.161 s m⁻¹ (exact to the printed digits).
///
/// Terms: PH-17-011
pub const SABINE_CONSTANT: f64 = 0.161;

/// Sabine reverberation time `T = 0.161 V / A` for the total absorption area `A`.
///
/// Terms: PH-17-011
pub fn sabine_reverberation_time(volume: Volume<f64>, absorption: Area<f64>) -> Time<f64> {
    Time::new(SABINE_CONSTANT * volume.value() / absorption.value())
}

/// Eyring reverberation time `T = 0.161 V / (−S ln(1 − ᾱ))`.
///
/// `mean_absorption` is the area-weighted mean energy absorption coefficient
/// `ᾱ`, in `[0, 1)`. For `ᾱ ≥ 1` the result is not defined, and the function
/// returns infinity.
///
/// Terms: PH-17-011, PH-17-012
pub fn eyring_reverberation_time(
    volume: Volume<f64>,
    surface: Area<f64>,
    mean_absorption: Dimensionless<f64>,
) -> Time<f64> {
    let a = mean_absorption.value();
    if a >= 1.0 {
        return Time::new(f64::INFINITY);
    }
    let denom = -surface.value() * (1.0 - a).ln();
    Time::new(SABINE_CONSTANT * volume.value() / denom)
}

/// One image source with the arrival and weight needed for the energy response.
///
/// Terms: PH-17-013, PH-17-014
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImageSource {
    /// Distance from the image to the receiver.
    pub distance: Length<f64>,
    /// Total number of wall reflections on the path.
    pub reflections: u32,
    /// Energy weight `(1 − α)^reflections`.
    pub weight: Dimensionless<f64>,
}

/// A rectangular room with a uniform energy absorption coefficient per wall.
///
/// Terms: PH-17-013
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RectRoom {
    /// Dimensions `(Lx, Ly, Lz)`.
    pub dims: [Length<f64>; 3],
    /// Energy absorption coefficient `α` of every wall, in `[0, 1)`.
    pub alpha: Dimensionless<f64>,
}

impl RectRoom {
    /// Creates a room.
    ///
    /// Terms: PH-17-013
    pub const fn new(dims: [Length<f64>; 3], alpha: Dimensionless<f64>) -> Self {
        Self { dims, alpha }
    }

    /// Volume `V = Lx Ly Lz`.
    ///
    /// Terms: PH-17-011
    pub fn volume(&self) -> Volume<f64> {
        Volume::new(self.dims.iter().map(|l| l.value()).product())
    }

    /// Total surface area `S = 2(LxLy + LyLz + LzLx)`.
    ///
    /// Terms: PH-17-011
    pub fn surface(&self) -> Area<f64> {
        let [x, y, z] = self.dims.map(|l| l.value());
        Area::new(2.0 * (x * y + y * z + z * x))
    }

    /// Image sources whose distance from the receiver is at most `max_distance`,
    /// for a source at `src` and receiver at `rcv` (both inside the room).
    ///
    /// Terms: PH-17-013, PH-17-014
    pub fn image_sources(
        &self,
        src: [Length<f64>; 3],
        rcv: [Length<f64>; 3],
        max_distance: Length<f64>,
    ) -> Vec<ImageSource> {
        let rmax = max_distance.value();
        let keep = 1.0 - self.alpha.value();
        // Per axis: (image coordinate minus receiver, reflection count).
        let axes: [Vec<(f64, u32)>; 3] = core::array::from_fn(|a| {
            let l = self.dims[a].value();
            let xs = src[a].value();
            let xr = rcv[a].value();
            let nmax = (rmax / (2.0 * l)).ceil() as i64 + 2;
            let mut v = Vec::new();
            for n in -nmax..=nmax {
                let nf = n as f64;
                let pos_plus = 2.0 * nf * l + xs;
                let pos_minus = 2.0 * nf * l - xs;
                if (pos_plus - xr).abs() <= rmax {
                    v.push((pos_plus - xr, (2 * n).unsigned_abs() as u32));
                }
                if (pos_minus - xr).abs() <= rmax {
                    v.push((pos_minus - xr, (2 * n - 1).unsigned_abs() as u32));
                }
            }
            v
        });
        let mut out = Vec::new();
        for &(dx, hx) in &axes[0] {
            for &(dy, hy) in &axes[1] {
                for &(dz, hz) in &axes[2] {
                    let r = (dx * dx + dy * dy + dz * dz).sqrt();
                    if r <= rmax {
                        let reflections = hx + hy + hz;
                        out.push(ImageSource {
                            distance: Length::new(r),
                            reflections,
                            weight: Dimensionless::new(keep.powi(reflections as i32)),
                        });
                    }
                }
            }
        }
        out
    }
}
