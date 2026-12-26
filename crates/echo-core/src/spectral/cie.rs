//! CIE 1931 2° standard colorimetric observer (colour-matching functions).
//!
//! The table is embedded from `data/color/cie/CIE_xyz_1931_2deg.csv`, the
//! official CIE dataset (DOI 10.25039/CIE.DS.xvudnb9b, CIE 018:2019 Table 6),
//! and parsed once on first use. Provenance and licence: `data/color/cie/README.md`.
//!
//! Terms: PH-16-013

use std::sync::OnceLock;

use crate::units::Length;

const CSV: &str = include_str!("../../../../data/color/cie/CIE_xyz_1931_2deg.csv");

/// Colour-matching functions tabulated on a uniform wavelength grid.
///
/// Terms: PH-16-013
#[derive(Debug, Clone, PartialEq)]
pub struct Cmf {
    nm: Vec<f64>,
    xyz: Vec<[f64; 3]>,
    first_nm: f64,
    last_nm: f64,
    uniform_inv_step: Option<f64>,
}

impl Cmf {
    /// Wavelengths of the table rows in nanometres, ascending.
    pub fn wavelengths_nm(&self) -> &[f64] {
        &self.nm
    }

    /// Tabulated `[x̄, ȳ, z̄]` for each row of [`Cmf::wavelengths_nm`].
    pub fn rows(&self) -> impl Iterator<Item = (f64, [f64; 3])> + '_ {
        self.nm.iter().copied().zip(self.xyz.iter().copied())
    }

    /// Linearly interpolated `[x̄, ȳ, z̄]` at `lambda`; zero outside the table.
    ///
    /// Terms: PH-16-013
    #[inline]
    pub fn eval(&self, lambda: Length) -> [f64; 3] {
        self.eval_nm(lambda.value() * 1e9)
    }

    #[inline]
    pub(crate) fn eval_nm(&self, nm: f64) -> [f64; 3] {
        if nm < self.first_nm - RANGE_EPS_NM || nm > self.last_nm + RANGE_EPS_NM {
            return [0.0; 3];
        }
        let n = self.nm.len();
        let i = if let Some(inv_step) = self.uniform_inv_step {
            let hint = ((nm - self.first_nm) * inv_step).floor() as isize + 1;
            if hint > 0 && (hint as usize) < n {
                let h = hint as usize;
                if self.nm[h - 1] <= nm && nm < self.nm[h] {
                    h
                } else {
                    self.nm.partition_point(|&p| p <= nm)
                }
            } else {
                self.nm.partition_point(|&p| p <= nm)
            }
        } else {
            self.nm.partition_point(|&p| p <= nm)
        };
        if i == 0 {
            return self.xyz[0];
        }
        if i == n {
            return self.xyz[n - 1];
        }
        let (x0, x1) = (self.nm[i - 1], self.nm[i]);
        let t = (nm - x0) / (x1 - x0);
        let (a, b) = (self.xyz[i - 1], self.xyz[i]);
        [
            a[0] + t * (b[0] - a[0]),
            a[1] + t * (b[1] - a[1]),
            a[2] + t * (b[2] - a[2]),
        ]
    }
}

/// Tolerance (nm) for the range check, absorbing `Length` round-off.
const RANGE_EPS_NM: f64 = 1e-9;

fn parse(csv: &str) -> Cmf {
    let mut nm = Vec::new();
    let mut xyz = Vec::new();
    for line in csv.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let mut cols = line.split(',').map(|c| {
            c.trim()
                .parse::<f64>()
                .expect("embedded CIE table: malformed number")
        });
        let lambda = cols.next().expect("embedded CIE table: missing wavelength");
        let x = cols.next().expect("embedded CIE table: missing x̄");
        let y = cols.next().expect("embedded CIE table: missing ȳ");
        let z = cols.next().expect("embedded CIE table: missing z̄");
        assert!(cols.next().is_none(), "embedded CIE table: extra column");
        nm.push(lambda);
        xyz.push([x, y, z]);
    }
    assert!(!nm.is_empty(), "embedded CIE table is empty");
    let first_nm = nm[0];
    let last_nm = nm[nm.len() - 1];
    let uniform_inv_step = if nm.len() > 2 {
        let step = nm[1] - nm[0];
        let uniform = step > 0.0
            && nm
                .windows(2)
                .all(|w| ((w[1] - w[0]) - step).abs() <= 1e-12 * step.abs());
        uniform.then_some(1.0 / step)
    } else {
        None
    };
    Cmf {
        nm,
        xyz,
        first_nm,
        last_nm,
        uniform_inv_step,
    }
}

/// CIE 1931 2° standard observer colour-matching functions, 360–830 nm at 1 nm.
///
/// Parsed from the embedded CSV on first call and cached.
///
/// Terms: PH-16-013
#[inline]
pub fn cie1931_2deg() -> &'static Cmf {
    static CMF: OnceLock<Cmf> = OnceLock::new();
    CMF.get_or_init(|| parse(CSV))
}
