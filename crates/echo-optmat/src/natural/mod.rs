//! Spectral reflectance of natural surfaces: soil, sand, rock, vegetation, snow and ice.
//!
//! The table is `data/optics/surfaces/splib07a_natural_10nm.csv`, produced by
//! `data/optics/surfaces/fetch.sh` from the USGS Spectral Library Version 7 (splib07a):
//! Driscoll & Klein (2017), USGS Data Series 1035, DOI 10.3133/ds1035. Each value is a
//! box average of the native measurements within half a native step (at least 5 nm) of
//! the 10 nm node. Empty cells mean that the library has no valid data at that node.
//!
//! Values are linearly interpolated in wavelength. Queries outside the table, or with an
//! empty node on either side, are errors. Chromaticity is computed under an equal-energy
//! illuminant (CIE illuminant E), because no D65 table is in the repository.
//!
//! Terms: PH-08-007, PH-08-089

use echo_core::spectral::cie1931_2deg;
use echo_core::units::Length;

/// The 10 nm table of the selected splib07a samples, embedded at build time.
pub const SPLIB07A_NATURAL_CSV: &str =
    include_str!("../../../../data/optics/surfaces/splib07a_natural_10nm.csv");

/// Lower end of the chromaticity integration range (nm).
pub const CHROMATICITY_MIN_NM: f64 = 380.0;
/// Upper end of the chromaticity integration range (nm).
pub const CHROMATICITY_MAX_NM: f64 = 780.0;

/// Errors from loading the surface table or evaluating it.
#[derive(Debug)]
pub enum NaturalError {
    /// A line of the CSV could not be parsed.
    Parse {
        /// One-based line number in the CSV text.
        line: usize,
        /// Human-readable description of the problem.
        message: String,
    },
    /// The table has fewer than two wavelength rows.
    TooFewRows,
    /// No sample has this identifier.
    UnknownSample(String),
    /// The wavelength lies outside the tabulated range.
    OutOfRange {
        /// Requested wavelength (nm).
        nm: f64,
    },
    /// One of the two nodes around the wavelength has no valid value.
    MissingNode {
        /// Wavelength of the empty node (nm).
        nm: f64,
    },
}

impl std::fmt::Display for NaturalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Parse { line, message } => write!(f, "surface table line {line}: {message}"),
            Self::TooFewRows => write!(f, "surface table needs at least two rows"),
            Self::UnknownSample(id) => write!(f, "unknown surface sample: {id:?}"),
            Self::OutOfRange { nm } => write!(f, "wavelength {nm} nm is outside the table"),
            Self::MissingNode { nm } => write!(f, "no valid reflectance at {nm} nm"),
        }
    }
}

impl std::error::Error for NaturalError {}

/// CIE 1931 chromaticity and relative luminance of a reflectance under illuminant E.
///
/// Terms: PH-08-007
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Chromaticity {
    /// CIE x.
    pub x: f64,
    /// CIE y.
    pub y: f64,
    /// Luminance relative to a perfect white reflector (`Σ R ȳ / Σ ȳ`), dimensionless.
    pub relative_luminance: f64,
}

/// Chromaticity under equal-energy illumination of a reflectance given as a function of
/// wavelength in nanometres, integrated over `min_nm..=max_nm` on the 1 nm CIE 1931 grid.
///
/// The first error returned by `reflectance_at_nm` is propagated.
///
/// Terms: PH-08-007
pub fn chromaticity_equal_energy<E>(
    min_nm: f64,
    max_nm: f64,
    mut reflectance_at_nm: impl FnMut(f64) -> Result<f64, E>,
) -> Result<Chromaticity, E> {
    let (mut xs, mut ys, mut zs, mut ys_white) = (0.0, 0.0, 0.0, 0.0);
    for (nm, cmf) in cie1931_2deg().rows() {
        if !(min_nm..=max_nm).contains(&nm) {
            continue;
        }
        let r = reflectance_at_nm(nm)?;
        xs += r * cmf[0];
        ys += r * cmf[1];
        zs += r * cmf[2];
        ys_white += cmf[1];
    }
    let sum = xs + ys + zs;
    Ok(Chromaticity {
        x: xs / sum,
        y: ys / sum,
        relative_luminance: ys / ys_white,
    })
}

/// Reflectance table of the natural-surface samples on a common wavelength grid.
///
/// Terms: PH-08-007, PH-08-089
#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceTable {
    wavelengths_nm: Vec<f64>,
    ids: Vec<String>,
    /// `values[sample][row]`; `None` where the library has no valid data.
    values: Vec<Vec<Option<f64>>>,
}

impl SurfaceTable {
    /// Loads the embedded table.
    ///
    /// Terms: PH-08-007
    pub fn load() -> Result<Self, NaturalError> {
        Self::from_csv(SPLIB07A_NATURAL_CSV)
    }

    /// Parses a CSV with a header `wavelength_nm,<id>,...` and one row per wavelength.
    ///
    /// Terms: PH-08-007
    pub fn from_csv(text: &str) -> Result<Self, NaturalError> {
        let mut lines = text.lines().enumerate();
        let (_, header) = lines.next().ok_or(NaturalError::TooFewRows)?;
        let mut header_cells = header.split(',');
        if header_cells.next() != Some("wavelength_nm") {
            return Err(NaturalError::Parse {
                line: 1,
                message: "first column must be wavelength_nm".into(),
            });
        }
        let ids: Vec<String> = header_cells.map(str::to_owned).collect();
        let mut wavelengths_nm = Vec::new();
        let mut values = vec![Vec::new(); ids.len()];
        for (index, line) in lines {
            let line_no = index + 1;
            let mut cells = line.split(',');
            let nm_text = cells.next().unwrap_or_default();
            let nm: f64 = nm_text.parse().map_err(|_| NaturalError::Parse {
                line: line_no,
                message: format!("bad wavelength {nm_text:?}"),
            })?;
            wavelengths_nm.push(nm);
            let mut count = 0;
            for (column, cell) in cells.enumerate() {
                if column >= ids.len() {
                    return Err(NaturalError::Parse {
                        line: line_no,
                        message: "too many columns".into(),
                    });
                }
                let value = if cell.is_empty() {
                    None
                } else {
                    let v: f64 = cell.parse().map_err(|_| NaturalError::Parse {
                        line: line_no,
                        message: format!("bad value {cell:?}"),
                    })?;
                    Some(v)
                };
                values[column].push(value);
                count += 1;
            }
            if count != ids.len() {
                return Err(NaturalError::Parse {
                    line: line_no,
                    message: format!("expected {} value columns, got {count}", ids.len()),
                });
            }
        }
        if wavelengths_nm.len() < 2 {
            return Err(NaturalError::TooFewRows);
        }
        Ok(Self {
            wavelengths_nm,
            ids,
            values,
        })
    }

    /// Sample identifiers in column order.
    pub fn ids(&self) -> &[String] {
        &self.ids
    }

    /// Wavelength nodes of the table (nm), ascending.
    pub fn wavelengths_nm(&self) -> &[f64] {
        &self.wavelengths_nm
    }

    /// Node values of one sample, in the order of [`SurfaceTable::wavelengths_nm`].
    ///
    /// Terms: PH-08-007
    pub fn node_values(&self, id: &str) -> Result<&[Option<f64>], NaturalError> {
        let column = self
            .ids
            .iter()
            .position(|s| s == id)
            .ok_or_else(|| NaturalError::UnknownSample(id.to_owned()))?;
        Ok(&self.values[column])
    }

    /// Reflectance of one sample at `lambda`, linearly interpolated between the nodes.
    ///
    /// Terms: PH-08-007
    pub fn reflectance(&self, id: &str, lambda: Length) -> Result<f64, NaturalError> {
        let nm = lambda.value() * 1.0e9;
        let column = self.node_values(id)?;
        let grid = &self.wavelengths_nm;
        let (first, last) = (grid[0], grid[grid.len() - 1]);
        if !(first..=last).contains(&nm) {
            return Err(NaturalError::OutOfRange { nm });
        }
        let upper = grid.partition_point(|&g| g < nm).clamp(1, grid.len() - 1);
        let lower = upper - 1;
        let (a, b) = match (column[lower], column[upper]) {
            (Some(a), Some(b)) => (a, b),
            (None, _) => return Err(NaturalError::MissingNode { nm: grid[lower] }),
            (_, None) => return Err(NaturalError::MissingNode { nm: grid[upper] }),
        };
        let t = (nm - grid[lower]) / (grid[upper] - grid[lower]);
        Ok(a + t * (b - a))
    }

    /// Chromaticity of one sample under equal-energy illumination over 380–780 nm.
    ///
    /// Terms: PH-08-007
    pub fn chromaticity(&self, id: &str) -> Result<Chromaticity, NaturalError> {
        self.chromaticity_in_range(id, CHROMATICITY_MIN_NM, CHROMATICITY_MAX_NM)
    }

    /// Chromaticity of one sample over `min_nm..=max_nm`; fails if a node in that range is empty.
    ///
    /// Terms: PH-08-007
    pub fn chromaticity_in_range(
        &self,
        id: &str,
        min_nm: f64,
        max_nm: f64,
    ) -> Result<Chromaticity, NaturalError> {
        chromaticity_equal_energy(min_nm, max_nm, |nm| {
            self.reflectance(id, Length::new(nm * 1.0e-9))
        })
    }
}
