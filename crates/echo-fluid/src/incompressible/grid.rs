//! 直交・一様な MAC 格子の添字規則。

use echo_core::units::Length;

use super::FluidError;

/// Uniform 3-D staggered grid.
///
/// Cells are indexed `(i, j, k)` with `0 <= i < n[0]` etc. A velocity component `c`
/// lives on the faces normal to axis `c`. On a non-periodic axis there are `n + 1`
/// such faces (face `p` lies at the lower boundary of cell `p`); on a periodic axis
/// there are `n` faces, and face `p` is identified with the lower boundary of cell `p`.
/// The 2-D case is `n[2] = 1` with `periodic[2] = true`.
///
/// Terms: PH-05-013
#[derive(Debug, Clone, PartialEq)]
pub struct Grid {
    pub(crate) n: [usize; 3],
    pub(crate) h: [f64; 3],
    pub(crate) periodic: [bool; 3],
}

impl Grid {
    /// Create a grid. Spacings are SI lengths.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidGrid`] if an axis has no cells or a non-positive spacing.
    ///
    /// Terms: PH-05-013
    pub fn new(n: [usize; 3], h: [Length; 3], periodic: [bool; 3]) -> Result<Self, FluidError> {
        for a in 0..3 {
            if n[a] == 0 {
                return Err(FluidError::InvalidGrid(format!("axis {a} has zero cells")));
            }
            let ha = h[a].value();
            if !(ha.is_finite() && ha > 0.0) {
                return Err(FluidError::InvalidGrid(format!(
                    "axis {a} has non-positive spacing {ha}"
                )));
            }
        }
        Ok(Self {
            n,
            h: [h[0].value(), h[1].value(), h[2].value()],
            periodic,
        })
    }

    /// Grid from already validated raw parts (used for coarse levels).
    pub(crate) fn from_raw(n: [usize; 3], h: [f64; 3], periodic: [bool; 3]) -> Self {
        Self { n, h, periodic }
    }

    /// Number of cells along each axis.
    #[must_use]
    pub fn cells_per_axis(&self) -> [usize; 3] {
        self.n
    }

    /// Total number of cells.
    #[must_use]
    pub fn cell_count(&self) -> usize {
        self.n[0] * self.n[1] * self.n[2]
    }

    /// Cell spacing along `axis`, in m.
    #[must_use]
    pub fn spacing(&self, axis: usize) -> Length {
        Length::new(self.h[axis])
    }

    /// Whether `axis` is periodic.
    #[must_use]
    pub fn is_periodic(&self, axis: usize) -> bool {
        self.periodic[axis]
    }

    /// Array dimensions of the velocity component `c` (faces normal to `c`).
    pub(crate) fn dims(&self, c: usize) -> [usize; 3] {
        let mut d = self.n;
        if !self.periodic[c] {
            d[c] += 1;
        }
        d
    }

    /// Flat index of `p` in the array of component `c`.
    pub(crate) fn comp_index(&self, c: usize, p: [usize; 3]) -> usize {
        let d = self.dims(c);
        p[0] + d[0] * (p[1] + d[1] * p[2])
    }

    /// Flat index of cell `p` (all indices in range).
    pub(crate) fn cell_index(&self, p: [usize; 3]) -> usize {
        p[0] + self.n[0] * (p[1] + self.n[1] * p[2])
    }

    /// Inverse of [`Grid::cell_index`].
    pub(crate) fn cell_coords(&self, flat: usize) -> [usize; 3] {
        let i = flat % self.n[0];
        let rest = flat / self.n[0];
        [i, rest % self.n[1], rest / self.n[1]]
    }

    /// Map a signed index on `axis` into range: wraps on periodic axes, returns `None` outside otherwise.
    pub(crate) fn wrap(&self, axis: usize, i: isize) -> Option<usize> {
        let n = self.n[axis] as isize;
        if self.periodic[axis] {
            Some(i.rem_euclid(n) as usize)
        } else if (0..n).contains(&i) {
            Some(i as usize)
        } else {
            None
        }
    }

    /// Map a signed cell index triple into range (wrapping periodic axes).
    pub(crate) fn wrap_cell(&self, p: [isize; 3]) -> Option<[usize; 3]> {
        Some([
            self.wrap(0, p[0])?,
            self.wrap(1, p[1])?,
            self.wrap(2, p[2])?,
        ])
    }

    /// Physical position (m) of entry `p` of component `c`'s array.
    ///
    /// Components are on faces normal to `c` (coordinate `p[c] * h`) and at cell centres elsewhere.
    ///
    /// Terms: PH-05-013
    #[must_use]
    pub fn position(&self, c: usize, p: [usize; 3]) -> [f64; 3] {
        let mut x = [0.0; 3];
        for (a, xa) in x.iter_mut().enumerate() {
            let idx = p[a] as f64;
            *xa = if a == c {
                idx * self.h[a]
            } else {
                (idx + 0.5) * self.h[a]
            };
        }
        x
    }

    /// Position (m) of the centre of cell `p`.
    ///
    /// Terms: PH-05-013
    #[must_use]
    pub fn cell_centre(&self, p: [usize; 3]) -> [f64; 3] {
        [
            (p[0] as f64 + 0.5) * self.h[0],
            (p[1] as f64 + 0.5) * self.h[1],
            (p[2] as f64 + 0.5) * self.h[2],
        ]
    }
}
