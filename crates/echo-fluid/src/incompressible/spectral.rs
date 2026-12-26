//! Direct pressure solve on a fully periodic box: the discrete Laplacian of the staggered grid is
//! diagonal in Fourier modes, so the projection is exact to round-off in one pass.
//!
//! Terms: PH-05-013

use std::f64::consts::TAU;

use echo_core::math::complex::Complex64;
use rayon::prelude::*;

use super::grid::Grid;

/// Fourier transform of one length made of the factors 2, 3 and 5 (Stockham, out of place).
#[derive(Debug, Clone)]
struct Line {
    n: usize,
    factors: Vec<usize>,
    /// `exp(−2πi t/n)`.
    roots: Vec<Complex64>,
}

impl Line {
    fn new(n: usize) -> Option<Self> {
        let (mut rest, mut factors) = (n, Vec::new());
        for p in [2, 3, 5] {
            while rest > 1 && rest % p == 0 {
                factors.push(p);
                rest /= p;
            }
        }
        (rest == 1).then(|| Self {
            n,
            factors,
            roots: (0..n)
                .map(|t| Complex64::from_polar(1.0, -TAU * t as f64 / n as f64))
                .collect(),
        })
    }

    /// Transforms `x` in place; `y` is scratch of the same length.
    fn run(&self, x: &mut [Complex64], y: &mut [Complex64]) {
        let n = self.n;
        let mut l = 1;
        for &p in &self.factors {
            let m = n / (l * p);
            for k in 0..m {
                for j in 0..l {
                    let mut t = [Complex64::ZERO; 5];
                    for (r, t) in t.iter_mut().enumerate().take(p) {
                        *t = x[j + l * (k + m * r)] * self.roots[r * j * m];
                    }
                    let out = j + l * p * k;
                    if p == 2 {
                        y[out] = t[0] + t[1];
                        y[out + l] = t[0] - t[1];
                    } else {
                        for q in 0..p {
                            let mut s = t[0];
                            for (r, &v) in t.iter().enumerate().take(p).skip(1) {
                                s = s + v * self.roots[(r * q % p) * (n / p)];
                            }
                            y[out + l * q] = s;
                        }
                    }
                }
            }
            x.copy_from_slice(y);
            l *= p;
        }
    }
}

/// Inverse of the negative Laplacian with periodic sides.
#[derive(Debug, Clone)]
pub(crate) struct Spectral {
    lines: [Line; 3],
    /// `(2 − 2 cos k)/h²` per axis.
    eigen: [Vec<f64>; 3],
}

impl Spectral {
    /// `None` unless every axis is periodic and has a length made of 2, 3 and 5.
    pub(crate) fn new(grid: &Grid) -> Option<Self> {
        if grid.periodic != [true; 3] {
            return None;
        }
        let lines = [
            Line::new(grid.n[0])?,
            Line::new(grid.n[1])?,
            Line::new(grid.n[2])?,
        ];
        let eigen = std::array::from_fn(|a| {
            let (n, h) = (grid.n[a], grid.h[a]);
            (0..n)
                .map(|k| (2.0 - 2.0 * (TAU * k as f64 / n as f64).cos()) / (h * h))
                .collect()
        });
        Some(Self { lines, eigen })
    }

    /// Transform along x and y of every z slice.
    fn planes(&self, d: &mut [Complex64]) {
        let (nx, ny) = (self.lines[0].n, self.lines[1].n);
        d.par_chunks_mut(nx * ny).for_each(|slab| {
            let mut a = vec![Complex64::ZERO; nx.max(ny)];
            let mut b = a.clone();
            for row in slab.chunks_mut(nx) {
                self.lines[0].run(row, &mut b[..nx]);
            }
            for i in 0..nx {
                for j in 0..ny {
                    a[j] = slab[i + nx * j];
                }
                self.lines[1].run(&mut a[..ny], &mut b[..ny]);
                for j in 0..ny {
                    slab[i + nx * j] = a[j];
                }
            }
        });
    }

    /// Solves `−∇²x = b` with zero mean of `x`; the mean of `b` is ignored.
    pub(crate) fn solve(&self, b: &[f64]) -> Vec<f64> {
        let (nx, ny, nz) = (self.lines[0].n, self.lines[1].n, self.lines[2].n);
        let plane = nx * ny;
        let mut d: Vec<Complex64> = b.iter().map(|&v| Complex64::real(v)).collect();
        self.planes(&mut d);
        // Along z the modes are independent: forward, divide, conjugate, forward again. The
        // conjugate trick turns the forward transform into the inverse one.
        let mut columns = vec![Complex64::ZERO; d.len()];
        let scale = 1.0 / d.len() as f64;
        columns
            .par_chunks_mut(nz)
            .enumerate()
            .for_each(|(c, column)| {
                let mut work = vec![Complex64::ZERO; nz];
                for (k, v) in column.iter_mut().enumerate() {
                    *v = d[c + plane * k];
                }
                self.lines[2].run(column, &mut work);
                let flat = self.eigen[0][c % nx] + self.eigen[1][c / nx];
                for (k, v) in column.iter_mut().enumerate() {
                    let e = flat + self.eigen[2][k];
                    let f = if e > 0.0 { scale / e } else { 0.0 };
                    *v = Complex64::new(v.re * f, -v.im * f);
                }
                self.lines[2].run(column, &mut work);
            });
        d.par_chunks_mut(plane).enumerate().for_each(|(k, slab)| {
            for (c, v) in slab.iter_mut().enumerate() {
                *v = columns[c * nz + k];
            }
        });
        self.planes(&mut d);
        d.iter().map(|v| v.re).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use echo_core::units::Length;

    #[test]
    fn inverts_the_discrete_laplacian() {
        let n = [12, 10, 16];
        let h = [0.1, 0.2, 0.15];
        let grid = Grid::new(n, h.map(Length::new), [true; 3]).unwrap();
        let s = Spectral::new(&grid).unwrap();
        let mut x: Vec<f64> = (0..grid.cell_count())
            .map(|i| ((i * 7919 + 13) % 1009) as f64 / 1009.0)
            .collect();
        let mean = x.iter().sum::<f64>() / x.len() as f64;
        x.iter_mut().for_each(|v| *v -= mean);
        let at = |i: usize, j: usize, k: usize| x[i % n[0] + n[0] * (j % n[1] + n[1] * (k % n[2]))];
        let mut b = Vec::new();
        for k in 0..n[2] {
            for j in 0..n[1] {
                for i in 0..n[0] {
                    let c = 2.0 * at(i, j, k);
                    b.push(
                        (c - at(i + 1, j, k) - at(i + n[0] - 1, j, k)) / (h[0] * h[0])
                            + (c - at(i, j + 1, k) - at(i, j + n[1] - 1, k)) / (h[1] * h[1])
                            + (c - at(i, j, k + 1) - at(i, j, k + n[2] - 1)) / (h[2] * h[2]),
                    );
                }
            }
        }
        for (a, b) in s.solve(&b).iter().zip(&x) {
            assert!((a - b).abs() < 1e-11, "{a} {b}");
        }
    }

    #[test]
    fn refuses_walls_and_odd_primes() {
        let h = [Length::new(1.0); 3];
        assert!(Spectral::new(&Grid::new([8, 8, 8], h, [true, false, true]).unwrap()).is_none());
        assert!(Spectral::new(&Grid::new([8, 7, 8], h, [true; 3]).unwrap()).is_none());
    }
}
