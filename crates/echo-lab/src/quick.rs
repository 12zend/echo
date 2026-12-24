//! Short forms for writing labs: checks by kind of evidence, sampled curves, a Runge–Kutta step,
//! quadrature, root finding and pictures from functions.
//!
//! Terms: PH-30-010, PH-30-015

use crate::{Check, Evidence, LabError, LabImage, Series, color};

/// Check against a closed form, relative tolerance.
pub fn analytic(
    name: &str,
    terms: &[&'static str],
    basis: &'static str,
    value: f64,
    expected: f64,
    rel: f64,
) -> Check {
    Check::relative(
        name,
        terms,
        (Evidence::Analytic, basis),
        value,
        expected,
        rel,
    )
}

/// Check of a conserved or bounded quantity, absolute tolerance.
pub fn invariant(
    name: &str,
    terms: &[&'static str],
    basis: &'static str,
    value: f64,
    expected: f64,
    abs: f64,
) -> Check {
    Check::absolute(
        name,
        terms,
        (Evidence::Invariant, basis),
        value,
        expected,
        abs,
    )
}

/// Check against another numerical method or an order of convergence, absolute tolerance.
pub fn converged(
    name: &str,
    terms: &[&'static str],
    basis: &'static str,
    value: f64,
    expected: f64,
    abs: f64,
) -> Check {
    Check::absolute(
        name,
        terms,
        (Evidence::Convergence, basis),
        value,
        expected,
        abs,
    )
}

/// Check against a published measurement, absolute tolerance.
pub fn measured(
    name: &str,
    terms: &[&'static str],
    basis: &'static str,
    value: f64,
    expected: f64,
    abs: f64,
) -> Check {
    Check::absolute(
        name,
        terms,
        (Evidence::Measured, basis),
        value,
        expected,
        abs,
    )
}

/// Samples `f` at `n + 1` equally spaced points of `lo..=hi`.
pub fn curve(
    name: &str,
    x: &str,
    y: &str,
    (lo, hi, n): (f64, f64, usize),
    mut f: impl FnMut(f64) -> f64,
) -> Series {
    let points = (0..=n)
        .map(|i| {
            let t = lo + (hi - lo) * i as f64 / n as f64;
            (t, f(t))
        })
        .collect();
    Series::new(name, x, y, points)
}

/// One classical Runge–Kutta step of `y' = f(t, y)`.
pub fn rk4<const N: usize>(
    t: f64,
    y: [f64; N],
    h: f64,
    f: &impl Fn(f64, &[f64; N]) -> [f64; N],
) -> [f64; N] {
    let shift = |k: &[f64; N], c: f64| -> [f64; N] { core::array::from_fn(|i| y[i] + c * k[i]) };
    let k1 = f(t, &y);
    let k2 = f(t + 0.5 * h, &shift(&k1, 0.5 * h));
    let k3 = f(t + 0.5 * h, &shift(&k2, 0.5 * h));
    let k4 = f(t + h, &shift(&k3, h));
    core::array::from_fn(|i| y[i] + h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]))
}

/// Integrates with [`rk4`] and returns every state with its time, the initial one first.
pub fn solve<const N: usize>(
    y0: [f64; N],
    h: f64,
    steps: usize,
    f: impl Fn(f64, &[f64; N]) -> [f64; N],
) -> Vec<(f64, [f64; N])> {
    let mut out = Vec::with_capacity(steps + 1);
    let mut y = y0;
    out.push((0.0, y));
    for i in 0..steps {
        y = rk4(i as f64 * h, y, h, &f);
        out.push(((i + 1) as f64 * h, y));
    }
    out
}

/// Curve of one component of a [`solve`] path, at most about 200 points.
pub fn path_curve<const N: usize>(
    name: &str,
    x: &str,
    y: &str,
    path: &[(f64, [f64; N])],
    component: usize,
) -> Series {
    let step = (path.len() / 200).max(1);
    let points = path
        .iter()
        .step_by(step)
        .map(|(t, s)| (*t, s[component]))
        .collect();
    Series::new(name, x, y, points)
}

/// Midpoint quadrature with `n` cells.
pub fn integrate(lo: f64, hi: f64, n: usize, f: impl Fn(f64) -> f64) -> f64 {
    let h = (hi - lo) / n as f64;
    (0..n).map(|i| f(lo + (i as f64 + 0.5) * h)).sum::<f64>() * h
}

/// Root of `f` in `lo..hi` by bisection; the signs at the ends must differ.
pub fn root(mut lo: f64, mut hi: f64, f: impl Fn(f64) -> f64) -> Result<f64, LabError> {
    let rising = f(hi) > 0.0;
    if (f(lo) > 0.0) == rising {
        return Err(LabError(format!("no sign change in {lo}..{hi}")));
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if (f(mid) > 0.0) == rising {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// Least-squares slope of `ln y` against `ln x`.
pub fn log_slope(points: &[(f64, f64)]) -> f64 {
    let n = points.len() as f64;
    let (mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0);
    for (x, y) in points {
        let (x, y) = (x.ln(), y.ln());
        sx += x;
        sy += y;
        sxx += x * x;
        sxy += x * y;
    }
    (n * sxy - sx * sy) / (n * sxx - sx * sx)
}

/// False-colour picture of `f(x, y)` with `x, y` in `0..1`, y upwards.
pub fn map(
    name: &str,
    caption: &str,
    (width, height): (usize, usize),
    range: (f64, f64),
    f: impl Fn(f64, f64) -> f64,
) -> Result<LabImage, LabError> {
    let field: Vec<f64> = at_pixels(width, height, f);
    LabImage::false_color(name, caption, width, height, &field, range)
}

/// Camera picture of surfaces of reflectance `f(x, y, nm)` in sunlight, white balanced.
/// Points of the picture whose reflectance is the same should share a material index from
/// `material(x, y)`; `spectrum(index, nm)` is evaluated once per index.
pub fn sunlit(
    name: &str,
    caption: &str,
    (width, height): (usize, usize),
    materials: usize,
    material: impl Fn(f64, f64) -> usize,
    spectrum: impl Fn(usize, f64) -> f64,
) -> Result<LabImage, LabError> {
    let sun = |nm: f64| color::planck(nm, 5772.0);
    let table: Vec<[f64; 3]> = (0..materials)
        .map(|m| color::xyz_of(|nm| sun(nm) * spectrum(m, nm)))
        .collect();
    let index = at_pixels(width, height, material);
    let xyz: Option<Vec<[f64; 3]>> = index.iter().map(|m| table.get(*m).copied()).collect();
    let xyz = xyz.ok_or_else(|| LabError("material index out of range".into()))?;
    LabImage::from_xyz_balanced(name, caption, width, height, &xyz, color::xyz_of(sun))
}

/// Evaluates `f` at the pixel centres, `x, y` in `0..1` with y upwards, in image row order.
pub fn at_pixels<T>(width: usize, height: usize, f: impl Fn(f64, f64) -> T) -> Vec<T> {
    let mut out = Vec::with_capacity(width * height);
    for row in 0..height {
        for col in 0..width {
            out.push(f(
                (col as f64 + 0.5) / width as f64,
                1.0 - (row as f64 + 0.5) / height as f64,
            ));
        }
    }
    out
}

/// Luminance of a linear sRGB pixel.
pub fn luminance(p: [f32; 3]) -> f64 {
    0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2])
}

/// Turns any error of a model into a lab error; use as `.map_err(fail)`.
pub fn fail(e: impl core::fmt::Debug) -> LabError {
    LabError(format!("{e:?}"))
}
