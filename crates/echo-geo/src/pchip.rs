//! Monotone piecewise cubic Hermite interpolation (PCHIP).
//!
//! The derivative at each knot is the Fritsch–Butland weighted harmonic mean of
//! the neighbouring secant slopes (zero at a local extremum of the data), and
//! the end derivatives use the shape-preserving three-point formula. The result
//! is monotone wherever the data are monotone, and its first derivative is
//! continuous everywhere (C¹), which the gradient of the terrain needs.
//!
//! The algorithm is the one of `scipy.interpolate.PchipInterpolator`; the node
//! values are cross-checked against scipy in the tests.
//!
//! Terms: (planet terrain, card pending)

/// Monotone cubic interpolant through strictly increasing abscissae `x`.
///
/// Terms: (planet terrain, card pending)
#[derive(Debug, Clone, PartialEq)]
pub struct Pchip {
    x: Vec<f64>,
    y: Vec<f64>,
    d: Vec<f64>,
}

impl Pchip {
    /// Builds the interpolant. `x` must be strictly increasing and have the
    /// same length as `y`, with at least two knots.
    ///
    /// Terms: (planet terrain, card pending)
    pub fn new(x: Vec<f64>, y: Vec<f64>) -> Self {
        let n = x.len();
        assert!(n >= 2 && y.len() == n, "PCHIP needs at least two knots");
        assert!(
            x.windows(2).all(|w| w[1] > w[0]),
            "PCHIP abscissae must increase strictly"
        );
        let h: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
        let delta: Vec<f64> = (0..n - 1).map(|k| (y[k + 1] - y[k]) / h[k]).collect();
        let mut d = vec![0.0; n];
        if n == 2 {
            d[0] = delta[0];
            d[1] = delta[0];
        } else {
            for k in 1..n - 1 {
                let (dl, dr) = (delta[k - 1], delta[k]);
                if dl * dr > 0.0 {
                    let w1 = 2.0 * h[k] + h[k - 1];
                    let w2 = h[k] + 2.0 * h[k - 1];
                    d[k] = (w1 + w2) / (w1 / dl + w2 / dr);
                }
            }
            d[0] = edge_slope(h[0], h[1], delta[0], delta[1]);
            d[n - 1] = edge_slope(h[n - 2], h[n - 3], delta[n - 2], delta[n - 3]);
        }
        Self { x, y, d }
    }

    /// Lower end of the domain.
    ///
    /// Terms: (planet terrain, card pending)
    pub fn x_min(&self) -> f64 {
        self.x[0]
    }

    /// Upper end of the domain.
    ///
    /// Terms: (planet terrain, card pending)
    pub fn x_max(&self) -> f64 {
        self.x[self.x.len() - 1]
    }

    /// Knot abscissae.
    ///
    /// Terms: (planet terrain, card pending)
    pub fn knots(&self) -> &[f64] {
        &self.x
    }

    /// Knot ordinates.
    ///
    /// Terms: (planet terrain, card pending)
    pub fn values(&self) -> &[f64] {
        &self.y
    }

    /// Value and derivative at `x`. Outside the domain the end value is returned
    /// with a zero derivative.
    ///
    /// Terms: (planet terrain, card pending)
    pub fn eval(&self, x: f64) -> (f64, f64) {
        let n = self.x.len();
        if x <= self.x[0] {
            return (self.y[0], 0.0);
        }
        if x >= self.x[n - 1] {
            return (self.y[n - 1], 0.0);
        }
        // Index of the interval [x_i, x_{i+1}] containing x.
        let i = self.x.partition_point(|&v| v <= x) - 1;
        let h = self.x[i + 1] - self.x[i];
        let t = (x - self.x[i]) / h;
        let (t2, t3) = (t * t, t * t * t);
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;
        let value =
            h00 * self.y[i] + h10 * h * self.d[i] + h01 * self.y[i + 1] + h11 * h * self.d[i + 1];
        let dh00 = 6.0 * t2 - 6.0 * t;
        let dh10 = 3.0 * t2 - 4.0 * t + 1.0;
        let dh01 = -6.0 * t2 + 6.0 * t;
        let dh11 = 3.0 * t2 - 2.0 * t;
        let slope = (dh00 * self.y[i]
            + dh10 * h * self.d[i]
            + dh01 * self.y[i + 1]
            + dh11 * h * self.d[i + 1])
            / h;
        (value, slope)
    }
}

/// Shape-preserving three-point end derivative (Fritsch–Carlson form, as in SciPy).
fn edge_slope(h0: f64, h1: f64, delta0: f64, delta1: f64) -> f64 {
    let d = ((2.0 * h0 + h1) * delta0 - h0 * delta1) / (h0 + h1);
    if d.signum() != delta0.signum() {
        0.0
    } else if delta0.signum() != delta1.signum() && d.abs() > (3.0 * delta0).abs() {
        3.0 * delta0
    } else {
        d
    }
}
