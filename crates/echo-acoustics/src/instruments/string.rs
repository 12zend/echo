//! Vibrating strings with pinned ends: the ideal string, the stiff (bending) string,
//! and a leapfrog finite-difference solver for both.
//!
//! Terms: PH-17-035

use std::f64::consts::PI;

use echo_core::units::{Force, Frequency, Length, Pressure, Time, Velocity};

use super::{BendingRate, InstrumentError, LinearDensity};

/// Transverse wave speed on an ideal string, v = sqrt(T / μ).
///
/// Terms: PH-17-035
pub fn wave_speed(tension: Force, mu: LinearDensity) -> Velocity {
    Velocity::new((tension.value() / mu.value()).sqrt())
}

/// Frequency of the `mode`-th harmonic of an ideal string with pinned ends, f_n = n v / (2L).
///
/// Derivation: the wave equation with y(0) = y(L) = 0 has modes sin(nπx/L) and
/// ω_n = n π v / L.
///
/// Terms: PH-17-035
///
/// # Errors
/// Returns [`InstrumentError::ModeZero`] when `mode == 0`.
pub fn ideal_frequency(
    length: Length,
    tension: Force,
    mu: LinearDensity,
    mode: u32,
) -> Result<Frequency, InstrumentError> {
    if mode == 0 {
        return Err(InstrumentError::ModeZero);
    }
    let v = wave_speed(tension, mu).value();
    Ok(Frequency::new(f64::from(mode) * v / (2.0 * length.value())))
}

/// Bending rate κ = E I / μ with I = π d⁴ / 64 for a solid round string.
///
/// The unit is m⁴ s⁻². The stiff string equation is y_tt = c² y_xx − κ y_xxxx.
///
/// Terms: PH-17-035
pub fn bending_rate(youngs: Pressure, diameter: Length, mu: LinearDensity) -> BendingRate {
    let d = diameter.value();
    let i = PI * d.powi(4) / 64.0;
    BendingRate::new(youngs.value() * i / mu.value())
}

/// Inharmonicity coefficient B = π³ E d⁴ / (64 T L²) for a string with pinned ends.
///
/// This equals (E I / T)(π / L)², so the mode frequencies are f_n = n f_1 sqrt(1 + B n²).
/// B is dimensionless.
///
/// Terms: PH-17-035
pub fn inharmonicity(youngs: Pressure, diameter: Length, tension: Force, length: Length) -> f64 {
    let d = diameter.value();
    let l = length.value();
    PI.powi(3) * youngs.value() * d.powi(4) / (64.0 * tension.value() * l * l)
}

/// Frequency of the `mode`-th partial of a stiff string with pinned ends,
/// f_n = n f_1 sqrt(1 + B n²), where f_1 is the ideal fundamental and `b` the inharmonicity.
///
/// Derivation: with ω² μ = T k² + E I k⁴ and k = nπ/L, the ratio of the two terms
/// gives (E I / T) k² = n² B, so ω_n = n ω_1 sqrt(1 + B n²).
///
/// Terms: PH-17-035
///
/// # Errors
/// Returns [`InstrumentError::ModeZero`] when `mode == 0`, and
/// [`InstrumentError::OutOfRange`] when `b` is negative or not finite.
pub fn stiff_frequency(
    fundamental: Frequency,
    b: f64,
    mode: u32,
) -> Result<Frequency, InstrumentError> {
    if mode == 0 {
        return Err(InstrumentError::ModeZero);
    }
    if !(b >= 0.0 && b.is_finite()) {
        return Err(InstrumentError::OutOfRange(
            "inharmonicity B must be finite and >= 0",
        ));
    }
    let n = f64::from(mode);
    Ok(Frequency::new(
        n * fundamental.value() * (1.0 + b * n * n).sqrt(),
    ))
}

/// Leapfrog finite-difference solver for y_tt = c² y_xx − κ y_xxxx with pinned ends.
///
/// Space: `cells` intervals, second-order central differences; the pinned ends
/// are y = 0 and y_xx = 0, which are enforced by odd reflection of the ghost points.
/// Time: second-order leapfrog with Δt = courant · Δx / c.
///
/// Terms: PH-17-035
#[derive(Debug, Clone)]
pub struct LeapfrogString {
    cells: usize,
    dx: f64,
    dt: f64,
    speed: f64,
    kappa: f64,
    now: Vec<f64>,
    before: Vec<f64>,
    steps: u64,
}

impl LeapfrogString {
    /// Creates a string whose initial shape is sin(mode π x / L) at rest.
    ///
    /// # Errors
    /// Returns [`InstrumentError::OutOfRange`] when `cells < 4`, `courant` is not in
    /// (0, 1], or the explicit step is unstable with the bending term; and
    /// [`InstrumentError::ModeZero`] when `mode == 0`.
    pub fn new(
        cells: usize,
        length: Length,
        speed: Velocity,
        bending: BendingRate,
        courant: f64,
        mode: u32,
    ) -> Result<Self, InstrumentError> {
        if mode == 0 {
            return Err(InstrumentError::ModeZero);
        }
        if cells < 4 {
            return Err(InstrumentError::OutOfRange("cells must be >= 4"));
        }
        if !(courant > 0.0 && courant <= 1.0) {
            return Err(InstrumentError::OutOfRange("courant must be in (0, 1]"));
        }
        let dx = length.value() / cells as f64;
        let c = speed.value();
        let kappa = bending.value();
        let dt = courant * dx / c;
        // Largest angular frequency of the discrete operator (upper bound), for stability.
        let omega_max = (4.0 * c * c / (dx * dx) + 16.0 * kappa / dx.powi(4)).sqrt();
        if dt * omega_max > 2.0 {
            return Err(InstrumentError::OutOfRange(
                "explicit step unstable with this bending",
            ));
        }
        let now: Vec<f64> = (0..=cells)
            .map(|i| (f64::from(mode) * PI * (i as f64) / (cells as f64)).sin())
            .collect();
        let mut s = Self {
            cells,
            dx,
            dt,
            speed: c,
            kappa,
            now: now.clone(),
            before: now,
            steps: 0,
        };
        // Zero initial velocity: y(-dt) = y(0) + dt²/2 · acc(y(0)).
        let acc = s.acceleration(&s.now);
        for (b, a) in s.before.iter_mut().zip(acc) {
            *b += 0.5 * dt * dt * a;
        }
        Ok(s)
    }

    /// Time step Δt (s).
    pub fn time_step(&self) -> Time {
        Time::new(self.dt)
    }

    /// Simulated time so far (s).
    pub fn time(&self) -> Time {
        Time::new(self.steps as f64 * self.dt)
    }

    /// Transverse displacement at grid node `i` (0 ..= cells), in metres.
    pub fn displacement(&self, i: usize) -> Length {
        Length::new(self.now[i])
    }

    /// Number of cells.
    pub fn cells(&self) -> usize {
        self.cells
    }

    /// Advances one time step.
    pub fn step(&mut self) {
        let acc = self.acceleration(&self.now);
        let dt2 = self.dt * self.dt;
        let mut next = vec![0.0; self.now.len()];
        for i in 1..self.cells {
            next[i] = 2.0 * self.now[i] - self.before[i] + dt2 * acc[i];
        }
        self.before = std::mem::replace(&mut self.now, next);
        self.steps += 1;
    }

    fn ext(&self, y: &[f64], i: isize) -> f64 {
        let n = self.cells as isize;
        if (0..=n).contains(&i) {
            y[i as usize]
        } else if i < 0 {
            -y[(-i) as usize]
        } else {
            -y[(2 * n - i) as usize]
        }
    }

    fn acceleration(&self, y: &[f64]) -> Vec<f64> {
        let c2 = self.speed * self.speed;
        let dx2 = self.dx * self.dx;
        let dx4 = dx2 * dx2;
        let mut acc = vec![0.0; y.len()];
        for (i, a) in acc.iter_mut().enumerate().take(self.cells).skip(1) {
            let k = i as isize;
            let yy = self.ext(y, k);
            let second = (self.ext(y, k + 1) - 2.0 * yy + self.ext(y, k - 1)) / dx2;
            let fourth = (self.ext(y, k + 2) - 4.0 * self.ext(y, k + 1) + 6.0 * yy
                - 4.0 * self.ext(y, k - 1)
                + self.ext(y, k - 2))
                / dx4;
            *a = c2 * second - self.kappa * fourth;
        }
        acc
    }
}
