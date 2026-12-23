//! Hysteresis operators: the play operator `H_r` and Prandtl–Ishlinskii sums.
//!
//! The play operator with threshold `r ≥ 0` maps an input history `x(t)` to
//! `y(t)` by keeping `|y − x| ≤ r` and moving only when the input pushes
//! against the boundary:
//! `y_n = min(max(y_{n−1}, x_n − r), x_n + r)`.
//! (Prandtl 1928; Krasnosel'skii & Pokrovskii, Systems with Hysteresis, 1983.)
//!
//! Terms: PH-19-022

use echo_core::units::Dimensionless;

use super::DynamicsError;

/// One play operator with threshold `r`.
///
/// Terms: PH-19-022
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlayOperator {
    threshold: Dimensionless,
    output: Option<Dimensionless>,
}

impl PlayOperator {
    /// Creates a play operator whose output is initialised to the first input.
    ///
    /// Terms: PH-19-022
    pub fn new(threshold: Dimensionless) -> Result<Self, DynamicsError> {
        if threshold.value() < 0.0 || !threshold.value().is_finite() {
            return Err(DynamicsError::OutOfRange);
        }
        Ok(Self {
            threshold,
            output: None,
        })
    }

    /// Creates a play operator with a prescribed initial output.
    ///
    /// Terms: PH-19-022
    pub fn with_initial(
        threshold: Dimensionless,
        initial_output: Dimensionless,
    ) -> Result<Self, DynamicsError> {
        if threshold.value() < 0.0 || !threshold.value().is_finite() {
            return Err(DynamicsError::OutOfRange);
        }
        if !initial_output.value().is_finite() {
            return Err(DynamicsError::OutOfRange);
        }
        Ok(Self {
            threshold,
            output: Some(initial_output),
        })
    }

    /// Current threshold `r`.
    ///
    /// Terms: PH-19-022
    pub fn threshold(&self) -> Dimensionless {
        self.threshold
    }

    /// Current output, if the operator has been applied at least once.
    ///
    /// Terms: PH-19-022
    pub fn output(&self) -> Option<Dimensionless> {
        self.output
    }

    /// Applies the operator to the next input sample and returns the output.
    ///
    /// Terms: PH-19-022
    pub fn apply(&mut self, input: Dimensionless) -> Dimensionless {
        let r = self.threshold.value();
        let previous = self.output.unwrap_or(input).value();
        let lower = input.value() - r;
        let upper = input.value() + r;
        let clamped = if previous < lower {
            lower
        } else if previous > upper {
            upper
        } else {
            previous
        };
        let out = Dimensionless::new(clamped);
        self.output = Some(out);
        out
    }

    /// Explicitly sets the output state (for example to a saturated branch).
    ///
    /// Terms: PH-19-022
    pub fn reset(&mut self, output: Dimensionless) {
        self.output = Some(output);
    }
}

/// Prandtl–Ishlinskii superposition `y = Σ w_k H_{r_k}[x]`.
///
/// Terms: PH-19-022
#[derive(Debug, Clone, PartialEq)]
pub struct PrandtlIshlinskii {
    operators: Vec<PlayOperator>,
    weights: Vec<f64>,
}

impl PrandtlIshlinskii {
    /// Builds the weighted sum of play operators.
    ///
    /// `thresholds` and `weights` must have the same non-zero length; thresholds
    /// must be non-negative and weights non-negative and finite. If
    /// `initial_outputs` is `Some`, it must have the same length and is used to
    /// initialise each operator's state.
    ///
    /// Terms: PH-19-022
    pub fn new(
        thresholds: &[Dimensionless],
        weights: &[Dimensionless],
        initial_outputs: Option<&[Dimensionless]>,
    ) -> Result<Self, DynamicsError> {
        if thresholds.is_empty() || thresholds.len() != weights.len() {
            return Err(if thresholds.is_empty() {
                DynamicsError::OutOfRange
            } else {
                DynamicsError::LengthMismatch
            });
        }
        if let Some(init) = initial_outputs
            && init.len() != thresholds.len()
        {
            return Err(DynamicsError::LengthMismatch);
        }
        let mut operators = Vec::with_capacity(thresholds.len());
        let mut weights_out = Vec::with_capacity(thresholds.len());
        for (k, (&threshold, &weight)) in thresholds.iter().zip(weights.iter()).enumerate() {
            let w = weight.value();
            if w < 0.0 || !w.is_finite() {
                return Err(DynamicsError::OutOfRange);
            }
            let op = match initial_outputs {
                Some(init) => PlayOperator::with_initial(threshold, init[k])?,
                None => PlayOperator::new(threshold)?,
            };
            operators.push(op);
            weights_out.push(w);
        }
        Ok(Self {
            operators,
            weights: weights_out,
        })
    }

    /// Applies all play operators and returns `Σ w_k y_k`.
    ///
    /// Terms: PH-19-022
    pub fn apply(&mut self, input: Dimensionless) -> Dimensionless {
        let mut total = 0.0_f64;
        for (op, &w) in self.operators.iter_mut().zip(self.weights.iter()) {
            let y = op.apply(input);
            total += w * y.value();
        }
        Dimensionless::new(total)
    }

    /// Number of play operators in the sum.
    ///
    /// Terms: PH-19-022
    pub fn len(&self) -> usize {
        self.operators.len()
    }

    /// Whether the sum has no operators (always false for a constructed value).
    ///
    /// Terms: PH-19-022
    pub fn is_empty(&self) -> bool {
        self.operators.is_empty()
    }
}
