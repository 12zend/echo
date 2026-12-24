//! Coupled lossless transmission lines: near-end and far-end crosstalk.
//!
//! Terms: PH-07-068

use echo_core::units::{Length, Time};

use super::{
    CapacitancePerLength, ElectrostaticsError, InductancePerLength, Voltage, finite, positive,
};

/// Geometry and per-unit-length parameters of two identical coupled lossless lines.
///
/// Terms: PH-07-068
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoupledLine {
    /// Coupled length `l`, m.
    pub length: Length<f64>,
    /// Self inductance per unit length `L`, H m⁻¹.
    pub self_inductance: InductancePerLength<f64>,
    /// Self capacitance per unit length `C`, F m⁻¹.
    pub self_capacitance: CapacitancePerLength<f64>,
    /// Mutual inductance per unit length `L_m`, H m⁻¹.
    pub mutual_inductance: InductancePerLength<f64>,
    /// Mutual capacitance per unit length `C_m`, F m⁻¹.
    pub mutual_capacitance: CapacitancePerLength<f64>,
}

/// Excitation and discretization of a crosstalk simulation.
///
/// Terms: PH-07-068
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrosstalkSettings {
    /// Step amplitude of the aggressor source, V.
    pub source_voltage: Voltage<f64>,
    /// Linear rise time of the aggressor step, s.
    pub rise_time: Time<f64>,
    /// Total simulated time, s.
    pub duration: Time<f64>,
    /// Number of spatial cells along the coupled length.
    pub cells: usize,
    /// Courant factor `v dt / dz`, in `(0, 1]`.
    pub cfl: f64,
}

/// One time sample at the three monitored terminals.
///
/// Terms: PH-07-068
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrosstalkSample {
    /// Time in second.
    pub time: Time<f64>,
    /// Aggressor voltage at the near (source) end, V.
    pub aggressor_near: Voltage<f64>,
    /// Victim voltage at the near end, V.
    pub victim_near: Voltage<f64>,
    /// Victim voltage at the far end, V.
    pub victim_far: Voltage<f64>,
}

/// Near-end coupling coefficient `K_NE = ¼ (C_m/C + L_m/L)` of a weak-coupling uniform line.
///
/// Terms: PH-07-068
pub fn near_end_coefficient(line: &CoupledLine) -> Result<f64, ElectrostaticsError> {
    let (_, l, c, lm, cm) = checked(line)?;
    Ok(0.25 * (cm / c + lm / l))
}

/// Far-end modal difference `C_m/C − L_m/L`; it vanishes for a uniform TEM medium where
/// `C_m/C = L_m/L`, which cancels far-end crosstalk.
///
/// Terms: PH-07-068
pub fn far_end_modal_difference(line: &CoupledLine) -> Result<f64, ElectrostaticsError> {
    let (_, l, c, lm, cm) = checked(line)?;
    Ok(cm / c - lm / l)
}

/// Solves the 2-conductor lossless telegrapher equations in the time domain by explicit FDTD
///
/// `∂V/∂z = −L ∂I/∂t`, `∂I/∂z = −C ∂V/∂t`
///
/// with `L = [[L, L_m], [L_m, L]]` and `C = [[C, −C_m], [−C_m, C]]` (the off-diagonal
/// capacitance is negative because a positive voltage on one line induces negative charge on
/// the other), matched resistive terminations `R = √(L/C)` at both ends of both lines, and a
/// linear step source on line 1. The numerical solution is the T1 model; the T0 closed-form
/// coefficients are the independent checks.
///
/// Terms: PH-07-068
pub fn simulate_crosstalk(
    line: &CoupledLine,
    settings: &CrosstalkSettings,
) -> Result<Vec<CrosstalkSample>, ElectrostaticsError> {
    let (length, l, c, lm, cm) = checked(line)?;
    let vs = finite(
        settings.source_voltage.value(),
        "source voltage must be finite",
    )?;
    let tr = positive(settings.rise_time.value(), "rise time must be positive")?;
    let duration = positive(settings.duration.value(), "duration must be positive")?;
    let cells = settings.cells;
    if cells < 2 {
        return Err(ElectrostaticsError::InvalidParameter(
            "need at least two cells",
        ));
    }
    let cfl = positive(settings.cfl, "Courant factor must be positive")?;
    if cfl > 1.0 {
        return Err(ElectrostaticsError::InvalidParameter(
            "Courant factor must not exceed 1",
        ));
    }

    let dz = length / cells as f64;
    // Largest modal speed is 1/sqrt((L - |Lm|)(C - |Cm|)); dt = cfl dz / v_max.
    let vmax_factor = ((l - lm.abs()) * (c - cm.abs())).sqrt();
    let dt = cfl * dz * vmax_factor;
    let steps = ((duration / dt).ceil() as usize).max(1);

    let det_l = l * l - lm * lm;
    let det_c = c * c - cm * cm;
    let linv = [[l / det_l, -lm / det_l], [-lm / det_l, l / det_l]];
    let cinv = [[c / det_c, cm / det_c], [cm / det_c, c / det_c]];

    let z0 = (l / c).sqrt();
    let scale = dt / dz;

    let mut v = vec![[0.0_f64; 2]; cells + 1];
    let mut i = vec![[0.0_f64; 2]; cells];
    let mut out = Vec::with_capacity(steps + 1);
    out.push(CrosstalkSample {
        time: Time::new(0.0),
        aggressor_near: Voltage::new(0.0),
        victim_near: Voltage::new(0.0),
        victim_far: Voltage::new(0.0),
    });

    for n in 0..steps {
        // 1. Currents on edges at t + dt/2 from voltages at t.
        for k in 0..cells {
            let dv = [v[k + 1][0] - v[k][0], v[k + 1][1] - v[k][1]];
            let dl = mul2(linv, dv);
            i[k][0] -= scale * dl[0];
            i[k][1] -= scale * dl[1];
        }

        // 2. Voltages at t + dt from the new currents.
        let mut next = v.clone();
        for node in 1..cells {
            let di = [i[node][0] - i[node - 1][0], i[node][1] - i[node - 1][1]];
            let dq = mul2(cinv, di);
            next[node][0] -= scale * dq[0];
            next[node][1] -= scale * dq[1];
        }
        // Left boundary: line 1 driven by Vs(t + dt/2) through z0; line 2 matched to ground.
        let t_half = (n as f64 + 0.5) * dt;
        let v_source = ramp(t_half, tr, vs);
        let i_left = [(v_source - v[0][0]) / z0, -v[0][1] / z0];
        let di_left = [i[0][0] - i_left[0], i[0][1] - i_left[1]];
        let dq_left = mul2(cinv, di_left);
        next[0][0] -= scale * dq_left[0];
        next[0][1] -= scale * dq_left[1];

        // Right boundary: both lines matched to ground.
        let i_right = [v[cells][0] / z0, v[cells][1] / z0];
        let di_right = [i_right[0] - i[cells - 1][0], i_right[1] - i[cells - 1][1]];
        let dq_right = mul2(cinv, di_right);
        next[cells][0] -= scale * dq_right[0];
        next[cells][1] -= scale * dq_right[1];

        v = next;
        out.push(CrosstalkSample {
            time: Time::new((n + 1) as f64 * dt),
            aggressor_near: Voltage::new(v[0][0]),
            victim_near: Voltage::new(v[0][1]),
            victim_far: Voltage::new(v[cells][1]),
        });
    }
    Ok(out)
}

fn ramp(t: f64, tr: f64, amplitude: f64) -> f64 {
    if t <= 0.0 {
        0.0
    } else if t >= tr {
        amplitude
    } else {
        amplitude * t / tr
    }
}

fn mul2(m: [[f64; 2]; 2], x: [f64; 2]) -> [f64; 2] {
    [
        m[0][0] * x[0] + m[0][1] * x[1],
        m[1][0] * x[0] + m[1][1] * x[1],
    ]
}

fn checked(line: &CoupledLine) -> Result<(f64, f64, f64, f64, f64), ElectrostaticsError> {
    let length = positive(line.length.value(), "line length must be positive")?;
    let l = positive(
        line.self_inductance.value(),
        "self inductance must be positive",
    )?;
    let c = positive(
        line.self_capacitance.value(),
        "self capacitance must be positive",
    )?;
    let lm = finite(
        line.mutual_inductance.value(),
        "mutual inductance must be finite",
    )?;
    let cm = finite(
        line.mutual_capacitance.value(),
        "mutual capacitance must be finite",
    )?;
    if lm.abs() >= l {
        return Err(ElectrostaticsError::InvalidParameter(
            "mutual inductance must be smaller than self inductance",
        ));
    }
    if cm.abs() >= c {
        return Err(ElectrostaticsError::InvalidParameter(
            "mutual capacitance must be smaller than self capacitance",
        ));
    }
    Ok((length, l, c, lm, cm))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(lm_ratio: f64, cm_ratio: f64) -> CoupledLine {
        let l = InductancePerLength::new(250e-9);
        let c = CapacitancePerLength::new(100e-12);
        CoupledLine {
            length: Length::new(1.0),
            self_inductance: l,
            self_capacitance: c,
            mutual_inductance: InductancePerLength::new(lm_ratio * l.value()),
            mutual_capacitance: CapacitancePerLength::new(cm_ratio * c.value()),
        }
    }

    fn settings() -> CrosstalkSettings {
        let td = 1.0 * (250e-9 * 100e-12_f64).sqrt();
        CrosstalkSettings {
            source_voltage: Voltage::new(1.0),
            rise_time: Time::new(0.05 * td),
            duration: Time::new(4.0 * td),
            cells: 120,
            cfl: 0.5,
        }
    }

    #[test]
    fn weak_coupling_near_end_matches_closed_form() {
        let l = line(0.05, 0.10);
        let trace = simulate_crosstalk(&l, &settings()).unwrap();
        let td = 5.0e-9_f64;
        let (mut sum, mut count) = (0.0_f64, 0usize);
        for s in &trace {
            let t = s.time.value();
            if t > 0.2 * td && t < 1.5 * td {
                sum += s.victim_near.value();
                count += 1;
            }
        }
        let plateau = sum / count as f64;
        let launched = 0.5;
        let k = near_end_coefficient(&l).unwrap();
        let measured = plateau / launched;
        assert!(
            (measured / k - 1.0).abs() < 5e-3,
            "plateau={plateau}, k={k}"
        );
    }

    #[test]
    fn far_end_cancels_for_equal_ratios() {
        let l = line(0.02, 0.02);
        let trace = simulate_crosstalk(&l, &settings()).unwrap();
        let peak = trace
            .iter()
            .map(|s| s.victim_far.value().abs())
            .fold(0.0, f64::max);
        assert!(peak < 1e-3, "far-end peak={peak}");
    }
}
