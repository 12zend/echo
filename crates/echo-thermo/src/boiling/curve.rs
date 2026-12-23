//! 沸騰曲線と熱流束・温度で指定した経路（PH-06-043・020）。
//!
//! 沸騰曲線は、壁過熱度 `ΔT = T_w − T_sat` に対して次の区分で与える。
//! 1. 沸騰前の自然対流（`ΔT < ΔT_ONB`）。
//! 2. ローゼナウの核沸騰（`ΔT_ONB <= ΔT <= ΔT_CHF`）。
//! 3. 遷移沸騰：`(ΔT_CHF, q''_CHF)` から `(ΔT_Leid, q''_min)` の線形補間。
//!    負の傾きをもつため、温度制御では到達できるが熱流束制御では不安定。
//! 4. ブロムリーの膜沸騰（`ΔT > ΔT_Leid`）。ライデンフロスト点は
//!    `q''_film(ΔT_Leid) = q''_min` を満たす温度として定義する。
//!
//! 熱流束制御では、核沸騰側（下側の分岐）で `q''_CHF` を超えると膜沸騰へ跳び、
//! 膜沸騰側で `q''_min` を下回ると核沸騰側へ戻る（ヒステリシス）。
//! 温度制御では遷移沸騰も含めて単一の曲線を連続にたどる。
//!
//! 相関式と係数は unverified（[`super::correlations`] を参照）。
//!
//! Terms: PH-06-043, PH-06-020

use echo_core::units::Temperature;

use super::correlations::{
    BoilingConstants, BoilingFluid, HeatedSurface, bromley_film_heat_flux, leidenfrost_superheat,
    natural_convection_heat_flux, rohsenow_heat_flux, rohsenow_superheat, zuber_chf,
    zuber_minimum_flux,
};
use super::{BoilingError, HeatFlux, HeatTransferCoefficient};

/// The model parameters used to build a boiling curve.
///
/// Terms: PH-06-043
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoilingModel {
    /// Fluid properties.
    ///
    /// Terms: PH-06-043
    pub fluid: BoilingFluid,
    /// Surface and correlation coefficients.
    ///
    /// Terms: PH-06-043
    pub surface: HeatedSurface,
    /// Physical constants and Zuber coefficients.
    ///
    /// Terms: PH-06-043
    pub constants: BoilingConstants,
}

/// Boiling heat-transfer regime.
///
/// Terms: PH-06-043
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoilingRegime {
    /// Natural convection before onset of nucleate boiling.
    ///
    /// Terms: PH-06-043
    NaturalConvection,
    /// Nucleate boiling (Rohsenow).
    ///
    /// Terms: PH-06-043
    Nucleate,
    /// Transition boiling between CHF and the Leidenfrost point.
    ///
    /// Terms: PH-06-043
    Transition,
    /// Film boiling (Bromley).
    ///
    /// Terms: PH-06-043
    Film,
}

/// State on the boiling curve at a given superheat.
///
/// Terms: PH-06-043
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoilingState {
    /// Regime at this superheat.
    ///
    /// Terms: PH-06-043
    pub regime: BoilingRegime,
    /// Wall superheat `T_w − T_sat`, K.
    ///
    /// Terms: PH-06-043
    pub superheat: Temperature,
    /// Heat flux, W/m².
    ///
    /// Terms: PH-06-043
    pub heat_flux: HeatFlux,
    /// Effective heat-transfer coefficient `q''/ΔT`, W/(m² K); zero at ΔT = 0.
    ///
    /// Terms: PH-06-043
    pub heat_transfer_coefficient: HeatTransferCoefficient,
}

/// Stable branch held when the heat flux is prescribed.
///
/// Terms: PH-06-043
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StableBranch {
    /// Natural convection or nucleate boiling branch.
    ///
    /// Terms: PH-06-043
    Nucleate,
    /// Film boiling branch.
    ///
    /// Terms: PH-06-043
    Film,
}

/// Equilibrium state under prescribed heat flux, including the branch held.
///
/// Terms: PH-06-043
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FluxControlledState {
    /// Branch held after applying the hysteresis rule.
    ///
    /// Terms: PH-06-043
    pub branch: StableBranch,
    /// Boiling state on that branch.
    ///
    /// Terms: PH-06-043
    pub state: BoilingState,
}

/// Boiling curve with precomputed onset, CHF and Leidenfrost points.
///
/// Terms: PH-06-043
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoilingCurve {
    model: BoilingModel,
    onset_superheat: Temperature,
    onset_flux: HeatFlux,
    chf_superheat: Temperature,
    chf_flux: HeatFlux,
    leidenfrost_superheat: Temperature,
    minimum_flux: HeatFlux,
}

const DISCONTINUITY_TOL: f64 = 1.0e-12;

fn solve_increasing<F>(
    quantity: &'static str,
    mut lo: f64,
    mut hi: f64,
    target: f64,
    f: F,
) -> Result<f64, BoilingError>
where
    F: Fn(f64) -> Result<f64, BoilingError>,
{
    let flo = f(lo)? - target;
    let fhi = f(hi)? - target;
    if flo > 0.0 || fhi < 0.0 {
        return Err(BoilingError::NoBracket { quantity });
    }
    if flo == 0.0 {
        return Ok(lo);
    }
    if fhi == 0.0 {
        return Ok(hi);
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        let fm = f(mid)? - target;
        if fm == 0.0 || (hi - lo) < DISCONTINUITY_TOL {
            return Ok(mid);
        }
        if fm < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

impl BoilingCurve {
    /// Builds the curve and its switching points.
    ///
    /// # Errors
    ///
    /// Returns [`BoilingError::OutOfRange`] for invalid properties and
    /// [`BoilingError::NoBracket`] if the onset or Leidenfrost point cannot be
    /// bracketed or the switching points are not ordered.
    ///
    /// Terms: PH-06-043
    pub fn new(model: BoilingModel) -> Result<Self, BoilingError> {
        let chf_flux = zuber_chf(&model.fluid, &model.constants)?;
        let minimum_flux = zuber_minimum_flux(&model.fluid, &model.constants)?;
        let chf_superheat =
            rohsenow_superheat(&model.fluid, &model.surface, &model.constants, chf_flux)?;
        let leidenfrost_superheat =
            leidenfrost_superheat(&model.fluid, &model.surface, &model.constants)?;
        if chf_flux.value() <= minimum_flux.value() {
            return Err(BoilingError::OutOfRange {
                quantity: "critical heat flux",
                bound: "q_chf > q_min",
            });
        }
        if chf_superheat.value() >= leidenfrost_superheat.value() {
            return Err(BoilingError::NoBracket {
                quantity: "boiling transition interval",
            });
        }
        // Onset: equality of natural convection and Rohsenow nucleate boiling.
        let onset_superheat = solve_increasing(
            "onset of nucleate boiling superheat",
            1.0e-6,
            chf_superheat.value(),
            0.0,
            |dt| {
                let nat = natural_convection_heat_flux(
                    &model.fluid,
                    &model.surface,
                    &model.constants,
                    Temperature::new(dt),
                )?
                .value();
                let nuc = rohsenow_heat_flux(
                    &model.fluid,
                    &model.surface,
                    &model.constants,
                    Temperature::new(dt),
                )?
                .value();
                if nat <= 0.0 || nuc <= 0.0 {
                    return Err(BoilingError::NoBracket {
                        quantity: "onset of nucleate boiling",
                    });
                }
                Ok((nuc / nat).ln())
            },
        )?;
        if !(onset_superheat > 0.0 && onset_superheat < chf_superheat.value()) {
            return Err(BoilingError::NoBracket {
                quantity: "onset of nucleate boiling superheat",
            });
        }
        let onset_flux = natural_convection_heat_flux(
            &model.fluid,
            &model.surface,
            &model.constants,
            Temperature::new(onset_superheat),
        )?;
        Ok(Self {
            model,
            onset_superheat: Temperature::new(onset_superheat),
            onset_flux,
            chf_superheat,
            chf_flux,
            leidenfrost_superheat,
            minimum_flux,
        })
    }

    /// The model parameters.
    ///
    /// Terms: PH-06-043
    pub fn model(&self) -> &BoilingModel {
        &self.model
    }

    /// Superheat at onset of nucleate boiling, K.
    ///
    /// Terms: PH-06-043
    pub fn onset_superheat(&self) -> Temperature {
        self.onset_superheat
    }

    /// Heat flux at onset of nucleate boiling, W/m².
    ///
    /// Terms: PH-06-043
    pub fn onset_flux(&self) -> HeatFlux {
        self.onset_flux
    }

    /// Superheat at critical heat flux, K.
    ///
    /// Terms: PH-06-043
    pub fn chf_superheat(&self) -> Temperature {
        self.chf_superheat
    }

    /// Critical heat flux, W/m².
    ///
    /// Terms: PH-06-043
    pub fn chf_flux(&self) -> HeatFlux {
        self.chf_flux
    }

    /// Leidenfrost superheat, K.
    ///
    /// Terms: PH-06-043
    pub fn leidenfrost_superheat(&self) -> Temperature {
        self.leidenfrost_superheat
    }

    /// Minimum heat flux at the Leidenfrost point, W/m².
    ///
    /// Terms: PH-06-043
    pub fn minimum_flux(&self) -> HeatFlux {
        self.minimum_flux
    }

    /// Evaluates the temperature-controlled boiling curve at `delta_t`.
    ///
    /// This is the path followed when the wall temperature is prescribed: the
    /// transition regime is traversed continuously.
    ///
    /// # Errors
    ///
    /// Returns [`BoilingError::OutOfRange`] for negative or non-finite superheat.
    ///
    /// Terms: PH-06-043
    pub fn state_at_superheat(&self, delta_t: Temperature) -> Result<BoilingState, BoilingError> {
        let dt = delta_t.value();
        if dt.is_nan() || dt < 0.0 {
            return Err(BoilingError::OutOfRange {
                quantity: "wall superheat",
                bound: "delta_t >= 0",
            });
        }
        let onset = self.onset_superheat.value();
        let chf_dt = self.chf_superheat.value();
        let leid_dt = self.leidenfrost_superheat.value();
        let (regime, flux) = if dt < onset {
            (
                BoilingRegime::NaturalConvection,
                natural_convection_heat_flux(
                    &self.model.fluid,
                    &self.model.surface,
                    &self.model.constants,
                    delta_t,
                )?
                .value(),
            )
        } else if dt <= chf_dt {
            (
                BoilingRegime::Nucleate,
                rohsenow_heat_flux(
                    &self.model.fluid,
                    &self.model.surface,
                    &self.model.constants,
                    delta_t,
                )?
                .value(),
            )
        } else if dt <= leid_dt {
            let q_chf = self.chf_flux.value();
            let q_min = self.minimum_flux.value();
            let frac = (dt - chf_dt) / (leid_dt - chf_dt);
            (BoilingRegime::Transition, q_chf + (q_min - q_chf) * frac)
        } else {
            (
                BoilingRegime::Film,
                bromley_film_heat_flux(
                    &self.model.fluid,
                    &self.model.surface,
                    &self.model.constants,
                    delta_t,
                )?
                .value(),
            )
        };
        let h = if dt > 0.0 { flux / dt } else { 0.0 };
        Ok(BoilingState {
            regime,
            superheat: delta_t,
            heat_flux: HeatFlux::new(flux),
            heat_transfer_coefficient: HeatTransferCoefficient::new(h),
        })
    }

    fn lower_branch_state(&self, flux: HeatFlux) -> Result<BoilingState, BoilingError> {
        let q = flux.value();
        if q <= self.onset_flux.value() {
            let dt = solve_increasing(
                "natural-convection superheat",
                0.0,
                self.onset_superheat.value(),
                q,
                |x| {
                    Ok(natural_convection_heat_flux(
                        &self.model.fluid,
                        &self.model.surface,
                        &self.model.constants,
                        Temperature::new(x),
                    )?
                    .value())
                },
            )?;
            self.state_at_superheat(Temperature::new(dt))
        } else {
            let dt = rohsenow_superheat(
                &self.model.fluid,
                &self.model.surface,
                &self.model.constants,
                flux,
            )?;
            self.state_at_superheat(dt)
        }
    }

    fn film_branch_state(
        &self,
        flux: HeatFlux,
        minimum_dt: f64,
    ) -> Result<BoilingState, BoilingError> {
        let q = flux.value();
        let mut lo = minimum_dt;
        let f_lo = bromley_film_heat_flux(
            &self.model.fluid,
            &self.model.surface,
            &self.model.constants,
            Temperature::new(lo),
        )?
        .value()
            - q;
        if f_lo > 0.0 {
            // For q below the minimum flux the film branch is not used.
            return Err(BoilingError::NoBracket {
                quantity: "film-boiling superheat",
            });
        }
        let mut hi = (lo * 2.0).max(lo + 1.0);
        let mut f_hi = bromley_film_heat_flux(
            &self.model.fluid,
            &self.model.surface,
            &self.model.constants,
            Temperature::new(hi),
        )?
        .value()
            - q;
        let mut expansions = 0;
        while f_hi < 0.0 {
            lo = hi;
            hi *= 2.0;
            expansions += 1;
            if expansions > 30 || hi > 1.0e5 {
                return Err(BoilingError::NoBracket {
                    quantity: "film-boiling superheat",
                });
            }
            f_hi = bromley_film_heat_flux(
                &self.model.fluid,
                &self.model.surface,
                &self.model.constants,
                Temperature::new(hi),
            )?
            .value()
                - q;
        }
        let dt = solve_increasing("film-boiling superheat", lo, hi, q, |x| {
            Ok(bromley_film_heat_flux(
                &self.model.fluid,
                &self.model.surface,
                &self.model.constants,
                Temperature::new(x),
            )?
            .value())
        })?;
        self.state_at_superheat(Temperature::new(dt))
    }

    /// Equilibrium state for a prescribed heat flux on the currently held branch.
    ///
    /// If `branch == Nucleate` and `flux > q''_CHF`, the state jumps to the
    /// film branch. If `branch == Film` and `flux < q''_min`, it jumps back to
    /// the lower branch. Between these limits the held branch is retained.
    ///
    /// # Errors
    ///
    /// Returns [`BoilingError::OutOfRange`] for negative flux and
    /// [`BoilingError::NoBracket`] if a branch solution cannot be bracketed.
    ///
    /// Terms: PH-06-043
    pub fn equilibrium_at_flux(
        &self,
        flux: HeatFlux,
        branch: StableBranch,
    ) -> Result<FluxControlledState, BoilingError> {
        let q = flux.value();
        if q.is_nan() || q < 0.0 {
            return Err(BoilingError::OutOfRange {
                quantity: "heat flux",
                bound: "q >= 0",
            });
        }
        let chf = self.chf_flux.value();
        let q_min = self.minimum_flux.value();
        let film_min_dt = self.leidenfrost_superheat.value();
        match branch {
            StableBranch::Nucleate => {
                if q <= chf {
                    Ok(FluxControlledState {
                        branch: StableBranch::Nucleate,
                        state: self.lower_branch_state(flux)?,
                    })
                } else {
                    let state = self.film_branch_state(flux, film_min_dt)?;
                    Ok(FluxControlledState {
                        branch: StableBranch::Film,
                        state,
                    })
                }
            }
            StableBranch::Film => {
                if q >= q_min {
                    let state = self.film_branch_state(flux, film_min_dt)?;
                    Ok(FluxControlledState {
                        branch: StableBranch::Film,
                        state,
                    })
                } else {
                    Ok(FluxControlledState {
                        branch: StableBranch::Nucleate,
                        state: self.lower_branch_state(flux)?,
                    })
                }
            }
        }
    }
}

/// Path under temperature control: one state per prescribed superheat.
///
/// # Errors
///
/// Propagates [`BoilingCurve::state_at_superheat`].
///
/// Terms: PH-06-043
pub fn temperature_controlled_path(
    curve: &BoilingCurve,
    superheats: &[Temperature],
) -> Result<Vec<BoilingState>, BoilingError> {
    superheats
        .iter()
        .map(|&dt| curve.state_at_superheat(dt))
        .collect()
}

/// Path under heat-flux control: branch tracking with jumps at CHF and `q''_min`.
///
/// The first flux uses `initial_branch`; each subsequent state starts from the
/// branch held after the previous step.
///
/// # Errors
///
/// Propagates [`BoilingCurve::equilibrium_at_flux`].
///
/// Terms: PH-06-043
pub fn flux_controlled_path(
    curve: &BoilingCurve,
    fluxes: &[HeatFlux],
    initial_branch: StableBranch,
) -> Result<Vec<FluxControlledState>, BoilingError> {
    let mut branch = initial_branch;
    let mut path = Vec::with_capacity(fluxes.len());
    for &flux in fluxes {
        let state = curve.equilibrium_at_flux(flux, branch)?;
        branch = state.branch;
        path.push(state);
    }
    Ok(path)
}
