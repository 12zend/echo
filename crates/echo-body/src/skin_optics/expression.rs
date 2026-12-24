//! Facial expression (PH-15-041): linear blendshape displacement of the skin
//! from expression-muscle activation.
//!
//! T0 model of the card: `d = sum_i w_i D_i`, with force and skin stiffness
//! scaling the displacement in the lab scene.
//!
//! Terms: PH-15-041

use echo_core::units::Length;

/// Linear blendshape displacement magnitude for one action unit:
/// `d = w * (F_scale / k_scale) * D_i`.
///
/// `unit_displacement` is the AU's unit displacement at unit activation and
/// nominal force/stiffness.
///
/// Terms: PH-15-041
pub fn blendshape_displacement(
    activation: f64,
    muscle_force_scale: f64,
    skin_stiffness_scale: f64,
    unit_displacement: Length,
) -> Length {
    let stiffness = skin_stiffness_scale.max(1.0e-9);
    Length::new(activation * muscle_force_scale * unit_displacement.value() / stiffness)
}

/// A small set of named action units and their directions on the 2D face
/// patch. The signs are screen directions: +y is downward, +x is right.
///
/// Terms: PH-15-041
pub fn au_offset(
    au: ActionUnit,
    w: f64,
    force_scale: f64,
    stiffness_scale: f64,
    unit_displacement: Length,
) -> (f64, f64) {
    let (dx, dy) = match au {
        ActionUnit::MouthLift => (0.4, -1.0),
        ActionUnit::BrowRaise => (0.0, -0.8),
        ActionUnit::BrowLower => (0.0, 0.8),
        ActionUnit::EyeSquint => (0.5, 0.1),
    };
    let d = blendshape_displacement(w, force_scale, stiffness_scale, unit_displacement).value();
    (dx * d, dy * d)
}

/// Expressions used by the face lab.
///
/// Terms: PH-15-041
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActionUnit {
    /// AU12: lift the mouth corners.
    MouthLift,
    /// AU1/2: raise the brows.
    BrowRaise,
    /// AU4: lower the brows.
    BrowLower,
    /// AU6: squint/raise the cheeks.
    EyeSquint,
}
