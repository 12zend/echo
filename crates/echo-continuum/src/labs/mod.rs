//! Phenomenon labs of this crate (ADR-0008).

use echo_lab::Lab;

pub mod existing_s04_a;
pub mod existing_s04_b;
pub mod fracture_modes;
pub mod granular_flow;
pub mod metallurgy;
pub mod porous_drying;

/// All labs of this crate.
pub fn labs() -> Vec<Lab> {
    let mut all = Vec::new();
    all.extend(existing_s04_a::labs());
    all.extend(existing_s04_b::labs());
    all.extend(fracture_modes::labs());
    all.extend(granular_flow::labs());
    all.extend(metallurgy::labs());
    all.extend(porous_drying::labs());
    all
}
