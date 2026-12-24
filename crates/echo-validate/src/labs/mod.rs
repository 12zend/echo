//! Phenomenon labs of this crate (ADR-0008).

use echo_lab::Lab;

pub mod existing_s30_a;
pub mod foundations_a;
pub mod foundations_b;
pub mod model_distinctions;
pub mod numerics_a;
pub mod numerics_b;
pub mod numerics_c;

/// All labs of this crate.
pub fn labs() -> Vec<Lab> {
    let mut all = Vec::new();
    all.extend(existing_s30_a::labs());
    all.extend(foundations_a::labs());
    all.extend(foundations_b::labs());
    all.extend(model_distinctions::labs());
    all.extend(numerics_a::labs());
    all.extend(numerics_b::labs());
    all.extend(numerics_c::labs());
    all
}
