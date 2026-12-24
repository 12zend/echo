//! Phenomenon labs of this crate (ADR-0008).

use echo_lab::Lab;

pub mod crystals_plasmon;
pub mod existing_s08_a;
pub mod existing_s08_b;
pub mod existing_s08_c;
pub mod existing_s08_d;
pub mod luminescence;
pub mod nonlinear;
pub mod scattering;

/// All labs of this crate.
pub fn labs() -> Vec<Lab> {
    let mut all = Vec::new();
    all.extend(crystals_plasmon::labs());
    all.extend(existing_s08_a::labs());
    all.extend(existing_s08_b::labs());
    all.extend(existing_s08_c::labs());
    all.extend(existing_s08_d::labs());
    all.extend(luminescence::labs());
    all.extend(nonlinear::labs());
    all.extend(scattering::labs());
    all
}
