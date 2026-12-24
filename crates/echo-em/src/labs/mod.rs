//! Phenomenon labs of this crate (ADR-0008).

use echo_lab::Lab;

pub mod discharges;
pub mod electrostatics;
pub mod existing_s07_a;
pub mod existing_s07_b;
pub mod existing_s07_c;
pub mod magnetic_media;
pub mod mhd;
pub mod semiconductors;

/// All labs of this crate.
pub fn labs() -> Vec<Lab> {
    let mut all = Vec::new();
    all.extend(discharges::labs());
    all.extend(electrostatics::labs());
    all.extend(existing_s07_a::labs());
    all.extend(existing_s07_b::labs());
    all.extend(existing_s07_c::labs());
    all.extend(magnetic_media::labs());
    all.extend(mhd::labs());
    all.extend(semiconductors::labs());
    all
}
