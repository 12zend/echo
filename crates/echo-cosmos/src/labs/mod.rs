//! Phenomenon labs of this crate (ADR-0008).

use echo_lab::Lab;

pub mod compact;
pub mod cosmology;
pub mod existing_s18_a;
pub mod existing_s18_b;
pub mod solar_system;
pub mod stellar;

/// All labs of this crate.
pub fn labs() -> Vec<Lab> {
    let mut all = Vec::new();
    all.extend(compact::labs());
    all.extend(cosmology::labs());
    all.extend(existing_s18_a::labs());
    all.extend(existing_s18_b::labs());
    all.extend(solar_system::labs());
    all.extend(stellar::labs());
    all
}
