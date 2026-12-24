//! Phenomenon labs of this crate (ADR-0008).

use echo_lab::Lab;

pub mod contact_motion;
pub mod existing_s03_a;
pub mod existing_s03_b;
pub mod existing_s03_c;
pub mod kinematics;
pub mod wear;

/// All labs of this crate.
pub fn labs() -> Vec<Lab> {
    let mut all = Vec::new();
    all.extend(contact_motion::labs());
    all.extend(existing_s03_a::labs());
    all.extend(existing_s03_b::labs());
    all.extend(existing_s03_c::labs());
    all.extend(kinematics::labs());
    all.extend(wear::labs());
    all
}
