//! Phenomenon labs of this crate (ADR-0008).

use echo_lab::Lab;

pub mod body_senses;
pub mod depth_attention;
pub mod eye_optics;
pub mod hearing;
pub mod photoreception;
pub mod spatial_vision;
pub mod temporal_vision;

/// All labs of this crate.
pub fn labs() -> Vec<Lab> {
    let mut all = Vec::new();
    all.extend(body_senses::labs());
    all.extend(depth_attention::labs());
    all.extend(eye_optics::labs());
    all.extend(hearing::labs());
    all.extend(photoreception::labs());
    all.extend(spatial_vision::labs());
    all.extend(temporal_vision::labs());
    all
}
