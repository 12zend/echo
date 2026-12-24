//! Phenomenon labs of this crate (ADR-0008).

use echo_lab::Lab;

pub mod circulation;
pub mod face_voice;
pub mod musculoskeletal;
pub mod regulation;
pub mod skin_optics;

/// All labs of this crate.
pub fn labs() -> Vec<Lab> {
    let mut all = Vec::new();
    all.extend(circulation::labs());
    all.extend(face_voice::labs());
    all.extend(musculoskeletal::labs());
    all.extend(regulation::labs());
    all.extend(skin_optics::labs());
    all
}
