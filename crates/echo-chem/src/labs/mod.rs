//! Phenomenon labs of this crate (ADR-0008).

use echo_lab::Lab;

pub mod battery_ageing;
pub mod blast_visuals;
pub mod bonding;
pub mod electro_surface;
pub mod existing_s12_a;
pub mod existing_s12_b;
pub mod fire_dynamics;
pub mod flame_phenomena;
pub mod reactions;
pub mod room_fire;
pub mod separations;
pub mod solutions;

/// All labs of this crate.
pub fn labs() -> Vec<Lab> {
    let mut all = Vec::new();
    all.extend(battery_ageing::labs());
    all.extend(blast_visuals::labs());
    all.extend(bonding::labs());
    all.extend(electro_surface::labs());
    all.extend(existing_s12_a::labs());
    all.extend(existing_s12_b::labs());
    all.extend(fire_dynamics::labs());
    all.extend(flame_phenomena::labs());
    all.extend(reactions::labs());
    all.extend(room_fire::labs());
    all.extend(separations::labs());
    all.extend(solutions::labs());
    all
}
