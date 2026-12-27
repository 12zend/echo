//! Waves that travel: ripples in a tank, shock waves in air, and what loud sound does to matter.

#[path = "fronts_gas.rs"]
mod gas;
#[path = "fronts_ripples.rs"]
mod ripples;
#[path = "fronts_shocks.rs"]
mod shocks;

pub(super) use ripples::{DOPPLER, REFRACTION, TANK};
pub(super) use shocks::{BULLET, CONE, DIAMONDS};

fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}
