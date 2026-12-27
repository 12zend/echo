//! Bodies and columns of air that vibrate, and what makes it visible: blur, flames, dust, ripples.
//!
//! Terms: PH-17-011, PH-17-012, PH-17-023, PH-17-035, PH-17-036, PH-17-038

use echo_light::integrator::Primitive;
use echo_light::integrator::extended::ToLocal;

use crate::shapes::{Surf, v};
use crate::stuff;

mod drum;
mod fork;
mod strings;
mod tubes;

pub(super) use drum::DRUM_HEAD;
pub(super) use fork::TUNING_FORK_WATER;
pub(super) use strings::GUITAR_STRING;
pub(super) use tubes::{KUNDT_TUBE, RUBENS_TUBE};

/// Top of a table of oak boards, 1.6 × 1.2 m and 2 mm above the ground of the entry, that the things
/// stand on.
fn table(seed: u64) -> Result<Vec<Primitive>, String> {
    (0..8u64)
        .map(|i| {
            let z = -0.6 + 0.15 * i as f64;
            // Boards of one tree differ: each is cut from another place of it.
            let far = 3.0 * (i + seed) as f64;
            let mut m = stuff::oak(0.35, 470 + i as u32)?;
            m = m.placed(&ToLocal {
                translation: v(far, 0.13 * far, 0.0),
                ..ToLocal::identity()
            });
            Surf::block(
                v(-0.8, -0.02, z + 0.0004),
                v(0.8, 0.002, z + 0.1496),
                0.0008,
            )
            .with(m)
        })
        .collect()
}

fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}
