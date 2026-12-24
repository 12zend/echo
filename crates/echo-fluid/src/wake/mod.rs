//! Flow past a circular cylinder: boundary layer, vorticity, and the wake.
//!
//! - [`blasius`]: the Blasius similarity solution of the laminar flat-plate boundary layer
//!   (PH-05-008 T1, used as an independent check of the wall shear).
//! - [`vorticity`]: the z-vorticity ω = ∂v/∂x − ∂u/∂y of a 2-D cell-centred velocity field
//!   (PH-05-006 T0 diagnostic; vortex cores are checked against Lamb–Oseen, PH-05-005 T1).
//! - [`cylinder`]: a circular cylinder as a Darcy resistance inside the incompressible MAC
//!   solver, in a periodic channel driven by a body force. It gives the drag, the momentum
//!   budget and the recirculation length behind the cylinder.
//!
//! The cylinder is a resistance term (K dt may be arbitrarily large), so its boundary is a
//! staircase of cells (see PH-05-026). The channel walls add blockage, which the caller must
//! report alongside any drag value.
//!
//! Terms: PH-05-003, PH-05-005, PH-05-006, PH-05-008, PH-05-009, PH-05-010, PH-05-011

pub mod blasius;
pub mod cylinder;
pub mod vorticity;
