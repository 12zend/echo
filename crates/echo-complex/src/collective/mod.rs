//! Collective motion and synchronization of many interacting agents.
//!
//! 担当：PH-19-008（同期）、PH-19-009（集団運動）、PH-19-011（渋滞形成）、
//! PH-19-026（同期崩壊）、PH-19-032（引き込み）、PH-19-033（キメラ状態）。
//!
//! Submodules:
//! - [`kuramoto`]: all-to-all Kuramoto phase oscillators, frequency distributions,
//!   critical coupling and the Ott–Antonsen mean-field amplitude.
//! - [`adler`]: the Adler phase-difference equation, phase locking and slip period.
//! - [`chimera`]: non-locally coupled phase oscillators on a ring (chimera states).
//! - [`vicsek`]: the Vicsek flocking model with periodic boundaries.
//! - [`traffic`]: macroscopic LWR traffic flow (Godunov scheme) and the
//!   microscopic Intelligent Driver Model (IDM).

pub mod adler;
pub mod chimera;
pub mod kuramoto;
pub mod traffic;
pub mod vicsek;
