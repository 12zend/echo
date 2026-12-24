//! `echo-observer` — Observers: camera (lens, shutter, sensor, RAW/ISP), eye, microphone.
//!
//! 担当分野: §20 計測、§28 撮像装置（`docs/01_architecture.md` §11）。

pub mod aberrations;
pub mod labs;
pub mod quantum_measurement;
pub mod recording;

pub mod camera;
pub mod lens;
pub mod lens_camera;
pub mod measurement;
pub mod output;
pub mod sensor;
