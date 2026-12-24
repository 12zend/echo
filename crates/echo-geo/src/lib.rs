//! `echo-geo` — Earth, geology and landforms (procedural only, no real map data).
//!
//! 担当分野: §13 地球・地質（`docs/01_architecture.md` §11）。
//!
//! 最小版の手続き地形（T-0091）：
//!
//! 1. [`legendre`]：完全正規化した陪ルジャンドル関数と実数の球面調和関数（正規直交）。
//! 2. [`field`]：次数分散 `C_ℓ ∝ ℓ^-β` のガウス確率場（シードと次数・順序から直接引く乱数）。
//! 3. [`hypsometry`]：地球の高度分布（ETOPO1 の面積統計、単調 3 次補間の分位関数）。
//! 4. [`terrain`]：確率場の順位（経験分布関数）を高度分布に写して標高を決める。
//!    方向 → 標高、勾配、海か陸か、を返す。
//!
//! 実在の地図・標高データは使わない（`docs/10_data_policy.md` §1）。入力は公表された統計量だけ。
//!
//! Terms: (planet terrain, card pending)

pub mod labs;
pub mod surface_processes;
pub mod tectonics;
pub mod volcanism;

pub mod aeolian;
pub mod field;
pub mod hypsometry;
pub mod landscape;
pub mod legendre;
pub mod pchip;
pub mod quadrature;
pub mod seismic;
pub mod slope;
pub mod surface_climate;
pub mod terrain;
pub mod volcanic;

pub use field::Field;
pub use hypsometry::Hypsometry;
pub use terrain::{TerrainModel, TerrainParams};
