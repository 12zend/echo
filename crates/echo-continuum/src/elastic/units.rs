//! Additional typed SI quantities used by the elasticity module.
//!
//! Terms: PH-04-001, PH-04-012, PH-04-013, PH-04-028

use echo_core::units::{Dim, Quantity};
use typenum::consts::{N2, P1, P2, P3, P4, Z0};

/// Second moment of area, L⁴ (m⁴).
///
/// Terms: PH-04-001, PH-04-012
pub type SecondMomentOfArea<T = f64> = Quantity<Dim<P4, Z0, Z0, Z0, Z0, Z0, Z0>, T>;

/// Flexural rigidity `E I`, M L³ T⁻² (N m²).
///
/// Terms: PH-04-001, PH-04-012, PH-04-013
pub type FlexuralRigidity<T = f64> = Quantity<Dim<P3, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Axial rigidity `E A`, M L T⁻² (N).
///
/// Terms: PH-04-001
pub type AxialRigidity<T = f64> = Quantity<Dim<P1, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Shear rigidity `κ G A`, M L T⁻² (N).
///
/// Terms: PH-04-001
pub type ShearRigidity<T = f64> = Quantity<Dim<P1, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Force per unit length (line load), M T⁻² (N m⁻¹).
///
/// Terms: PH-04-001
pub type LineLoad<T = f64> = Quantity<Dim<Z0, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Moment of inertia of a mass / rotational inertia, M L² (kg m²).
///
/// Terms: PH-04-001
pub type Inertia<T = f64> = Quantity<Dim<P2, P1, Z0, Z0, Z0, Z0, Z0>, T>;

/// Helper alias for a dimensionless ratio (stretch, strain, factor).
pub type Ratio<T = f64> = Quantity<Dim<Z0, Z0, Z0, Z0, Z0, Z0, Z0>, T>;
