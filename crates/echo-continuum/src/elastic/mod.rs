//! Elasticity: linear isotropic and orthotropic constitutive laws, tetrahedral
//! finite elements, finite-deformation Neo-Hookean rubber, beams, buckling,
//! elastica, Lamé cylinder and stress concentration.
//!
//! The reference implementations use `f64` throughout (AGENTS.md §4).
//!
//! Terms: PH-04-001, PH-04-012, PH-04-013, PH-04-028, PH-04-042, PH-04-043,
//! PH-04-044

pub mod analytic;
pub mod beam;
pub mod elastica;
pub mod fem;
pub mod hyperelastic;
pub mod material;
pub mod quadratic;
pub mod units;

pub use analytic::{
    CylinderEndCondition, KirschHole, LameCylinder, PolarStress,
    elliptical_hole_stress_concentration,
};
pub use beam::{
    BeamSection, BeamSolution, EndCondition, RECTANGULAR_SHEAR_CORRECTION,
    cantilever_euler_bernoulli_deflection, cantilever_timoshenko_deflection, euler_buckling_load,
    simply_supported_buckling_load, simply_supported_euler_bernoulli_deflection,
    simply_supported_timoshenko_deflection, solve_cantilever_beam, solve_simply_supported_beam,
};
pub use elastica::{
    ElasticaState, complete_elliptic_e, complete_elliptic_k, elastica_shape,
    pinned_elastica_from_k, pinned_elastica_from_load, pinned_elastica_from_shortening,
};
pub use fem::{
    LinearSolution, PcgReport, SolveOptions, SparseMatrix, TetMesh,
    preconditioned_conjugate_gradient, solve_linear_elasticity,
};
pub use hyperelastic::{
    HyperelasticOptions, HyperelasticSolution, NeoHookean, UniaxialState, solve_neo_hookean,
    uniaxial_incompressible,
};
pub use material::{ElasticError, Stiffness, Strain, Stress, zener_anisotropy};
pub use quadratic::{
    DynamicState, EigenOptions, Eigenmode, MassKind, NewmarkIntegrator, NewmarkOptions, QuadFace,
    QuadMesh, QuadraticSolution, RayleighDamping, assemble_consistent_mass, assemble_lumped_mass,
    assemble_quadratic_stiffness, body_force_loads, plate_with_hole_mesh,
    quarter_plate_with_hole_mesh, solve_quadratic_eigenmodes, solve_quadratic_elasticity,
    surface_pressure_loads, surface_traction_loads,
};
pub use units::{
    AxialRigidity, FlexuralRigidity, Inertia, LineLoad, Ratio, SecondMomentOfArea, ShearRigidity,
};
