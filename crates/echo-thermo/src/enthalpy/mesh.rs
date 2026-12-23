//! Finite-volume meshes: uniform Cartesian grids (1 to 3 D) and 1-D radial grids.
//!
//! A mesh is a graph: cells with volumes, interior faces with `area / distance`,
//! and boundary faces. The solver does not depend on the geometry beyond this.
//!
//! Terms: PH-06-002, PH-06-005

use core::ops::{Div, Mul};
use std::f64::consts::PI;

use echo_core::units::{Area, Length, Power, Temperature, Volume};

/// Heat flux, W/m².
///
/// Terms: PH-06-002
pub type HeatFlux = <Power as Div<Area>>::Output;

/// Heat transfer coefficient, W/(m² K).
///
/// Terms: PH-06-002
pub type HeatTransferCoefficient = <Power as Div<<Area as Mul<Temperature>>::Output>>::Output;

/// A boundary condition on a boundary face.
///
/// Terms: PH-06-002
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Boundary {
    /// No heat flow across the face.
    Insulated,
    /// Fixed temperature of the face. The conduction path lies inside the cell.
    Temperature(Temperature),
    /// Prescribed heat flux into the domain.
    HeatFlux(HeatFlux),
    /// Convection to an ambient temperature through a film coefficient.
    Convection {
        /// Film coefficient.
        coefficient: HeatTransferCoefficient,
        /// Ambient temperature.
        ambient: Temperature,
    },
}

/// Boundary face record (SI internally).
#[derive(Clone, Copy, Debug)]
pub(crate) struct BoundaryFace {
    pub cell: usize,
    /// Face area, m².
    pub area: f64,
    /// Distance from the cell centre to the face, m.
    pub half_distance: f64,
    pub condition: Boundary,
}

/// Interior face record (SI internally).
#[derive(Clone, Copy, Debug)]
pub(crate) struct InteriorFace {
    pub a: usize,
    pub b: usize,
    /// Face area divided by the distance between the cell centres, m.
    pub geometry: f64,
}

/// A finite-volume mesh.
///
/// Terms: PH-06-002, PH-06-005
#[derive(Clone, Debug)]
pub struct Mesh {
    pub(crate) volumes: Vec<f64>,
    pub(crate) centers: Vec<[f64; 3]>,
    pub(crate) faces: Vec<InteriorFace>,
    pub(crate) boundaries: Vec<BoundaryFace>,
}

/// Sides of a Cartesian box, in the order `[x-, x+, y-, y+, z-, z+]`.
pub type Sides = [Boundary; 6];

impl Mesh {
    /// Uniform Cartesian grid with `dims` cells of edge `spacing`.
    ///
    /// Use `dims = [n, 1, 1]` for a 1-D problem. The cross-section is then `spacing²`,
    /// and the boundaries on the other sides should be [`Boundary::Insulated`].
    ///
    /// Terms: PH-06-005
    pub fn cartesian(dims: [usize; 3], spacing: Length, sides: Sides) -> Self {
        assert!(
            dims.iter().all(|&n| n >= 1),
            "every dimension needs at least one cell"
        );
        let h = spacing.value();
        assert!(
            h > 0.0 && h.is_finite(),
            "spacing must be positive and finite"
        );
        let [nx, ny, nz] = dims;
        let index = |i: usize, j: usize, k: usize| i + nx * (j + ny * k);
        let n = nx * ny * nz;
        let mut volumes = vec![0.0; n];
        let mut centers = vec![[0.0; 3]; n];
        let mut faces = Vec::new();
        let mut boundaries = Vec::new();
        let area = h * h;
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let c = index(i, j, k);
                    volumes[c] = h * h * h;
                    centers[c] = [
                        (i as f64 + 0.5) * h,
                        (j as f64 + 0.5) * h,
                        (k as f64 + 0.5) * h,
                    ];
                    if i + 1 < nx {
                        faces.push(InteriorFace {
                            a: c,
                            b: index(i + 1, j, k),
                            geometry: area / h,
                        });
                    }
                    if j + 1 < ny {
                        faces.push(InteriorFace {
                            a: c,
                            b: index(i, j + 1, k),
                            geometry: area / h,
                        });
                    }
                    if k + 1 < nz {
                        faces.push(InteriorFace {
                            a: c,
                            b: index(i, j, k + 1),
                            geometry: area / h,
                        });
                    }
                }
            }
        }
        // Boundary faces: one per cell on each side plane.
        for (side, &condition) in sides.iter().enumerate() {
            if condition == Boundary::Insulated {
                continue;
            }
            for k in 0..nz {
                for j in 0..ny {
                    for i in 0..nx {
                        if on_side(side, dims, (i, j, k)) {
                            boundaries.push(BoundaryFace {
                                cell: index(i, j, k),
                                area,
                                half_distance: h / 2.0,
                                condition,
                            });
                        }
                    }
                }
            }
        }
        Self {
            volumes,
            centers,
            faces,
            boundaries,
        }
    }

    /// Spherically symmetric grid. The cells are shells of thickness `radius / n`, and the
    /// outer surface carries `outer`. The centre (r = 0) is a symmetry plane, so it carries no flux.
    ///
    /// Terms: PH-06-005
    pub fn sphere(n: usize, radius: Length, outer: Boundary) -> Self {
        let h = radius.value() / n as f64;
        let r_face = |i: usize| i as f64 * h;
        let volumes = (0..n)
            .map(|i| 4.0 * PI / 3.0 * (r_face(i + 1).powi(3) - r_face(i).powi(3)))
            .collect();
        let centers = (0..n).map(|i| [(i as f64 + 0.5) * h, 0.0, 0.0]).collect();
        let faces = (0..n.saturating_sub(1))
            .map(|i| InteriorFace {
                a: i,
                b: i + 1,
                geometry: 4.0 * PI * r_face(i + 1).powi(2) / h,
            })
            .collect();
        let boundaries = radial_outer(n, 4.0 * PI * radius.value().powi(2), h, outer);
        Self {
            volumes,
            centers,
            faces,
            boundaries,
        }
    }

    /// Axisymmetric cylinder of radius `radius` and depth `depth` (the axis is at r = 0).
    ///
    /// Terms: PH-06-005
    pub fn cylinder(n: usize, radius: Length, depth: Length, outer: Boundary) -> Self {
        let h = radius.value() / n as f64;
        let d = depth.value();
        let r_face = |i: usize| i as f64 * h;
        let volumes = (0..n)
            .map(|i| PI * d * (r_face(i + 1).powi(2) - r_face(i).powi(2)))
            .collect();
        let centers = (0..n).map(|i| [(i as f64 + 0.5) * h, 0.0, 0.0]).collect();
        let faces = (0..n.saturating_sub(1))
            .map(|i| InteriorFace {
                a: i,
                b: i + 1,
                geometry: 2.0 * PI * r_face(i + 1) * d / h,
            })
            .collect();
        let boundaries = radial_outer(n, 2.0 * PI * radius.value() * d, h, outer);
        Self {
            volumes,
            centers,
            faces,
            boundaries,
        }
    }

    /// Number of cells.
    pub fn cell_count(&self) -> usize {
        self.volumes.len()
    }

    /// Volume of a cell.
    pub fn volume(&self, cell: usize) -> Volume {
        Volume::new(self.volumes[cell])
    }

    /// Centre of a cell (x, y, z). Radial grids use x as r and set y = z = 0.
    pub fn center(&self, cell: usize) -> [Length; 3] {
        let c = self.centers[cell];
        [Length::new(c[0]), Length::new(c[1]), Length::new(c[2])]
    }
}

/// Whether the cell `(i, j, k)` lies on box side `side` (order `[x-, x+, y-, y+, z-, z+]`).
fn on_side(side: usize, dims: [usize; 3], (i, j, k): (usize, usize, usize)) -> bool {
    let at = [i, j, k];
    let axis = side / 2;
    if side % 2 == 0 {
        at[axis] == 0
    } else {
        at[axis] + 1 == dims[axis]
    }
}

/// Outer boundary faces of a 1-D radial grid (the last cell).
fn radial_outer(n: usize, area: f64, h: f64, outer: Boundary) -> Vec<BoundaryFace> {
    if outer == Boundary::Insulated {
        return Vec::new();
    }
    vec![BoundaryFace {
        cell: n - 1,
        area,
        half_distance: h / 2.0,
        condition: outer,
    }]
}
