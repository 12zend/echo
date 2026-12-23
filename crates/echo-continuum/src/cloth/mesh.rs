//! Planar rest mesh and material coordinates for a thin sheet.
//!
//! `rest` holds the flat material coordinates `(x, y)` in metres. Each
//! triangle stores the inverse rest shape-function matrix used by the
//! membrane finite element and vertex lumped rest areas used as mass
//! quadrature weights and as the integration measure for bending.
//!
//! Terms: PH-04-063

use echo_core::units::Length;

use crate::cloth::ClothError;

/// Triangular sheet mesh with planar rest coordinates.
///
/// Terms: PH-04-063
#[derive(Debug, Clone)]
pub struct TriangularMesh {
    pub(crate) rest: Vec<[f64; 2]>,
    pub(crate) triangles: Vec<[usize; 3]>,
    pub(crate) rest_triangle_area: Vec<f64>,
    /// Rows of `D_m^{-1}` for each triangle, where
    /// `D_m = [p1 - p0, p2 - p0]` (2x2).
    pub(crate) rest_inv_dm: Vec<[[f64; 2]; 2]>,
    pub(crate) vertex_area: Vec<f64>,
    pub(crate) neighbors: Vec<Vec<usize>>,
}

impl TriangularMesh {
    /// Builds a mesh from planar rest coordinates (metres) and triangles.
    ///
    /// Terms: PH-04-063
    pub fn from_triangles(rest: &[[f64; 2]], triangles: &[[usize; 3]]) -> Result<Self, ClothError> {
        if rest.len() < 3 {
            return Err(ClothError::DegenerateMesh(
                "a sheet mesh needs at least three vertices".into(),
            ));
        }
        if triangles.is_empty() {
            return Err(ClothError::DegenerateMesh(
                "a sheet mesh needs at least one triangle".into(),
            ));
        }
        for (i, p) in rest.iter().enumerate() {
            if !p[0].is_finite() || !p[1].is_finite() {
                return Err(ClothError::DegenerateMesh(format!(
                    "vertex {i} has a non-finite rest coordinate"
                )));
            }
        }
        let n = rest.len();
        let mut vertex_area = vec![0.0; n];
        let mut rest_triangle_area = Vec::with_capacity(triangles.len());
        let mut rest_inv_dm = Vec::with_capacity(triangles.len());
        let mut neighbors: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (ti, tri) in triangles.iter().enumerate() {
            let [a, b, c] = *tri;
            if a >= n || b >= n || c >= n {
                return Err(ClothError::DegenerateMesh(format!(
                    "triangle {ti} has an out-of-range vertex index"
                )));
            }
            if a == b || b == c || c == a {
                return Err(ClothError::DegenerateMesh(format!(
                    "triangle {ti} repeats a vertex"
                )));
            }
            let (p0, p1, p2) = (rest[a], rest[b], rest[c]);
            let d1 = [p1[0] - p0[0], p1[1] - p0[1]];
            let d2 = [p2[0] - p0[0], p2[1] - p0[1]];
            let det = d1[0] * d2[1] - d2[0] * d1[1];
            if !det.is_finite() || det.abs() <= 1.0e-24 {
                return Err(ClothError::DegenerateMesh(format!(
                    "triangle {ti} has zero rest area"
                )));
            }
            let inv_det = 1.0 / det;
            // Dm = [[d1.x, d2.x], [d1.y, d2.y]], inverse:
            // [[d2.y, -d2.x], [-d1.y, d1.x]] / det.
            let inv = [
                [d2[1] * inv_det, -d2[0] * inv_det],
                [-d1[1] * inv_det, d1[0] * inv_det],
            ];
            let area = 0.5 * det.abs();
            rest_triangle_area.push(area);
            rest_inv_dm.push(inv);
            for v in [a, b, c] {
                vertex_area[v] += area / 3.0;
            }
            for (u, v) in [(a, b), (b, c), (c, a)] {
                if !neighbors[u].contains(&v) {
                    neighbors[u].push(v);
                }
                if !neighbors[v].contains(&u) {
                    neighbors[v].push(u);
                }
            }
        }
        Ok(Self {
            rest: rest.to_vec(),
            triangles: triangles.to_vec(),
            rest_triangle_area,
            rest_inv_dm,
            vertex_area,
            neighbors,
        })
    }

    /// Builds a structured rectangular grid with `nx` by `ny` cells.
    /// The rest domain is `[0, width] x [0, height]`; every quad is split
    /// into two triangles with a consistent diagonal.
    ///
    /// Terms: PH-04-063
    pub fn rectangular_grid(
        width: Length,
        height: Length,
        nx: usize,
        ny: usize,
    ) -> Result<Self, ClothError> {
        if nx == 0 || ny == 0 {
            return Err(ClothError::DegenerateMesh(
                "grid subdivisions must be at least 1".into(),
            ));
        }
        if width.value() <= 0.0 || height.value() <= 0.0 {
            return Err(ClothError::DegenerateMesh(
                "grid dimensions must be positive".into(),
            ));
        }
        let w = width.value();
        let h = height.value();
        let mut rest = Vec::with_capacity((nx + 1) * (ny + 1));
        for j in 0..=ny {
            for i in 0..=nx {
                rest.push([w * i as f64 / nx as f64, h * j as f64 / ny as f64]);
            }
        }
        let mut triangles = Vec::with_capacity(2 * nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                let a = j * (nx + 1) + i;
                let b = a + 1;
                let c = a + nx + 1;
                let d = c + 1;
                triangles.push([a, b, d]);
                triangles.push([a, d, c]);
            }
        }
        Self::from_triangles(&rest, &triangles)
    }

    /// Builds a circular disk mesh with `rings` radial subdivisions and
    /// `sectors` angular subdivisions. A centre vertex is surrounded by
    /// `rings * sectors` vertices.
    ///
    /// Terms: PH-04-063
    pub fn disk(radius: Length, rings: usize, sectors: usize) -> Result<Self, ClothError> {
        if rings == 0 || sectors < 3 {
            return Err(ClothError::DegenerateMesh(
                "disk needs at least one ring and three sectors".into(),
            ));
        }
        if radius.value() <= 0.0 {
            return Err(ClothError::DegenerateMesh(
                "disk radius must be positive".into(),
            ));
        }
        let r = radius.value();
        let mut rest = vec![[0.0, 0.0]];
        for ir in 1..=rings {
            let rad = r * ir as f64 / rings as f64;
            for is in 0..sectors {
                let theta = core::f64::consts::TAU * is as f64 / sectors as f64;
                rest.push([rad * theta.cos(), rad * theta.sin()]);
            }
        }
        let idx = |ir: usize, is: usize| -> usize {
            if ir == 0 {
                0
            } else {
                1 + (ir - 1) * sectors + (is % sectors)
            }
        };
        let mut triangles = Vec::new();
        for is in 0..sectors {
            triangles.push([0, idx(1, is), idx(1, is + 1)]);
        }
        for ir in 1..rings {
            for is in 0..sectors {
                let a = idx(ir, is);
                let b = idx(ir, is + 1);
                let c = idx(ir + 1, is);
                let d = idx(ir + 1, is + 1);
                triangles.push([a, c, d]);
                triangles.push([a, d, b]);
            }
        }
        Self::from_triangles(&rest, &triangles)
    }

    /// Number of vertices.
    pub fn vertex_count(&self) -> usize {
        self.rest.len()
    }

    /// Number of triangles.
    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }

    /// Rest coordinates of a vertex, metres.
    pub fn rest_position(&self, i: usize) -> [f64; 2] {
        self.rest[i]
    }

    /// Total rest area in m^2.
    pub fn total_rest_area(&self) -> f64 {
        self.rest_triangle_area.iter().sum()
    }

    /// Lumped vertex rest area in m^2 (`sum of adjacent triangle areas / 3`).
    pub fn vertex_rest_area(&self, i: usize) -> f64 {
        self.vertex_area[i]
    }

    /// Triangle vertex indices.
    pub fn triangle(&self, i: usize) -> [usize; 3] {
        self.triangles[i]
    }

    /// All vertex triangles.
    pub fn triangles(&self) -> &[[usize; 3]] {
        &self.triangles
    }

    /// Rest coordinates of all vertices.
    pub fn rest_positions(&self) -> &[[f64; 2]] {
        &self.rest
    }
}
