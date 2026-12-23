//! Hypsometric quantile function of the Earth's surface, from the ETOPO1 area
//! statistics (NOAA NGDC, Eakins & Sharman 2012).
//!
//! `Q(u)` maps the area fraction `u ∈ [0, 1]` (counted from the deepest point)
//! to the elevation in metres. It is a monotone cubic (PCHIP) through the node
//! table `data/geo/hypsometry/nodes.csv` (126 nodes; interpolation error below
//! 2.6 m against the 1 m histogram). The table has two features, the continental
//! peak just above sea level and the deep-ocean plain near 4300 m depth, and the
//! PCHIP keeps both: it is C¹, so the derivative of the surface is continuous.
//!
//! Counterfactual scaling (params/env/terrain.toml): the sea area fraction `p`
//! moves the sea level (the table's `u` is mapped piecewise linearly on each side),
//! and the mean ocean depth and mean land elevation scale the shape of each side
//! by a constant factor, so the form is kept. The defaults give the identity
//! (up to the rounding of the input means, see the tests).
//!
//! Terms: (planet terrain, card pending)

use crate::pchip::Pchip;

/// The node table of the Earth's hypsometry (CSV: `cum_area_fraction,elevation_m`).
pub const EARTH_NODES_CSV: &str = include_str!("../../../data/geo/hypsometry/nodes.csv");

/// Parses the node CSV into `(cumulative area fraction, elevation in m)` pairs.
///
/// Terms: (planet terrain, card pending)
pub fn parse_nodes(csv: &str) -> Vec<(f64, f64)> {
    csv.lines()
        .skip(1)
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            let mut parts = line.split(',');
            let u: f64 = parts
                .next()
                .expect("u column")
                .trim()
                .parse()
                .expect("u is a number");
            let z: f64 = parts
                .next()
                .expect("z column")
                .trim()
                .parse()
                .expect("z is a number");
            (u, z)
        })
        .collect()
}

/// Hypsometric quantile function with counterfactual scaling.
///
/// Terms: (planet terrain, card pending)
#[derive(Debug, Clone, PartialEq)]
pub struct Hypsometry {
    table: Pchip,
    /// Sea area fraction of the table (`Q(p_table) = 0`).
    p_table: f64,
    /// Sea area fraction used by this model.
    p: f64,
    ocean_scale: f64,
    land_scale: f64,
    table_mean_ocean: f64,
    table_mean_land: f64,
}

impl Hypsometry {
    /// Builds the Earth's hypsometry from the bundled node table.
    ///
    /// `ocean_fraction` is the sea area fraction `p`, `mean_ocean_depth` and
    /// `mean_land_elevation` are the target means in metres (positive numbers).
    /// Passing the table's own values gives the identity.
    ///
    /// Terms: (planet terrain, card pending)
    pub fn earth(ocean_fraction: f64, mean_ocean_depth: f64, mean_land_elevation: f64) -> Self {
        Self::from_nodes(
            &parse_nodes(EARTH_NODES_CSV),
            ocean_fraction,
            mean_ocean_depth,
            mean_land_elevation,
        )
    }

    /// Builds the quantile function from `(u, z)` nodes. The nodes must contain a
    /// node at `z = 0` (sea level), and `u` must increase strictly.
    ///
    /// Terms: (planet terrain, card pending)
    pub fn from_nodes(
        nodes: &[(f64, f64)],
        ocean_fraction: f64,
        mean_ocean_depth: f64,
        mean_land_elevation: f64,
    ) -> Self {
        assert!(
            0.0 < ocean_fraction && ocean_fraction < 1.0,
            "ocean fraction must be in (0, 1)"
        );
        assert!(
            mean_ocean_depth > 0.0 && mean_land_elevation > 0.0,
            "means must be positive"
        );
        let u: Vec<f64> = nodes.iter().map(|n| n.0).collect();
        let z: Vec<f64> = nodes.iter().map(|n| n.1).collect();
        let table = Pchip::new(u, z);
        let p_table = nodes
            .iter()
            .find(|n| n.1 == 0.0)
            .expect("the node table must contain sea level (z = 0)")
            .0;
        let table_mean_ocean = mean_over(&table, table.x_min(), p_table) / p_table;
        let table_mean_land = mean_over(&table, p_table, table.x_max()) / (table.x_max() - p_table);
        assert!(
            table_mean_ocean < 0.0 && table_mean_land > 0.0,
            "sea level must split the table"
        );
        Self {
            table,
            p_table,
            p: ocean_fraction,
            ocean_scale: mean_ocean_depth / (-table_mean_ocean),
            land_scale: mean_land_elevation / table_mean_land,
            table_mean_ocean,
            table_mean_land,
        }
    }

    /// Sea area fraction `p` of this model.
    ///
    /// Terms: (planet terrain, card pending)
    pub fn ocean_fraction(&self) -> f64 {
        self.p
    }

    /// Mean elevation of the ocean part of the table (m, negative), computed by
    /// integrating the PCHIP. This is the table's own value before scaling.
    ///
    /// Terms: (planet terrain, card pending)
    pub fn table_mean_ocean(&self) -> f64 {
        self.table_mean_ocean
    }

    /// Mean elevation of the land part of the table (m), before scaling.
    ///
    /// Terms: (planet terrain, card pending)
    pub fn table_mean_land(&self) -> f64 {
        self.table_mean_land
    }

    /// Elevation (m, positive up) at area rank `u ∈ [0, 1]`.
    ///
    /// Terms: (planet terrain, card pending)
    pub fn elevation(&self, u: f64) -> f64 {
        self.elevation_and_slope(u).0
    }

    /// Derivative `d(elevation)/du` (m per unit area fraction).
    ///
    /// Terms: (planet terrain, card pending)
    pub fn d_elevation(&self, u: f64) -> f64 {
        self.elevation_and_slope(u).1
    }

    fn elevation_and_slope(&self, u: f64) -> (f64, f64) {
        let p = self.p;
        let (ut, dut_du, scale) = if u < p {
            (u * self.p_table / p, self.p_table / p, self.ocean_scale)
        } else {
            (
                self.p_table + (u - p) * (1.0 - self.p_table) / (1.0 - p),
                (1.0 - self.p_table) / (1.0 - p),
                self.land_scale,
            )
        };
        let (q, dq) = self.table.eval(ut);
        (scale * q, scale * dq * dut_du)
    }
}

/// `∫_a^b Q(u) du` for the PCHIP `table`. The integrand is cubic on each node
/// interval, so a 3-point Gauss rule is exact.
fn mean_over(table: &Pchip, a: f64, b: f64) -> f64 {
    let knots = table.knots();
    let g = [-(0.6_f64).sqrt(), 0.0, (0.6_f64).sqrt()];
    let w = [5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0];
    let mut total = 0.0;
    for k in 0..knots.len() - 1 {
        let lo = knots[k].max(a);
        let hi = knots[k + 1].min(b);
        if hi <= lo {
            continue;
        }
        let mid = 0.5 * (lo + hi);
        let half = 0.5 * (hi - lo);
        for (gi, wi) in g.iter().zip(w.iter()) {
            total += wi * half * table.eval(mid + half * gi).0;
        }
    }
    total
}
