//! Air of a scene: wind, warm air that rises, moisture that condenses, and smoke that is carried
//! along, from a room to a field of cumulus clouds.
//!
//! Large-eddy simulation of moist air at low speed. The flow comes from
//! [`echo_fluid::incompressible::PeriodicFlow`] (floor and lid, Smagorinsky–Lilly turbulence). It
//! carries three fields: the liquid-water potential temperature
//! `θ_l = θ − (L_v / (c_p Π)) q_l`, the total water `q_t`, and smoke. None of them changes when
//! water condenses, so clouds follow from saturation alone. The lift is `g (1 − T_v,0 / T_v)` minus the
//! weight of the droplets, with the hydrostatic air at rest as the reference. It holds for the
//! small differences of weather and also for hot gas, whose density it takes from the ideal gas law;
//! the inertia of hot gas is that of cool air (Boussinesq).
//!
//! Left out: rain, ice, the heat of radiation in the air, the shadow of the clouds on the ground, the
//! rotation of the Earth, and the fall of density with height in the continuity equation (error of
//! the order of height / 8 km).
//!
//! Terms: PH-05-029, PH-05-054, PH-09-013, PH-30-028

use echo_core::rng::Rng;
use echo_core::units::{Length, Pressure, Temperature};
use echo_fluid::incompressible::{Grid, KinematicViscosity, PeriodicFlow};
use rayon::prelude::*;

use crate::moist::thermo::{MoistThermoConstants, saturation_mixing_ratio};

/// Kinematic viscosity and thermal diffusivity of air at 20 °C, m²/s (Incropera & DeWitt; unverified).
const NU: f64 = 1.51e-5;
const ALPHA: f64 = 2.14e-5;
/// Smagorinsky constant (Lilly 1967: 0.17).
const SMAGORINSKY: f64 = 0.17;
/// Sideways push in a source in units of its lift.
const STIR: f64 = 1.0;
/// Von Kármán constant.
const KARMAN: f64 = 0.4;

/// Error of the air simulation.
#[derive(Debug, Clone, PartialEq)]
pub struct AirError(pub String);

impl std::fmt::Display for AirError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for AirError {}

fn fail(e: impl std::fmt::Display) -> AirError {
    AirError(e.to_string())
}

/// Saturation vapour pressure over water: Alduchov & Eskridge (1996), J. Appl. Meteor. 35, 601
/// (coefficients unverified). Held at its value at 90 °C above, where air mixes with steam.
///
/// Terms: PH-09-039
pub fn saturation_pressure(t: Temperature) -> Pressure {
    let c = (t.value() - 273.15).clamp(-80.0, 90.0);
    Pressure::new(610.94 * (17.625 * c / (c + 243.04)).exp())
}

/// Air at rest before anything happens, and the wind.
///
/// Terms: PH-09-012, PH-09-039
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Weather {
    /// Thermodynamic constants.
    pub constants: MoistThermoConstants,
    /// Temperature at the floor, K.
    pub temperature: f64,
    /// Pressure at the floor, Pa.
    pub pressure: f64,
    /// Relative humidity at the floor, 0 to 1.
    pub humidity: f64,
    /// Height up to which the air is well mixed, m.
    pub mixed_height: f64,
    /// Rise of the potential temperature with height above that, K/m.
    pub stability: f64,
    /// Height over which the moisture falls by `e` above the mixed layer, m.
    pub moisture_height: f64,
    /// Wind along x and z, m/s.
    pub wind: [f64; 2],
}

/// Exchange with the ground.
///
/// Terms: PH-06-003, PH-09-039
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Floor {
    /// Heat given to the air, W/m².
    pub heat: f64,
    /// Water given to the air, kg m⁻² s⁻¹.
    pub vapour: f64,
    /// Roughness length, m. Zero: no friction.
    pub roughness: f64,
    /// The Sun that warms the ground. Without it the ground is as warm everywhere.
    pub sun: Option<Sunshine>,
}

/// Sunshine on the ground and on the things in the air.
///
/// Terms: PH-06-004, PH-09-013
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sunshine {
    /// Direction to the Sun, with a positive height.
    pub direction: [f64; 3],
    /// Share of the heat (and vapour) of the ground that is left in the shade: light of the sky.
    pub shade: f64,
    /// Heat that the sunlit tops of things give to the air, W/m².
    pub tops: f64,
}

/// Where a source gives to the air.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Place {
    /// The air inside an upright cylinder.
    Column {
        /// Middle of its foot, m.
        foot: [f64; 3],
        /// Radius, m.
        radius: f64,
        /// Height, m.
        height: f64,
    },
    /// The air that touches a warm or cold thing.
    Around(Obstacle),
}

/// Thing that gives heat, vapour and smoke to the air.
///
/// Terms: PH-05-054
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Source {
    /// Air that gets it.
    pub place: Place,
    /// Heat, W. Negative for cold things.
    pub heat: f64,
    /// Water vapour, kg/s.
    pub vapour: f64,
    /// Smoke, as the cross-section for absorption and for scattering that is given off per second,
    /// m²/s: the mass per second times the mass coefficient. Different smokes add up in one air.
    pub smoke: [f64; 2],
}

/// Thing that the air flows around.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Obstacle {
    /// Box with its corners, m.
    Box([f64; 3], [f64; 3]),
    /// Ball with its centre and radius, m.
    Ball([f64; 3], f64),
    /// Cylinder: middle of its foot, vector from the foot to the top, radius, m.
    Can([f64; 3], [f64; 3], f64),
    /// Box that is turned: its middle and the vectors from there to the middles of three faces, m.
    Turned([f64; 3], [[f64; 3]; 3]),
    /// Wall without thickness, with a corner and its two edges, m. It fills the cells it crosses.
    Sheet([f64; 3], [[f64; 3]; 2]),
    /// Half of such a sheet: a triangle of a mesh.
    Triangle([f64; 3], [[f64; 3]; 2]),
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn minus(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|k| a[k] - b[k])
}

impl Obstacle {
    /// Whether it fills the cell of the size `h` around `p`.
    fn holds(&self, p: [f64; 3], h: f64) -> bool {
        match *self {
            Self::Box(lo, hi) => (0..3).all(|k| lo[k] <= p[k] && p[k] <= hi[k]),
            Self::Ball(c, r) => dot(minus(p, c), minus(p, c)) <= r * r,
            Self::Can(foot, up, r) => {
                let q = minus(p, foot);
                let along = dot(q, up) / dot(up, up);
                let side: [f64; 3] = std::array::from_fn(|k| q[k] - along * up[k]);
                (0.0..=1.0).contains(&along) && dot(side, side) <= r * r
            }
            Self::Turned(c, axes) => {
                let q = minus(p, c);
                axes.iter().all(|&a| dot(q, a).abs() <= dot(a, a))
            }
            Self::Sheet(corner, [u, w]) | Self::Triangle(corner, [u, w]) => {
                let n = [
                    u[1] * w[2] - u[2] * w[1],
                    u[2] * w[0] - u[0] * w[2],
                    u[0] * w[1] - u[1] * w[0],
                ];
                let area = dot(n, n).sqrt();
                let q = minus(p, corner);
                // Half a cell in the direction in which the cells are crossed: no gaps.
                let thick = n.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
                if area <= 0.0 || dot(q, n).abs() > 0.5 * h * thick * (1.0 + 1e-9) {
                    return false;
                }
                // Coordinates along the edges.
                let (uu, uw, ww) = (dot(u, u), dot(u, w), dot(w, w));
                let (qu, qw) = (dot(q, u), dot(q, w));
                let det = uu * ww - uw * uw;
                let (a, b) = ((qu * ww - qw * uw) / det, (qw * uu - qu * uw) / det);
                let (ea, eb) = (0.5 * h / uu.sqrt(), 0.5 * h / ww.sqrt());
                let whole = matches!(self, Self::Sheet(..));
                (-ea..=1.0 + ea).contains(&a)
                    && (-eb..=1.0 + eb).contains(&b)
                    && (whole || a + b <= 1.0 + ea.max(eb))
            }
        }
    }

    /// Smallest box around it, m.
    pub fn bounds(&self) -> ([f64; 3], [f64; 3]) {
        // Middle and half the extent along each axis.
        let (c, e): ([f64; 3], [f64; 3]) = match *self {
            Self::Box(lo, hi) => return (lo, hi),
            Self::Ball(c, r) => (c, [r; 3]),
            Self::Can(foot, up, r) => {
                let long = dot(up, up);
                (
                    std::array::from_fn(|k| foot[k] + 0.5 * up[k]),
                    std::array::from_fn(|k| {
                        0.5 * up[k].abs() + r * (1.0 - up[k] * up[k] / long).max(0.0).sqrt()
                    }),
                )
            }
            Self::Turned(c, axes) => (
                c,
                std::array::from_fn(|k| axes.iter().map(|a| a[k].abs()).sum()),
            ),
            Self::Triangle(o, [u, w]) => {
                let q = |k: usize| [o[k], o[k] + u[k], o[k] + w[k]];
                return (
                    std::array::from_fn(|k| q(k).into_iter().fold(f64::INFINITY, f64::min)),
                    std::array::from_fn(|k| q(k).into_iter().fold(f64::NEG_INFINITY, f64::max)),
                );
            }
            Self::Sheet(o, [u, w]) => (
                std::array::from_fn(|k| o[k] + 0.5 * (u[k] + w[k])),
                std::array::from_fn(|k| 0.5 * (u[k].abs() + w[k].abs())),
            ),
        };
        (
            std::array::from_fn(|k| c[k] - e[k]),
            std::array::from_fn(|k| c[k] + e[k]),
        )
    }

    /// Point in the middle.
    pub fn middle(&self) -> [f64; 3] {
        let (lo, hi) = self.bounds();
        std::array::from_fn(|k| 0.5 * (lo[k] + hi[k]))
    }
}

impl Place {
    /// Smallest box around it, m.
    pub fn bounds(&self) -> ([f64; 3], [f64; 3]) {
        match *self {
            Self::Column {
                foot: [x, y, z],
                radius: r,
                height,
            } => ([x - r, y, z - r], [x + r, y + height, z + r]),
            Self::Around(o) => o.bounds(),
        }
    }

    /// Point in the middle.
    pub fn middle(&self) -> [f64; 3] {
        let (lo, hi) = self.bounds();
        std::array::from_fn(|k| 0.5 * (lo[k] + hi[k]))
    }
}

/// Box of air. The floor is at `lo[1]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Region {
    /// Lowest corner, m.
    pub lo: [f64; 3],
    /// Side of the cubic cells, m.
    pub cell: f64,
    /// Number of cells along each axis, made of the factors 2, 3 and 5.
    pub cells: [usize; 3],
    /// Fresh air comes in at the sides. Otherwise what leaves on one side comes in on the other, as
    /// in a wide landscape of the same kind.
    pub open: bool,
}

impl Region {
    /// Smallest number `≥ n` made of the factors 2, 3 and 5.
    pub fn size(n: usize) -> usize {
        (n.max(4)..)
            .find(|&n| {
                let mut m = n;
                for p in [2, 3, 5] {
                    while m % p == 0 {
                        m /= p;
                    }
                }
                m == 1
            })
            .expect("a power of two follows every number")
    }

    /// Middle of the cell with the index `i`, m.
    pub fn center(&self, i: usize) -> [f64; 3] {
        let [nx, ny, _] = self.cells;
        let q = [i % nx, i / nx % ny, i / (nx * ny)];
        std::array::from_fn(|k| self.lo[k] + (q[k] as f64 + 0.5) * self.cell)
    }

    /// Whether the point is in the box.
    pub fn contains(&self, p: [f64; 3]) -> bool {
        self.cell_at(p).is_some()
    }

    /// Cell that holds a point.
    fn cell_at(&self, p: [f64; 3]) -> Option<usize> {
        let mut q = [0; 3];
        for (k, q) in q.iter_mut().enumerate() {
            let x = (p[k] - self.lo[k]) / self.cell;
            if !(0.0..self.cells[k] as f64).contains(&x) {
                return None;
            }
            *q = x as usize;
        }
        let [nx, ny, _] = self.cells;
        Some(q[0] + nx * (q[1] + ny * q[2]))
    }

    /// Marks the cells that a thing fills.
    fn fill(&self, o: &Obstacle, solid: &mut [bool]) {
        let (lo, hi) = o.bounds();
        let h = self.cell;
        let range = |k: usize| {
            let at = |x: f64| ((x - self.lo[k]) / h).clamp(-1.0, self.cells[k] as f64 + 1.0);
            let first = (at(lo[k]) - 1.0).floor().max(0.0) as usize;
            let end = ((at(hi[k]) + 1.0).ceil().max(0.0) as usize).min(self.cells[k]);
            first.min(end)..end
        };
        let [nx, ny, _] = self.cells;
        for k in range(2) {
            for j in range(1) {
                for i in range(0) {
                    let i = i + nx * (j + ny * k);
                    solid[i] = solid[i] || o.holds(self.center(i), h);
                }
            }
        }
    }

    /// Open cells that get what a source gives.
    fn reach(&self, place: &Place, solid: &[bool]) -> Option<Vec<usize>> {
        let [nx, ny, nz] = self.cells;
        let cells = 0..solid.len();
        let inside: Vec<usize> = match place {
            Place::Column {
                foot,
                radius,
                height,
            } => cells
                .filter(|&i| {
                    let p = self.center(i);
                    !solid[i]
                        && (p[0] - foot[0]).hypot(p[2] - foot[2]) <= *radius
                        && (foot[1]..=foot[1] + height).contains(&p[1])
                })
                .collect(),
            Place::Around(body) => {
                let mut held = vec![false; solid.len()];
                self.fill(body, &mut held);
                cells
                    .filter(|&i| {
                        let q = [i % nx, i / nx % ny, i / (nx * ny)];
                        let stride = [1, nx, nx * ny];
                        let n = [nx, ny, nz];
                        !solid[i]
                            && !held[i]
                            && (0..3).any(|a| {
                                q[a] > 0 && held[i - stride[a]]
                                    || q[a] + 1 < n[a] && held[i + stride[a]]
                            })
                    })
                    .collect()
            }
        };
        if !inside.is_empty() {
            return Some(inside);
        }
        // Smaller than a cell: the cell that holds its middle, or the first open one above.
        let mut i = self.cell_at(place.middle())?;
        while solid[i] {
            if i / nx % ny + 1 == ny {
                return None;
            }
            i += nx;
        }
        Some(vec![i])
    }

    /// Cells next to the ground (`false`) and above things (`true`) with the share of the heat they
    /// get: 1 in the sun, `shade` where a thing is in the way.
    fn warmed(&self, solid: &[bool], sun: Option<Sunshine>) -> Vec<(usize, bool, f64)> {
        let [nx, ny, _] = self.cells;
        (0..solid.len())
            .into_par_iter()
            .filter_map(|i| {
                let above = i / nx % ny > 0;
                if solid[i] || above && (sun.is_none() || !solid[i - nx]) {
                    return None;
                }
                let Some(s) = sun else {
                    return Some((i, above, 1.0));
                };
                let d = s.direction;
                let step = 0.5 * self.cell / dot(d, d).sqrt();
                let mut p = self.center(i);
                loop {
                    p = std::array::from_fn(|k| p[k] + step * d[k]);
                    match self.cell_at(p) {
                        None => return Some((i, above, 1.0)),
                        Some(j) if solid[j] => return Some((i, above, s.shade)),
                        Some(_) => {}
                    }
                }
            })
            .collect()
    }
}

/// Reference values of a level.
#[derive(Debug, Clone, Copy)]
struct Level {
    /// Potential temperature, total water.
    theta: f64,
    water: f64,
    /// Pressure, Exner function, density, virtual temperature.
    pressure: f64,
    exner: f64,
    density: f64,
    virtual_t: f64,
}

/// Air in motion.
///
/// Terms: PH-05-029, PH-09-013
#[derive(Debug, Clone)]
pub struct Air {
    region: Region,
    weather: Weather,
    levels: Vec<Level>,
    floor: Floor,
    sources: Vec<(Source, Vec<usize>)>,
    /// Cells warmed from below, whether by a thing, and their share of the heat.
    warmed: Vec<(usize, bool, f64)>,
    solid: Vec<bool>,
    edges: Vec<f64>,
    flow: PeriodicFlow,
    rng: Rng,
    /// Longest step that the supply of heat allows, s.
    first: f64,
    time: f64,
    steps: usize,
}

/// 1 at the open sides, 0 from four cells inwards; also below the lid of an open box.
fn edge(region: &Region, i: usize) -> f64 {
    if !region.open {
        return 0.0;
    }
    let [nx, ny, nz] = region.cells;
    let q = [i % nx, i / nx % ny, i / (nx * ny)];
    let near = q[0]
        .min(nx - 1 - q[0])
        .min(q[2])
        .min(nz - 1 - q[2])
        .min(ny - 1 - q[1]);
    1.0 - (near as f64 / 4.0).min(1.0)
}

const HEAT: usize = 0;
const WATER: usize = 1;
/// Absorption and scattering of the smoke, 1/m. Only carried when there is any.
const SMOKE: [usize; 2] = [2, 3];

impl Air {
    /// Air at rest or in an even wind. `seed` sets the small differences of temperature
    /// (`ripple`, K) in the lowest quarter from which convection starts.
    ///
    /// # Errors
    /// Fails for values without a physical meaning and for grids that the solver refuses.
    ///
    /// Terms: PH-05-029, PH-09-012
    pub fn new(
        region: Region,
        weather: Weather,
        floor: Floor,
        sources: &[Source],
        obstacles: &[Obstacle],
        (seed, ripple): (u64, f64),
    ) -> Result<Self, AirError> {
        let h = region.cell;
        let [nx, ny, nz] = region.cells;
        let c = &weather.constants;
        if !(weather.temperature > 150.0 && weather.pressure > 0.0) {
            return Err(fail(
                "the air needs a temperature above 150 K and a pressure",
            ));
        }
        let (g, cp) = (c.gravity.value(), c.cp_dry.value());
        let kappa = c.kappa().map_err(fail)?.value();
        let eps = c.epsilon().map_err(fail)?.value();
        let p0 = c.reference_pressure.value();
        // Hydrostatic air: dΠ/dz = −g / (c_p θ_v).
        let mut exner = (weather.pressure / p0).powf(kappa);
        let ground = weather.temperature / exner;
        let wet = weather.humidity.clamp(0.0, 1.0)
            * saturation_mixing_ratio(
                c,
                &saturation_pressure,
                Temperature::new(weather.temperature),
                Pressure::new(weather.pressure),
            )
            .map_err(fail)?
            .value();
        let mut levels = Vec::with_capacity(ny);
        for j in 0..ny {
            let z = (j as f64 + 0.5) * h;
            let above = (z - weather.mixed_height).max(0.0);
            let theta = ground + weather.stability * above;
            let mut water = wet * (-above / weather.moisture_height).exp();
            let share = |q: f64| (1.0 + q / eps) / (1.0 + q);
            let step = if j == 0 { 0.5 * h } else { h };
            exner -= g * step / (cp * theta * share(water));
            if exner <= 0.1 {
                return Err(fail("the box reaches above the atmosphere"));
            }
            let pressure = p0 * exner.powf(1.0 / kappa);
            let t = theta * exner;
            // The air at rest has no clouds.
            let most = saturation_mixing_ratio(
                c,
                &saturation_pressure,
                Temperature::new(t),
                Pressure::new(pressure),
            )
            .map_err(fail)?
            .value();
            water = water.min(0.98 * most);
            levels.push(Level {
                theta,
                water,
                pressure,
                exner,
                density: pressure / (c.rd.value() * t * share(water)),
                virtual_t: t * share(water),
            });
        }
        let grid = Grid::new(region.cells, [Length::new(h); 3], [true, false, true])
            .map_err(|e| fail(format!("{e:?}")))?;
        let mut flow = PeriodicFlow::new(
            &grid,
            KinematicViscosity::new(NU),
            KinematicViscosity::new(ALPHA),
            if sources.iter().any(|s| s.smoke != [0.0; 2]) {
                4
            } else {
                2
            },
        )
        .map_err(|e| fail(format!("{e:?}")))?;
        flow.velocity[0].fill(weather.wind[0]);
        flow.velocity[2].fill(weather.wind[1]);
        let rng = Rng::new(seed, 0xA12);
        for i in 0..nx * ny * nz {
            let j = i / nx % ny;
            let shake = if 4 * j < ny {
                ripple * (2.0 * rng.uniform_f64(i as u32, 0, 0) - 1.0)
            } else {
                0.0
            };
            flow.scalars[HEAT][i] = levels[j].theta + shake;
            flow.scalars[WATER][i] = levels[j].water;
        }
        if let Some(s) = floor.sun
            && s.direction[1].partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
        {
            return Err(fail(
                "the Sun that warms the ground must be above the horizon",
            ));
        }
        let mut solid = vec![false; nx * ny * nz];
        for o in obstacles {
            region.fill(o, &mut solid);
        }
        let warmed = region.warmed(&solid, floor.sun);
        let sources = sources
            .iter()
            .map(|s| {
                let inside = region
                    .reach(&s.place, &solid)
                    .ok_or_else(|| fail("a source of heat lies outside the box of air"))?;
                Ok((*s, inside))
            })
            .collect::<Result<Vec<_>, _>>()?;
        // Time in which freshly heated air crosses half a cell: its lift grows evenly.
        let hottest = sources
            .iter()
            .map(|(s, inside): &(Source, Vec<usize>)| {
                s.heat.abs() / (inside.len() as f64 * h * h * h)
            })
            .fold(
                floor.heat.abs().max(floor.sun.map_or(0.0, |s| s.tops)) / h,
                f64::max,
            )
            / (levels[0].density * cp);
        let first = (3.0 * h * weather.temperature / (g * hottest).max(1e-300)).cbrt();
        Ok(Self {
            rng,
            first,
            region,
            weather,
            levels,
            floor,
            sources,
            warmed,
            solid,
            edges: (0..nx * ny * nz).map(|i| edge(&region, i)).collect(),
            flow,
            time: 0.0,
            steps: 0,
        })
    }

    /// Box of air.
    pub fn region(&self) -> &Region {
        &self.region
    }

    /// Time since the start, s.
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Steps taken.
    pub fn steps(&self) -> usize {
        self.steps
    }

    fn level(&self, i: usize) -> &Level {
        let [nx, ny, _] = self.region.cells;
        &self.levels[i / nx % ny]
    }

    /// Temperature (K), droplets and vapour (kg per kg of air) from the carried values.
    fn state(&self, i: usize) -> (f64, f64, f64) {
        let l = self.level(i);
        let c = &self.weather.constants;
        let (rd, rv, latent) = (c.rd.value(), c.rv.value(), c.latent_heat.value());
        let eps = rd / rv;
        let cold = self.flow.scalars[HEAT][i] * l.exner;
        let water = self.flow.scalars[WATER][i].max(0.0);
        let most = |t: f64| {
            let e = saturation_pressure(Temperature::new(t))
                .value()
                .min(0.9 * l.pressure);
            eps * e / (l.pressure - e)
        };
        if water <= most(cold) {
            return (cold, 0.0, water);
        }
        // Condensation warms until the rest is just saturated (Newton).
        let k = latent / c.cp_dry.value();
        let mut t = cold;
        for _ in 0..6 {
            let q = most(t);
            let slope = q * latent / (rv * t * t);
            t -= (t - cold - k * (water - q)) / (1.0 + k * slope);
        }
        let drops = (water - most(t)).max(0.0);
        (t, drops, water - drops)
    }

    /// Upward acceleration, m/s².
    fn lift(&self, i: usize) -> f64 {
        let (t, drops, vapour) = self.state(i);
        let c = &self.weather.constants;
        let virtual_t = t * (1.0 + vapour * c.rv.value() / c.rd.value()) / (1.0 + vapour);
        c.gravity.value() * (1.0 - self.level(i).virtual_t / virtual_t - drops)
    }

    /// Moves on to `until` (s) in at most `limit` steps.
    ///
    /// # Errors
    /// Fails when the steps run out.
    ///
    /// Terms: PH-05-029, PH-05-054, PH-09-013
    pub fn run(&mut self, until: f64, limit: usize) -> Result<(), AirError> {
        for _ in 0..limit {
            if self.time >= until {
                return Ok(());
            }
            self.step(until - self.time);
        }
        if self.time < until {
            return Err(AirError(format!(
                "空気の計算が {limit} 歩で {:.3} s までしか進みません（格子を粗くするか時間を短くする）",
                self.time
            )));
        }
        Ok(())
    }

    fn step(&mut self, most: f64) {
        let [nx, ny, _] = self.region.cells;
        let h = self.region.cell;
        let cells = self.solid.len();
        let c = self.weather.constants;
        let cp = c.cp_dry.value();
        let lifts: Vec<f64> = (0..cells).into_par_iter().map(|i| self.lift(i)).collect();
        // Buoyancy frequency from the lift itself, which is relative to the air at rest: its own
        // stability has to be added.
        let g = c.gravity.value();
        let rest: Vec<f64> = (0..ny)
            .map(|j| {
                let (a, b) = (j.saturating_sub(1), (j + 1).min(ny - 1));
                g * (self.levels[b].theta / self.levels[a].theta).ln() / ((b - a) as f64 * h)
            })
            .collect();
        self.flow.update_eddy(SMAGORINSKY, |i, above, below| {
            let tall = if above == i || below == i { h } else { 2.0 * h };
            (lifts[above] - lifts[below]) / tall + rest[i / nx % ny]
        });
        let fastest = (0..cells)
            .into_par_iter()
            .map(|i| (0..3).map(|k| self.flow.velocity[k][i].abs()).sum::<f64>())
            .reduce(|| 0.0, f64::max);
        let pull = lifts.par_iter().map(|l| l.abs()).reduce(|| 0.0, f64::max);
        let blur = 3.0 * self.flow.largest_eddy() + ALPHA;
        let dt = (0.6 * h / fastest.max(1e-9))
            .min((0.5 * h / pull.max(1e-9)).sqrt())
            .min(0.12 * h * h / blur)
            .min(self.first)
            .min(most);

        // Supplies.
        for (s, inside) in &self.sources {
            let share = dt / (inside.len() as f64 * h * h * h);
            for &i in inside {
                // Turbulence below the size of a cell makes the supply uneven.
                let share = share * 2.0 * self.rng.uniform_f64(i as u32, self.steps as u32, 1);
                let l = &self.levels[i / nx % ny];
                self.flow.scalars[HEAT][i] += share * s.heat / (l.density * cp * l.exner);
                self.flow.scalars[WATER][i] += share * s.vapour / l.density;
                for (field, given) in SMOKE.into_iter().zip(s.smoke) {
                    if given != 0.0 {
                        self.flow.scalars[field][i] += share * given;
                    }
                }
            }
        }
        let tops = self.floor.sun.map_or(0.0, |s| s.tops);
        for &(i, thing, share) in &self.warmed {
            let l = &self.levels[i / nx % ny];
            let up = share * dt / (l.density * h);
            let (heat, vapour) = if thing {
                (tops, 0.0)
            } else {
                (self.floor.heat, self.floor.vapour)
            };
            self.flow.scalars[HEAT][i] += up * heat / (cp * l.exner);
            self.flow.scalars[WATER][i] += up * vapour;
        }

        // Forces: lift, friction of the ground, things in the way, and the edges.
        let drag = if self.floor.roughness > 0.0 {
            (KARMAN / (0.5 * h / self.floor.roughness).max(2.0).ln()).powi(2)
        } else {
            0.0
        };
        let top = ny as f64 * h;
        let wind = [self.weather.wind[0], 0.0, self.weather.wind[1]];
        let edges = &self.edges;
        // A plume leaves its source with eddies (speeds vary by about 30 %, George et al. 1977). They
        // are smaller than the cells there, so they are supplied as sideways pushes of the order of
        // the lift, new after each cell that the air has crossed.
        let gust = u32::try_from(self.steps / 2).unwrap_or(0);
        let mut stirred = vec![false; cells];
        for (_, inside) in &self.sources {
            inside.iter().for_each(|&i| stirred[i] = true);
        }
        let rng = &self.rng;
        let forces: [Vec<f64>; 3] = std::array::from_fn(|a| {
            let stride = [1, nx, nx * ny][a];
            let u = &self.flow.velocity;
            (0..cells)
                .into_par_iter()
                .map(|i| {
                    let q = [i % nx, i / nx % ny, i / (nx * ny)];
                    // The cell on the other side of the lower face.
                    let below = if q[a] > 0 {
                        i - stride
                    } else {
                        i + stride * (self.region.cells[a] - 1)
                    };
                    let now = u[a][i];
                    if self.solid[i] || self.solid[below] {
                        return -now / dt;
                    }
                    let mut f = 0.0;
                    if a == 1 {
                        if q[1] == 0 {
                            return 0.0;
                        }
                        f += 0.5 * (lifts[i] + lifts[below]);
                    } else if q[1] == 0 {
                        let speed = u[0][i].hypot(u[2][i]);
                        f -= (drag * speed / h).min(0.5 / dt) * now;
                    }
                    if a != 1 && stirred[i] {
                        let r = rng.uniform_f64(i as u32, gust, 2 + a as u32);
                        f += STIR * lifts[i] * (2.0 * r - 1.0);
                    }
                    // Waves must not come back from the lid.
                    let z = (q[1] as f64 + 0.5) * h / top;
                    let calm = if z > 0.85 {
                        ((z - 0.85) / 0.15).powi(2) * 0.1 / dt.max(1.0)
                    } else {
                        0.0
                    };
                    let sides = edges[i] * fastest.max(0.1) / (4.0 * h);
                    f - (calm + sides).min(0.5 / dt) * (now - wind[a])
                })
                .collect()
        });
        self.flow.step(dt, &forces);

        if self.region.open {
            let keep: Vec<f64> = (0..nx * ny * self.region.cells[2])
                .into_par_iter()
                .map(|i| (-self.edges[i] * fastest.max(0.1) * dt / (4.0 * h)).exp())
                .collect();
            for (f, field) in self.flow.scalars.iter_mut().enumerate() {
                field
                    .par_iter_mut()
                    .zip(&keep)
                    .enumerate()
                    .for_each(|(i, (x, k))| {
                        if *k < 1.0 {
                            let l = &self.levels[i / nx % ny];
                            let fresh = [l.theta, l.water, 0.0, 0.0][f];
                            *x = fresh + (*x - fresh) * k;
                        }
                    });
            }
        }
        self.time += dt;
        self.steps += 1;
    }

    /// Temperature of a cell, K.
    pub fn temperature(&self, i: usize) -> f64 {
        self.state(i).0
    }

    /// Temperature above that of the air at rest, K.
    pub fn warmth(&self, i: usize) -> f64 {
        let l = self.level(i);
        self.state(i).0 - l.theta * l.exner
    }

    /// Density of the air, kg/m³.
    pub fn density(&self, i: usize) -> f64 {
        let (t, _, vapour) = self.state(i);
        let c = &self.weather.constants;
        let (rd, rv) = (c.rd.value(), c.rv.value());
        self.level(i).pressure * (1.0 + vapour) / (t * (rd + vapour * rv))
    }

    /// Mass of droplets in the air, kg/m³.
    pub fn droplets(&self, i: usize) -> f64 {
        self.state(i).1 * self.level(i).density
    }

    /// Absorption and scattering coefficients of the smoke in the air, 1/m.
    pub fn smoke(&self, i: usize) -> [f64; 2] {
        SMOKE.map(|f| self.flow.scalars.get(f).map_or(0.0, |s| s[i].max(0.0)))
    }

    /// Velocity in the middle of a cell, m/s.
    pub fn velocity(&self, i: usize) -> [f64; 3] {
        let [nx, ny, nz] = self.region.cells;
        let q = [i % nx, i / nx % ny, i / (nx * ny)];
        let stride = [1, nx, nx * ny];
        std::array::from_fn(|a| {
            let u = &self.flow.velocity[a];
            let n = [nx, ny, nz][a];
            let next = if q[a] + 1 < n {
                i + stride[a]
            } else {
                i + stride[a] - n * stride[a]
            };
            0.5 * (u[i] + u[next])
        })
    }

    /// Heat above the state of rest, J, with the heat that droplets have given off.
    pub fn stored_heat(&self) -> f64 {
        let volume = self.region.cell.powi(3) * self.weather.constants.cp_dry.value();
        (0..self.solid.len())
            .map(|i| {
                let l = self.level(i);
                (self.flow.scalars[HEAT][i] - l.theta) * l.exner * l.density * volume
            })
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use echo_core::units::Quantity as Q;

    fn weather(humidity: f64) -> Weather {
        Weather {
            constants: MoistThermoConstants {
                gravity: Q::new(9.806_65),
                cp_dry: Q::new(1005.0),
                rd: Q::new(287.05),
                rv: Q::new(461.5),
                latent_heat: Q::new(2.46e6),
                reference_pressure: Q::new(1.0e5),
            },
            temperature: 293.15,
            pressure: 101_325.0,
            humidity,
            mixed_height: 0.0,
            stability: 0.0,
            moisture_height: 1e9,
            wind: [0.0, 0.0],
        }
    }

    fn region(cell: f64, cells: [usize; 3], open: bool) -> Region {
        let half = |n: usize| -0.5 * n as f64 * cell;
        Region {
            lo: [half(cells[0]), 0.0, half(cells[2])],
            cell,
            cells,
            open,
        }
    }

    #[test]
    fn calm_air_stays_calm() {
        let mut w = weather(0.5);
        w.stability = 0.003;
        let mut a = Air::new(
            region(50.0, [12, 20, 12], false),
            w,
            Floor::default(),
            &[],
            &[],
            (1, 0.0),
        )
        .unwrap();
        a.run(600.0, 200).unwrap();
        let v = (0..12 * 20 * 12)
            .flat_map(|i| a.velocity(i))
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(v < 1e-9, "{v}");
    }

    /// All the heat of a source is found in the air, and the mean plume has the measured speed,
    /// warmth and width: `w = 3.4 F^(1/3) z^(−1/3)` with `F = g Q/(ρ c_p T)`,
    /// `ΔT = 25 K (Q/kW)^(2/3) (z/m)^(−5/3)` (Heskestad's plume law) and the half width `0.11 z`.
    #[test]
    fn a_plume_rises_as_measured() {
        let source = Source {
            place: Place::Column {
                foot: [0.0, 0.0, 0.0],
                radius: 0.1,
                height: 0.1,
            },
            heat: 500.0,
            vapour: 0.0,
            smoke: [0.0; 2],
        };
        let r = region(0.05, [40, 60, 40], false);
        let n = 40 * 60 * 40;
        let mut a = Air::new(r, weather(0.0), Floor::default(), &[source], &[], (1, 0.5)).unwrap();
        a.run(3.0, 3000).unwrap();
        let share = a.stored_heat() / 1500.0;
        assert!((share - 1.0).abs() < 0.03, "{share}");
        a.run(5.5, 3000).unwrap();
        let (mut mean, mut count) = (vec![[0.0; 2]; n], 0.0);
        while a.time() < 14.0 {
            a.run(a.time() + 0.1, 100).unwrap();
            count += 1.0;
            for (i, x) in mean.iter_mut().enumerate() {
                x[0] += a.velocity(i)[1];
                x[1] += a.warmth(i);
            }
        }
        let j = 30;
        let layer = |k: usize| {
            (0..1600)
                .map(move |i| i % 40 + 40 * (j + 60 * (i / 40)))
                .map(|i| mean[i][k] / count)
                .fold(0.0, f64::max)
        };
        let (w, warm) = (layer(0), layer(1));
        let wide = (0..1600)
            .filter(|i| mean[i % 40 + 40 * (j + 60 * (i / 40))][0] / count > 0.5 * w)
            .count() as f64;
        let half = (wide * 0.05 * 0.05 / std::f64::consts::PI).sqrt();
        let z = 1.525_f64;
        let f = 9.806_65 * 500.0 / (1.2 * 1005.0 * 293.0);
        let law = [
            3.4 * f64::cbrt(f / z),
            25.0 * 0.5_f64.powf(2.0 / 3.0) * z.powf(-5.0 / 3.0),
            0.11 * z,
        ];
        for (x, y) in [w, warm, half].into_iter().zip(law) {
            assert!((0.7..1.35).contains(&(x / y)), "{x} {y}");
        }
    }

    /// Moist air that rises becomes a cloud at the condensation level.
    #[test]
    fn clouds_begin_at_the_condensation_level() {
        let w = weather(0.6);
        // Spread of temperature and dew point: 125 m per kelvin.
        let e = 0.6 * saturation_pressure(Q::new(293.15)).value();
        let l = (e / 610.94).ln();
        let dew = 243.04 * l / (17.625 - l);
        let base = 125.0 * (20.0 - dew);
        let source = Source {
            place: Place::Column {
                foot: [0.0, 0.0, 0.0],
                radius: 200.0,
                height: 100.0,
            },
            heat: 3e8,
            vapour: 0.0,
            smoke: [0.0; 2],
        };
        let mut weather = w;
        weather.mixed_height = 1100.0;
        weather.stability = 0.004;
        weather.moisture_height = 1500.0;
        let r = region(50.0, [32, 48, 32], false);
        let mut a = Air::new(r, weather, Floor::default(), &[source], &[], (1, 0.0)).unwrap();
        a.run(900.0, 2000).unwrap();
        let lowest = (0..32 * 48 * 32)
            .filter(|&i| a.droplets(i) > 1e-5)
            .map(|i| r.center(i)[1])
            .fold(f64::INFINITY, f64::min);
        assert!(
            (base - 60.0..base + 260.0).contains(&lowest),
            "{lowest} {base}"
        );
    }

    #[test]
    fn the_wind_goes_around_a_box() {
        let mut w = weather(0.0);
        w.wind = [2.0, 0.0];
        let house = Obstacle::Box([-1.0, 0.0, -1.0], [1.0, 2.0, 1.0]);
        let r = region(0.5, [32, 16, 20], true);
        let mut a = Air::new(r, w, Floor::default(), &[], &[house], (1, 0.0)).unwrap();
        a.run(8.0, 500).unwrap();
        let at = |x: f64, y: f64, z: f64| {
            let q = [x, y, z];
            let k: Vec<usize> = (0..3).map(|a| ((q[a] - r.lo[a]) / 0.5) as usize).collect();
            a.velocity(k[0] + 32 * (k[1] + 16 * k[2]))[0]
        };
        assert!(at(0.1, 1.1, 0.1).abs() < 0.05);
        assert!(at(1.6, 0.9, 0.1) < 1.0, "lee {}", at(1.6, 0.9, 0.1));
        assert!(at(0.1, 2.9, 0.1) > 2.1, "roof {}", at(0.1, 2.9, 0.1));
    }

    /// A hot ball warms the air at its surface, none of the heat gets lost inside it, and the warm
    /// air rises above it.
    #[test]
    fn a_hot_ball_warms_the_air_around_it() {
        let ball = Obstacle::Ball([0.0, 0.3, 0.0], 0.15);
        let s = Source {
            place: Place::Around(ball),
            heat: 200.0,
            vapour: 0.0,
            smoke: [0.0; 2],
        };
        let r = region(0.05, [24, 30, 24], false);
        let mut a = Air::new(r, weather(0.0), Floor::default(), &[s], &[ball], (1, 0.0)).unwrap();
        a.run(1.5, 1000).unwrap();
        let share = a.stored_heat() / 300.0;
        assert!((share - 1.0).abs() < 0.03, "{share}");
        a.run(4.0, 1000).unwrap();
        // The plume meanders: means over discs above the ball and beside it.
        let mean = |x: f64| {
            let near: Vec<usize> = (0..24 * 30 * 24)
                .filter(|&i| {
                    let p = r.center(i);
                    (p[1] - 0.725).abs() < 0.03 && (p[0] - x).hypot(p[2]) < 0.12
                })
                .collect();
            let n = near.len() as f64;
            near.iter().fold([0.0; 2], |m, &i| {
                [m[0] + a.warmth(i) / n, m[1] + a.velocity(i)[1] / n]
            })
        };
        let (above, beside) = (mean(0.0), mean(0.45));
        assert!(above[0] > 2.0 && above[1] > 0.2, "{above:?} {beside:?}");
        assert!(beside[0] < 0.3 * above[0], "{above:?} {beside:?}");
    }

    /// The ground in the shade of a wall stays cooler than the ground in the sun.
    #[test]
    fn shade_keeps_the_ground_cool() {
        let r = region(0.25, [24, 16, 24], false);
        let wall = Obstacle::Sheet([0.0, 0.0, -3.0], [[0.0, 2.0, 0.0], [0.0, 0.0, 6.0]]);
        let floor = Floor {
            heat: 300.0,
            sun: Some(Sunshine {
                direction: [1.0, 1.0, 0.0],
                shade: 0.2,
                tops: 0.0,
            }),
            ..Floor::default()
        };
        let mut a = Air::new(r, weather(0.0), floor, &[], &[wall], (1, 0.0)).unwrap();
        let at = |x: f64| r.cell_at([x, 0.1, 0.1]).unwrap();
        a.run(1.0, 200).unwrap();
        let (sunny, shady) = (a.warmth(at(1.6)), a.warmth(at(-0.9)));
        assert!(sunny > 3.0 * shady && shady > 0.0, "{sunny} {shady}");
        // Beyond the shadow of the wall the sun shines again.
        assert!(a.warmth(at(-2.6)) > 3.0 * shady);
    }

    #[test]
    fn shapes_hold_their_points() {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let turned = Obstacle::Turned(
            [0.0; 3],
            [
                [2.0 * s, 0.0, 2.0 * s],
                [0.0, 1.0, 0.0],
                [-0.5 * s, 0.0, 0.5 * s],
            ],
        );
        assert!(turned.holds([1.3, 0.5, 1.3], 0.1));
        assert!(!turned.holds([1.3, 0.5, -1.3], 0.1));
        let can = Obstacle::Can([0.0; 3], [0.0, 2.0, 0.0], 0.5);
        assert!(can.holds([0.3, 1.9, 0.3], 0.1) && !can.holds([0.4, 1.0, 0.4], 0.1));
        assert_eq!(can.bounds(), ([-0.5, 0.0, -0.5], [0.5, 2.0, 0.5]));
        // A slanted sheet leaves no gap between the cells on its two sides.
        let sheet = Obstacle::Sheet([-1.0, -1.0, -1.0], [[2.0, 1.4, 0.0], [0.0, 0.0, 2.0]]);
        for i in 0..20 {
            let x = -0.95 + 0.1 * f64::from(i);
            let filled = (0..20).any(|j| sheet.holds([x, -0.95 + 0.1 * f64::from(j), 0.05], 0.1));
            assert!(filled, "{x}");
        }
    }
}
