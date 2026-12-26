//! The air that all things in a scene share: heat rises, wind carries smoke, vapour becomes steam
//! and clouds, and warm air bends the light.
//!
//! The motion comes from `echo_atmos::air`. This module sets it up for a scene and turns the result
//! into what a camera sees: smoke and droplets as volumes, warm air as a region with curved rays.
//!
//! An entry of the catalogue can move its own small box of air. In a scene with one air for all
//! ([`Setup::share`]) every flame, cup and stick of incense gives its heat, vapour and smoke to the
//! same air, the things stand in its way, and the sunlit ground warms it.
//!
//! Left out: the flames of the fire entries keep the shape that they have in still air (the camp
//! fire leans with the wind), and heat that travels as radiation reaches no other thing.
//!
//! Terms: PH-05-029, PH-05-054, PH-08-108, PH-09-013, PH-08-053

use echo_atmos::air::{Air, Floor, Obstacle, Place, Region, Source, Sunshine, Weather};
use echo_atmos::moist::thermo::MoistThermoConstants;
use echo_core::units::{Acceleration, Length, Pressure, Quantity};
use echo_light::integrator::extended::{Bender, ToLocal};
use echo_light::volume::heterogeneous::Lattice;
use echo_params::ParamSet;
use rayon::prelude::*;
use std::sync::Arc;

use crate::fields::cloud;
use crate::gallery::{Light, View};
use crate::shapes::{Surf, v};
use crate::surfaces::{coat, matte};
use crate::{Cx, Group, Parts, Phenomenon, Placement, flat, input, phases, rgb};

/// Extinction (m²/g) and scattering share of the soot of flames: Mulholland & Croarkin (2000),
/// 8.7 m²/g; about a quarter is scattering (unverified).
pub(crate) const SOOT: (f64, f64) = (8.7, 0.25);
/// The same for the pale smoke of smouldering wood, which is mostly scattering (unverified).
pub(crate) const PALE: (f64, f64) = (4.4, 0.9);

/// Share of the power of a filament lamp that warms the glass and from there the air (unverified).
pub(crate) const LAMP_HEAT: f64 = 0.25;

/// Smoke of a kind, kg/s, in the measure of [`Source::smoke`].
pub(crate) fn smoke(rate: f64, (extinction, scattering): (f64, f64)) -> [f64; 2] {
    let all = rate * 1000.0 * extinction;
    [all * (1.0 - scattering), all * scattering]
}

/// Heat that a surface gives to calm air by free convection, W/(m² K). `length` is the size of the
/// surface: `Nu = 0.54 Ra^(1/4)` for small and `0.15 Ra^(1/3)` for large ones (Incropera & DeWitt;
/// properties of air at the film temperature as power laws through 273 K; unverified).
///
/// Terms: PH-06-003, PH-05-029
pub fn exchange(surface: f64, air: f64, length: f64) -> f64 {
    let film = 273.15 + 0.5 * (surface + air);
    let warm = film / 273.15;
    let (k, nu, alpha) = (
        0.0241 * warm.powf(0.8),
        1.33e-5 * warm.powf(1.75),
        1.87e-5 * warm.powf(1.75),
    );
    let ra = 9.81 * (surface - air).abs() / film / (nu * alpha) * length.powi(3);
    k / length * (0.54 * ra.powf(0.25)).max(0.15 * ra.cbrt())
}

/// Latent heat of evaporation at 20 °C, J/kg.
const LATENT: f64 = 2.454e6;

/// Air of a scene. The defaults are a calm room at 20 °C.
#[derive(Debug, Clone, PartialEq)]
pub struct Setup {
    /// Lowest corner of the box of air, m. Its height is that of the ground or floor.
    pub lo: [f64; 3],
    /// Highest corner, m.
    pub hi: [f64; 3],
    /// Cells along the longest side.
    pub cells: usize,
    /// Fresh air at the sides and above; otherwise the scene goes on in the same way sideways.
    pub open: bool,
    /// Temperature at the ground, °C.
    pub celsius: f64,
    /// Relative humidity at the ground, 0 to 1.
    pub humidity: f64,
    /// Pressure at the ground, Pa.
    pub pressure: f64,
    /// Wind along x and z, m/s.
    pub wind: [f64; 2],
    /// Height of the well-mixed air, m, and the rise of the potential temperature above, K/m.
    pub layers: (f64, f64),
    /// Heat of the ground, W/m², and its vapour, kg m⁻² s⁻¹.
    pub ground: (f64, f64),
    /// Sun that warms the ground; things throw a cool shadow. See [`Setup::sunlit`].
    pub sun: Option<Sunshine>,
    /// Roughness of the ground, m.
    pub roughness: f64,
    /// Droplets per m³ of cloudy air (condensation nuclei).
    pub nuclei: f64,
    /// Whether warm air bends the light.
    pub haze: bool,
    /// Time to run, s.
    pub time: f64,
    /// Seed of the small differences from which turbulence starts, and their size, K.
    pub start: (u64, f64),
}

impl Default for Setup {
    fn default() -> Self {
        Self {
            lo: [-1.0, 0.0, -1.0],
            hi: [1.0, 2.0, 1.0],
            cells: 60,
            open: true,
            celsius: 20.0,
            humidity: 0.5,
            pressure: 101_325.0,
            wind: [0.0, 0.0],
            layers: (0.0, 0.0),
            ground: (0.0, 0.0),
            roughness: 1e-3,
            nuclei: 3e8,
            sun: None,
            haze: true,
            time: 5.0,
            start: (1, 0.05),
        }
    }
}

/// Constants of moist air. `R` and `g` come from the parameters of the world; the heat capacity and the
/// latent heat (at 20 °C) are those of the tables (unverified).
fn constants(params: &ParamSet) -> Result<MoistThermoConstants, String> {
    let si = |id: &str| params.si_value(id).map_err(|e| e.to_string());
    let r = si("const.k_B")? * si("const.N_A")?;
    Ok(MoistThermoConstants {
        gravity: Acceleration::new(si("env.planet.surface_gravity")?),
        cp_dry: Quantity::new(1005.0),
        rd: Quantity::new(r / 0.028_965),
        rv: Quantity::new(r / 0.018_015),
        latent_heat: Quantity::new(LATENT),
        reference_pressure: Pressure::new(1.0e5),
    })
}

impl Setup {
    /// Sets the air in motion around the things of a scene.
    ///
    /// # Errors
    /// Fails for an empty box and for values without a physical meaning.
    ///
    /// Terms: PH-05-029
    pub fn start(
        &self,
        params: &ParamSet,
        sources: &[Source],
        obstacles: &[Obstacle],
    ) -> Result<Air, String> {
        let size: [f64; 3] = std::array::from_fn(|k| self.hi[k] - self.lo[k]);
        if size
            .iter()
            .any(|s| s.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater))
        {
            return Err("空気の箱の大きさは正の数にする".into());
        }
        let cell = size.iter().copied().fold(0.0, f64::max) / self.cells.clamp(8, 400) as f64;
        let cells = size.map(|s| Region::size((s / cell).ceil() as usize));
        // The rounded box grows evenly to the sides and upwards.
        let grown = |k: usize| 0.5 * (cells[k] as f64 * cell - size[k]);
        let region = Region {
            lo: [self.lo[0] - grown(0), self.lo[1], self.lo[2] - grown(2)],
            cell,
            cells,
            open: self.open,
        };
        let weather = Weather {
            constants: constants(params)?,
            temperature: self.celsius + 273.15,
            pressure: self.pressure,
            humidity: self.humidity,
            mixed_height: self.layers.0,
            stability: self.layers.1,
            // Scale height of the vapour of the atmosphere, about 2 km (unverified).
            moisture_height: 2000.0,
            wind: self.wind,
        };
        let floor = Floor {
            heat: self.ground.0,
            vapour: self.ground.1,
            roughness: self.roughness,
            sun: self.sun,
        };
        Air::new(region, weather, floor, sources, obstacles, self.start).map_err(|e| e.to_string())
    }

    /// The same air for something that is placed at `at`: its wind has the direction and, for a model
    /// of another size, the speed that belongs to it there (Froude).
    pub fn seen_from(&self, at: &Placement) -> Self {
        let w = at
            .rotation
            .transpose()
            .mul_vec(v(self.wind[0], 0.0, self.wind[1]));
        let k = 1.0 / at.scale.sqrt();
        Self {
            wind: [w.x * k, w.z * k],
            ..self.clone()
        }
    }

    /// Lets the Sun warm the ground. `direct` and `sky` are the light on level ground, W/m²;
    /// `albedo` is that of the ground, and `wet` the share of the heat that evaporates water.
    ///
    /// The ground sends out 80 W/m² more heat radiation than it gets from a clear sky, and a tenth of
    /// the rest goes into the soil (typical daytime values of FAO-56; unverified).
    ///
    /// Terms: PH-06-004, PH-09-013
    pub fn sunlit(&mut self, direction: [f64; 3], direct: f64, sky: f64, albedo: f64, wet: f64) {
        let left = |light: f64| (0.9 * ((1.0 - albedo) * light - 80.0)).max(0.0);
        let all = left(direct + sky);
        self.ground = ((1.0 - wet) * all, wet * all / LATENT);
        self.sun = (all > 0.0 && direction[1] > 0.0).then(|| Sunshine {
            direction,
            shade: left(sky) / all,
            tops: all,
        });
    }

    /// Makes the box fit around the things, with room for what rises from them and for the lee.
    ///
    /// # Errors
    /// Fails when there is nothing to fit it around.
    pub fn surround(&mut self, sources: &[Source], obstacles: &[Obstacle]) -> Result<(), String> {
        let floor = self.lo[1];
        let things = sources.iter().map(|s| s.place.bounds()).chain(
            obstacles
                .iter()
                .filter(|o| !matches!(o, Obstacle::Sheet(..) | Obstacle::Triangle(..)))
                .map(Obstacle::bounds),
        );
        let (mut lo, mut hi) = things
            .reduce(|(a, b), (c, d)| {
                (
                    std::array::from_fn(|k| a[k].min(c[k])),
                    std::array::from_fn(|k| b[k].max(d[k])),
                )
            })
            .ok_or("空気の範囲を決める物がない（[air] に min と max を書く）")?;
        let span = (hi[0] - lo[0])
            .max(hi[2] - lo[2])
            .max(hi[1] - floor)
            .max(0.2);
        for (k, wind) in [(0, self.wind[0]), (2, self.wind[1])] {
            // A plume in the wind goes as far as it rises.
            let lee = |towards: bool| if towards { 1.5 } else { 0.5 };
            lo[k] -= lee(wind < -0.05) * span;
            hi[k] += lee(wind > 0.05) * span;
        }
        lo[1] = floor;
        hi[1] += 1.5 * span;
        (self.lo, self.hi) = (lo, hi);
        Ok(())
    }

    /// Time after which the plumes have filled the box, or the wind has crossed it twice, s.
    pub fn settling(&self, sources: &[Source]) -> f64 {
        let size: [f64; 3] = std::array::from_fn(|k| self.hi[k] - self.lo[k]);
        let lift = |heat: f64| 9.81 * heat.abs() / (1.2 * 1005.0 * (self.celsius + 273.15));
        // The front of a plume moves at half the speed on its axis, `3.4 F^(1/3) z^(-1/3)`.
        let mut plumes: Vec<f64> = sources
            .iter()
            .filter(|s| s.heat != 0.0)
            .map(|s| 0.75 * size[1].powf(4.0 / 3.0) / (1.7 * lift(s.heat).cbrt()))
            .collect();
        plumes.sort_by(f64::total_cmp);
        let slowest = match (plumes.first(), plumes.last()) {
            (Some(&quick), Some(&slow)) => slow.min(3.0 * quick),
            _ => 0.0,
        };
        // Convection over warm ground: Deardorff's speed (F h)^(1/3).
        let thermals = if self.ground.0 > 0.0 {
            2.0 * size[1] / (lift(self.ground.0) * size[1]).cbrt()
        } else {
            0.0
        };
        let calm = 1.3 * slowest.max(thermals);
        let speed = self.wind[0].hypot(self.wind[1]);
        let crossing = if speed > 0.0 {
            2.0 * size[0].max(size[2]) / speed
        } else {
            f64::INFINITY
        };
        match (calm > 0.0, crossing.is_finite()) {
            (true, _) => calm.min(crossing),
            (false, true) => crossing,
            (false, false) => 0.0,
        }
    }

    /// Runs one air for all things of a scene, and tells what a camera sees of it, with notes about
    /// the run for the metadata. Sources outside the box are left out and named.
    ///
    /// # Errors
    /// Like [`Setup::start`] and [`Setup::show`], and when the run takes too long.
    ///
    /// Terms: PH-05-029, PH-05-054, PH-08-108
    pub fn share(
        &self,
        params: &ParamSet,
        sources: &[Source],
        obstacles: &[Obstacle],
    ) -> Result<(Parts, Vec<String>), String> {
        // The box of the air can be a little larger than asked for, never smaller.
        let within = |p: [f64; 3]| (0..3).all(|k| self.lo[k] <= p[k] && p[k] < self.hi[k]);
        let (inside, outside): (Vec<Source>, Vec<Source>) =
            sources.iter().partition(|s| within(s.place.middle()));
        let mut air = self.start(params, &inside, obstacles)?;
        air.run(self.time, 20_000).map_err(|e| e.to_string())?;
        let parts = self.show(&air)?;
        let r = air.region();
        let heat: f64 = inside.iter().map(|s| s.heat).sum();
        let mut notes = vec![format!(
            "air: {} x {} x {} cells of {:.4} m from {:?} m, {:.2} s in {} steps, {} °C, humidity {}, \
             wind {:?} m/s, {} sources with {heat:.1} W, ground {:.1} W/m² and {:.2e} kg/(m² s) of \
             vapour, {} bodies [PH-05-029 PH-05-054]",
            r.cells[0],
            r.cells[1],
            r.cells[2],
            r.cell,
            r.lo,
            air.time(),
            air.steps(),
            self.celsius,
            self.humidity,
            self.wind,
            inside.len(),
            self.ground.0,
            self.ground.1,
            obstacles.len(),
        )];
        for s in outside {
            notes.push(format!(
                "air: a source of {:.1} W at {:?} lies outside the box and is left out",
                s.heat,
                s.place.middle()
            ));
        }
        Ok((parts, notes))
    }

    /// What a camera sees of the air.
    ///
    /// # Errors
    /// Fails when a field cannot be stored.
    ///
    /// Terms: PH-08-053, PH-08-108
    pub fn show(&self, air: &Air) -> Result<Parts, String> {
        let mut parts = Parts::default();
        // Droplets of the same number everywhere: the extinction `2 π r² N` goes with w^(2/3).
        let radius =
            |w: f64| (3.0 * w / (4.0 * std::f64::consts::PI * 1000.0 * self.nuclei)).cbrt();
        if let Some((wet, most)) = field(air, 1e-7, |i| air.droplets(i))? {
            // One phase function for the whole cloud, for the typical drop.
            let typical = (0.8 * radius(most)).clamp(5e-7, 2e-5);
            let sigma = 2.0 * std::f64::consts::PI * self.nuclei;
            let wet = map(&wet, |w| radius(w).powi(2))?;
            parts.volumes.push(cloud(
                wet,
                flat(0.0),
                flat(sigma),
                phases::drops((typical * 1e6).round().max(1.0) * 1e-6, 0.3)?,
            )?);
        }
        // Smoke that takes away less than 1e-4 of the light on its way through the box is left out.
        let r = air.region();
        let least = 1e-4 / (r.cell * r.cells.iter().copied().fold(1.0, |m, n| (n as f64).max(m)));
        for kind in 0..2 {
            if let Some((seen, _)) = field(air, least, |i| air.smoke(i)[kind])? {
                // Finer than the wavelength: about 1/λ.
                let s = rgb::sampled(|l| 0.633e-6 / l.value());
                let (absorbed, scattered) = if kind == 0 {
                    (s, flat(0.0))
                } else {
                    (flat(0.0), s)
                };
                parts
                    .volumes
                    .push(cloud(seen, absorbed, scattered, phases::hg(0.6)?)?);
            }
        }
        if let Some((lo, hi)) = extent(air, 2.0).filter(|_| self.haze) {
            // Gladstone–Dale: n − 1 = K ρ with K = 2.26e-4 m³/kg for visible light in air.
            let [nx, ny, _] = r.cells;
            let dims: [usize; 3] = std::array::from_fn(|k| hi[k] - lo[k] + 1);
            let mut values = Vec::with_capacity(dims.iter().product());
            for k in lo[2]..=hi[2] {
                for j in lo[1]..=hi[1] {
                    for i in lo[0]..=hi[0] {
                        values.push(2.26e-4 * air.density(i + nx * (j + ny * k)));
                    }
                }
            }
            let c = r.center(lo[0] + nx * (lo[1] + ny * lo[2]));
            let n = Lattice::new(v(c[0], c[1], c[2]), Length::new(r.cell), dims, values)
                .map_err(|e| format!("{e:?}"))?;
            parts.benders.push(Bender::Index {
                to_local: ToLocal::identity(),
                field: Arc::new(n),
            });
        }
        Ok(parts)
    }
}

fn map(l: &Lattice, f: impl Fn(f64) -> f64 + Sync) -> Result<Lattice, String> {
    crate::gas::mapped(l, |_, x| f(x))
}

/// The one air of a scene as the user describes it, for scene files and for ECHO Studio.
#[derive(Debug, Clone, PartialEq)]
pub struct Shared {
    /// Air. The box, the time, the nuclei and the ground are set by [`Shared::blow`].
    pub setup: Setup,
    /// Lowest and highest corner, m. `None`: a box around the things.
    pub range: Option<([f64; 3], [f64; 3])>,
    /// Time that the air has moved, s. `None`: until the plumes have filled the box.
    pub time: Option<f64>,
    /// Droplets per m³ of cloudy air. `None`: 3e8 for clouds and 5e10 for steam.
    pub nuclei: Option<f64>,
    /// Heat of the ground (W/m²) in place of that from the Sun.
    pub heat: Option<f64>,
    /// Sunshine on the ground, when the Sun warms it.
    pub day: Option<Daylight>,
}

/// Light on level ground over all wavelengths, and the ground.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Daylight {
    /// Direction to the Sun.
    pub direction: [f64; 3],
    /// Light of the Sun, W/m².
    pub direct: f64,
    /// Light of the sky, W/m².
    pub sky: f64,
    /// Reflectance of the ground.
    pub albedo: f64,
    /// Share of the heat of the ground that evaporates water.
    pub wet: f64,
}

impl Shared {
    /// Runs the air among the things of the scene. See [`Setup::share`].
    ///
    /// # Errors
    /// Like [`Setup::surround`] and [`Setup::share`].
    ///
    /// Terms: PH-05-029, PH-05-054
    pub fn blow(
        &self,
        params: &ParamSet,
        sources: &[Source],
        obstacles: &[Obstacle],
    ) -> Result<(Parts, Vec<String>), String> {
        let mut s = self.setup.clone();
        match self.range {
            Some((lo, hi)) => (s.lo, s.hi) = (lo, hi),
            None => s.surround(sources, obstacles)?,
        }
        if let Some(d) = &self.day {
            s.sunlit(d.direction, d.direct, d.sky, d.albedo, d.wet);
        }
        if let Some(heat) = self.heat {
            s.ground.0 = heat;
        }
        let size = (0..3).map(|k| s.hi[k] - s.lo[k]).fold(0.0, f64::max);
        let wide = size > 200.0;
        s.nuclei = self.nuclei.unwrap_or(if wide { 3e8 } else { 5e10 });
        if wide {
            // The air over a landscape is never as even as that in a room.
            s.start.1 = 0.3;
        }
        s.time = self.time.unwrap_or(s.settling(sources));
        s.share(params, sources, obstacles)
    }
}

/// Smallest box of cells `(lowest, highest)` that holds all with `f`, with one more around it.
fn bounds(air: &Air, f: impl Fn(usize) -> bool + Sync) -> Option<([usize; 3], [usize; 3])> {
    let [nx, ny, nz] = air.region().cells;
    let hits: Vec<usize> = (0..nx * ny * nz)
        .into_par_iter()
        .filter(|&i| f(i))
        .collect();
    let q = |i: usize| [i % nx, i / nx % ny, i / (nx * ny)];
    let first = q(*hits.first()?);
    let (lo, hi) = hits.iter().fold((first, first), |(lo, hi), &i| {
        let p = q(i);
        (
            std::array::from_fn(|k| lo[k].min(p[k])),
            std::array::from_fn(|k| hi[k].max(p[k])),
        )
    });
    let n = [nx, ny, nz];
    Some((
        lo.map(|a| a.saturating_sub(1)),
        std::array::from_fn(|k| (hi[k] + 1).min(n[k] - 1)),
    ))
}

/// Cells that are warmer than the air at rest by more than `kelvin`.
fn extent(air: &Air, kelvin: f64) -> Option<([usize; 3], [usize; 3])> {
    bounds(air, |i| air.warmth(i).abs() > kelvin)
}

/// Field on the smallest lattice that holds all its values above `least`, and its largest value.
fn field(
    air: &Air,
    least: f64,
    f: impl Fn(usize) -> f64 + Sync,
) -> Result<Option<(Lattice, f64)>, String> {
    let Some((lo, hi)) = bounds(air, |i| f(i) > least) else {
        return Ok(None);
    };
    let r = air.region();
    let [nx, ny, _] = r.cells;
    let dims: [usize; 3] = std::array::from_fn(|k| hi[k] - lo[k] + 1);
    let values: Vec<f64> = (0..dims.iter().product())
        .into_par_iter()
        .map(|n| {
            let q = [n % dims[0], n / dims[0] % dims[1], n / (dims[0] * dims[1])];
            let x = f(lo[0] + q[0] + nx * (lo[1] + q[1] + ny * (lo[2] + q[2])));
            if x > least { x } else { 0.0 }
        })
        .collect();
    let most = values.iter().copied().fold(0.0, f64::max);
    let c = r.center(lo[0] + nx * (lo[1] + ny * lo[2]));
    let l = Lattice::new(v(c[0], c[1], c[2]), Length::new(r.cell), dims, values)
        .map_err(|e| format!("{e:?}"))?;
    Ok(Some((l, most)))
}

/// Gives the heat, vapour and smoke of an entry to the air: that of the scene, or else a box of its own,
/// whose picture is added to the things of the entry.
fn blow(
    cx: &Cx,
    setup: &Setup,
    sources: &[Source],
    obstacles: &[Obstacle],
    mut parts: Parts,
) -> Result<Parts, String> {
    if cx.air.is_some() {
        if cx.time != 0.0 {
            return Err(
                "時刻は場面全体の空気（[air] の time_s）が決めるので、ここでは指定できない".into(),
            );
        }
        parts.sources.extend(sources);
        parts.obstacles.extend(obstacles);
        return Ok(parts);
    }
    let mut air = setup.start(cx.params, sources, obstacles)?;
    air.run(setup.time, 20_000).map_err(|e| e.to_string())?;
    let seen = setup.show(&air)?;
    parts.volumes.extend(seen.volumes);
    parts.benders.extend(seen.benders);
    Ok(parts)
}

/// Seed of the turbulence: that of the entry, or of the air of the scene.
fn seed(cx: &Cx) -> Result<u64, String> {
    Ok(cx.of_air("seed", |a| a.start.0 as f64)?.round().max(0.0) as u64)
}

/// Warm or cold water in an open cup with the radius `r`, whose rim is around `rim`: heat, and vapour
/// with the same exchange (Lewis).
///
/// Terms: PH-06-003, PH-09-039
pub fn open_water(rim: [f64; 3], r: f64, celsius: f64, room: f64, humidity: f64) -> Source {
    let area = std::f64::consts::PI * r * r;
    let h = exchange(celsius, room, r);
    let wet = |c: f64| {
        let e = echo_atmos::air::saturation_pressure(Quantity::new(c + 273.15)).value();
        e / (461.5 * (c + 273.15))
    };
    Source {
        place: Place::Column {
            foot: rim,
            radius: 0.9 * r,
            height: 0.2 * r,
        },
        heat: h * area * (celsius - room),
        vapour: h / (1.2 * 1005.0) * area * (wet(celsius) - humidity * wet(room)).max(0.0),
        smoke: [0.0; 2],
    }
}

/// Heat that a warm body gives to the air around it. `area` is its surface and `length` its size, m.
///
/// Terms: PH-06-003, PH-05-029
pub fn warm_body(body: Obstacle, celsius: f64, area: f64, length: f64, room: f64) -> Source {
    Source {
        place: Place::Around(body),
        heat: exchange(celsius, room, length) * area * (celsius - room),
        vapour: 0.0,
        smoke: [0.0; 2],
    }
}

fn incense(cx: &Cx) -> Result<Parts, String> {
    let tall = 0.09;
    let tip = v(0.0, tall, 0.0);
    let setup = Setup {
        lo: [-0.08, 0.0, -0.08],
        hi: [0.08, 0.42, 0.08],
        cells: 108,
        wind: [cx.of_air("draught", |a| a.wind[0])?, 0.0],
        time: 4.0 + cx.time,
        start: (seed(cx)?, 0.05),
        ..Setup::default()
    };
    // A stick burns about 1 mg/s of wood powder at 15 kJ/g; a tenth of the heat goes to the air and
    // 4 % of the mass becomes smoke (order of magnitude, unverified).
    let rate = cx.get("burn") * 1e-6;
    let source = Source {
        place: Place::Column {
            foot: [tip.x, tip.y - 0.003, tip.z],
            radius: 0.003,
            height: 0.006,
        },
        heat: 0.1 * rate * 15e6,
        vapour: 0.5 * rate,
        smoke: smoke(0.04 * rate, PALE),
    };
    let stick = Surf::tube(&[v(0.0, 0.0, 0.0), tip], 12, |_| 0.0011);
    let ember = Surf::tube(&[tip - v(0.0, 0.004, 0.0), tip], 12, |_| 0.0013);
    let hot = echo_light::integrator::extended::ScalarField::Uniform(1000.0);
    let parts = vec![
        stick.with(matte([0.25, 0.18, 0.1]))?,
        ember.with(matte([0.1; 3]).with_thermal(crate::surfaces::glow(cx, hot)?))?,
    ];
    blow(cx, &setup, &[source], &[], parts.into())
}

fn hot_drink(cx: &Cx) -> Result<Parts, String> {
    let (r, h, fill) = (0.04, 0.08, 0.07);
    let hot = cx.get("drink");
    let room = cx.of_air("room", |a| a.celsius)?;
    let humidity = cx.of_air("humidity", |a| 100.0 * a.humidity)? / 100.0;
    let setup = Setup {
        lo: [-0.13, 0.0, -0.13],
        hi: [0.13, 0.42, 0.13],
        cells: 80,
        celsius: room,
        humidity,
        // Droplets of steam over a cup: a few micrometres (unverified).
        nuclei: 5e10,
        time: 3.0 + cx.time,
        start: (seed(cx)?, 0.05),
        wind: [cx.of_air("draught", |a| a.wind[0])?, 0.0],
        ..Setup::default()
    };
    let source = open_water([0.0, h, 0.0], r, hot, room, humidity);
    let w = 0.003;
    let cup = [
        (0.0, 0.0),
        (0.8 * r, 0.0),
        (r + w, 0.02),
        (r + w, h - 0.001),
        (r + 0.5 * w, h),
        (r, h - 0.001),
        (r, 0.02),
        (0.75 * r, w),
        (0.0, w),
    ];
    let drink = [(r - 1e-5, fill), (0.0, fill)];
    let glaze = coat(flat(0.75), "water", Vec::new(), 0.0)?;
    let coffee = coat(
        rgb::sampled(|l| 0.02 + 0.06 * ((l.value() * 1e9 - 550.0) / 150.0).clamp(0.0, 1.0)),
        "water",
        Vec::new(),
        0.0,
    )?;
    let parts = vec![
        Surf::lathe(&cup, 96).with(glaze)?,
        Surf::lathe(&drink, 96).with(coffee)?,
    ];
    let solid = Obstacle::Can([0.0; 3], [0.0, h - 0.005, 0.0], r + w);
    blow(cx, &setup, &[source], &[solid], parts.into())
}

fn cumulus(cx: &Cx) -> Result<Parts, String> {
    if cx.air.is_some() {
        return Err(
            "雲は空気そのものなので、[air] と一緒には置けない（[air] の範囲を数 km にして日なたの \
             地面で暖めると、同じ計算で雲ができる）"
                .into(),
        );
    }
    let setup = Setup {
        lo: [-2800.0, 0.0, -2800.0],
        hi: [2800.0, 3600.0, 2800.0],
        cells: 72,
        open: false,
        celsius: cx.get("temperature"),
        humidity: cx.get("humidity") / 100.0,
        wind: [cx.get("wind"), 0.0],
        layers: (cx.get("mixed"), 0.004),
        ground: (cx.get("heat"), cx.get("evaporation") / 2.454e6),
        roughness: 0.1,
        nuclei: 3e8,
        time: 60.0 * cx.get("minutes") + cx.time,
        start: (seed(cx)?, 0.3),
        ..Setup::default()
    };
    blow(cx, &setup, &[], &[], Parts::default())
}

fn chimney(cx: &Cx) -> Result<Parts, String> {
    let (tall, r) = (12.0, 0.6);
    let setup = Setup {
        lo: [-8.0, 0.0, -9.0],
        hi: [40.0, 30.0, 9.0],
        cells: 120,
        celsius: 15.0,
        wind: [cx.of_air("wind", |a| a.wind[0])?, 0.0],
        roughness: 0.03,
        time: 20.0 + cx.time,
        start: (seed(cx)?, 0.05),
        layers: (0.0, cx.of_air("stability", |a| 1e3 * a.layers.1)? * 1e-3),
        ..Setup::default()
    };
    let source = Source {
        place: Place::Column {
            foot: [0.0, tall, 0.0],
            radius: r,
            height: 0.8,
        },
        heat: cx.get("heat") * 1e3,
        vapour: 0.0,
        smoke: smoke(cx.get("smoke") * 1e-3, (8.7, 0.4)),
    };
    let stack = [
        (0.0, 0.0),
        (1.1, 0.0),
        (r + 0.15, tall),
        (r, tall),
        (r, tall - 1.0),
        (0.0, tall - 1.0),
    ];
    let parts = vec![Surf::lathe(&stack, 48).with(crate::stuff::concrete(61)?)?];
    let body = Obstacle::Can([0.0; 3], [0.0, tall - 0.3, 0.0], 0.8);
    blow(cx, &setup, &[source], &[body], parts.into())
}

fn heat_haze(cx: &Cx) -> Result<Parts, String> {
    // A hot plate in front of a striped wall: the stripes waver.
    let (half, y) = (0.25, 0.06);
    let setup = Setup {
        lo: [-0.45, 0.0, -0.45],
        hi: [0.45, 0.9, 0.45],
        cells: 90,
        time: 3.0 + cx.time,
        start: (seed(cx)?, 0.05),
        ..Setup::default()
    };
    let hot = cx.get("plate");
    let room = cx.air.as_ref().map_or(setup.celsius, |a| a.celsius);
    let area = std::f64::consts::PI * half * half;
    let source = Source {
        place: Place::Column {
            foot: [0.0, y, 0.0],
            radius: half,
            height: 0.02,
        },
        heat: exchange(hot, room, half) * area * (hot - room),
        vapour: 0.0,
        smoke: [0.0; 2],
    };
    let disc = [(0.0, y - 0.02), (half, y - 0.02), (half, y), (0.0, y)];
    let mut parts = vec![Surf::lathe(&disc, 72).with(matte([0.08; 3]))?];
    for (offset, colour) in [(0.0, 0.8), (1.0, 0.03)] {
        let mut stripes = Surf::default();
        for i in 0..20 {
            let x = -1.0 + 0.1 * (f64::from(i) + 0.5 * offset);
            stripes.add(Surf::cuboid(v(x, 0.0, -1.62), v(x + 0.05, 1.5, -1.6)));
        }
        parts.push(stripes.with(matte([colour; 3]))?);
    }
    let solid = Obstacle::Can([0.0; 3], [0.0, y, 0.0], half);
    blow(cx, &setup, &[source], &[solid], parts.into())
}

pub(crate) static ENTRIES: &[Phenomenon] = &[
    Phenomenon {
        id: "incense",
        label: "線香の煙",
        group: Group::Air,
        terms: &["PH-05-054", "PH-05-029", "PH-05-003"],
        about: "暖かい煙が細く昇り、途中で乱れる。空気の流れを三次元で解く",
        inputs: &[
            input("burn", "燃える速さ", "mg/s", 1.0, 0.1, 5.0),
            input("draught", "すきま風", "m/s", 0.0, -0.3, 0.3),
            input("seed", "乱れの種", "1", 1.0, 0.0, 999.0),
        ],
        duration: Some(4.0),
        view: View::new([0.0, 0.22, 0.85], [0.0, 0.2, 0.0], 28.0, Light::Studio),
        build: incense,
    },
    Phenomenon {
        id: "hot_drink",
        label: "湯気の立つカップ",
        group: Group::Air,
        terms: &["PH-05-029", "PH-06-003", "PH-08-053"],
        about: "蒸発した水蒸気が冷えて細かい水滴になる。部屋の温度と湿度で湯気の量が変わる",
        inputs: &[
            input("drink", "飲み物の温度", "°C", 85.0, 20.0, 98.0),
            input("room", "部屋の温度", "°C", 15.0, -20.0, 35.0),
            input("humidity", "湿度", "%", 60.0, 0.0, 99.0),
            input("draught", "すきま風", "m/s", 0.0, -0.3, 0.3),
            input("seed", "乱れの種", "1", 1.0, 0.0, 999.0),
        ],
        duration: Some(4.0),
        view: View::new([0.0, 0.26, 0.7], [0.0, 0.13, 0.0], 26.0, Light::Studio),
        build: hot_drink,
    },
    Phenomenon {
        id: "heat_haze",
        label: "陽炎（熱い板の上のゆらぎ）",
        group: Group::Air,
        terms: &["PH-08-108", "PH-05-029", "PH-08-025"],
        about: "暖まった空気の濃淡で光が曲がり、向こうの縞が揺れて見える",
        inputs: &[
            input("plate", "板の温度", "°C", 400.0, 20.0, 900.0),
            input("seed", "乱れの種", "1", 1.0, 0.0, 999.0),
        ],
        duration: Some(3.0),
        view: View::new([0.0, 0.28, 3.0], [0.0, 0.3, 0.0], 13.0, Light::Overcast),
        build: heat_haze,
    },
    Phenomenon {
        id: "chimney",
        label: "煙突の煙と風",
        group: Group::Air,
        terms: &["PH-05-054", "PH-05-032", "PH-05-033"],
        about: "煙が浮力で昇りながら風に流される。空気の層が安定だと横にたなびく",
        inputs: &[
            input("wind", "風", "m/s", 3.0, 0.0, 12.0),
            input("heat", "煙の熱", "kW", 300.0, 0.0, 3000.0),
            input("smoke", "すす", "g/s", 5.0, 0.0, 50.0),
            input("stability", "上空ほど暖かい度合い", "K/km", 0.0, 0.0, 50.0),
            input("seed", "乱れの種", "1", 1.0, 0.0, 999.0),
        ],
        duration: Some(20.0),
        view: View::new(
            [14.0, 8.0, 52.0],
            [14.0, 15.0, 0.0],
            40.0,
            Light::Day(40.0, 60.0),
        ),
        build: chimney,
    },
    Phenomenon {
        id: "cumulus",
        label: "積雲（日なたの上昇気流が作る雲）",
        group: Group::Air,
        terms: &["PH-09-013", "PH-05-029", "PH-09-014"],
        about: "地面で暖まった空気が昇り、冷えて雲になる。雲の底の高さは気温と湿度で決まる",
        inputs: &[
            input("temperature", "地上の気温", "°C", 27.0, 0.0, 40.0),
            input("humidity", "地上の湿度", "%", 62.0, 10.0, 95.0),
            input("heat", "地面が空気を暖める強さ", "W/m²", 250.0, 0.0, 600.0),
            input("evaporation", "蒸発に使われる熱", "W/m²", 250.0, 0.0, 600.0),
            input("mixed", "混ざった空気の厚さ", "m", 900.0, 100.0, 2500.0),
            input("wind", "風", "m/s", 3.0, 0.0, 20.0),
            input("minutes", "日が照ってからの時間", "分", 60.0, 5.0, 240.0),
            input("seed", "乱れの種", "1", 1.0, 0.0, 999.0),
        ],
        duration: Some(1800.0),
        view: View::new(
            [0.0, 60.0, 6800.0],
            [0.0, 1500.0, 0.0],
            44.0,
            Light::Day(48.0, 150.0),
        ),
        build: cumulus,
    },
];
