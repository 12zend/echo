//! Bay tides and seiches: Merian periods, tidal-current amplitude, and the free
//! oscillation of a closed rectangular basin (PH-10-022 T0/T1, PH-10-007 T0, PH-10-006).
//!
//! - Merian (1828) period of the first `n` modes of a closed channel of length `L` and
//!   uniform depth `H`: `T_n = 2 L / (n sqrt(g H))`. For a rectangular basin with walls
//!   on all sides, the modes are `omega_{nm} = pi sqrt(g H) sqrt((n / L_x)^2 + (m / L_y)^2)`
//!   (Rabinovich, 2009, *Handbook of Coastal and Ocean Engineering*; unverified).
//! - Progressive long-wave tidal current `U = sqrt(g / H) a`, where `a` is the
//!   elevation amplitude (peak, not RMS). This holds for `k H << 1`.
//! - [`ClosedBasin`] integrates the linear shallow-water equations on a staggered (C)
//!   grid, with walls where the normal velocity is zero. The scheme is forward-backward
//!   (symplectic Euler) in time, and conserves the volume exactly, because the flux
//!   divergence telescopes over the closed boundary.
//!
//! Terms: PH-10-022, PH-10-007, PH-10-006

use echo_core::units::{Acceleration, Frequency, Length, Time, Velocity, Volume};

use super::{CirculationError, require_positive};

/// Merian period `T_n = 2 L / (n sqrt(g H))` of the mode `n >= 1` of a closed channel.
///
/// Terms: PH-10-022
pub fn merian_period(
    length: Length<f64>,
    depth: Length<f64>,
    gravity: Acceleration<f64>,
    mode: u32,
) -> Result<Time<f64>, CirculationError> {
    require_positive(length.value())?;
    require_positive(depth.value())?;
    require_positive(gravity.value())?;
    if mode == 0 {
        return Err(CirculationError::InvalidInput);
    }
    let c = (gravity.value() * depth.value()).sqrt();
    Ok(Time::new(2.0 * length.value() / (f64::from(mode) * c)))
}

/// Peak tidal-current amplitude `U = sqrt(g / H) a` of a progressive long wave.
///
/// `elevation_amplitude` is the peak elevation amplitude `a`, not the RMS value. The
/// relation is `u = (c / H) eta` with `c = sqrt(g H)`, valid for `k H << 1`.
///
/// Terms: PH-10-007
pub fn progressive_wave_current_amplitude(
    elevation_amplitude: Length<f64>,
    depth: Length<f64>,
    gravity: Acceleration<f64>,
) -> Result<Velocity<f64>, CirculationError> {
    require_positive(depth.value())?;
    require_positive(gravity.value())?;
    if !elevation_amplitude.value().is_finite() {
        return Err(CirculationError::InvalidInput);
    }
    Ok(Velocity::new(
        (gravity.value() / depth.value()).sqrt() * elevation_amplitude.value().abs(),
    ))
}

/// A closed rectangular basin of uniform depth.
///
/// Terms: PH-10-022
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RectangularBasin {
    lx: f64,
    ly: f64,
    depth: f64,
    gravity: f64,
}

impl RectangularBasin {
    /// Creates a basin of side lengths `lx`, `ly`, uniform depth, and gravity.
    ///
    /// Terms: PH-10-022
    pub fn new(
        lx: Length<f64>,
        ly: Length<f64>,
        depth: Length<f64>,
        gravity: Acceleration<f64>,
    ) -> Result<Self, CirculationError> {
        require_positive(lx.value())?;
        require_positive(ly.value())?;
        require_positive(depth.value())?;
        require_positive(gravity.value())?;
        Ok(Self {
            lx: lx.value(),
            ly: ly.value(),
            depth: depth.value(),
            gravity: gravity.value(),
        })
    }

    /// Wave speed `sqrt(g H)`.
    ///
    /// Terms: PH-10-022
    pub fn wave_speed(&self) -> Velocity<f64> {
        Velocity::new((self.gravity * self.depth).sqrt())
    }

    /// Natural angular frequency of the mode `(n, m)` with `n` nodes in `x` and `m` in `y`.
    ///
    /// The mode shape is `cos(n pi x / L_x) cos(m pi y / L_y)`.
    ///
    /// Terms: PH-10-022
    pub fn mode_frequency(&self, n: u32, m: u32) -> Frequency<f64> {
        let kx = f64::from(n) * std::f64::consts::PI / self.lx;
        let ky = f64::from(m) * std::f64::consts::PI / self.ly;
        Frequency::new(self.wave_speed().value() * (kx * kx + ky * ky).sqrt())
    }

    /// Period of the mode `(n, m)`.
    ///
    /// Terms: PH-10-022
    pub fn mode_period(&self, n: u32, m: u32) -> Result<Time<f64>, CirculationError> {
        let omega = self.mode_frequency(n, m).value();
        if omega == 0.0 {
            return Err(CirculationError::InvalidInput);
        }
        Ok(Time::new(2.0 * std::f64::consts::PI / omega))
    }

    /// Basin surface area `L_x L_y`, in `m^2`.
    pub fn area(&self) -> f64 {
        self.lx * self.ly
    }

    /// Side lengths `(L_x, L_y)` in metres.
    pub fn sides(&self) -> (f64, f64) {
        (self.lx, self.ly)
    }

    /// Depth `H` in metres.
    pub fn depth(&self) -> f64 {
        self.depth
    }

    /// Gravity in `m s^-2`.
    pub fn gravity(&self) -> f64 {
        self.gravity
    }
}

/// Linear shallow-water solver on a closed rectangular basin (C grid, forward-backward).
///
/// The elevation `eta` sits at cell centres `(i, j)`, `i < nx`, `j < ny`. The depth-averaged
/// velocities `u` sit on x-faces and `v` on y-faces. Walls are at the outer faces, where
/// the normal velocity is zero.
///
/// Terms: PH-10-022
#[derive(Debug, Clone)]
pub struct ClosedBasin {
    basin: RectangularBasin,
    nx: usize,
    ny: usize,
    dx: f64,
    dy: f64,
    dt: f64,
    eta: Vec<f64>,
    u: Vec<f64>,
    v: Vec<f64>,
    time: f64,
}

impl ClosedBasin {
    /// Creates the solver with the initial elevation `initial(x, y)` and velocities at rest.
    ///
    /// The time step is `dt = cfl / (c sqrt(1/dx^2 + 1/dy^2))`, with `0 < cfl <= 1`.
    ///
    /// Terms: PH-10-022
    pub fn new(
        basin: RectangularBasin,
        nx: usize,
        ny: usize,
        cfl: f64,
        initial: impl Fn(Length<f64>, Length<f64>) -> Length<f64>,
    ) -> Result<Self, CirculationError> {
        if nx < 2 || ny < 1 || !(cfl > 0.0 && cfl <= 1.0) {
            return Err(CirculationError::InvalidInput);
        }
        let dx = basin.lx / nx as f64;
        let dy = basin.ly / ny as f64;
        let c = basin.wave_speed().value();
        let dt = cfl / (c * (1.0 / (dx * dx) + 1.0 / (dy * dy)).sqrt());
        let mut eta = Vec::with_capacity(nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                let x = (i as f64 + 0.5) * dx;
                let y = (j as f64 + 0.5) * dy;
                eta.push(initial(Length::new(x), Length::new(y)).value());
            }
        }
        Ok(Self {
            basin,
            nx,
            ny,
            dx,
            dy,
            dt,
            eta,
            u: vec![0.0; (nx + 1) * ny],
            v: vec![0.0; nx * (ny + 1)],
            time: 0.0,
        })
    }

    /// Time step `dt`.
    ///
    /// Terms: PH-10-022
    pub fn time_step(&self) -> Time<f64> {
        Time::new(self.dt)
    }

    /// Elapsed model time.
    ///
    /// Terms: PH-10-022
    pub fn time(&self) -> Time<f64> {
        Time::new(self.time)
    }

    /// Surface elevation of the cell `(i, j)`.
    ///
    /// Terms: PH-10-022
    pub fn elevation(&self, i: usize, j: usize) -> Length<f64> {
        Length::new(self.eta[j * self.nx + i])
    }

    /// Total water volume above the datum, `sum eta dA`.
    ///
    /// Terms: PH-10-022
    pub fn volume(&self) -> Volume<f64> {
        let cell = self.dx * self.dy;
        Volume::new(self.eta.iter().sum::<f64>() * cell)
    }

    /// Advances the solution by one time step.
    ///
    /// Terms: PH-10-022
    pub fn step(&mut self) {
        let g = self.basin.gravity;
        let h = self.basin.depth;
        let (nx, ny, dx, dy, dt) = (self.nx, self.ny, self.dx, self.dy, self.dt);

        for j in 0..ny {
            for i in 1..nx {
                let d_eta = self.eta[j * nx + i] - self.eta[j * nx + i - 1];
                self.u[j * (nx + 1) + i] -= g * dt * d_eta / dx;
            }
        }
        for j in 1..ny {
            for i in 0..nx {
                let d_eta = self.eta[j * nx + i] - self.eta[(j - 1) * nx + i];
                self.v[j * nx + i] -= g * dt * d_eta / dy;
            }
        }
        for j in 0..ny {
            for i in 0..nx {
                let du = self.u[j * (nx + 1) + i + 1] - self.u[j * (nx + 1) + i];
                let dv = self.v[(j + 1) * nx + i] - self.v[j * nx + i];
                self.eta[j * nx + i] -= h * dt * (du / dx + dv / dy);
            }
        }
        self.time += dt;
    }
}
