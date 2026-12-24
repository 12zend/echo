//! Small 2D DEM of the Brazil-nut effect in a vertically vibrated container.
//!
//! The container frame carries `N` small disks and one larger intruder. The
//! driving acceleration in the container frame is
//! `a_y(t) = -g + A omega^2 sin(omega t)`, with `omega = 2 pi f`; the
//! dimensionless shaking strength is `Gamma = A omega^2 / g` (card PH-04-059).
//! Contacts are linear springs with viscous damping, Coulomb-limited
//! tangential friction and rigid walls. Particles are non-rotating 2D disks of
//! unit thickness; this restriction is stated in the lab warnings.
//!
//! Terms: PH-04-059

use echo_core::rng::Rng;
use echo_core::units::{Acceleration, Density, Dimensionless, Frequency, Length, Mass, Time};

use super::{GranularFlowError, positive};

/// Inputs of the small Brazil-nut DEM.
///
/// Terms: PH-04-059
#[derive(Clone, Copy, Debug)]
pub struct BrazilNutParams {
    /// Container vibration amplitude `A` (m).
    pub amplitude: Length,
    /// Vibration frequency `f` (Hz); `omega = 2 pi f`.
    pub frequency: Frequency,
    /// Gravitational acceleration `g` (m s^-2).
    pub gravity: Acceleration,
    /// Small-particle radius (m).
    pub small_radius: Length,
    /// Large-intruder radius (m).
    pub large_radius: Length,
    /// Container width (m).
    pub container_width: Length,
    /// Container height (m).
    pub container_height: Length,
    /// Particle density (kg m^-3, unit thickness).
    pub density: Density,
    /// Coulomb friction coefficient (dimensionless).
    pub friction: Dimensionless,
    /// Time step (s).
    pub dt: Time,
    /// Number of vibration cycles after settling.
    pub cycles: usize,
    /// Number of explicit steps per vibration cycle.
    pub steps_per_cycle: usize,
    /// Settling steps before vibration starts.
    pub settle_steps: usize,
    /// Counter-based RNG seed.
    pub seed: u64,
}

/// Result of the Brazil-nut DEM run.
///
/// Terms: PH-04-059
#[derive(Clone, Debug)]
pub struct BrazilNutResult {
    /// Shaking strength `Gamma = A omega^2 / g`.
    pub gamma: Dimensionless,
    /// Large-particle centre height before vibration (m).
    pub initial_large_height: Length,
    /// Large-particle centre height after vibration (m).
    pub final_large_height: Length,
    /// Large-particle height at the end of each cycle.
    pub history: Vec<(Time, Length)>,
    /// Number of small particles.
    pub small_count: usize,
    /// Number of large intruders.
    pub large_count: usize,
    /// Total mass (kg, unit thickness).
    pub total_mass: Mass,
    /// Final disk centres `(x, y)`, radii and large flags.
    pub disks: Vec<([Length; 2], Length, bool)>,
    /// Container size (width, height).
    pub container: [Length; 2],
}

struct Disk {
    x: f64,
    y: f64,
    vx: f64,
    vy: f64,
    r: f64,
    m: f64,
    large: bool,
}

fn build_bed(p: &BrazilNutParams) -> Result<(Vec<Disk>, usize), GranularFlowError> {
    let w = positive("container_width", p.container_width.value())?;
    let h = positive("container_height", p.container_height.value())?;
    let rs = positive("small_radius", p.small_radius.value())?;
    let rl = positive("large_radius", p.large_radius.value())?;
    let rho = positive("density", p.density.value())?;
    if rl <= rs || 2.0 * rl >= w || 2.0 * rl >= h {
        return Err(GranularFlowError::InvalidParameter("radii_or_box"));
    }
    let rng = Rng::new(p.seed, 17);
    let mut disks = Vec::new();
    // Large intruder starts near the bottom centre.
    let lx = 0.5 * w;
    let ly = rl + 0.0002;
    disks.push(Disk {
        x: lx,
        y: ly,
        vx: 0.0,
        vy: 0.0,
        r: rl,
        m: rho * core::f64::consts::PI * rl * rl,
        large: true,
    });
    // Small particles on a slightly jittered square lattice, skipping overlaps
    // with the intruder.
    let gap = 2.0 * rs * 1.03;
    let cols = ((w - 2.0 * rs) / gap).floor() as usize;
    if cols == 0 {
        return Err(GranularFlowError::InvalidParameter("container_width"));
    }
    let rows = 8usize;
    let x0 = 0.5 * (w - (cols - 1) as f64 * gap);
    let y0 = rs + 0.0001;
    let mut count = 0usize;
    for row in 0..rows {
        for col in 0..cols {
            let cell = (row * cols + col) as u32;
            let jx = (rng.uniform_f64(cell, 0, 0) - 0.5) * 0.12 * rs;
            let jy = (rng.uniform_f64(cell, 0, 1) - 0.5) * 0.12 * rs;
            let x = x0 + col as f64 * gap + jx;
            let y = y0 + row as f64 * gap + jy;
            if x - rs < 0.0 || x + rs > w || y + rs > h {
                continue;
            }
            let dx = x - lx;
            let dy = y - ly;
            if (dx * dx + dy * dy).sqrt() < rs + rl + 0.0001 {
                continue;
            }
            disks.push(Disk {
                x,
                y,
                vx: 0.0,
                vy: 0.0,
                r: rs,
                m: rho * core::f64::consts::PI * rs * rs,
                large: false,
            });
            count += 1;
        }
    }
    Ok((disks, count))
}

#[allow(clippy::too_many_arguments)]
fn accelerations(
    disks: &mut [Disk],
    ax: &mut [f64],
    ay: &mut [f64],
    w: f64,
    h: f64,
    g_eff: f64,
    friction: f64,
    stiffness: f64,
    damping: f64,
) {
    let n = disks.len();
    for a in ay.iter_mut() {
        *a = g_eff;
    }
    for a in ax.iter_mut() {
        *a = 0.0;
    }
    for i in 0..n {
        for j in (i + 1)..n {
            let dx = disks[i].x - disks[j].x;
            let dy = disks[i].y - disks[j].y;
            let d2 = dx * dx + dy * dy;
            let sum_r = disks[i].r + disks[j].r;
            if d2 >= sum_r * sum_r {
                continue;
            }
            let d = d2.sqrt().max(1e-12);
            let nx = dx / d;
            let ny = dy / d;
            let overlap = sum_r - d;
            let rvx = disks[i].vx - disks[j].vx;
            let rvy = disks[i].vy - disks[j].vy;
            let vn = rvx * nx + rvy * ny;
            let f_n = (stiffness * overlap - damping * vn).max(0.0);
            let tx = -ny;
            let ty = nx;
            let vt = rvx * tx + rvy * ty;
            let f_t_limit = friction * f_n;
            let f_t = (damping * vt).abs().min(f_t_limit) * if vt < 0.0 { 1.0 } else { -1.0 };
            let fx = f_n * nx + f_t * tx;
            let fy = f_n * ny + f_t * ty;
            ax[i] += fx / disks[i].m;
            ay[i] += fy / disks[i].m;
            ax[j] -= fx / disks[j].m;
            ay[j] -= fy / disks[j].m;
        }
    }
    // Rigid walls: bottom (y=0), top (y=h), left (x=0), right (x=w).
    for (i, disk) in disks.iter().enumerate() {
        if disk.y - disk.r < 0.0 {
            let overlap = disk.r - disk.y;
            let f_n = (stiffness * overlap + damping * disk.vy).max(0.0);
            let f_t = (damping * disk.vx).abs().min(friction * f_n)
                * if disk.vx < 0.0 { 1.0 } else { -1.0 };
            ay[i] += f_n / disk.m;
            ax[i] += f_t / disk.m;
        }
        if disk.y + disk.r > h {
            let overlap = disk.y + disk.r - h;
            let f_n = (stiffness * overlap - damping * disk.vy).max(0.0);
            let f_t = (damping * disk.vx).abs().min(friction * f_n)
                * if disk.vx < 0.0 { 1.0 } else { -1.0 };
            ay[i] -= f_n / disk.m;
            ax[i] += f_t / disk.m;
        }
        if disk.x - disk.r < 0.0 {
            let overlap = disk.r - disk.x;
            let f_n = (stiffness * overlap + damping * disk.vx).max(0.0);
            let f_t = (damping * disk.vy).abs().min(friction * f_n)
                * if disk.vy < 0.0 { 1.0 } else { -1.0 };
            ax[i] += f_n / disk.m;
            ay[i] += f_t / disk.m;
        }
        if disk.x + disk.r > w {
            let overlap = disk.x + disk.r - w;
            let f_n = (stiffness * overlap - damping * disk.vx).max(0.0);
            let f_t = (damping * disk.vy).abs().min(friction * f_n)
                * if disk.vy < 0.0 { 1.0 } else { -1.0 };
            ax[i] -= f_n / disk.m;
            ay[i] += f_t / disk.m;
        }
    }
}

/// Runs the small vibrated bidisperse DEM.
///
/// Returns the intruder height history, mass and final packing. A run is fully
/// deterministic for a given seed and uses only [`Rng`].
///
/// Terms: PH-04-059
pub fn simulate_brazil_nut(p: &BrazilNutParams) -> Result<BrazilNutResult, GranularFlowError> {
    let w = positive("container_width", p.container_width.value())?;
    let h = positive("container_height", p.container_height.value())?;
    let rs = positive("small_radius", p.small_radius.value())?;
    let rl = positive("large_radius", p.large_radius.value())?;
    let rho = positive("density", p.density.value())?;
    let _ = rl;
    let g = positive("gravity", p.gravity.value())?;
    let freq = positive("frequency", p.frequency.value())?;
    let amp = p.amplitude.value();
    if !amp.is_finite() || amp < 0.0 {
        return Err(GranularFlowError::InvalidParameter("amplitude"));
    }
    let mu = p.friction.value();
    if !mu.is_finite() || mu < 0.0 {
        return Err(GranularFlowError::InvalidParameter("friction"));
    }
    let dt = positive("dt", p.dt.value())?;
    if p.cycles == 0 || p.steps_per_cycle == 0 {
        return Err(GranularFlowError::InvalidParameter("cycles"));
    }
    let omega = core::f64::consts::TAU * freq;
    let gamma = amp * omega * omega / g;
    let (mut disks, small_count) = build_bed(p)?;
    let m_small = rho * core::f64::consts::PI * rs * rs;
    let stiffness = 0.005 * m_small / (dt * dt);
    let damping = 0.15 * 2.0 * (m_small * stiffness).sqrt();
    let total_mass: f64 = disks.iter().map(|d| d.m).sum();
    let n = disks.len();
    let mut ax = vec![0.0_f64; n];
    let mut ay = vec![0.0_f64; n];

    // Settle under gravity.
    for _ in 0..p.settle_steps {
        accelerations(
            &mut disks, &mut ax, &mut ay, w, h, -g, mu, stiffness, damping,
        );
        for i in 0..n {
            disks[i].vx += ax[i] * dt;
            disks[i].vy += ay[i] * dt;
            disks[i].x += disks[i].vx * dt;
            disks[i].y += disks[i].vy * dt;
        }
    }
    let large_index = disks.iter().position(|d| d.large).unwrap_or(0);
    let initial_large_height = disks[large_index].y;
    let mut history = Vec::with_capacity(p.cycles + 1);
    history.push((Time::new(0.0), Length::new(initial_large_height)));

    let mut t = 0.0_f64;
    for _cycle in 1..=p.cycles {
        for _ in 0..p.steps_per_cycle {
            t += dt;
            let g_eff = -g + amp * omega * omega * (omega * t).sin();
            accelerations(
                &mut disks, &mut ax, &mut ay, w, h, g_eff, mu, stiffness, damping,
            );
            for i in 0..n {
                disks[i].vx += ax[i] * dt;
                disks[i].vy += ay[i] * dt;
                disks[i].x += disks[i].vx * dt;
                disks[i].y += disks[i].vy * dt;
            }
        }
        history.push((Time::new(t), Length::new(disks[large_index].y)));
    }
    let final_large_height = disks[large_index].y;
    let output = disks
        .iter()
        .map(|d| {
            (
                [Length::new(d.x), Length::new(d.y)],
                Length::new(d.r),
                d.large,
            )
        })
        .collect();
    Ok(BrazilNutResult {
        gamma: Dimensionless::new(gamma),
        initial_large_height: Length::new(initial_large_height),
        final_large_height: Length::new(final_large_height),
        history,
        small_count,
        large_count: 1,
        total_mass: Mass::new(total_mass),
        disks: output,
        container: [Length::new(w), Length::new(h)],
    })
}
