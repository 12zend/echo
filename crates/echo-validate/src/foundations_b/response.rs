//! Exponential relaxation and the impulse response of a damped harmonic oscillator.
//!
//! Terms: PH-01-044, PH-01-045

use echo_core::units::{Length, Mass, Momentum, Time};

/// Integrates `dx/dt = -(x - x_eq)/tau` with classical RK4.
///
/// Terms: PH-01-044
pub fn integrate_relaxation(
    tau: Time,
    x0: f64,
    x_eq: f64,
    t_end: Time,
    steps: usize,
) -> Result<(Vec<Time>, Vec<f64>), &'static str> {
    let tau = tau.value();
    let total = t_end.value();
    if !(tau.is_finite() && tau > 0.0 && total.is_finite() && total >= 0.0) {
        return Err("relaxation time must be positive and t_end non-negative");
    }
    if steps == 0 {
        return Err("need at least one step");
    }
    let h = total / steps as f64;
    let f = |x: f64| -(x - x_eq) / tau;
    let mut t = Vec::with_capacity(steps + 1);
    let mut xs = Vec::with_capacity(steps + 1);
    let mut x = x0;
    t.push(Time::new(0.0));
    xs.push(x);
    for i in 1..=steps {
        let k1 = f(x);
        let k2 = f(x + 0.5 * h * k1);
        let k3 = f(x + 0.5 * h * k2);
        let k4 = f(x + h * k3);
        x += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        t.push(Time::new(i as f64 * h));
        xs.push(x);
    }
    Ok((t, xs))
}

/// Fits `x(t) = x_eq + A exp(-t/tau)` by linear least squares on `ln|x - x_eq|`.
///
/// Terms: PH-01-044
pub fn fit_relaxation_time(
    times: &[Time],
    values: &[f64],
    x_eq: f64,
) -> Result<Time, &'static str> {
    if times.len() != values.len() {
        return Err("time and value arrays have different lengths");
    }
    let mut ts = Vec::new();
    let mut ys = Vec::new();
    for (&t, &v) in times.iter().zip(values) {
        let dev = (v - x_eq).abs();
        if dev > 1.0e-15 && dev.is_finite() {
            ts.push(t.value());
            ys.push(dev.ln());
        }
    }
    if ts.len() < 2 {
        return Err("not enough decaying samples");
    }
    let n = ts.len() as f64;
    let mean_t = ts.iter().sum::<f64>() / n;
    let mean_y = ys.iter().sum::<f64>() / n;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    for (&t, &y) in ts.iter().zip(&ys) {
        sxx += (t - mean_t) * (t - mean_t);
        sxy += (t - mean_t) * (y - mean_y);
    }
    if !sxx.is_finite() || !sxy.is_finite() || sxx <= 0.0 || sxy >= 0.0 {
        return Err("fit did not find a decaying slope");
    }
    Ok(Time::new(-1.0 / (sxy / sxx)))
}

/// Impulse response `x(t)` of `m x'' + 2 m gamma x' + m omega0^2 x = f(t)` to an
/// impulse in N s, integrated with classical RK4 from `x(0)=0`, `v(0)=I/m`.
///
/// `gamma` is the decay rate in s^-1 and `omega0` the undamped angular frequency
/// in rad/s. Returns times and displacements.
///
/// Terms: PH-01-044, PH-01-045
pub fn damped_impulse_response(
    mass: Mass,
    gamma: f64,
    omega0: f64,
    impulse: Momentum,
    dt: Time,
    steps: usize,
) -> Result<(Vec<Time>, Vec<Length>), &'static str> {
    let m = mass.value();
    let h = dt.value();
    if !(m.is_finite()
        && m > 0.0
        && gamma.is_finite()
        && gamma >= 0.0
        && omega0.is_finite()
        && omega0 > 0.0
        && h.is_finite()
        && h > 0.0)
    {
        return Err("invalid oscillator parameters");
    }
    if steps == 0 {
        return Err("need at least one step");
    }
    let deriv = |state: [f64; 2]| -> [f64; 2] {
        let [x, v] = state;
        [v, -2.0 * gamma * v - omega0 * omega0 * x]
    };
    let mut s = [0.0, impulse.value() / m];
    let mut times = Vec::with_capacity(steps + 1);
    let mut xs = Vec::with_capacity(steps + 1);
    times.push(Time::new(0.0));
    xs.push(Length::new(s[0]));
    for i in 1..=steps {
        let k1 = deriv(s);
        let s2 = [s[0] + 0.5 * h * k1[0], s[1] + 0.5 * h * k1[1]];
        let k2 = deriv(s2);
        let s3 = [s[0] + 0.5 * h * k2[0], s[1] + 0.5 * h * k2[1]];
        let k3 = deriv(s3);
        let s4 = [s[0] + h * k3[0], s[1] + h * k3[1]];
        let k4 = deriv(s4);
        s[0] += h / 6.0 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]);
        s[1] += h / 6.0 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]);
        times.push(Time::new(i as f64 * h));
        xs.push(Length::new(s[0]));
    }
    Ok((times, xs))
}
