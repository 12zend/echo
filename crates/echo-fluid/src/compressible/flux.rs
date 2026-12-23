//! Physical and approximate Riemann fluxes for the ideal-gas Euler equations.
//!
//! HLLC follows Toro (1999), chapter 10. The HLLC flux falls back to HLLE
//! whenever a star state would have non-positive density or pressure or the
//! wave-speed ordering is degenerate; this keeps strong rarefactions positive.
//!
//! Terms: PH-05-012, PH-05-015, PH-05-016

/// Physical Euler flux in interface-normal coordinates.
///
/// Input primitive state is `[rho, u_n, u_t, p]`; output is
/// `[rho u_n, rho u_n^2 + p, rho u_n u_t, (rho E + p) u_n]`.
#[inline]
pub(crate) fn physical_flux_local(gamma: f64, prim: [f64; 4]) -> [f64; 4] {
    let rho = prim[0];
    let un = prim[1];
    let ut = prim[2];
    let p = prim[3];
    let etot = p / (gamma - 1.0) + 0.5 * rho * (un * un + ut * ut);
    [rho * un, rho * un * un + p, rho * un * ut, (etot + p) * un]
}

#[inline]
fn conserved_local(gamma: f64, prim: [f64; 4]) -> [f64; 4] {
    let rho = prim[0];
    let un = prim[1];
    let ut = prim[2];
    let p = prim[3];
    let etot = p / (gamma - 1.0) + 0.5 * rho * (un * un + ut * ut);
    [rho, rho * un, rho * ut, etot]
}

#[inline]
fn hlle_from_fluxes(
    s_l: f64,
    s_r: f64,
    f_l: &[f64; 4],
    f_r: &[f64; 4],
    u_l: &[f64; 4],
    u_r: &[f64; 4],
) -> [f64; 4] {
    if s_l >= 0.0 {
        return *f_l;
    }
    if s_r <= 0.0 {
        return *f_r;
    }
    let denom = s_r - s_l;
    if denom.abs() <= 1.0e-300 {
        let mut out = [0.0; 4];
        for k in 0..4 {
            out[k] = 0.5 * (f_l[k] + f_r[k]);
        }
        return out;
    }
    let mut out = [0.0; 4];
    for k in 0..4 {
        out[k] = (s_r * f_l[k] - s_l * f_r[k] + s_l * s_r * (u_r[k] - u_l[k])) / denom;
    }
    out
}

/// HLLC flux in interface-normal coordinates, falling back to HLLE.
pub(crate) fn hllc_flux_local(gamma: f64, left: [f64; 4], right: [f64; 4]) -> [f64; 4] {
    let rho_l = left[0];
    let un_l = left[1];
    let ut_l = left[2];
    let p_l = left[3];
    let rho_r = right[0];
    let un_r = right[1];
    let ut_r = right[2];
    let p_r = right[3];

    let f_l = physical_flux_local(gamma, left);
    let f_r = physical_flux_local(gamma, right);
    if !(rho_l > 0.0
        && rho_r > 0.0
        && p_l > 0.0
        && p_r > 0.0
        && rho_l.is_finite()
        && rho_r.is_finite()
        && p_l.is_finite()
        && p_r.is_finite())
    {
        // Callers should have sanitized the states already; a safe central flux
        // avoids NaNs if a malformed state slips through.
        let mut out = [0.0; 4];
        for k in 0..4 {
            out[k] = 0.5 * (f_l[k] + f_r[k]);
        }
        return out;
    }

    let u_l = conserved_local(gamma, left);
    let u_r = conserved_local(gamma, right);
    let a_l = (gamma * p_l / rho_l).sqrt();
    let a_r = (gamma * p_r / rho_r).sqrt();

    let sqrt_rl = rho_l.sqrt();
    let sqrt_rr = rho_r.sqrt();
    let inv_sum = 1.0 / (sqrt_rl + sqrt_rr);
    let un_tilde = (sqrt_rl * un_l + sqrt_rr * un_r) * inv_sum;
    let ut_tilde = (sqrt_rl * ut_l + sqrt_rr * ut_r) * inv_sum;
    let h_l = (u_l[3] + p_l) / rho_l;
    let h_r = (u_r[3] + p_r) / rho_r;
    let h_tilde = (sqrt_rl * h_l + sqrt_rr * h_r) * inv_sum;
    let a_tilde_sq = (gamma - 1.0) * (h_tilde - 0.5 * (un_tilde * un_tilde + ut_tilde * ut_tilde));
    let a_tilde = if a_tilde_sq > 0.0 {
        a_tilde_sq.sqrt()
    } else {
        0.0
    };

    let s_l = (un_l - a_l).min(un_tilde - a_tilde);
    let s_r = (un_r + a_r).max(un_tilde + a_tilde);

    if s_l >= 0.0 {
        return f_l;
    }
    if s_r <= 0.0 {
        return f_r;
    }

    let denom = rho_l * (s_l - un_l) - rho_r * (s_r - un_r);
    if denom.abs() <= 1.0e-300 {
        return hlle_from_fluxes(s_l, s_r, &f_l, &f_r, &u_l, &u_r);
    }
    let s_m = (p_r - p_l + rho_l * un_l * (s_l - un_l) - rho_r * un_r * (s_r - un_r)) / denom;
    if !(s_l < s_m && s_m < s_r) {
        return hlle_from_fluxes(s_l, s_r, &f_l, &f_r, &u_l, &u_r);
    }

    // Left star state.
    let p_star_l = p_l + rho_l * (s_l - un_l) * (s_m - un_l);
    let rho_star_l = rho_l * (s_l - un_l) / (s_l - s_m);
    let p_star_r = p_r + rho_r * (s_r - un_r) * (s_m - un_r);
    let rho_star_r = rho_r * (s_r - un_r) / (s_r - s_m);
    if !(p_star_l > 0.0
        && p_star_r > 0.0
        && rho_star_l > 0.0
        && rho_star_r > 0.0
        && p_star_l.is_finite()
        && p_star_r.is_finite())
    {
        return hlle_from_fluxes(s_l, s_r, &f_l, &f_r, &u_l, &u_r);
    }

    let e_l = u_l[3] / rho_l;
    let e_r = u_r[3] / rho_r;
    let e_star_l = e_l + (s_m - un_l) * (s_m + p_l / (rho_l * (s_l - un_l)));
    let e_star_r = e_r + (s_m - un_r) * (s_m + p_r / (rho_r * (s_r - un_r)));
    let u_star_l = [
        rho_star_l,
        rho_star_l * s_m,
        rho_star_l * ut_l,
        rho_star_l * e_star_l,
    ];
    let u_star_r = [
        rho_star_r,
        rho_star_r * s_m,
        rho_star_r * ut_r,
        rho_star_r * e_star_r,
    ];

    if s_m >= 0.0 {
        let mut out = [0.0; 4];
        for k in 0..4 {
            out[k] = f_l[k] + s_l * (u_star_l[k] - u_l[k]);
        }
        out
    } else {
        let mut out = [0.0; 4];
        for k in 0..4 {
            out[k] = f_r[k] + s_r * (u_star_r[k] - u_r[k]);
        }
        out
    }
}

/// HLLE-only flux in interface-normal coordinates (positivity fallback).
pub(crate) fn hlle_flux_local(gamma: f64, left: [f64; 4], right: [f64; 4]) -> [f64; 4] {
    let rho_l = left[0];
    let un_l = left[1];
    let p_l = left[3];
    let rho_r = right[0];
    let un_r = right[1];
    let p_r = right[3];
    let f_l = physical_flux_local(gamma, left);
    let f_r = physical_flux_local(gamma, right);
    if !(rho_l > 0.0 && rho_r > 0.0 && p_l > 0.0 && p_r > 0.0) {
        let mut out = [0.0; 4];
        for k in 0..4 {
            out[k] = 0.5 * (f_l[k] + f_r[k]);
        }
        return out;
    }
    let u_l = conserved_local(gamma, left);
    let u_r = conserved_local(gamma, right);
    let a_l = (gamma * p_l / rho_l).sqrt();
    let a_r = (gamma * p_r / rho_r).sqrt();
    let sqrt_rl = rho_l.sqrt();
    let sqrt_rr = rho_r.sqrt();
    let inv_sum = 1.0 / (sqrt_rl + sqrt_rr);
    let un_tilde = (sqrt_rl * un_l + sqrt_rr * un_r) * inv_sum;
    let ut_tilde = (sqrt_rl * left[2] + sqrt_rr * right[2]) * inv_sum;
    let h_l = (u_l[3] + p_l) / rho_l;
    let h_r = (u_r[3] + p_r) / rho_r;
    let h_tilde = (sqrt_rl * h_l + sqrt_rr * h_r) * inv_sum;
    let a_tilde_sq = (gamma - 1.0) * (h_tilde - 0.5 * (un_tilde * un_tilde + ut_tilde * ut_tilde));
    let a_tilde = if a_tilde_sq > 0.0 {
        a_tilde_sq.sqrt()
    } else {
        0.0
    };
    let s_l = (un_l - a_l).min(un_tilde - a_tilde);
    let s_r = (un_r + a_r).max(un_tilde + a_tilde);
    hlle_from_fluxes(s_l, s_r, &f_l, &f_r, &u_l, &u_r)
}
