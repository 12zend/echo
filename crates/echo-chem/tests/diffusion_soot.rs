//! Two-equation soot model and the soot absorption: analytic solutions of the rate equations
//! (tanh for nucleation with coagulation, the linear growth–oxidation solution), conservation of
//! the volume fraction under coagulation, the refractive-index fit against the card table, and
//! the Rayleigh absorption against the Mie efficiency computed from the Riccati–Bessel
//! coefficients (a1 and b1), with the error scaling in `x = π d/λ`.
//!
//! Test values (not from a source): rates a = 1.0, K = 1.0, ν = 0.3, g = 0.7, k = 0.2,
//! f₀ = 0.2. The card values of m(λ) and E(m) (PH-12-008 table) are used as the reference
//! for the refractive index; they are marked there as "要確認" and are unverified here.
//!
//! Terms: PH-12-008, PH-12-009

use echo_chem::combustion::diffusion::soot::{
    CoagulationKernel, NumberDensity, NumberRate, Rate, SootRates, SootState, absorption_function,
    integrate, rayleigh_absorption_coefficient, refractive_index,
};
use echo_core::units::{Dimensionless, Length, Time};

fn rates(nucleation: f64, k_coag: f64, nu_vol: f64, growth: f64, oxidation: f64) -> SootRates {
    SootRates {
        nucleation_number: NumberRate::new(nucleation),
        nucleation_volume: Rate::new(nu_vol),
        growth: Rate::new(growth),
        oxidation: Rate::new(oxidation),
        coagulation: CoagulationKernel::new(k_coag),
    }
}

/// `N' = a − (K/2) N²` from `N(0) = 0` has the solution `N = √(a/b) tanh(√(ab) t)`, `b = K/2`.
#[test]
fn number_density_matches_the_tanh_solution() {
    let (a, k_coag, t) = (1.0_f64, 1.0_f64, 2.0_f64);
    let b = 0.5 * k_coag;
    let exact = (a / b).sqrt() * (((a * b).sqrt()) * t).tanh();
    let initial = SootState {
        volume_fraction: Dimensionless::new(0.0),
        number_density: NumberDensity::new(0.0),
    };
    let r = rates(a, k_coag, 0.0, 0.0, 0.0);
    let err = |steps: usize| {
        let s = integrate(&r, initial, Time::new(t), steps).expect("valid");
        (s.number_density.value() - exact).abs()
    };
    let (e20, e40) = (err(20), err(40));
    let e200 = err(200);
    assert!(e200 < 1e-9, "finest error {e200}");
    let ratio = e20 / e40;
    assert!(ratio > 12.0 && ratio < 20.0, "RK4 order ratio {ratio}");
}

/// `f' = ν + (g − k) f` from `f(0) = f₀` has `f = (f₀ + ν/λ) e^{λt} − ν/λ`, `λ = g − k`.
#[test]
fn volume_fraction_matches_growth_and_oxidation() {
    let (nu, g, ox, f0, t) = (0.3_f64, 0.7_f64, 0.2_f64, 0.2_f64, 1.5_f64);
    let lam = g - ox;
    let exact = (f0 + nu / lam) * (lam * t).exp() - nu / lam;
    let initial = SootState {
        volume_fraction: Dimensionless::new(f0),
        number_density: NumberDensity::new(0.0),
    };
    let r = rates(0.0, 0.0, nu, g, ox);
    let s = integrate(&r, initial, Time::new(t), 400).expect("valid");
    assert!(
        (s.volume_fraction.value() - exact).abs() < 1e-10,
        "f = {}, exact {exact}",
        s.volume_fraction.value()
    );
}

/// Coagulation alone keeps the volume fraction exactly, while `N` follows
/// `N(t) = N₀ / (1 + K N₀ t / 2)`.
#[test]
fn coagulation_conserves_volume_and_follows_the_analytic_number_density() {
    let (k_coag, n0, f0, t) = (2.0, 5.0, 0.2, 0.8);
    let initial = SootState {
        volume_fraction: Dimensionless::new(f0),
        number_density: NumberDensity::new(n0),
    };
    let r = rates(0.0, k_coag, 0.0, 0.0, 0.0);
    let s = integrate(&r, initial, Time::new(t), 400).expect("valid");
    let exact_n = n0 / (1.0 + k_coag * n0 * t / 2.0);
    assert!((s.number_density.value() - exact_n).abs() < 1e-9);
    assert!(
        (s.volume_fraction.value() - f0).abs() < 1e-13,
        "volume changed by {}",
        s.volume_fraction.value() - f0
    );
}

/// The refractive index at 431, 516 and 650 nm agrees with the card table (computed from the
/// same fit; marked unverified against the source). Tolerance 0.002.
#[test]
fn refractive_index_matches_the_card_table() {
    let table = [
        (431.0, 1.699, 0.650),
        (516.0, 1.727, 0.606),
        (650.0, 1.758, 0.573),
    ];
    for (nm, n_ref, k_ref) in table {
        let (n, k) = refractive_index(Length::new(nm * 1e-9)).expect("valid");
        assert!((n - n_ref).abs() < 0.002, "n at {nm} nm: {n}");
        assert!((k - k_ref).abs() < 0.002, "k at {nm} nm: {k}");
    }
}

/// `E(m)` at the same wavelengths matches the card's values (0.267, 0.244, 0.226).
#[test]
fn absorption_function_matches_the_card_table() {
    let table = [(431.0, 0.267), (516.0, 0.244), (650.0, 0.226)];
    for (nm, e_ref) in table {
        let e = absorption_function(Length::new(nm * 1e-9)).expect("valid");
        assert!((e - e_ref).abs() < 0.002, "E at {nm} nm: {e}");
    }
}

/// `κ ∝ f_v` exactly, and the wavelength dependence is `E(m)/λ`.
#[test]
fn absorption_is_linear_in_volume_fraction_and_follows_one_over_lambda() {
    let lam1 = Length::new(450e-9);
    let lam2 = Length::new(650e-9);
    let k1 = rayleigh_absorption_coefficient(Dimensionless::new(1e-6), lam1)
        .expect("valid")
        .value();
    let k1b = rayleigh_absorption_coefficient(Dimensionless::new(2e-6), lam1)
        .expect("valid")
        .value();
    assert!((k1b / k1 - 2.0).abs() < 1e-12);
    let k2 = rayleigh_absorption_coefficient(Dimensionless::new(1e-6), lam2)
        .expect("valid")
        .value();
    let e1 = absorption_function(lam1).expect("valid");
    let e2 = absorption_function(lam2).expect("valid");
    let expected = (e1 / lam1.value()) / (e2 / lam2.value());
    assert!((k1 / k2 - expected).abs() / expected < 1e-12);
    // The value at 431 nm for f_v = 1e-6 from the card: about 11.7 m⁻¹.
    let k431 = rayleigh_absorption_coefficient(Dimensionless::new(1e-6), Length::new(431e-9))
        .expect("valid")
        .value();
    assert!((k431 - 11.7).abs() < 0.1, "kappa at 431 nm: {k431}");
}

// ---- Mie efficiency from the Riccati–Bessel coefficients (n = 1 only), test-side ---------------

#[derive(Clone, Copy, Debug)]
struct C {
    re: f64,
    im: f64,
}

impl C {
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    fn real(x: f64) -> Self {
        Self::new(x, 0.0)
    }
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }
    fn mul(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
    fn div(self, o: Self) -> Self {
        let d = o.re * o.re + o.im * o.im;
        Self::new(
            (self.re * o.re + self.im * o.im) / d,
            (self.im * o.re - self.re * o.im) / d,
        )
    }
    fn scale(self, s: f64) -> Self {
        Self::new(self.re * s, self.im * s)
    }
    fn sin(self) -> Self {
        Self::new(
            self.re.sin() * self.im.cosh(),
            self.re.cos() * self.im.sinh(),
        )
    }
    fn cos(self) -> Self {
        Self::new(
            self.re.cos() * self.im.cosh(),
            -self.re.sin() * self.im.sinh(),
        )
    }
    fn norm2(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}

/// Riccati–Bessel `ψ₁(z) = z j₁(z) = sin z / z − cos z` and its derivative.
fn psi1(z: C) -> C {
    z.sin().div(z).sub(z.cos())
}
fn dpsi1(z: C) -> C {
    z.cos().div(z).sub(z.sin().div(z.mul(z))).add(z.sin())
}
/// `ξ₁(z) = z h₁⁽¹⁾(z) = ψ₁ + i χ₁`, with `χ₁ = −cos z / z − sin z`, for real `z`.
fn xi1(x: f64) -> C {
    let psi = x.sin() / x - x.cos();
    let chi = -x.cos() / x - x.sin();
    C::new(psi, chi)
}
fn dxi1(x: f64) -> C {
    let dpsi = x.cos() / x - x.sin() / (x * x) + x.sin();
    let dchi = x.sin() / x + x.cos() / (x * x) - x.cos();
    C::new(dpsi, dchi)
}

/// Mie efficiency `Q_abs` of a sphere, from the n = 1 coefficients only (the electric and
/// magnetic dipoles). `x` is the size parameter, `m` the complex refractive index.
fn mie_q_abs_dipole(x: f64, m: C) -> f64 {
    let mx = m.scale(x);
    let psi_x = psi1(C::real(x)).re; // real
    let dpsi_x = dpsi1(C::real(x)).re; // real
    let psi_mx = psi1(mx);
    let dpsi_mx = dpsi1(mx);
    let xi = xi1(x);
    let dxi = dxi1(x);
    let psi_x_c = C::real(psi_x);
    let dpsi_x_c = C::real(dpsi_x);

    // a1 = [m ψ(mx) ψ'(x) − ψ(x) ψ'(mx)] / [m ψ(mx) ξ'(x) − ξ(x) ψ'(mx)]
    let a_num = m.mul(psi_mx).mul(dpsi_x_c).sub(psi_x_c.mul(dpsi_mx));
    let a_den = m.mul(psi_mx).mul(dxi).sub(xi.mul(dpsi_mx));
    let a1 = a_num.div(a_den);
    // b1 = [ψ(mx) ψ'(x) − m ψ(x) ψ'(mx)] / [ψ(mx) ξ'(x) − m ξ(x) ψ'(mx)]
    let b_num = psi_mx.mul(dpsi_x_c).sub(m.mul(psi_x_c).mul(dpsi_mx));
    let b_den = psi_mx.mul(dxi).sub(m.mul(xi).mul(dpsi_mx));
    let b1 = b_num.div(b_den);

    // Q_ext − Q_sca with the n = 1 terms of (2/x²) Σ (2n+1)(…).
    let weight = 2.0 / (x * x) * 3.0;
    weight * (a1.re + b1.re - a1.norm2() - b1.norm2())
}

/// The Rayleigh limit is the small-particle limit of the Mie absorption: with
/// `κ_Mie = (3 f_v / (2 d)) Q_abs` (number density from `f_v = N π d³ / 6`) the Mie value
/// approaches the Rayleigh coefficient, and the relative difference falls as `x²`.
#[test]
fn rayleigh_absorption_is_the_small_particle_limit_of_mie() {
    let lambda = 650e-9;
    let f_v = 1e-6;
    let (n, k) = refractive_index(Length::new(lambda)).expect("valid");
    let m = C::new(n, k);
    let kappa_rayleigh =
        rayleigh_absorption_coefficient(Dimensionless::new(f_v), Length::new(lambda))
            .expect("valid")
            .value();
    let mut errs = Vec::new();
    for &d_nm in &[10.0, 5.0, 2.5] {
        let d = d_nm * 1e-9;
        let x = std::f64::consts::PI * d / lambda;
        let kappa_mie = 3.0 * f_v / (2.0 * d) * mie_q_abs_dipole(x, m);
        let err = (kappa_mie / kappa_rayleigh - 1.0).abs();
        errs.push(err);
    }
    assert!(errs[0] < 0.01, "error at 10 nm: {}", errs[0]);
    let r1 = errs[0] / errs[1];
    let r2 = errs[1] / errs[2];
    assert!(r1 > 3.0 && r1 < 5.5, "order ratio {r1}");
    assert!(r2 > 3.0 && r2 < 5.5, "order ratio {r2}");
}

/// Validity range: outside 0.38–0.78 µm the fit is refused.
#[test]
fn refractive_index_outside_the_fit_range_is_refused() {
    assert!(refractive_index(Length::new(300e-9)).is_err());
    assert!(refractive_index(Length::new(900e-9)).is_err());
}
