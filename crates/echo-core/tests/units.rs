//! Tests for the dimensioned quantity system (`echo_core::units`).
//!
//! Terms: PH-01-040, PH-01-047

use echo_core::units::{
    Acceleration, AngularMomentum, Area, Dimensionless, Energy, Force, Frequency, Length, Mass,
    Momentum, Power, Pressure, Radiance, Seconds, SpectralRadiance, Time, Velocity, Volume,
};

/// Relative comparison that does not depend on the implementation under test.
fn assert_rel_eq(actual: f64, expected: f64, rel_tol: f64) {
    let scale = expected.abs().max(f64::MIN_POSITIVE);
    assert!(
        ((actual - expected) / scale).abs() <= rel_tol,
        "actual {actual:e} differs from expected {expected:e} (rel tol {rel_tol:e})"
    );
}

#[test]
fn units_length_over_time_is_velocity() {
    let v: Velocity = Length::new(10.0) / Time::new(2.0);
    assert_eq!(v.value(), 5.0);
}

#[test]
fn units_velocity_times_time_is_length() {
    let l: Length = Velocity::new(3.0) * Time::new(4.0);
    assert_eq!(l.value(), 12.0);
}

#[test]
fn units_force_times_length_is_energy() {
    let e: Energy = Force::new(3.0) * Length::new(2.0);
    assert_eq!(e.value(), 6.0);
}

#[test]
fn units_mass_times_acceleration_is_force() {
    let f: Force = Mass::new(2.0) * Acceleration::new(3.0);
    assert_eq!(f.value(), 6.0);
}

#[test]
fn units_power_times_time_is_energy() {
    let e: Energy = Power::new(5.0) * Seconds::new(4.0);
    assert_eq!(e.value(), 20.0);
}

#[test]
fn units_energy_over_time_is_power() {
    let p: Power = Energy::new(20.0) / Time::new(4.0);
    assert_eq!(p.value(), 5.0);
}

#[test]
fn units_force_over_area_is_pressure() {
    let p: Pressure = Force::new(101_325.0) / Area::new(1.0);
    assert_eq!(p.value(), 101_325.0);
}

#[test]
fn units_momentum_and_angular_momentum_dimensions() {
    let p: Momentum = Mass::new(2.0) * Velocity::new(3.0);
    assert_eq!(p.value(), 6.0);
    // Angular momentum = momentum * length.
    let l: AngularMomentum = p * Length::new(4.0);
    assert_eq!(l.value(), 24.0);
}

#[test]
fn units_frequency_is_inverse_time() {
    let f: Frequency = Dimensionless::new(1.0) / Time::new(0.5);
    assert_eq!(f.value(), 2.0);
}

#[test]
fn units_same_dimension_ratio_is_dimensionless() {
    let r: Dimensionless = Length::new(6.0) / Length::new(3.0);
    assert_eq!(r.into_scalar(), 2.0);
}

#[test]
fn units_area_and_volume_from_length_products() {
    let a: Area = Length::new(2.0) * Length::new(3.0);
    let v: Volume = a * Length::new(4.0);
    assert_eq!(a.value(), 6.0);
    assert_eq!(v.value(), 24.0);
}

#[test]
fn units_add_sub_neg_and_assign_same_dimension() {
    let a = Length::new(1.5);
    let b = Length::new(0.5);
    assert_eq!((a + b).value(), 2.0);
    assert_eq!((a - b).value(), 1.0);
    assert_eq!((-a).value(), -1.5);

    let mut c = Time::new(1.0);
    c += Time::new(2.0);
    c -= Time::new(0.5);
    assert_eq!(c.value(), 2.5);
}

#[test]
fn units_scalar_multiplication_and_division_keep_dimension() {
    let l: Length = Length::new(3.0) * 2.0;
    assert_eq!(l.value(), 6.0);
    let t: Time = Time::new(3.0) / 4.0;
    assert_eq!(t.value(), 0.75);
}

#[test]
fn units_comparison_within_dimension() {
    assert!(Length::new(1.0) < Length::new(2.0));
    assert!(Mass::new(2.0) == Mass::new(2.0));
    assert!(Time::new(3.0) > Time::new(1.0));
}

/// Analytic check: E = m c^2 with m = 1 kg gives c^2 in joules.
/// c = 299 792 458 m/s (exact by definition); c^2 = 8.987 551 787 368 176e16 J.
#[test]
fn units_mass_energy_equivalence_matches_c_squared() {
    let c = Velocity::new(299_792_458.0);
    let e: Energy = Mass::new(1.0) * c * c;
    assert_rel_eq(e.value(), 8.987_551_787_368_176e16, 1e-15);
}

/// Analytic check: a 2 kg mass at 3 m/s has kinetic energy 1/2 m v^2 = 9 J.
#[test]
fn units_kinetic_energy_from_products() {
    let m = Mass::new(2.0);
    let v = Velocity::new(3.0);
    let ke: Energy = (m * v * v) * 0.5;
    assert_eq!(ke.value(), 9.0);
    // Kinetic energy and momentum relation: E = p^2 / (2m).
    let p: Momentum = m * v;
    let ke2: Energy = (p * p / m) * 0.5;
    assert_eq!(ke2.value(), 9.0);
}

/// Dimension mismatches must be rejected at compile time (see `tests/ui/`).
#[test]
fn units_dimension_mismatch_fails_to_compile() {
    trybuild::TestCases::new().compile_fail("tests/ui/*.rs");
}

#[test]
fn units_f32_quantities_follow_same_rules() {
    let v: Velocity<f32> = Length::<f32>::new(10.0) / Time::<f32>::new(4.0);
    assert_eq!(v.value(), 2.5_f32);
    let e: Energy<f32> = Force::<f32>::new(2.0) * Length::<f32>::new(5.0);
    assert_eq!(e.value(), 10.0_f32);
    let r: Dimensionless<f32> = Time::<f32>::new(2.0) / Seconds::<f32>::new(4.0);
    assert_eq!(r.into_scalar(), 0.5_f32);
}

#[test]
fn units_quantity_is_copy_and_repr_transparent() {
    // Size of a quantity equals the size of its scalar: the dimension is zero-sized.
    assert_eq!(std::mem::size_of::<Length>(), std::mem::size_of::<f64>());
    assert_eq!(
        std::mem::size_of::<Energy<f32>>(),
        std::mem::size_of::<f32>()
    );
    let a = Length::new(1.0);
    let b = a;
    assert_eq!(a.value(), b.value());
}

/// SpectralRadiance is W sr^-1 m^-2 m^-1 = kg m^-1 s^-3 = Power / Volume.
#[test]
fn units_spectral_radiance_dimension_is_power_per_volume() {
    let s: SpectralRadiance = Power::new(1.0) / Volume::new(1.0);
    assert_eq!(s.value(), 1.0);
}

/// Radiance is W m^-2 sr^-1 = kg s^-3 = Power / Area.
#[test]
fn units_radiance_dimension_is_power_per_area() {
    let r: Radiance = Power::new(7.0) / Area::new(7.0);
    assert_eq!(r.value(), 1.0);
}

#[test]
fn units_spectral_radiance_nm_conversion_factor_is_1e9() {
    // 1 W sr^-1 m^-2 nm^-1 = 1e9 W sr^-1 m^-3 in SI.
    let s = SpectralRadiance::<f64>::from_w_per_sr_m2_nm(1.0);
    assert_eq!(s.value(), 1.0e9);
    assert_eq!(s.to_w_per_sr_m2_nm(), 1.0);
}

#[test]
fn units_spectral_radiance_nm_roundtrip() {
    let x = 0.123_456_789_f64;
    let back = SpectralRadiance::from_w_per_sr_m2_nm(x).to_w_per_sr_m2_nm();
    assert_rel_eq(back, x, 1e-15);

    let y = 3.5_f32;
    let back32 = SpectralRadiance::<f32>::from_w_per_sr_m2_nm(y).to_w_per_sr_m2_nm();
    assert_eq!(back32, y);
}

#[test]
fn units_spectral_radiance_nm_conversion_f32() {
    let s = SpectralRadiance::<f32>::from_w_per_sr_m2_nm(2.0);
    assert_eq!(s.value(), 2.0e9_f32);
}

#[test]
fn units_dim_sig_runtime_signature() {
    use echo_core::units::{DimSig, Dimension, Energy, Quantity, SpectralRadiance};
    fn sig<D: Dimension, T>(_: Quantity<D, T>) -> DimSig {
        D::SIG
    }
    assert_eq!(sig(Energy::new(1.0)), DimSig([2, 1, -2, 0, 0, 0, 0]));
    assert_eq!(sig(Energy::new(1.0)).to_string(), "m^2 kg s^-2");
    assert_eq!(sig(SpectralRadiance::new(1.0)).to_string(), "m^-1 kg s^-3");
    assert_eq!(DimSig::DIMENSIONLESS.to_string(), "1");
}
