//! Upper atmosphere table (PH-18-028, PH-21-015), checked against the hydrostatic equation.

use echo_em::aurora::atmosphere::UpperAtmosphere;
use echo_em::aurora::mass_density;

/// `dp/dz = -rho g`: the pressure column and the density columns are separate columns of the table,
/// so an error in either breaks the balance. Trace gases (Ar, He, H) are not in the density
/// columns; He matters above about 400 km, so the check stops there.
///
/// Terms: PH-18-028
#[test]
fn the_table_is_in_hydrostatic_balance() {
    let m = UpperAtmosphere::standard_1976();
    let g = |z: f64| 9.80665 * (6_356_766.0f64 / (6_356_766.0 + z)).powi(2);
    for (a, b) in [(90.0e3, 110.0e3), (120.0e3, 150.0e3), (200.0e3, 300.0e3)] {
        let p = |z: f64| m.nodes.iter().find(|n| n.height == z).unwrap().pressure;
        let n = 4000;
        let dz = (b - a) / n as f64;
        let weight: f64 = (0..n)
            .map(|i| {
                let z = a + (i as f64 + 0.5) * dz;
                mass_density(&m.sample(echo_core::units::Length::new(z))).value() * g(z) * dz
            })
            .sum();
        let drop = p(a) - p(b);
        assert!(
            (weight / drop - 1.0).abs() < 0.02,
            "{a}-{b} m: {weight} vs {drop} Pa"
        );
    }
}

/// `p = n k T` with the three species (helium passes 1 % above 300 km).
///
/// Terms: PH-18-028
#[test]
fn the_table_obeys_the_ideal_gas_law() {
    for n in UpperAtmosphere::standard_1976().nodes {
        if n.height > 300.0e3 {
            continue;
        }
        let p = n.density.iter().sum::<f64>() * 1.380_649e-23 * n.temperature;
        assert!(
            (p / n.pressure - 1.0).abs() < 0.03,
            "{} m: {p} vs {}",
            n.height,
            n.pressure
        );
    }
}

/// Atomic oxygen has a maximum near 100 km (photodissociation above, recombination below) and
/// becomes the main constituent between 150 and 200 km.
///
/// Terms: PH-18-028
#[test]
fn atomic_oxygen_peaks_near_100_km_and_dominates_above_200_km() {
    let m = UpperAtmosphere::standard_1976();
    let top = m
        .nodes
        .iter()
        .max_by(|a, b| a.density[2].total_cmp(&b.density[2]))
        .unwrap();
    assert!(
        (94.0e3..=104.0e3).contains(&top.height),
        "O peak at {} m",
        top.height
    );
    assert!(m.density(2, 150.0e3) < m.density(0, 150.0e3));
    assert!(m.density(2, 200.0e3) > m.density(0, 200.0e3));
}
