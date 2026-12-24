//! Frank-Kamenetskii thermal explosion of a slab (PH-06-060).

use echo_thermo::equilibrium::runaway::{
    critical_delta, simulate_slab, slab_delta_from_center, steady_center_temperature,
    steady_profile,
};

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

#[test]
fn critical_frank_kamenetskii_value_and_center_temperature() {
    let (dc, tmc) = critical_delta().expect("critical");
    eprintln!("delta_c = {dc:.9}, theta_m,c = {tmc:.9}");
    assert!(rel(dc, 0.878_457_68) < 1e-5);
    assert!(rel(tmc, 1.186_842) < 1e-3);
    // Independent Simpson refinement: doubling intervals changes delta by < 1e-7 relative.
    let d_coarse = slab_delta_from_center(1.0, 200).expect("delta");
    let d_fine = slab_delta_from_center(1.0, 2000).expect("delta");
    assert!(rel(d_coarse, d_fine) < 1e-6);
    // The lower branch exists below delta_c and does not exist above it.
    assert!(steady_center_temperature(0.5 * dc).is_ok());
    assert!(steady_center_temperature(1.05 * dc).is_err());
    assert!(slab_delta_from_center(-0.1, 100).is_err());
}

#[test]
fn steady_profile_meets_the_surface_boundary_condition() {
    let (dc, _) = critical_delta().expect("critical");
    for frac in [0.2, 0.5, 0.9] {
        let profile = steady_profile(frac * dc, 80).expect("profile");
        let center = profile[0];
        assert!(center > 0.0);
        let boundary = profile[profile.len() - 1];
        assert!(boundary.abs() < 1e-3, "frac {frac}: boundary {boundary}");
        // Temperature decreases monotonically from the centre to the surface.
        for pair in profile.windows(2) {
            assert!(pair[1] <= pair[0] + 1e-12);
        }
    }
    assert!(steady_profile(dc * 1.01, 40).is_err());
}

#[test]
fn transient_is_subcritical_below_and_runs_away_above() {
    let (dc, _) = critical_delta().expect("critical");
    let sub = simulate_slab(0.4, 60, 2.0e-4, 25_000).expect("subcritical");
    let sub_max = sub.max_temperature.last().copied().expect("max");
    eprintln!("subcritical max theta = {sub_max:.4}");
    assert!(sub_max < 0.5);
    assert!(sub_max > 0.2);
    let sup = simulate_slab(1.0, 60, 2.0e-4, 25_000).expect("supercritical");
    let sup_max = sup.max_temperature.last().copied().expect("max");
    eprintln!("supercritical max theta = {sup_max:.4}");
    assert!(sup_max >= 10.0);
    assert!(sup.max_temperature.len() >= 2);
    let _ = dc;
    // Time step beyond the explicit stability limit is rejected.
    assert!(simulate_slab(0.5, 60, 1.0e-2, 10).is_err());
    assert!(simulate_slab(-0.1, 60, 2.0e-4, 10).is_err());
}
