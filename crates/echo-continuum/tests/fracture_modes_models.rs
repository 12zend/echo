//! Model tests for `echo_continuum::fracture_modes` (T-0339).
//!
//! Expected values come from analytic solutions, invariants, independent
//! numerical methods or unit conversions, not from the model functions.

use echo_continuum::fracture_modes::FractureEnergy;
use echo_continuum::fracture_modes::ductile::{
    GtnModel, cockcroft_latham_integral, evolve_porosity, plane_strain_pure_shear_localization,
};
use echo_continuum::fracture_modes::environmental::{
    SccLaw, center_crack_stress_intensity, grow_scc_crack, hydrogen_diffusion_1d,
    oriani_concentration,
};
use echo_continuum::fracture_modes::fragmentation::{
    bond_specific_energy, cubic_cleavage_energy, griffith_energy_release, griffith_stress,
    preferred_cleavage_plane, rosin_rammler_cdf, rosin_rammler_quantile,
};
use echo_continuum::fracture_modes::interfaces::{
    benzeggagh_kenane_toughness, dcb_compliance, dcb_energy_release, mode_iii_energy_release,
    trouser_tear_energy_release,
};
use echo_continuum::fracture_modes::machining::{
    chip_thickness_ratio, cutting_force, friction_angle, merchant_shear_angle, polygon_area,
    rasterize_puncture, shear_strain,
};
use echo_continuum::fracture_modes::thermal::{
    coffin_manson_cycles, constrained_cyclic_plastic_strain_range, constrained_thermal_stress,
    critical_temperature_difference, cyclic_plastic_strain_range_j2, quench_1d,
};
use echo_continuum::inelastic::fracture::StressIntensity;
use echo_core::units::{Dimensionless, Force, Length, Pressure, Temperature, Time};

fn erfc(x: f64) -> f64 {
    // Independent composite Simpson integration of the error-function integral.
    let n = 4000usize;
    let h = x / n as f64;
    let f = |t: f64| (-t * t).exp();
    let mut sum = f(0.0) + f(x);
    for i in 1..n {
        sum += if i % 2 == 1 { 4.0 } else { 2.0 } * f(i as f64 * h);
    }
    1.0 - 2.0 / std::f64::consts::PI.sqrt() * sum * h / 3.0
}

fn expected_plastic_range(e: f64, sy: f64, alpha: f64, dt: f64) -> f64 {
    (alpha * dt - 2.0 * sy / e).max(0.0)
}

#[test]
fn ductile_fracture_models_match_analytic_results() {
    let sy = Pressure::new(250.0e6);
    let gtn = GtnModel::new(sy, Dimensionless::new(1.5), Dimensionless::new(1.0)).expect("gtn");
    let seq = Pressure::new(300.0e6);
    let sm = Pressure::new(100.0e6);
    let phi0 = gtn
        .yield_function(seq, sm, Dimensionless::new(0.0))
        .expect("f=0");
    let vm = (300.0_f64 / 250.0).powi(2) - 1.0;
    assert!((phi0.value() - vm).abs() < 1.0e-12, "GTN f=0 -> von Mises");

    // Hydrostatic tension lowers the yield stress as f grows.
    let mut prev = f64::INFINITY;
    for k in 0..=10 {
        let f = Dimensionless::new(0.005 * k as f64);
        let mut lo = 0.0_f64;
        let mut hi = 2.0_f64;
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            let val = gtn
                .yield_function(
                    Pressure::new(mid * sy.value()),
                    Pressure::new(mid * sy.value() / 3.0),
                    f,
                )
                .expect("phi")
                .value();
            if val > 0.0 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        let r = 0.5 * (lo + hi);
        assert!(r < prev, "flow stress must decrease with porosity");
        prev = r;
    }

    // Cockcroft-Latham integral of constant stress.
    let sigma1 = Pressure::new(180.0e6);
    let integral =
        cockcroft_latham_integral(|_| sigma1, Dimensionless::new(0.6), 2000).expect("cl");
    assert!((integral.value() - 180.0e6 * 0.6).abs() <= 1.0e-9 * 180.0e6 * 0.6);

    // Variable stress: integral of a+b*eps is a E + b E^2/2.
    let a = 100.0e6_f64;
    let b = 200.0e6_f64;
    let e_end = 0.25_f64;
    let var = cockcroft_latham_integral(
        |eps| Pressure::new(a + b * eps.value()),
        Dimensionless::new(e_end),
        4000,
    )
    .expect("cl variable");
    let expected = a * e_end + 0.5 * b * e_end * e_end;
    assert!((var.value() - expected).abs() <= 1.0e-9 * expected.abs());

    // Void growth with constant dilation rate D: f = 1-(1-f0) exp(-D t).
    let f0 = Dimensionless::new(0.002);
    let d = 0.3_f64;
    let t = 7.0_f64;
    let evolved = evolve_porosity(f0, |_| Dimensionless::new(d), Time::new(t), 2000).expect("f");
    let expected_f = 1.0 - (1.0 - 0.002) * (-d * t).exp();
    assert!((evolved.value() - expected_f).abs() < 1.0e-10);

    // Void growth with time-dependent rate D(t)=1+t: integral D dt = t+t^2/2.
    let evolved_var = evolve_porosity(
        f0,
        |time| Dimensionless::new(1.0 + time.value()),
        Time::new(2.0),
        4000,
    )
    .expect("f time-dependent");
    let expected_var = 1.0 - (1.0 - 0.002) * (-4.0_f64).exp();
    assert!((evolved_var.value() - expected_var).abs() < 1.0e-9);
}

#[test]
fn shear_localisation_follows_rice_condition() {
    let e = Pressure::new(210.0e9);
    let nu = Dimensionless::new(0.3);
    let tau = Pressure::new(250.0e6 / 3.0_f64.sqrt());
    let hard = plane_strain_pure_shear_localization(e, nu, tau, Pressure::new(0.02 * 210.0e9))
        .expect("hardening");
    let soft = plane_strain_pure_shear_localization(e, nu, tau, Pressure::new(-0.02 * 210.0e9))
        .expect("softening");
    assert!(hard.normalized_min_determinant > 0.0);
    assert!(soft.normalized_min_determinant < 0.0);
    assert!((hard.angle_rad - std::f64::consts::FRAC_PI_4).abs() < 2.0e-3);
    assert!((soft.angle_rad - std::f64::consts::FRAC_PI_4).abs() < 2.0e-3);

    // Root of the normalised determinant in H/E is 0 for the associated J2 pure-shear state.
    let mut lo = -0.05_f64;
    let mut hi = 0.05_f64;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let loc = plane_strain_pure_shear_localization(e, nu, tau, Pressure::new(mid * e.value()))
            .expect("loc");
        if loc.normalized_min_determinant > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    assert!(0.5 * (lo + hi) < 1.0e-8);
}

#[test]
fn hydrogen_diffusion_and_ori_satisfy_independent_checks() {
    let l = Length::new(1.0e-3);
    let d = 1.0e-10;
    let t = 25.0;
    let nodes = 400usize;
    let steps = 400usize;
    let cs = 2.0;
    let profile =
        hydrogen_diffusion_1d(nodes, l, d, Time::new(t), steps, 0.0, cs).expect("diffusion");
    let dx = l.value() / nodes as f64;
    let probe = nodes / 10;
    let x = probe as f64 * dx;
    let expected = cs * erfc(x / (2.0 * (d * t).sqrt()));
    assert!(
        (profile[probe] - expected).abs() / expected < 3.0e-3,
        "numeric {} vs erfc {}",
        profile[probe],
        expected
    );

    // Analytic mass integral for the semi-infinite problem.
    let mass: f64 = profile
        .iter()
        .enumerate()
        .map(|(j, c)| {
            let w = if j == 0 || j == nodes { 0.5 } else { 1.0 };
            w * c * dx
        })
        .sum();
    let mass_analytic = 2.0 * cs * (d * t / std::f64::consts::PI).sqrt();
    assert!((mass - mass_analytic).abs() / mass_analytic < 3.0e-3);

    // Refining the grid and step reduces the error (second-order CN in space).
    let fine = hydrogen_diffusion_1d(800, l, d, Time::new(t), 800, 0.0, cs).expect("fine");
    let err_coarse = (profile[probe] - expected).abs();
    let err_fine = (fine[2 * probe] - expected).abs();
    assert!(err_fine < err_coarse, "fine grid should reduce error");

    // Oriani: d ln C / d sigma = V_H / (R T), and C(sigma=0) = C_L.
    let vh = 2.0e-6;
    let r_gas = 8.314462618;
    let temp = 300.0;
    let at_zero = oriani_concentration(1.5, vh, Pressure::new(0.0), Temperature::new(temp), r_gas)
        .expect("oriani");
    assert!((at_zero - 1.5).abs() < 1.0e-14);
    let s = 1.0e8;
    let h = 1.0e5;
    let c_hi = oriani_concentration(1.0, vh, Pressure::new(s + h), Temperature::new(temp), r_gas)
        .expect("hi");
    let c_lo = oriani_concentration(1.0, vh, Pressure::new(s - h), Temperature::new(temp), r_gas)
        .expect("lo");
    let slope = (c_hi.ln() - c_lo.ln()) / (2.0 * h);
    assert!((slope - vh / (r_gas * temp)).abs() / (vh / (r_gas * temp)) < 1.0e-8);
}

#[test]
fn scc_law_matches_analytic_stage_behaviour() {
    let law = SccLaw::new(
        StressIntensity::new(10.0e6).expect("kth"),
        StressIntensity::new(20.0e6).expect("k1"),
        StressIntensity::new(40.0e6).expect("k3"),
        echo_core::units::Velocity::new(1.0e-9),
        Dimensionless::new(4.0),
        Dimensionless::new(8.0),
    )
    .expect("law");
    // Below threshold exactly zero.
    let v0 = law
        .velocity(StressIntensity::new(9.0e6).expect("k"))
        .expect("v");
    assert_eq!(v0.value(), 0.0);
    // Stage I: v = v_II (K/K_I,II)^4.
    let k = StressIntensity::new(18.0e6).expect("k");
    let v1 = law.velocity(k).expect("v1");
    let expected1 = 1.0e-9 * (18.0 / 20.0_f64).powi(4);
    assert!((v1.value() - expected1).abs() < 1.0e-20);
    // Stage II: flat.
    let v2a = law
        .velocity(StressIntensity::new(25.0e6).expect("k"))
        .expect("v");
    let v2b = law
        .velocity(StressIntensity::new(35.0e6).expect("k"))
        .expect("v");
    assert!((v2a.value() - 1.0e-9).abs() < 1.0e-20);
    assert!((v2b.value() - 1.0e-9).abs() < 1.0e-20);
    // Stage III: steep power law.
    let v3 = law
        .velocity(StressIntensity::new(45.0e6).expect("k"))
        .expect("v");
    let expected3 = 1.0e-9 * (45.0 / 40.0_f64).powi(8);
    assert!((v3.value() - expected3).abs() < 1.0e-18);

    // Centre-crack growth in the plateau matches a(t) = a0 + v t.
    let stress = Pressure::new(300.0e6);
    let a0 = Length::new(1.5e-3);
    let duration = Time::new(1.0e6);
    let path =
        grow_scc_crack(&law, stress, Dimensionless::new(1.0), a0, duration, 200).expect("growth");
    let (_, a_end) = path.last().expect("last");
    let expected = a0.value() + 1.0e-9 * duration.value();
    assert!((a_end.value() - expected).abs() / expected < 1.0e-6);

    // Time-step convergence of RK4 for a nonlinear stage-III case.
    let nonlinear = grow_scc_crack(
        &law,
        Pressure::new(420.0e6),
        Dimensionless::new(1.0),
        Length::new(1.0e-3),
        Time::new(2.0e5),
        200,
    )
    .expect("nonlinear");
    let fine = grow_scc_crack(
        &law,
        Pressure::new(420.0e6),
        Dimensionless::new(1.0),
        Length::new(1.0e-3),
        Time::new(2.0e5),
        800,
    )
    .expect("fine");
    let coarse_end = nonlinear.last().expect("end").1.value();
    let fine_end = fine.last().expect("end").1.value();
    assert!((coarse_end - fine_end).abs() / fine_end < 1.0e-3);

    let k = center_crack_stress_intensity(stress, a0, Dimensionless::new(1.0)).expect("k");
    let expected_k = stress.value() * (std::f64::consts::PI * a0.value()).sqrt();
    assert!((k.value() - expected_k).abs() / expected_k < 1.0e-12);
}

#[test]
fn thermal_shock_and_fatigue_models_are_consistent() {
    let e = Pressure::new(70.0e9);
    let nu = Dimensionless::new(0.22);
    let alpha = 9.0e-6;
    let stress = constrained_thermal_stress(e, nu, alpha, Temperature::new(-80.0)).expect("stress");
    let expected = 70.0e9 * alpha * 80.0 / (1.0 - 0.22);
    assert!((stress.value() - expected).abs() / expected < 1.0e-12);
    let sigma_f = Pressure::new(30.0e6);
    let dt_c = critical_temperature_difference(sigma_f, e, nu, alpha).expect("dtc");
    assert!((dt_c.value() - 30.0e6 * (1.0 - 0.22) / (70.0e9 * alpha)).abs() < 1.0e-12);

    // Coffin-Manson: plug the inverse result back into the original equation.
    let deps = Dimensionless::new(0.004);
    let ef = Dimensionless::new(0.4);
    let c = Dimensionless::new(-0.55);
    let nf = coffin_manson_cycles(deps, ef, c).expect("nf");
    let deps_back = 2.0 * ef.value() * (2.0 * nf.value()).powf(c.value());
    assert!((deps_back - deps.value()).abs() / deps.value() < 1.0e-12);

    // Constrained cyclic plastic range formula and J2 constitutive driver.
    let e_steel = Pressure::new(210.0e9);
    let sy = Pressure::new(250.0e6);
    let alpha_steel = 12.0e-6;
    let dt = 300.0;
    let formula =
        constrained_cyclic_plastic_strain_range(alpha_steel, Temperature::new(dt), e_steel, sy)
            .expect("range");
    let expected_range = expected_plastic_range(210.0e9, 250.0e6, alpha_steel, dt);
    assert!((formula.value() - expected_range).abs() < 1.0e-12);
    let j2 = cyclic_plastic_strain_range_j2(
        e_steel,
        Dimensionless::new(0.3),
        sy,
        Dimensionless::new(alpha_steel * dt),
        3,
        60,
    )
    .expect("j2 cycles");
    assert!(
        (j2.value() - expected_range).abs() < 2.0e-5,
        "J2 {} vs analytic {}",
        j2.value(),
        expected_range
    );

    // Quench: conservative energy balance and monotonic cooling to ambient.
    let cells = 40usize;
    let kappa = 4.8e-7;
    let k = 1.0;
    let h = 2000.0;
    let thickness = 0.002;
    let duration = 2.0;
    let dx = thickness / cells as f64;
    let cvol = k / kappa;
    let dt_limit = 0.4 * (dx * dx / kappa).min(cvol * dx / h);
    let steps = (duration / dt_limit).ceil() as usize + 2;
    let q = quench_1d(
        cells,
        Length::new(thickness),
        kappa,
        k,
        h,
        Temperature::new(373.0),
        Temperature::new(293.0),
        Time::new(duration),
        steps,
        20,
    )
    .expect("quench");
    let balance = (q.final_energy_j_per_m2 + q.heat_lost_j_per_m2 - q.initial_energy_j_per_m2)
        .abs()
        / q.initial_energy_j_per_m2;
    assert!(balance < 1.0e-10, "energy balance residual {balance}");
    let t0 = 373.0;
    let tenv = 293.0;
    assert!(q.surface_temperature[0].value() == t0);
    let last = q.surface_temperature.last().expect("last").value();
    assert!(last < t0 && last > tenv, "surface temp {last}");
    // Surface cools faster than the insulated interior.
    let end_profile = q.final_profile;
    assert!(
        end_profile.first().expect("surface").value() <= end_profile.last().expect("back").value()
    );
    assert!(
        q.surface_temperature
            .windows(2)
            .all(|w| w[1].value() <= w[0].value() + 1e-12)
    );
}

#[test]
fn cleavage_and_fragmentation_models_match_independent_values() {
    let e = Pressure::new(210.0e9);
    let nu = Dimensionless::new(0.3);
    let gamma = FractureEnergy::new(1.0).expect("gamma");
    let a = Length::new(1.0e-3);
    let sigma = griffith_stress(e, nu, gamma, a, true).expect("sigma");
    let e_eff = 210.0e9 / (1.0 - 0.09);
    let expected = (2.0 * e_eff * 1.0 / (std::f64::consts::PI * 1.0e-3)).sqrt();
    assert!((sigma.value() - expected).abs() / expected < 1.0e-12);
    // G = K^2/E' = 2 gamma at the cleavage stress.
    let g = griffith_energy_release(sigma, a, e, nu, true).expect("g");
    assert!((g.value() - 2.0).abs() < 1.0e-12);
    // Plane-stress/strain switch.
    let s_ps = griffith_stress(e, nu, gamma, a, false).expect("ps");
    assert!((sigma.value() / s_ps.value() - 1.0 / (1.0 - nu.value().powi(2)).sqrt()).abs() < 1e-12);

    // Cubic anisotropy: {100} is the minimum, {111} the maximum, for a > 0.
    let base = FractureEnergy::new(0.5).expect("base");
    let aniso = Dimensionless::new(0.6);
    let e100 = cubic_cleavage_energy(base, aniso, [1.0, 0.0, 0.0]).expect("100");
    let e111 = cubic_cleavage_energy(
        base,
        aniso,
        [
            1.0 / 3.0_f64.sqrt(),
            1.0 / 3.0_f64.sqrt(),
            1.0 / 3.0_f64.sqrt(),
        ],
    )
    .expect("111");
    assert!((e100.value() - 0.5).abs() < 1.0e-15);
    assert!(e111.value() > e100.value());
    let planes = [e111, e100, FractureEnergy::new(0.7).expect("p")];
    assert_eq!(preferred_cleavage_plane(&planes).expect("preferred"), 1);

    // Rosin-Rammler analytic values and inverse consistency.
    let xc = Length::new(0.01);
    let n = Dimensionless::new(2.0);
    let f_xc = rosin_rammler_cdf(xc, xc, n).expect("cdf");
    assert!((f_xc.value() - (1.0 - (-1.0_f64).exp())).abs() < 1.0e-14);
    assert_eq!(
        rosin_rammler_cdf(Length::new(0.0), xc, n)
            .expect("cdf0")
            .value(),
        0.0
    );
    let u = Dimensionless::new(0.75);
    let x = rosin_rammler_quantile(u, xc, n).expect("q");
    let back = rosin_rammler_cdf(x, xc, n).expect("back");
    assert!((back.value() - 0.75).abs() < 1.0e-12);

    // Bond SI conversion from the conventional kWh/t formula.
    let wi = 43200.0;
    let feed = Length::new(0.01);
    let product = Length::new(1.0e-3);
    let si = bond_specific_energy(wi, feed, product).expect("bond");
    let conventional = 3600.0
        * 10.0
        * (wi / 3600.0)
        * (1.0 / (product.value() * 1.0e6).sqrt() - 1.0 / (feed.value() * 1.0e6).sqrt());
    assert!((si - conventional).abs() / conventional < 1.0e-12);
}

#[test]
fn puncture_and_cutting_models_follow_geometry_and_merchant_relation() {
    // General polygon area: triangle and rotated rectangle.
    let tri = [[0.0, 0.0], [0.3, 0.0], [0.0, 0.4]];
    assert!((polygon_area(&tri).expect("area").value() - 0.06).abs() < 1.0e-15);
    let angle = 0.37_f64;
    let (s, c) = angle.sin_cos();
    let a = 0.12_f64;
    let b = 0.08_f64;
    let rect = [
        [c * -a - s * -b, s * -a + c * -b],
        [c * a - s * -b, s * a + c * -b],
        [c * a - s * b, s * a + c * b],
        [c * -a - s * b, s * -a + c * b],
    ];
    assert!((polygon_area(&rect).expect("rect").value() - 4.0 * a * b).abs() < 1.0e-15);

    // Grid refinement converges to the analytic intruder area.
    let radius = 0.06_f64;
    let polygon: Vec<[f64; 2]> = (0..256)
        .map(|i| {
            let ang = std::f64::consts::TAU * i as f64 / 256.0;
            [radius * ang.cos(), radius * ang.sin()]
        })
        .collect();
    let coarse = rasterize_puncture(
        &polygon,
        Length::new(0.4),
        64,
        Length::new(0.015),
        Dimensionless::new(1.0),
    )
    .expect("coarse");
    let fine = rasterize_puncture(
        &polygon,
        Length::new(0.4),
        256,
        Length::new(0.015),
        Dimensionless::new(1.0),
    )
    .expect("fine");
    let analytic = std::f64::consts::PI * radius * radius;
    assert!((fine.hole_area.value() - analytic).abs() / analytic < 5.0e-3);
    assert!(
        (fine.hole_area.value() - analytic).abs()
            <= (coarse.hole_area.value() - analytic).abs() + 1e-6
    );
    // A tougher sheet has a narrower torn band.
    let tough = rasterize_puncture(
        &polygon,
        Length::new(0.4),
        128,
        Length::new(0.015),
        Dimensionless::new(2.0),
    )
    .expect("tough");
    let brittle = rasterize_puncture(
        &polygon,
        Length::new(0.4),
        128,
        Length::new(0.015),
        Dimensionless::new(0.5),
    )
    .expect("brittle");
    assert!(tough.damaged_area.value() < brittle.damaged_area.value());

    // Merchant: minimum of F_c(phi) is at phi = pi/4 + (alpha - beta)/2.
    let alpha = 0.2_f64;
    let mu = 0.4_f64;
    let beta = friction_angle(Dimensionless::new(mu)).expect("beta");
    let phi = merchant_shear_angle(Dimensionless::new(alpha), beta).expect("phi");
    let phi_expected = std::f64::consts::FRAC_PI_4 + 0.5 * (alpha - beta.value());
    assert!((phi.value() - phi_expected).abs() < 1.0e-15);

    // Independent golden-section minimum of the force expression.
    let tau = Pressure::new(300.0e6);
    let w = Length::new(1.0e-3);
    let t = Length::new(2.0e-4);
    let force = |ph: f64| {
        cutting_force(
            tau,
            w,
            t,
            Dimensionless::new(ph),
            Dimensionless::new(alpha),
            beta,
        )
        .expect("force")
        .value()
    };
    let mut lo = 0.05_f64;
    let mut hi = std::f64::consts::FRAC_PI_2 - 0.05;
    let gr = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut c = hi - gr * (hi - lo);
    let mut d = lo + gr * (hi - lo);
    let mut fc = force(c);
    let mut fd = force(d);
    for _ in 0..120 {
        if fc < fd {
            hi = d;
            d = c;
            fd = fc;
            c = hi - gr * (hi - lo);
            fc = force(c);
        } else {
            lo = c;
            c = d;
            fc = fd;
            d = lo + gr * (hi - lo);
            fd = force(d);
        }
    }
    let phi_min = 0.5 * (lo + hi);
    assert!((phi_min - phi.value()).abs() < 1.0e-6);

    // Zero-friction, zero-rake limit: phi = pi/4, F_c = 2 tau w t.
    let phi0 =
        merchant_shear_angle(Dimensionless::new(0.0), Dimensionless::new(0.0)).expect("phi0");
    let f0 = cutting_force(
        tau,
        w,
        t,
        phi0,
        Dimensionless::new(0.0),
        Dimensionless::new(0.0),
    )
    .expect("f0");
    assert!((f0.value() - 2.0 * tau.value() * w.value() * t.value()).abs() < 1.0e-12);
    assert!((phi0.value() - std::f64::consts::FRAC_PI_4).abs() < 1.0e-15);

    // r_c from the shear-plane geometry and shear strain at the limit.
    let rc = chip_thickness_ratio(phi, Dimensionless::new(alpha)).expect("rc");
    let expected_rc = phi.value().sin() / (phi.value() - alpha).cos();
    assert!((rc.value() - expected_rc).abs() < 1.0e-15);
    let gamma = shear_strain(phi0, Dimensionless::new(0.0)).expect("gamma");
    assert!((gamma.value() - 2.0).abs() < 1.0e-12);

    // Independent force-balance decomposition: F_s = tau w t / sin(phi),
    // R = F_s / cos(phi+beta-alpha), F_c = R cos(beta-alpha).
    let fs = tau.value() * w.value() * t.value() / phi.value().sin();
    let r = fs / (phi.value() + beta.value() - alpha).cos();
    let fc_balance = r * (beta.value() - alpha).cos();
    assert!((force(phi.value()) - fc_balance).abs() / fc_balance < 1.0e-12);
}

#[test]
fn tearing_and_delamination_match_energy_release_derivations() {
    let k = StressIntensity::new(3.2e6).expect("k");
    let mu = Pressure::new(1.0e9);
    let g = mode_iii_energy_release(k, mu).expect("g");
    let expected = 3.2e6 * 3.2e6 / (2.0 * 1.0e9);
    assert!((g.value() - expected).abs() / expected < 1.0e-12);

    // Independent numerical J-integral of the antiplane near-tip field.
    let radius = 0.01_f64;
    let samples = 1024usize;
    let dtheta = 2.0 * std::f64::consts::PI / samples as f64;
    let mut j = 0.0_f64;
    for i in 0..samples {
        let theta = std::f64::consts::PI + (i as f64 + 0.5) * dtheta;
        let denom = (2.0 * std::f64::consts::PI * radius).sqrt();
        let s_rz = k.value() * (0.5 * theta).sin() / denom;
        let s_tz = k.value() * (0.5 * theta).cos() / denom;
        let w = (s_rz * s_rz + s_tz * s_tz) / (2.0 * mu.value());
        let du_dr = k.value() / mu.value() * (0.5 * theta).sin() / denom;
        let du_dth_r = k.value() / mu.value() * (0.5 * theta).cos() / denom;
        let du_dx = du_dr * theta.cos() - du_dth_r * theta.sin();
        j += (w * theta.cos() - s_rz * du_dx) * radius * dtheta;
    }
    assert!(
        (g.value() - j).abs() / j < 1.0e-9,
        "J-integral {j} vs {g:?}"
    );

    let f = Force::new(0.75);
    let t = Length::new(1.0e-4);
    let gt = trouser_tear_energy_release(f, t).expect("tear");
    assert!((gt.value() - 2.0 * 0.75 / 1.0e-4).abs() / gt.value() < 1.0e-12);

    // DCB: compare G with a numerical derivative of Euler-Bernoulli compliance.
    let e = Pressure::new(70.0e9);
    let b = Length::new(0.02);
    let h = Length::new(0.002);
    let p = Force::new(12.0);
    let a = Length::new(0.035);
    let g_dcb = dcb_energy_release(p, a, e, b, h).expect("dcb");
    let c_mod = dcb_compliance(a, e, b, h).expect("C");
    let c_analytic = 8.0 * 0.035_f64.powi(3) / (70.0e9 * 0.02 * 0.002_f64.powi(3));
    assert!((c_mod - c_analytic).abs() / c_analytic < 1.0e-12);
    let da = 0.035 * 1.0e-4;
    let c_plus = dcb_compliance(Length::new(0.035 + da), e, b, h).expect("C+");
    let c_minus = dcb_compliance(Length::new(0.035 - da), e, b, h).expect("C-");
    let dcd = (c_plus - c_minus) / (2.0 * da);
    let g_numeric = p.value() * p.value() / (2.0 * b.value()) * dcd;
    assert!((g_dcb.value() - g_numeric).abs() / g_numeric < 1.0e-7);

    // BK: pure mode-I and pure mode-II endpoints and monotonicity in between.
    let g1c = FractureEnergy::new(300.0).expect("g1c");
    let g2c = FractureEnergy::new(600.0).expect("g2c");
    let eta = Dimensionless::new(1.5);
    let pure_i = benzeggagh_kenane_toughness(
        FractureEnergy::new(10.0).expect("g1"),
        FractureEnergy::new(0.0).expect("g2"),
        g1c,
        g2c,
        eta,
    )
    .expect("pure i");
    let pure_ii = benzeggagh_kenane_toughness(
        FractureEnergy::new(0.0).expect("g1"),
        FractureEnergy::new(10.0).expect("g2"),
        g1c,
        g2c,
        eta,
    )
    .expect("pure ii");
    assert!((pure_i.value() - 300.0).abs() < 1.0e-12);
    assert!((pure_ii.value() - 600.0).abs() < 1.0e-12);
    let mid = benzeggagh_kenane_toughness(
        FractureEnergy::new(5.0).expect("g1"),
        FractureEnergy::new(5.0).expect("g2"),
        g1c,
        g2c,
        eta,
    )
    .expect("mid");
    assert!(mid.value() > 300.0 && mid.value() < 600.0);
    let expected_mid = 300.0 + 300.0 * 0.5_f64.powf(1.5);
    assert!((mid.value() - expected_mid).abs() < 1.0e-10);

    // DCB propagation energy balance at constant load: dU = (1/2) P^2 dC, and
    // the released potential divided by b da equals G.
    let c_mid = dcb_compliance(a, e, b, h).expect("C");
    let u = 0.5 * p.value() * p.value() * c_mid;
    let du_da = p.value() * p.value() / 2.0 * dcd;
    let g_from_u = du_da / b.value();
    assert!((g_from_u - g_dcb.value()).abs() / g_dcb.value() < 1.0e-7);
    let _ = u;
}
