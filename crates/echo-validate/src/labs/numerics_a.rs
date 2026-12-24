//! Phenomenon labs of T-0414: numerics_a.
//!
//! Terms: PH-30-001, PH-30-002, PH-30-003, PH-30-004, PH-30-005, PH-30-006,
//! PH-30-007, PH-30-008, PH-30-009, PH-30-010, PH-30-011, PH-30-012, PH-30-013,
//! PH-30-014

use core::f64::consts::TAU;

use echo_core::math::Vec3;
use echo_core::units::{Acceleration, Length, Time, Velocity};
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::convergence::estimate_order;
use crate::numerics_a::{
    ConstitutiveLaw, HarmonicField, LinearElastic, LinearViscous, NumericsError, ScaleClass,
    ThermalBoundary, TriangleMesh, UniformGravity, advect_sine_lax_wendroff, advect_sine_upwind,
    camera_relative_separation_error, central_derivative_h, central_difference, classify_scale,
    diffuse_gaussian, dominant_frequency, fourier_amplitude, heat_1d, integrate_field,
    oscillator_euler, oscillator_verlet, richardson_extrapolate, sample_cosine, sphere_contains,
    sphere_signed_distance, upwind_amplitude_factor, upwind_difference_first,
};

const P_DIFFUSIVITY: &str = "validate.numerics_a.diffusivity";
const P_WIDTH: &str = "validate.numerics_a.gaussian_width";
const P_RADIUS: &str = "validate.numerics_a.sphere_radius";
const P_BOUNDARY_T: &str = "validate.numerics_a.boundary_temperature";
const P_INITIAL_T: &str = "validate.numerics_a.initial_temperature";
const P_YOUNGS: &str = "validate.numerics_a.steel_youngs_modulus";
const P_VISCOSITY: &str = "validate.numerics_a.water_viscosity";
const P_GRAVITY: &str = "validate.numerics_a.gravity";
const P_LENGTH: &str = "validate.numerics_a.representative_length";
const P_WAVENUMBER: &str = "validate.numerics_a.wavenumber";
const P_DT: &str = "validate.numerics_a.time_step";
const P_COURANT: &str = "validate.numerics_a.courant";
const P_FREQUENCY: &str = "validate.numerics_a.signal_frequency";
const P_RATE: &str = "validate.numerics_a.function_rate";

const T_DIFFUSION: &[&str] = &["PH-30-001", "PH-30-002"];
const T_SHAPE: &[&str] = &["PH-30-003"];
const T_BC: &[&str] = &["PH-30-004"];
const T_CONSTITUTIVE: &[&str] = &["PH-30-005", "PH-30-007"];
const T_FIELD: &[&str] = &["PH-30-006"];
const T_SCALE: &[&str] = &["PH-30-008"];
const T_DISCRETE: &[&str] = &["PH-30-009"];
const T_TIME: &[&str] = &["PH-30-010", "PH-30-011"];
const T_NUMDIFF: &[&str] = &["PH-30-012"];
const T_ALIAS: &[&str] = &["PH-30-013"];
const T_CONVERGE: &[&str] = &["PH-30-014"];

/// All labs of T-0414.
///
/// Terms: PH-30-001, PH-30-002, PH-30-003, PH-30-004, PH-30-005, PH-30-006,
/// PH-30-007, PH-30-008, PH-30-009, PH-30-010, PH-30-011, PH-30-012, PH-30-013,
/// PH-30-014
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "validate.diffusion_initial_state",
            title: "拡散方程式とガウス初期状態",
            terms: T_DIFFUSION,
            params: &[P_DIFFUSIVITY, P_WIDTH],
            run: diffusion_initial_state,
        },
        Lab {
            id: "validate.boundary_shape",
            title: "球の符号付き距離と多面体メッシュの収束",
            terms: T_SHAPE,
            params: &[P_RADIUS],
            run: boundary_shape,
        },
        Lab {
            id: "validate.boundary_conditions",
            title: "Dirichlet と周期境界の一次元熱伝導",
            terms: T_BC,
            params: &[P_BOUNDARY_T, P_INITIAL_T],
            run: boundary_conditions,
        },
        Lab {
            id: "validate.material_constitutive",
            title: "材料パラメータと弾性・粘性の構成則",
            terms: T_CONSTITUTIVE,
            params: &[P_YOUNGS, P_VISCOSITY],
            run: material_constitutive,
        },
        Lab {
            id: "validate.external_field",
            title: "一様重力と時間依存の外場による自由落下",
            terms: T_FIELD,
            params: &[P_GRAVITY],
            run: external_field,
        },
        Lab {
            id: "validate.scale_selection",
            title: "1 AU でのカメラ相対変換と尺度区分",
            terms: T_SCALE,
            params: &[P_LENGTH],
            run: scale_selection,
        },
        Lab {
            id: "validate.discretization",
            title: "中心差分と一次風上の離散化誤差の次数",
            terms: T_DISCRETE,
            params: &[P_WAVENUMBER],
            run: discretization,
        },
        Lab {
            id: "validate.time_integration",
            title: "時間積分の増幅率とシンプレクティック安定性",
            terms: T_TIME,
            params: &[P_DT],
            run: time_integration,
        },
        Lab {
            id: "validate.numerical_diffusion",
            title: "一次風上移流の数値拡散と高次スキーム",
            terms: T_NUMDIFF,
            params: &[P_COURANT],
            run: numerical_diffusion,
        },
        Lab {
            id: "validate.aliasing",
            title: "標本化のエイリアス周波数とプレフィルタ",
            terms: T_ALIAS,
            params: &[P_FREQUENCY],
            run: aliasing,
        },
        Lab {
            id: "validate.convergence_order",
            title: "収束次数の推定と Richardson 外挿",
            terms: T_CONVERGE,
            params: &[P_RATE],
            run: convergence_order,
        },
    ]
}

fn brightest_column(image: &LabImage) -> Option<usize> {
    if image.width == 0 || image.height == 0 {
        return None;
    }
    let mut best = 0usize;
    let mut best_lum = -1.0_f64;
    for x in 0..image.width {
        let mut lum = 0.0_f64;
        for y in 0..image.height {
            let c = image.pixels[y * image.width + x];
            lum += 0.2126 * f64::from(c[0]) + 0.7152 * f64::from(c[1]) + 0.0722 * f64::from(c[2]);
        }
        if lum > best_lum {
            best_lum = lum;
            best = x;
        }
    }
    Some(best)
}

/// Terms: PH-30-001, PH-30-002
fn diffusion_initial_state(p: &ParamSet) -> Result<LabOutput, LabError> {
    let d = p.si_value(P_DIFFUSIVITY)?;
    let sigma0 = p.si_value(P_WIDTH)?;
    let run = diffuse_gaussian(
        d,
        Length::new(1.0),
        201,
        Time::new(100.0),
        Length::new(sigma0),
    )
    .map_err(lab_err)?;
    let dx = run.dx.value();
    let t = run.final_time.value();
    let sigma_t = (sigma0 * sigma0 + 2.0 * d * t).sqrt();
    let numeric_peak = run.final_profile[run.final_profile.len() / 2];
    let analytic_peak = sigma0 / sigma_t;

    let symmetry: f64 = run
        .initial
        .iter()
        .zip(run.initial.iter().rev())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    let center_index = (run.initial.len() - 1) / 2;
    let initial_center_error = (run.initial[center_index] - 1.0).abs();

    let profile: Vec<(f64, f64)> = run
        .final_profile
        .iter()
        .enumerate()
        .map(|(i, &u)| (i as f64 * dx, u))
        .collect();
    let field = run.final_profile.clone();
    let height = 64usize;
    let repeated: Vec<f64> = (0..height).flat_map(|_| field.iter().copied()).collect();
    let image = LabImage::false_color(
        "diffusion_field",
        "final scalar field u (dimensionless), false colour 0..1, 201 px across 1 m",
        field.len(),
        height,
        &repeated,
        (0.0, 1.0),
    )?;
    let peak_column =
        brightest_column(&image).ok_or_else(|| LabError("empty diagnostic image".into()))?;
    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "final_profile",
            "x (m)",
            "u (dimensionless)",
            profile,
        )],
        checks: vec![
            Check::relative(
                "final Gaussian peak vs analytic sigma0/sigma(t)",
                T_DIFFUSION,
                (
                    Evidence::Analytic,
                    "u(0,t) = sigma0 / sqrt(sigma0^2 + 2 D t) for u_t = D u_xx",
                ),
                numeric_peak,
                analytic_peak,
                5e-3,
            ),
            Check::absolute(
                "initial profile asymmetry about L/2 (dimensionless)",
                &["PH-30-002"],
                (
                    Evidence::Invariant,
                    "the initial Gaussian with centre at L/2 is even about L/2",
                ),
                symmetry,
                0.0,
                1e-15,
            ),
            Check::absolute(
                "initial centre value error (dimensionless)",
                &["PH-30-002"],
                (Evidence::Analytic, "initial peak exp(0) = 1"),
                initial_center_error,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "brightest column read back from diagnostic image (px)",
                &["PH-30-001"],
                (
                    Evidence::Invariant,
                    "false-colour map is monotone in the scalar field; the peak stays at x = 0.5 m = column 100",
                ),
                peak_column as f64,
                100.0,
                0.5,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Terms: PH-30-003
fn boundary_shape(p: &ParamSet) -> Result<LabOutput, LabError> {
    let radius = p.si_value(P_RADIUS)?;
    let center = Vec3::new(0.0, 0.0, 0.0);
    let direction = Vec3::new(1.0, 0.3, 0.2).normalized();
    let query = direction * (1.3 * radius);
    let analytic_distance = sphere_signed_distance(center, radius, query);

    let mut mesh_errors = Vec::new();
    let mut steps = Vec::new();
    for subdivisions in 1..=3 {
        let mesh = TriangleMesh::icosphere(radius, subdivisions).map_err(lab_err)?;
        let mesh_distance = mesh.signed_distance(query);
        mesh_errors.push((mesh_distance - analytic_distance).abs());
        steps.push(2.0_f64.powi(-(subdivisions as i32)));
    }
    let order = estimate_order(&steps, &mesh_errors).order;

    let probes = [
        direction * (0.5 * radius),
        direction * (1.5 * radius),
        Vec3::new(-0.2 * radius, 0.1 * radius, -0.9 * radius),
    ];
    let mesh = TriangleMesh::icosphere(radius, 3).map_err(lab_err)?;
    let mut mismatches = 0.0_f64;
    for &probe in &probes {
        let analytic = sphere_contains(center, radius, probe);
        let mesh_inside = mesh.signed_distance(probe) < 0.0;
        if analytic != mesh_inside {
            mismatches += 1.0;
        }
    }
    let analytic_sdf_error: f64 = (0..10)
        .map(|i| {
            let r = radius * (0.5 + 0.1 * i as f64);
            let sdf = sphere_signed_distance(center, radius, direction * r);
            (sdf - (r - radius)).abs()
        })
        .fold(0.0, f64::max);

    let radial: Vec<(f64, f64)> = (0..=20)
        .map(|i| {
            let r = radius * 1.5 * i as f64 / 20.0;
            let p = direction * r;
            (
                r / radius,
                sphere_signed_distance(center, radius, p) / radius,
            )
        })
        .collect();
    let mesh_radial: Vec<(f64, f64)> = (0..=20)
        .map(|i| {
            let r = radius * 1.5 * i as f64 / 20.0;
            let p = direction * r;
            (r / radius, mesh.signed_distance(p) / radius)
        })
        .collect();
    Ok(LabOutput {
        series: vec![
            Series::new(
                "analytic_sdf",
                "r / R",
                "signed distance / R (dimensionless)",
                radial,
            ),
            Series::new(
                "mesh_sdf",
                "r / R",
                "signed distance / R (dimensionless)",
                mesh_radial,
            ),
        ],
        checks: vec![
            Check::absolute(
                "analytic sphere signed distance error (m)",
                T_SHAPE,
                (
                    Evidence::Analytic,
                    "|p - c| - R equals r - R on any ray from the centre",
                ),
                analytic_sdf_error,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "occupancy sign mismatches between analytic and mesh sphere",
                T_SHAPE,
                (
                    Evidence::Invariant,
                    "contains(p) iff signed distance <= 0 for a convex closed mesh",
                ),
                mismatches,
                0.0,
                0.0,
            ),
            Check::absolute(
                "convergence order of inscribed icosphere SDF error",
                T_SHAPE,
                (
                    Evidence::Convergence,
                    "maximum chord sagitta of an inscribed polyhedron is O(h^2), so SDF error is second order",
                ),
                order,
                2.0,
                0.2,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Terms: PH-30-004
fn boundary_conditions(p: &ParamSet) -> Result<LabOutput, LabError> {
    let boundary_t = p.si_value(P_BOUNDARY_T)?;
    let initial_t = p.si_value(P_INITIAL_T)?;
    let diffusivity = 2.2e-5;
    let dx = Length::new(0.02);
    let dt = Time::new(0.4 * 0.02 * 0.02 / diffusivity);
    let steps = 50;
    let uniform = vec![initial_t; 51];
    let dirichlet = heat_1d(
        &uniform,
        diffusivity,
        dx,
        dt,
        steps,
        ThermalBoundary::Dirichlet {
            left: boundary_t,
            right: boundary_t,
        },
    )
    .map_err(lab_err)?;
    let boundary_error = (dirichlet.final_profile[0] - boundary_t)
        .abs()
        .max((dirichlet.final_profile[50] - boundary_t).abs());

    let periodic = heat_1d(
        &uniform,
        diffusivity,
        dx,
        dt,
        steps,
        ThermalBoundary::Periodic,
    )
    .map_err(lab_err)?;
    let uniform_deviation = periodic
        .final_profile
        .iter()
        .map(|v| (v - initial_t).abs())
        .fold(0.0, f64::max);

    let shape: Vec<f64> = (0..51)
        .map(|i| {
            let x = i as f64 * 0.02;
            initial_t + 20.0 * (core::f64::consts::PI * x / 1.0).sin()
        })
        .collect();
    let mass_run = heat_1d(
        &shape,
        diffusivity,
        dx,
        dt,
        steps,
        ThermalBoundary::Periodic,
    )
    .map_err(lab_err)?;
    let mass_delta =
        (mass_run.final_profile.iter().sum::<f64>() - mass_run.initial.iter().sum::<f64>()).abs();

    let dirichlet_profile: Vec<(f64, f64)> = dirichlet
        .final_profile
        .iter()
        .enumerate()
        .map(|(i, &t)| (i as f64 * 0.02, t))
        .collect();
    let periodic_profile: Vec<(f64, f64)> = mass_run
        .final_profile
        .iter()
        .enumerate()
        .map(|(i, &t)| (i as f64 * 0.02, t))
        .collect();
    Ok(LabOutput {
        series: vec![
            Series::new(
                "dirichlet_profile",
                "x (m)",
                "temperature (K)",
                dirichlet_profile,
            ),
            Series::new(
                "periodic_profile",
                "x (m)",
                "temperature (K)",
                periodic_profile,
            ),
        ],
        checks: vec![
            Check::absolute(
                "max |Dirichlet boundary value - fixed value| (K)",
                T_BC,
                (
                    Evidence::Invariant,
                    "Dirichlet boundary values are prescribed and held after each step",
                ),
                boundary_error,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "max deviation of a uniform field under periodic BC (K)",
                T_BC,
                (
                    Evidence::Invariant,
                    "the discrete Laplacian of a uniform field is zero",
                ),
                uniform_deviation,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "periodic total temperature change (K)",
                T_BC,
                (
                    Evidence::Invariant,
                    "flux-form updates with periodic wrap telescope, conserving the sum",
                ),
                mass_delta,
                0.0,
                1e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Terms: PH-30-005, PH-30-007
fn material_constitutive(p: &ParamSet) -> Result<LabOutput, LabError> {
    let youngs = p.si_value(P_YOUNGS)?;
    let viscosity = p.si_value(P_VISCOSITY)?;
    let elastic = LinearElastic {
        youngs_modulus_pa: youngs,
    };
    let viscous = LinearViscous {
        viscosity_pa_s: viscosity,
    };
    let strain = 1.0e-3;
    let rate = 2.0;
    let elastic_stress = elastic.stress_pa(strain, 0.0);
    let expected_stress = youngs * strain;

    let subdivisions = 200usize;
    let mut stored = 0.0;
    for i in 0..subdivisions {
        let a = strain * i as f64 / subdivisions as f64;
        let b = strain * (i + 1) as f64 / subdivisions as f64;
        stored += 0.5 * (elastic.stress_pa(a, 0.0) + elastic.stress_pa(b, 0.0)) * (b - a);
    }
    let expected_stored = 0.5 * youngs * strain * strain;

    let duration = 0.5;
    let mut dissipated = 0.0;
    for _ in 0..subdivisions {
        let dt = duration / subdivisions as f64;
        dissipated += viscous.stress_pa(0.0, rate) * rate * dt;
    }
    let expected_dissipated = viscosity * rate * rate * duration;

    let elastic_curve: Vec<(f64, f64)> = (0..=50)
        .map(|i| {
            let e = strain * i as f64 / 50.0;
            (e, elastic.stress_pa(e, 0.0) / 1e6)
        })
        .collect();
    let viscous_curve: Vec<(f64, f64)> = (0..=50)
        .map(|i| {
            let r = 5.0 * i as f64 / 50.0;
            (r, viscous.stress_pa(0.0, r))
        })
        .collect();
    let default_accepted = if (youngs - 200.0e9).abs() <= 2.0e9 {
        1.0
    } else {
        0.0
    };
    Ok(LabOutput {
        series: vec![
            Series::new(
                "elastic_stress_strain",
                "strain (dimensionless)",
                "stress (MPa)",
                elastic_curve,
            ),
            Series::new(
                "viscous_stress_rate",
                "strain rate (1/s)",
                "stress (Pa)",
                viscous_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "elastic stress at fixed strain vs E*epsilon (Pa)",
                &["PH-30-007"],
                (Evidence::Analytic, "Hooke's law sigma = E epsilon"),
                elastic_stress,
                expected_stress,
                1e-12,
            ),
            Check::relative(
                "elastic stored energy by trapezoidal work integral (J m^-3)",
                &["PH-30-007"],
                (
                    Evidence::Analytic,
                    "work integral of sigma = E epsilon from 0 to epsilon equals 0.5 E epsilon^2",
                ),
                stored,
                expected_stored,
                1e-9,
            ),
            Check::relative(
                "viscous dissipated energy over duration vs mu gamma_dot^2 t (J m^-3)",
                &["PH-30-007"],
                (
                    Evidence::Analytic,
                    "constant strain rate gives power mu gamma_dot^2 per unit volume",
                ),
                dissipated,
                expected_dissipated,
                1e-12,
            ),
            Check::absolute(
                "steel Young's modulus default accepted as 200 GPa (Pa)",
                &["PH-30-005"],
                (
                    Evidence::Measured,
                    "typical carbon steel E ~ 200 GPa (unverified textbook value)",
                ),
                default_accepted,
                1.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Terms: PH-30-006
fn external_field(p: &ParamSet) -> Result<LabOutput, LabError> {
    let g = p.si_value(P_GRAVITY)?;
    let gravity = UniformGravity {
        gravity: Acceleration::new(g),
    };
    let dt = Time::new(0.001);
    let steps = 1000;
    let fall = integrate_field(
        &gravity,
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 0.0),
        dt,
        steps,
    )
    .map_err(lab_err)?;
    let mut max_pos_error = 0.0_f64;
    for (i, p) in fall.positions.iter().enumerate() {
        let t = i as f64 * dt.value();
        let exact = -0.5 * g * t * t;
        max_pos_error = max_pos_error.max((p.y - exact).abs());
    }
    let harmonic = HarmonicField {
        gravity: Acceleration::new(g),
        amplitude: Acceleration::new(2.0),
        angular_frequency: TAU,
    };
    let run = integrate_field(
        &harmonic,
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 0.0),
        dt,
        250,
    )
    .map_err(lab_err)?;
    let t_end = 0.25_f64;
    let analytic_vx = 2.0 * (TAU * t_end).sin() / TAU;
    let last_vx = run
        .velocities
        .last()
        .ok_or_else(|| LabError("empty field run".into()))?
        .x;
    let harmonic_v_error = (last_vx - analytic_vx).abs();

    let height: Vec<(f64, f64)> = fall
        .positions
        .iter()
        .enumerate()
        .step_by(20)
        .map(|(i, p)| (i as f64 * dt.value(), p.y))
        .collect();
    let vx_series: Vec<(f64, f64)> = run
        .velocities
        .iter()
        .enumerate()
        .map(|(i, v)| (i as f64 * dt.value(), v.x))
        .collect();
    Ok(LabOutput {
        series: vec![
            Series::new("free_fall_y", "time (s)", "y (m)", height),
            Series::new("harmonic_vx", "time (s)", "v_x (m s^-1)", vx_series),
        ],
        checks: vec![
            Check::absolute(
                "max free-fall position error vs 0.5 g t^2 (m)",
                T_FIELD,
                (
                    Evidence::Analytic,
                    "constant acceleration solution x(t) = x0 + v0 t + 0.5 g t^2",
                ),
                max_pos_error,
                0.0,
                1e-9,
            ),
            Check::absolute(
                "harmonic field velocity at t=0.25 s vs 2 sin(2 pi t)/2 pi (m/s)",
                T_FIELD,
                (
                    Evidence::Analytic,
                    "integral of A cos(omega t) from 0 to t is A sin(omega t)/omega",
                ),
                harmonic_v_error,
                0.0,
                5e-3,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Terms: PH-30-008
fn scale_selection(p: &ParamSet) -> Result<LabOutput, LabError> {
    let length = p.si_value(P_LENGTH)?;
    let error = camera_relative_separation_error(Length::new(length)).map_err(lab_err)?;
    let samples = [1e-9, 1e-6, 1e-3, 1.0, 1e3, 1e6];
    let expected = [
        ScaleClass::Microscopic,
        ScaleClass::Continuum,
        ScaleClass::Continuum,
        ScaleClass::Continuum,
        ScaleClass::Planetary,
        ScaleClass::Planetary,
    ];
    let mut mismatches = 0.0;
    for (&l, &want) in samples.iter().zip(expected.iter()) {
        match classify_scale(Length::new(l)) {
            Ok(got) if got == want => {}
            _ => mismatches += 1.0,
        }
    }
    let invalid_rejected = classify_scale(Length::new(0.0)).is_err();
    let series: Vec<(f64, f64)> = (0..=20)
        .map(|i| {
            let l = 10.0_f64.powf(-3.0 + 3.0 * i as f64 / 20.0);
            let e = camera_relative_separation_error(Length::new(l)).unwrap_or(f64::NAN);
            (l, e)
        })
        .collect();
    let error_at_param = vec![
        (length, error),
        (
            2.0 * length,
            camera_relative_separation_error(Length::new(2.0 * length)).unwrap_or(f64::NAN),
        ),
    ];
    Ok(LabOutput {
        series: vec![
            Series::new(
                "camera_relative_error",
                "separation (m)",
                "camera-relative f32 error (m)",
                series,
            ),
            Series::new(
                "camera_relative_error_at_selected_length",
                "separation (m)",
                "camera-relative f32 error (m)",
                error_at_param,
            ),
        ],
        checks: vec![
            Check::absolute(
                "camera-relative separation error at 1 AU (m)",
                T_SCALE,
                (
                    Evidence::Analytic,
                    "f64 subtraction in camera coordinates followed by f32 rounding has error <= 0.5 ulp of ~2 km",
                ),
                error,
                0.0,
                1e-3,
            ),
            Check::absolute(
                "scale classification mismatches over 1 nm..1000 km",
                T_SCALE,
                (
                    Evidence::Invariant,
                    "class boundaries at 1 um and 1 km: microscopic < 1 um, continuum < 1 km, else planetary",
                ),
                mismatches,
                0.0,
                0.0,
            ),
            Check::absolute(
                "non-positive length rejected by scale classifier",
                T_SCALE,
                (
                    Evidence::Invariant,
                    "a characteristic length must be finite and positive",
                ),
                if invalid_rejected { 1.0 } else { 0.0 },
                1.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Terms: PH-30-009
fn discretization(p: &ParamSet) -> Result<LabOutput, LabError> {
    let k = p.si_value(P_WAVENUMBER)?;
    let x0 = 1.0;
    let exact = k * (k * x0).cos();
    let hs = [0.08, 0.04, 0.02, 0.01];
    let mut central_errors = Vec::new();
    let mut upwind_errors = Vec::new();
    for &h in &hs {
        let values = [(k * (x0 - h)).sin(), (k * x0).sin(), (k * (x0 + h)).sin()];
        let c = central_difference(&values, 1, h)
            .ok_or_else(|| NumericsError::new("central difference failed"))
            .map_err(lab_err)?;
        let u = upwind_difference_first(&values, 1, h)
            .ok_or_else(|| NumericsError::new("upwind difference failed"))
            .map_err(lab_err)?;
        central_errors.push((c - exact).abs());
        upwind_errors.push((u - exact).abs());
    }
    let central_order = estimate_order(&hs, &central_errors).order;
    let upwind_order = estimate_order(&hs, &upwind_errors).order;

    let h_fine = 0.01;
    let fine: Vec<(f64, f64)> = (0..=100)
        .map(|i| {
            let x = 0.5 + i as f64 * 0.01;
            let values = [
                (k * (x - h_fine)).sin(),
                (k * x).sin(),
                (k * (x + h_fine)).sin(),
            ];
            (
                x,
                central_difference(&values, 1, h_fine).unwrap_or(f64::NAN),
            )
        })
        .collect();
    let coarse: Vec<(f64, f64)> = (0..=100)
        .map(|i| {
            let x = 0.5 + i as f64 * 0.01;
            let values = [
                (k * (x - h_fine)).sin(),
                (k * x).sin(),
                (k * (x + h_fine)).sin(),
            ];
            (
                x,
                upwind_difference_first(&values, 1, h_fine).unwrap_or(f64::NAN),
            )
        })
        .collect();
    Ok(LabOutput {
        series: vec![
            Series::new("central_derivative", "x (m)", "d sin(kx)/dx (1/m)", fine),
            Series::new("upwind_derivative", "x (m)", "d sin(kx)/dx (1/m)", coarse),
        ],
        checks: vec![
            Check::absolute(
                "observed convergence order of central difference",
                T_DISCRETE,
                (
                    Evidence::Convergence,
                    "symmetric stencil cancels the h term; truncation error is (h^2/6) f'''",
                ),
                central_order,
                2.0,
                0.05,
            ),
            Check::absolute(
                "observed convergence order of first-order upwind difference",
                T_DISCRETE,
                (
                    Evidence::Convergence,
                    "one-sided stencil has truncation error -(h/2) f'' + O(h^2)",
                ),
                upwind_order,
                1.0,
                0.05,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Terms: PH-30-010, PH-30-011
fn time_integration(p: &ParamSet) -> Result<LabOutput, LabError> {
    let dt = p.si_value(P_DT)?;
    let omega = TAU;
    let x0 = 1.0;
    let steps = 1000;
    let euler = oscillator_euler(omega, x0, Time::new(dt), steps).map_err(lab_err)?;
    let verlet = oscillator_verlet(omega, x0, Time::new(dt), steps).map_err(lab_err)?;
    let h = dt;
    let euler_factor_measured =
        (euler.positions[steps].powi(2) + (euler.velocities[steps] / omega).powi(2)).sqrt() / x0;
    let expected_euler = (1.0 + (h * omega).powi(2)).powf(0.5 * steps as f64);
    let energy = |x: f64, v: f64| 0.5 * v * v + 0.5 * omega * omega * x * x;
    let e0 = energy(x0, 0.0);
    let mut max_energy_deviation = 0.0_f64;
    for (x, v) in verlet.positions.iter().zip(verlet.velocities.iter()) {
        max_energy_deviation = max_energy_deviation.max((energy(*x, *v) - e0).abs() / e0);
    }

    let analytic_at = |t: f64| (omega * t).cos();
    let dt_list: [f64; 3] = [0.025, 0.0125, 0.00625];
    let mut verlet_errors = Vec::new();
    for &h_test in &dt_list {
        let n = (0.25 / h_test).round() as usize;
        let run = oscillator_verlet(omega, x0, Time::new(h_test), n).map_err(lab_err)?;
        let final_t = n as f64 * h_test;
        let err = (run.positions[n] - analytic_at(final_t)).abs();
        verlet_errors.push(err);
    }
    let verlet_order = estimate_order(&dt_list, &verlet_errors).order;

    let euler_curve: Vec<(f64, f64)> = euler
        .positions
        .iter()
        .zip(euler.velocities.iter())
        .enumerate()
        .step_by(10)
        .map(|(i, (x, v))| (i as f64 * dt, (x * x + (v / omega) * (v / omega)).sqrt()))
        .collect();
    let verlet_curve: Vec<(f64, f64)> = verlet
        .positions
        .iter()
        .zip(verlet.velocities.iter())
        .enumerate()
        .step_by(10)
        .map(|(i, (x, v))| (i as f64 * dt, (x * x + (v / omega) * (v / omega)).sqrt()))
        .collect();
    let bound = 2.0 * (h * omega).powi(2);
    Ok(LabOutput {
        series: vec![
            Series::new(
                "euler_amplitude",
                "time (s)",
                "phase-space radius sqrt(x^2 + (v/omega)^2) (m)",
                euler_curve,
            ),
            Series::new(
                "verlet_amplitude",
                "time (s)",
                "phase-space radius sqrt(x^2 + (v/omega)^2) (m)",
                verlet_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "explicit Euler amplitude ratio after N steps vs (1+(omega dt)^2)^(N/2)",
                T_TIME,
                (
                    Evidence::Analytic,
                    "explicit Euler matrix has eigenvalues 1 +/- i omega dt, modulus sqrt(1+(omega dt)^2)",
                ),
                euler_factor_measured,
                expected_euler,
                1e-6,
            ),
            Check::absolute(
                "max Verlet relative energy deviation (bounded by 2 (omega dt)^2)",
                T_TIME,
                (
                    Evidence::Convergence,
                    "symplectic modified energy differs from energy by O((omega dt)^2), so the deviation stays below 2(omega dt)^2",
                ),
                max_energy_deviation,
                0.0,
                bound,
            ),
            Check::absolute(
                "Verlet position error order at t = 0.25 s vs analytic cos(omega t)",
                &["PH-30-010"],
                (
                    Evidence::Convergence,
                    "Störmer-Verlet is a second-order method: global error is O(dt^2)",
                ),
                verlet_order,
                2.0,
                0.1,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Terms: PH-30-012
fn numerical_diffusion(p: &ParamSet) -> Result<LabOutput, LabError> {
    let courant = p.si_value(P_COURANT)?;
    let speed = 1.0;
    let grid_points = 64usize;
    let steps = 200usize;
    let sample_every = 20usize;
    let upwind = advect_sine_upwind(
        Velocity::new(speed),
        courant,
        2,
        grid_points,
        steps,
        sample_every,
    )
    .map_err(lab_err)?;
    let lw = advect_sine_lax_wendroff(
        Velocity::new(speed),
        courant,
        2,
        grid_points,
        steps,
        sample_every,
    )
    .map_err(lab_err)?;
    let dx = upwind.dx.value();
    let dt = upwind.dt.value();
    let k = TAU * 2.0;
    let k_dx = k * dx;
    let analytic_factor = upwind_amplitude_factor(courant, k_dx);
    let measured_factor = upwind.amplitudes[1] / upwind.amplitudes[0];
    let expected_factor = analytic_factor.powi(sample_every as i32);
    let measured_decay_rate =
        -(upwind.amplitudes.last().copied().unwrap_or(f64::NAN) / upwind.amplitudes[0]).ln()
            / (steps as f64 * dt);
    let d_num = speed * dx * 0.5 * (1.0 - courant);
    let predicted_decay = d_num * k * k;
    let lw_decay_rate = -(lw.amplitudes.last().copied().unwrap_or(f64::NAN) / lw.amplitudes[0])
        .ln()
        / (steps as f64 * dt);
    let decay_ratio = lw_decay_rate / measured_decay_rate;

    let upwind_series: Vec<(f64, f64)> = upwind
        .times
        .iter()
        .zip(upwind.amplitudes.iter())
        .map(|(t, &a)| (t.value(), a))
        .collect();
    let lw_series: Vec<(f64, f64)> = lw
        .times
        .iter()
        .zip(lw.amplitudes.iter())
        .map(|(t, &a)| (t.value(), a))
        .collect();
    Ok(LabOutput {
        series: vec![
            Series::new(
                "upwind_amplitude",
                "time (s)",
                "mode amplitude",
                upwind_series,
            ),
            Series::new(
                "lax_wendroff_amplitude",
                "time (s)",
                "mode amplitude",
                lw_series,
            ),
        ],
        checks: vec![
            Check::relative(
                "upwind amplitude ratio after 20 steps vs von Neumann |G|^20",
                T_NUMDIFF,
                (
                    Evidence::Analytic,
                    "von Neumann analysis gives |G|^2 = 1 - 4 C (1-C) sin^2(k dx / 2)",
                ),
                measured_factor,
                expected_factor,
                1e-9,
            ),
            Check::relative(
                "upwind measured decay rate vs modified-equation D_num k^2",
                T_NUMDIFF,
                (
                    Evidence::Analytic,
                    "modified equation diffusion coefficient D_num = c dx (1-C)/2; decay rate D_num k^2 with O((k dx)^2) correction",
                ),
                measured_decay_rate,
                predicted_decay,
                0.01,
            ),
            Check::absolute(
                "Lax-Wendroff decay rate / upwind decay rate (dimensionless)",
                T_NUMDIFF,
                (
                    Evidence::Analytic,
                    "Lax-Wendroff is third-order dissipative: |G|^2 = 1 - O((k dx)^4), so its decay is far smaller than upwind O((k dx)^2)",
                ),
                decay_ratio,
                0.0,
                0.05,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Terms: PH-30-013
fn aliasing(p: &ParamSet) -> Result<LabOutput, LabError> {
    let frequency = p.si_value(P_FREQUENCY)?;
    let fs = 128.0;
    let n = 128usize;
    let raw = sample_cosine(frequency, fs, n, false).map_err(lab_err)?;
    let filtered = sample_cosine(frequency, fs, n, true).map_err(lab_err)?;
    let observed = dominant_frequency(&raw, fs).map_err(lab_err)?;
    let cycles = (frequency / fs).round();
    let expected_alias = (frequency - cycles * fs).abs();
    let filtered_amplitude = fourier_amplitude(&filtered, fs, expected_alias).map_err(lab_err)?;
    let sinc =
        (core::f64::consts::PI * frequency / fs).sin() / (core::f64::consts::PI * frequency / fs);
    let expected_filtered = sinc.abs();

    let low_frequency = 40.0;
    let low_samples = sample_cosine(low_frequency, fs, n, false).map_err(lab_err)?;
    let low_observed = dominant_frequency(&low_samples, fs).map_err(lab_err)?;

    let raw_series: Vec<(f64, f64)> = raw
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as f64 / fs, v))
        .collect();
    let filtered_series: Vec<(f64, f64)> = filtered
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as f64 / fs, v))
        .collect();
    Ok(LabOutput {
        series: vec![
            Series::new(
                "samples_raw",
                "time (s)",
                "value (dimensionless)",
                raw_series,
            ),
            Series::new(
                "samples_box_filtered",
                "time (s)",
                "value (dimensionless)",
                filtered_series,
            ),
        ],
        checks: vec![
            Check::absolute(
                "observed alias frequency vs |f - round(f/fs) fs| (Hz)",
                T_ALIAS,
                (
                    Evidence::Analytic,
                    "sampling a cosine aliases it to the folded frequency |f - k fs| within the Nyquist band",
                ),
                observed,
                expected_alias,
                1e-6,
            ),
            Check::absolute(
                "dominant frequency of a 40 Hz signal sampled at 128 Hz (Hz)",
                T_ALIAS,
                (
                    Evidence::Analytic,
                    "Nyquist theorem: 40 Hz < fs/2 = 64 Hz is reconstructed without aliasing",
                ),
                low_observed,
                40.0,
                1e-6,
            ),
            Check::absolute(
                "box-prefiltered alias amplitude vs |sinc(f/fs)| (dimensionless)",
                T_ALIAS,
                (
                    Evidence::Analytic,
                    "averaging over one sample interval multiplies a sinusoid by sinc(f/fs) = sin(pi f/fs)/(pi f/fs)",
                ),
                filtered_amplitude,
                expected_filtered,
                1e-6,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Terms: PH-30-014
fn convergence_order(p: &ParamSet) -> Result<LabOutput, LabError> {
    let k = p.si_value(P_RATE)?;
    let hs = [0.08, 0.04, 0.02, 0.01];
    let mut errors = Vec::new();
    for &h in &hs {
        let d = central_derivative_h(k, h).map_err(lab_err)?;
        errors.push((d - k).abs());
    }
    let order = estimate_order(&hs, &errors).order;

    let mut richardson_errors = Vec::new();
    let mut richardson_h = Vec::new();
    for pair in hs.windows(2) {
        let (h, h2) = (pair[0], pair[1]);
        let d1 = central_derivative_h(k, h).map_err(lab_err)?;
        let d2 = central_derivative_h(k, h2).map_err(lab_err)?;
        let r = richardson_extrapolate(d1, d2, 2.0);
        richardson_errors.push((r - k).abs());
        richardson_h.push(h);
    }
    let richardson_order = estimate_order(&richardson_h, &richardson_errors).order;
    let fine_a = central_derivative_h(k, 0.04).map_err(lab_err)?;
    let fine_b = central_derivative_h(k, 0.02).map_err(lab_err)?;
    let richardson_value = richardson_extrapolate(fine_a, fine_b, 2.0);
    let richardson_abs_error = (richardson_value - k).abs();

    let error_curve: Vec<(f64, f64)> = hs
        .iter()
        .zip(errors.iter())
        .map(|(&h, &e)| (h, e))
        .collect();
    Ok(LabOutput {
        series: vec![Series::new(
            "central_error_vs_h",
            "h (m)",
            "|D_h - f'(0)| (1/m)",
            error_curve,
        )],
        checks: vec![
            Check::absolute(
                "observed convergence order of central difference of exp(kx)",
                T_CONVERGE,
                (
                    Evidence::Convergence,
                    "central difference truncation error is (h^2/6) f''' + O(h^4)",
                ),
                order,
                2.0,
                0.05,
            ),
            Check::absolute(
                "Richardson extrapolated derivative error at x = 0 (1/m)",
                T_CONVERGE,
                (
                    Evidence::Analytic,
                    "Richardson extrapolation cancels the h^2 term; residual O(h^4), bounded by 1e-6 at h = 0.02",
                ),
                richardson_abs_error,
                0.0,
                1e-6,
            ),
            Check::absolute(
                "observed convergence order of Richardson extrapolated error",
                T_CONVERGE,
                (
                    Evidence::Analytic,
                    "after cancelling h^2 the leading error is O(h^4), so halving h divides the error by 16",
                ),
                richardson_order,
                4.0,
                0.2,
            ),
        ],
        ..LabOutput::default()
    })
}
