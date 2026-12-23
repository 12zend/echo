//! Brightness reference for the rendered cloud (T-0223, item 6).
//!
//! The radiance factor `π I/(F₀ μ₀)` of a plane-parallel slab with the centre optical depth of the
//! rendered cloud (33.6, green channel) and the rendered sun elevation (35°), at the vertical view
//! (μ = 1) and at a side view (μ ≈ 0.2). The example prints the silhouette mean of the render; it
//! should lie between these two values. The slab is the discrete-ordinate reference of
//! `support/dom.rs`.
//!
//! Run in release: `cargo test --release -p echo-light --test cloudscape_brightness -- --nocapture`.
//!
//! Terms: PH-08-090, PH-09-036

// Shared by several test programs; each uses only a part of it.
#[allow(dead_code)]
#[path = "support/dom.rs"]
mod dom;

const G: f64 = 0.85;

#[test]
fn rendered_cloud_brightness_reference() {
    let tau = 33.6;
    let mu0 = 35f64.to_radians().sin();
    let rows = dom::slab_radiance_factor(tau, 1.0, G, mu0, 32, 256, 30);
    let nearest = |target: f64| {
        rows.iter()
            .min_by(|a, b| {
                (a.0 - target)
                    .abs()
                    .partial_cmp(&(b.0 - target).abs())
                    .expect("finite")
            })
            .copied()
            .expect("rows")
    };
    let vertical = nearest(1.0);
    let side = nearest(0.2);
    eprintln!(
        "plane-parallel τ={tau}, μ₀={mu0:.3}: radiance factor vertical (μ={:.3}) {:.4}; side (μ={:.3}) {:.4}",
        vertical.0, vertical.1, side.0, side.1
    );
    // Sanity: the factor is positive, and the vertical view is the brighter one for this geometry
    // only if the single-scattering peak is not in the way; here we only report.
    assert!(vertical.1 > 0.0 && side.1 > 0.0);
}
