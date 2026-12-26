//! Time of a step of the air: `air_speed [cells across] [steps]`.

use echo_atmos::air::{Air, Floor, Place, Region, Source, Weather};
use echo_atmos::moist::thermo::MoistThermoConstants;
use echo_core::units::Quantity;

fn main() {
    let arg = |i: usize, d: usize| {
        std::env::args()
            .nth(i)
            .and_then(|a| a.parse().ok())
            .unwrap_or(d)
    };
    let n = Region::size(arg(1, 100));
    let region = Region {
        lo: [-0.25, 0.0, -0.25],
        cell: 0.5 / n as f64,
        cells: [n; 3],
        open: true,
    };
    let weather = Weather {
        constants: MoistThermoConstants {
            gravity: Quantity::new(9.806_65),
            cp_dry: Quantity::new(1005.0),
            rd: Quantity::new(287.05),
            rv: Quantity::new(461.5),
            latent_heat: Quantity::new(2.46e6),
            reference_pressure: Quantity::new(1.0e5),
        },
        temperature: 293.15,
        pressure: 101_325.0,
        humidity: 0.5,
        mixed_height: 0.0,
        stability: 0.0,
        moisture_height: 1e9,
        wind: [0.05, 0.0],
    };
    let source = Source {
        place: Place::Column {
            foot: [0.0, 0.05, 0.0],
            radius: 0.01,
            height: 0.02,
        },
        heat: 50.0,
        vapour: 1e-6,
        smoke: [1e-4, 1e-3],
    };
    let mut air = Air::new(region, weather, Floor::default(), &[source], &[], (1, 0.05))
        .expect("the box is valid");
    let start = std::time::Instant::now();
    let _ = air.run(1e9, arg(2, 50));
    println!(
        "{n}^3 cells: {:.1} ms per step, {:.3} s of air in {} steps",
        1e3 * start.elapsed().as_secs_f64() / air.steps() as f64,
        air.time(),
        air.steps()
    );
}
