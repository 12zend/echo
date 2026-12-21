//! Philox4x32-10 throughput: 10^6 `uniform_f64` draws per iteration.
//!
//! Terms: PH-30-037

use echo_bench::measure;
use echo_core::rng::Rng;

const DRAWS: u32 = 1_000_000;

fn main() {
    let rng = Rng::new(0x5EED_0001, 1);
    let m = measure("philox_uniform_f64_1e6", 3, 15, || {
        let mut acc = 0.0;
        for i in 0..DRAWS {
            acc += rng.uniform_f64(i, 0, 0);
        }
        acc
    });
    println!(
        "{}",
        serde_json::to_string(&m).expect("measurement serialises")
    );
}
