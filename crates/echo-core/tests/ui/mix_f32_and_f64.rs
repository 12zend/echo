use echo_core::units::Length;

fn main() {
    // Mixing scalar types must not compile: f32 and f64 quantities are distinct.
    let _ = Length::<f64>::new(1.0) + Length::<f32>::new(1.0);
}
