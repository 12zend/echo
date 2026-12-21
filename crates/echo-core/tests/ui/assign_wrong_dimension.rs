use echo_core::units::{Length, Velocity};

fn main() {
    // A length is not a velocity: the result of a product must not be assigned to the wrong alias.
    let _: Velocity = Length::new(1.0) * Length::new(1.0);
}
