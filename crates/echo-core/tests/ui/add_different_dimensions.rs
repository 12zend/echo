use echo_core::units::{Length, Time};

fn main() {
    // Adding a length to a time must not compile.
    let _ = Length::new(1.0) + Time::new(1.0);
}
