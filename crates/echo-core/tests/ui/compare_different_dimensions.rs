use echo_core::units::{Length, Mass};

fn main() {
    // Comparing quantities of different dimensions must not compile.
    let _ = Length::new(1.0) < Mass::new(1.0);
}
