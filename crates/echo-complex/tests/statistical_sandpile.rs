//! Acceptance tests for the BTW sandpile: grain conservation and stability.

use echo_complex::statistical::sandpile::{Boundary, Sandpile, TOPPLE_THRESHOLD};

#[test]
fn closed_boundary_conserves_every_grain() {
    let l = 9;
    let mut pile = Sandpile::new(l, Boundary::Closed).unwrap();
    let mut added = 0_u64;
    for i in 0..50 {
        // Add near the centre to drive a real avalanche cascade.
        let x = 4 + (i % 2);
        let y = 4 + ((i / 2) % 2);
        let avalanche = pile.add_grain(x, y).unwrap();
        added += 1;
        assert_eq!(pile.total_grains(), added, "after grain {added}");
        assert_eq!(pile.lost_grains(), 0);
        assert!(pile.is_stable(), "unstable after grain {added}");
        let _ = avalanche;
    }
    assert_eq!(pile.total_grains(), 50);
    assert!(
        pile.total_topplings() > 0,
        "avalanches must have toppled sites"
    );
    assert!(pile.heights().iter().all(|&h| h < TOPPLE_THRESHOLD));
}

#[test]
fn open_boundary_mass_balance_and_stability() {
    let l = 16;
    let count = 4000_u32;
    let mut pile = Sandpile::new(l, Boundary::Open).unwrap();
    let sizes = pile.add_random_grains(count, 4242).unwrap();
    let total = pile.total_grains();
    let lost = pile.lost_grains();
    println!(
        "open L={l}: added={count}, remaining={total}, lost={lost}, topplings={}, max_avalanche={}",
        pile.total_topplings(),
        sizes.iter().copied().max().unwrap_or(0)
    );
    assert_eq!(total + lost, u64::from(count), "mass balance");
    assert!(lost > 0, "open boundary must lose grains");
    assert!(pile.is_stable());
    assert!(pile.heights().iter().all(|&h| h < TOPPLE_THRESHOLD));
}

#[test]
fn single_toppling_distributes_four_grains() {
    let l = 3;
    let mut pile = Sandpile::new(l, Boundary::Closed).unwrap();
    // Put 3 grains on the centre and the fourth triggers one toppling.
    for _ in 0..3 {
        assert_eq!(pile.add_grain(1, 1).unwrap(), 0);
    }
    let avalanche = pile.add_grain(1, 1).unwrap();
    assert_eq!(avalanche, 1, "one toppling of the centre");
    assert_eq!(pile.total_grains(), 4);
    // Centre fell 4 → 0; four neighbours each gained one.
    assert_eq!(pile.heights()[4], 0);
    assert_eq!(pile.heights()[1], 1);
    assert_eq!(pile.heights()[7], 1);
    assert_eq!(pile.heights()[3], 1);
    assert_eq!(pile.heights()[5], 1);
}
