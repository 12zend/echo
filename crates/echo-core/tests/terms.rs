//! Checks the term ID constants generated from `coverage/s*.md` (T-0009).

use echo_core::terms::{ALL_TERMS, PH_01_001, PH_05_063, TermId};

#[test]
fn all_terms_cover_the_glossary() {
    assert_eq!(ALL_TERMS.len(), 1378);
}

#[test]
fn generated_constants_hold_their_ids() {
    assert_eq!(PH_05_063.0, "PH-05-063");
    assert_eq!(PH_01_001, TermId("PH-01-001"));
}

#[test]
fn all_terms_are_sorted_and_unique() {
    for pair in ALL_TERMS.windows(2) {
        assert!(
            pair[0] < pair[1],
            "{:?} is not before {:?}",
            pair[0],
            pair[1]
        );
    }
}

#[test]
fn ids_have_the_expected_shape() {
    for term in ALL_TERMS {
        let b = term.0.as_bytes();
        assert_eq!(b.len(), 9, "{}", term.0);
        assert!(b.starts_with(b"PH-"), "{}", term.0);
        assert_eq!(b[5], b'-', "{}", term.0);
        assert!(
            b[3..5].iter().chain(&b[6..]).all(u8::is_ascii_digit),
            "{}",
            term.0
        );
    }
}
