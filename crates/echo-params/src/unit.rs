//! Parser for SI unit strings as written in `params/**/*.toml`.
//!
//! A unit string is a whitespace-separated list of tokens. Each token is either a
//! symbol (`m`) or a symbol with an integer exponent (`m^-2`). The string `1` is
//! dimensionless. Only SI base units and the named derived units listed in
//! [`symbol_signature`] are accepted; prefixed units such as `nm` are rejected so
//! that every default is written in SI base units.
//!
//! Terms: PH-01-040

use echo_core::units::DimSig;

use crate::error::ParamError;

/// Parses a unit string such as `W m^-2 K^-4` into its SI dimension signature.
///
/// `W m^-2 K^-4` gives `kg s^-3 K^-4`.
///
/// Terms: PH-01-040
pub fn parse_unit(unit: &str) -> Result<DimSig, ParamError> {
    let invalid = |reason: String| ParamError::InvalidUnit {
        unit: unit.to_string(),
        reason,
    };
    let trimmed = unit.trim();
    if trimmed.is_empty() {
        return Err(invalid(
            "empty unit string (use `1` for dimensionless)".into(),
        ));
    }
    if trimmed == "1" {
        return Ok(DimSig::DIMENSIONLESS);
    }

    let mut exponents = [0i8; 7];
    let mut seen: Vec<&str> = Vec::new();
    for token in trimmed.split_whitespace() {
        let (symbol, exponent) = match token.split_once('^') {
            Some((symbol, text)) => {
                let exponent = text.parse::<i8>().map_err(|_| {
                    invalid(format!("exponent `{text}` in `{token}` is not an integer"))
                })?;
                (symbol, exponent)
            }
            None => (token, 1),
        };
        let base = symbol_signature(symbol)
            .ok_or_else(|| invalid(format!("unknown or prefixed unit symbol `{symbol}`")))?;
        if seen.contains(&symbol) {
            return Err(invalid(format!(
                "unit symbol `{symbol}` appears more than once"
            )));
        }
        seen.push(symbol);
        for (acc, b) in exponents.iter_mut().zip(base.iter()) {
            let term = b
                .checked_mul(exponent)
                .ok_or_else(|| invalid(format!("exponent overflow in `{token}`")))?;
            *acc = acc
                .checked_add(term)
                .ok_or_else(|| invalid(format!("exponent overflow in `{token}`")))?;
        }
    }
    Ok(DimSig(exponents))
}

/// The dimension signature (m, kg, s, A, K, mol, cd) of a supported unit symbol.
///
/// Dimensionless named units (`sr`, `rad`) map to the zero signature.
fn symbol_signature(symbol: &str) -> Option<[i8; 7]> {
    // Order of exponents: m, kg, s, A, K, mol, cd.
    let sig = match symbol {
        "m" => [1, 0, 0, 0, 0, 0, 0],
        "kg" => [0, 1, 0, 0, 0, 0, 0],
        "s" => [0, 0, 1, 0, 0, 0, 0],
        "A" => [0, 0, 0, 1, 0, 0, 0],
        "K" => [0, 0, 0, 0, 1, 0, 0],
        "mol" => [0, 0, 0, 0, 0, 1, 0],
        "cd" => [0, 0, 0, 0, 0, 0, 1],
        // Derived units, expanded to base units.
        "Hz" => [0, 0, -1, 0, 0, 0, 0],
        "N" => [1, 1, -2, 0, 0, 0, 0],
        "Pa" => [-1, 1, -2, 0, 0, 0, 0],
        "J" => [2, 1, -2, 0, 0, 0, 0],
        "W" => [2, 1, -3, 0, 0, 0, 0],
        "C" => [0, 0, 1, 1, 0, 0, 0],
        "V" => [2, 1, -3, -1, 0, 0, 0],
        "F" => [-2, -1, 4, 2, 0, 0, 0],
        "Ω" | "ohm" => [2, 1, -3, -2, 0, 0, 0],
        "S" => [-2, -1, 3, 2, 0, 0, 0],
        "Wb" => [2, 1, -2, -1, 0, 0, 0],
        "T" => [0, 1, -2, -1, 0, 0, 0],
        "H" => [2, 1, -2, -2, 0, 0, 0],
        "sr" | "rad" => [0, 0, 0, 0, 0, 0, 0],
        "lm" => [0, 0, 0, 0, 0, 0, 1],
        "lx" => [-2, 0, 0, 0, 0, 0, 1],
        _ => return None,
    };
    Some(sig)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn watt_per_square_metre_kelvin_fourth_expands_to_base_units() {
        // W m^-2 K^-4 = kg s^-3 K^-4
        let sig = parse_unit("W m^-2 K^-4").unwrap();
        assert_eq!(sig, DimSig([0, 1, -3, 0, -4, 0, 0]));
    }

    #[test]
    fn dimensionless_and_named_units() {
        assert_eq!(parse_unit("1").unwrap(), DimSig::DIMENSIONLESS);
        assert_eq!(parse_unit("N").unwrap(), DimSig([1, 1, -2, 0, 0, 0, 0]));
        assert_eq!(parse_unit("Pa").unwrap(), DimSig([-1, 1, -2, 0, 0, 0, 0]));
        assert_eq!(parse_unit("J").unwrap(), parse_unit("N m").unwrap());
        assert_eq!(parse_unit("Ω").unwrap(), parse_unit("ohm").unwrap());
        assert_eq!(parse_unit("V A").unwrap(), parse_unit("W").unwrap());
        assert_eq!(parse_unit("sr").unwrap(), DimSig::DIMENSIONLESS);
        assert_eq!(parse_unit("lx").unwrap(), DimSig([-2, 0, 0, 0, 0, 0, 1]));
        assert_eq!(
            parse_unit("m s^-1").unwrap(),
            DimSig([1, 0, -1, 0, 0, 0, 0])
        );
    }

    #[test]
    fn rejects_prefixed_and_unknown_symbols() {
        for bad in ["nm", "g", "km s^-1", "eV", "foo"] {
            assert!(
                matches!(parse_unit(bad), Err(ParamError::InvalidUnit { .. })),
                "`{bad}` should be rejected"
            );
        }
    }

    #[test]
    fn rejects_malformed_strings() {
        for bad in ["", "   ", "m^1.5", "m^", "m m", "m^200"] {
            assert!(
                matches!(parse_unit(bad), Err(ParamError::InvalidUnit { .. })),
                "`{bad}` should be rejected"
            );
        }
    }
}
