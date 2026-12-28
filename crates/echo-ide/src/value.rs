//! Values that flow through a program.

use std::sync::Arc;

use echo_core::formula::Formula;

/// Value of a slot, a variable or a list entry.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// Number.
    Num(f64),
    /// Truth value.
    Truth(bool),
    /// Text. Things are named by text.
    Text(Arc<str>),
    /// Copy of a list.
    List(Arc<Vec<Value>>),
    /// Number that differs from place to place.
    Field(Arc<Formula>),
}

impl Default for Value {
    fn default() -> Self {
        Self::Num(0.0)
    }
}

impl From<f64> for Value {
    fn from(x: f64) -> Self {
        Self::Num(x)
    }
}

impl From<bool> for Value {
    fn from(x: bool) -> Self {
        Self::Truth(x)
    }
}

impl From<&str> for Value {
    fn from(x: &str) -> Self {
        Self::Text(x.into())
    }
}

impl From<String> for Value {
    fn from(x: String) -> Self {
        Self::Text(x.into())
    }
}

impl Value {
    /// The number, or why there is none. A text that reads as a number counts as one.
    ///
    /// # Errors
    /// Fails for texts that are no numbers and for lists.
    pub fn num(&self) -> Result<f64, String> {
        match self {
            Self::Num(x) => Ok(*x),
            Self::Truth(b) => Ok(f64::from(u8::from(*b))),
            Self::Text(t) => t
                .trim()
                .parse()
                .ok()
                .filter(|x: &f64| x.is_finite())
                .ok_or_else(|| format!("「{t}」は数ではありません")),
            Self::List(_) => Err("リストを数として使えません".into()),
            Self::Field(_) => Err(
                "場所や波長で変わる値は、ここでは使えません。x・y・z という名前の変数は $x のように書きます"
                    .into(),
            ),
        }
    }

    /// The truth value. Zero, the empty text and the empty list are false.
    pub fn truth(&self) -> bool {
        match self {
            Self::Num(x) => *x != 0.0,
            Self::Truth(b) => *b,
            Self::Text(t) => !t.is_empty(),
            Self::List(l) => !l.is_empty(),
            Self::Field(_) => true,
        }
    }

    /// The text that is shown for it.
    pub fn text(&self) -> String {
        match self {
            Self::Num(x) => number(*x),
            Self::Truth(true) => "はい".into(),
            Self::Truth(false) => "いいえ".into(),
            Self::Text(t) => t.to_string(),
            Self::List(l) => l.iter().map(Self::text).collect::<Vec<_>>().join(", "),
            Self::Field(_) => "場所で変わる値".into(),
        }
    }

    /// Equality as a program sees it: numbers as numbers (also when written as text), the rest as text.
    pub fn same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::List(a), Self::List(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(a, b)| a.same(b))
            }
            (Self::Field(a), Self::Field(b)) => a == b,
            (Self::List(_) | Self::Field(_), _) | (_, Self::List(_) | Self::Field(_)) => false,
            _ => match (self.num(), other.num()) {
                (Ok(a), Ok(b)) => a == b,
                _ => self.text() == other.text(),
            },
        }
    }
}

/// Number for people: without the tail of the binary representation.
pub fn number(x: f64) -> String {
    if x == 0.0 {
        return "0".into();
    }
    let a = x.abs();
    if (1e-4..1e15).contains(&a) {
        let digits = (12 - a.log10().floor() as i32).clamp(0, 15) as usize;
        let s = format!("{x:.digits$}");
        if s.contains('.') {
            return s.trim_end_matches('0').trim_end_matches('.').into();
        }
        return s;
    }
    let s = format!("{x:.9e}");
    match s.split_once('e') {
        Some((m, e)) if m.contains('.') => {
            format!("{}e{e}", m.trim_end_matches('0').trim_end_matches('.'))
        }
        _ => s,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_read_well() {
        for (x, s) in [
            (0.1 + 0.2, "0.3"),
            (-0.0, "0"),
            (5.0, "5"),
            (-1234.5, "-1234.5"),
            (100.0, "100"),
            (6.674e-11, "6.674e-11"),
            (3e20, "3e20"),
        ] {
            assert_eq!(number(x), s);
        }
    }

    #[test]
    fn texts_and_numbers_compare() {
        assert!(Value::from("10").same(&Value::from(10.0)));
        assert!(!Value::from("木").same(&Value::from(0.0)));
        assert!(Value::from("木").num().is_err());
        assert!(!Value::from("").truth() && Value::from("a").truth());
    }
}
