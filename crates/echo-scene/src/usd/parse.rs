//! Recursive-descent reader of the text form.

use std::collections::BTreeMap;

use super::UsdError;
use super::layer::{Attribute, Layer, Prim, Value};

/// Nesting limit of prims and values, so that a hostile file cannot exhaust the stack.
const MAX_DEPTH: usize = 128;

struct Reader<'a> {
    text: &'a [u8],
    at: usize,
    depth: usize,
}

type Read<T> = Result<T, UsdError>;

pub(super) fn layer(text: &str) -> Read<Layer> {
    if !text.trim_start_matches('\u{feff}').starts_with("#usda ") {
        return Err(UsdError {
            line: 1,
            message: "not a text layer: the first line must start with `#usda `".into(),
        });
    }
    let mut r = Reader {
        text: text.as_bytes(),
        at: 0,
        depth: 0,
    };
    let mut out = Layer::default();
    r.skip();
    if r.eat(b'(') {
        out.metadata = r.metadata()?;
    }
    loop {
        r.skip();
        if r.at >= r.text.len() {
            return Ok(out);
        }
        out.prims.push(r.prim()?);
    }
}

impl Reader<'_> {
    fn fail<T>(&self, message: impl Into<String>) -> Read<T> {
        let end = self.at.min(self.text.len());
        Err(UsdError {
            line: 1 + self.text[..end].iter().filter(|&&b| b == b'\n').count(),
            message: message.into(),
        })
    }

    fn peek(&self) -> Option<u8> {
        self.text.get(self.at).copied()
    }

    /// Skips white space, comments and separators (`;` and `,` only separate).
    fn skip(&mut self) {
        while let Some(b) = self.peek() {
            match b {
                b'#' => {
                    while self.peek().is_some_and(|b| b != b'\n') {
                        self.at += 1;
                    }
                }
                b' ' | b'\t' | b'\r' | b'\n' | b';' | b',' => self.at += 1,
                0xEF | 0xBB | 0xBF => self.at += 1,
                _ => return,
            }
        }
    }

    fn eat(&mut self, b: u8) -> bool {
        self.skip();
        let hit = self.peek() == Some(b);
        self.at += usize::from(hit);
        hit
    }

    fn expect(&mut self, b: u8) -> Read<()> {
        if self.eat(b) {
            Ok(())
        } else {
            self.fail(format!("expected `{}`", char::from(b)))
        }
    }

    fn enter(&mut self) -> Read<()> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return self.fail("nested too deeply");
        }
        Ok(())
    }

    /// An identifier, possibly with namespaces, dots and `[]`.
    fn word(&mut self) -> Read<String> {
        self.skip();
        let start = self.at;
        while self.peek().is_some_and(|b| {
            b.is_ascii_alphanumeric() || matches!(b, b'_' | b':' | b'.') || b >= 0x80
        }) {
            self.at += 1;
        }
        if self.at > start && self.text[self.at..].starts_with(b"[]") {
            self.at += 2;
        }
        if self.at == start {
            return self.fail("expected a name");
        }
        Ok(String::from_utf8_lossy(&self.text[start..self.at]).into_owned())
    }

    fn string(&mut self) -> Read<String> {
        self.skip();
        let Some(quote @ (b'"' | b'\'')) = self.peek() else {
            return self.fail("expected a string");
        };
        let long = self.text[self.at..].starts_with(&[quote; 3]);
        let width = if long { 3 } else { 1 };
        self.at += width;
        let mut out = Vec::new();
        loop {
            let Some(b) = self.peek() else {
                return self.fail("unterminated string");
            };
            if b == quote && (!long || self.text[self.at..].starts_with(&[quote; 3])) {
                self.at += width;
                return Ok(String::from_utf8_lossy(&out).into_owned());
            }
            self.at += 1;
            if b == b'\\' {
                let Some(e) = self.peek() else {
                    return self.fail("unterminated string");
                };
                self.at += 1;
                out.push(match e {
                    b'n' => b'\n',
                    b't' => b'\t',
                    b'r' => b'\r',
                    e => e,
                });
            } else {
                out.push(b);
            }
        }
    }

    fn until(&mut self, close: u8) -> Read<String> {
        let start = self.at;
        while let Some(b) = self.peek() {
            self.at += 1;
            if b == close {
                let inside = &self.text[start..self.at - 1];
                return Ok(String::from_utf8_lossy(inside).into_owned());
            }
        }
        self.fail(format!("expected `{}`", char::from(close)))
    }

    fn list(&mut self, close: u8) -> Read<Vec<Value>> {
        self.enter()?;
        let mut out = Vec::new();
        while !self.eat(close) {
            out.push(self.value()?);
        }
        self.depth -= 1;
        Ok(out)
    }

    fn value(&mut self) -> Read<Value> {
        self.skip();
        match self.peek() {
            None => self.fail("expected a value"),
            Some(b'"' | b'\'') => Ok(Value::Text(self.string()?)),
            Some(b'@') => {
                self.at += 1;
                Ok(Value::Asset(self.until(b'@')?))
            }
            Some(b'<') => {
                self.at += 1;
                Ok(Value::Paths(vec![self.until(b'>')?]))
            }
            Some(b'(') => {
                self.at += 1;
                Ok(Value::Tuple(self.list(b')')?))
            }
            Some(b'[') => {
                self.at += 1;
                let items = self.list(b']')?;
                let paths: Option<Vec<String>> = items
                    .iter()
                    .map(|v| match v {
                        Value::Paths(p) => p.first().cloned(),
                        _ => None,
                    })
                    .collect();
                Ok(match paths {
                    Some(p) if !p.is_empty() => Value::Paths(p),
                    _ => Value::Array(items),
                })
            }
            Some(b'{') => {
                self.at += 1;
                self.enter()?;
                let mut out = Vec::new();
                while !self.eat(b'}') {
                    let kind = self.word()?;
                    self.skip();
                    let name = match self.peek() {
                        Some(b'"' | b'\'') => self.string()?,
                        _ => self.word()?,
                    };
                    self.expect(b'=')?;
                    out.push((kind, name, self.value()?));
                }
                self.depth -= 1;
                Ok(Value::Dictionary(out))
            }
            Some(b) if b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.') => {
                let start = self.at;
                while self
                    .peek()
                    .is_some_and(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'+' | b'.'))
                {
                    self.at += 1;
                }
                let text = String::from_utf8_lossy(&self.text[start..self.at]).into_owned();
                match text.parse::<f64>() {
                    Ok(n) => Ok(Value::Number(n)),
                    Err(_) => self.fail(format!("`{text}` is not a number")),
                }
            }
            Some(_) => match self.word()?.as_str() {
                "None" => Ok(Value::Blocked),
                "true" => Ok(Value::Bool(true)),
                "false" => Ok(Value::Bool(false)),
                "inf" => Ok(Value::Number(f64::INFINITY)),
                "nan" => Ok(Value::Number(f64::NAN)),
                w => Ok(Value::Text(w.to_string())),
            },
        }
    }

    /// The inside of `( ... )`, up to and with the closing bracket.
    fn metadata(&mut self) -> Read<BTreeMap<String, Value>> {
        let mut out = BTreeMap::new();
        while !self.eat(b')') {
            if matches!(self.peek(), Some(b'"' | b'\'')) {
                // A bare string is the documentation.
                let doc = self.string()?;
                out.insert("doc".into(), Value::Text(doc));
                continue;
            }
            let mut name = self.word()?;
            if ["prepend", "append", "delete", "add", "reorder"].contains(&name.as_str()) {
                name = format!("{name} {}", self.word()?);
            }
            self.expect(b'=')?;
            let value = self.value()?;
            out.insert(name, value);
        }
        Ok(out)
    }

    fn prim(&mut self) -> Read<Prim> {
        self.enter()?;
        let specifier = self.word()?;
        if !["def", "over", "class"].contains(&specifier.as_str()) {
            return self.fail(format!("expected a prim, found `{specifier}`"));
        }
        self.skip();
        let kind = match self.peek() {
            Some(b'"' | b'\'') => String::new(),
            _ => self.word()?,
        };
        let mut out = Prim {
            specifier,
            kind,
            name: self.string()?,
            ..Prim::default()
        };
        if self.eat(b'(') {
            out.metadata = self.metadata()?;
        }
        self.expect(b'{')?;
        while !self.eat(b'}') {
            let start = self.at;
            let first = self.word()?;
            match first.as_str() {
                "def" | "over" | "class" => {
                    self.at = start;
                    out.children.push(self.prim()?);
                }
                "variantSet" => return self.fail("variant sets are outside the subset"),
                "reorder" => {
                    self.word()?;
                    self.expect(b'=')?;
                    self.value()?;
                }
                _ => self.attribute(first, &mut out)?,
            }
        }
        self.depth -= 1;
        Ok(out)
    }

    fn attribute(&mut self, first: String, prim: &mut Prim) -> Read<()> {
        // Qualifiers, the type and the name are words; the last one is the name.
        let mut words = vec![first];
        loop {
            self.skip_line_space();
            match self.peek() {
                Some(b) if b.is_ascii_alphabetic() || b == b'_' => words.push(self.word()?),
                _ => break,
            }
        }
        let Some(full) = words.pop().filter(|_| !words.is_empty()) else {
            return self.fail("expected `<type> <name>`");
        };
        let kind = words.join(" ");
        let (name, sampled) = match full.strip_suffix(".timeSamples") {
            Some(n) => (n.to_string(), true),
            None => (full, false),
        };
        // `.connect` stays in the name: it is a different opinion from the value.
        let entry = prim.attributes.entry(name).or_insert(Attribute {
            kind,
            value: None,
            samples: Vec::new(),
        });
        if !self.eat_on_line(b'=') {
            if self.eat_on_line(b'(') {
                self.metadata()?;
            }
            return Ok(());
        }
        if sampled {
            self.expect(b'{')?;
            while !self.eat(b'}') {
                let Value::Number(t) = self.value()? else {
                    return self.fail("expected a time code");
                };
                self.expect(b':')?;
                entry.samples.push((t, self.value()?));
            }
            entry.samples.sort_by(|a, b| a.0.total_cmp(&b.0));
        } else {
            entry.value = Some(self.value()?);
        }
        if self.eat_on_line(b'(') {
            self.metadata()?;
        }
        Ok(())
    }

    fn skip_line_space(&mut self) {
        while self.peek().is_some_and(|b| b == b' ' || b == b'\t') {
            self.at += 1;
        }
    }

    fn eat_on_line(&mut self, b: u8) -> bool {
        self.skip_line_space();
        let hit = self.peek() == Some(b);
        self.at += usize::from(hit);
        hit
    }
}
