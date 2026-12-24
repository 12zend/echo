//! The layer model and its writer.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use super::{UsdError, parse};

/// A value of an attribute or of metadata.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    /// `None`: a blocked value.
    Blocked,
    /// A number or a boolean written as a number.
    Number(f64),
    /// `true` or `false`.
    Bool(bool),
    /// A string or a token.
    Text(String),
    /// An asset path, written `@path@`.
    Asset(String),
    /// Prim or attribute paths, written `<path>`.
    Paths(Vec<String>),
    /// `(a, b, ...)`
    Tuple(Vec<Value>),
    /// `[a, b, ...]`
    Array(Vec<Value>),
    /// `{ type name = value ... }`: the type, the name and the value of each entry.
    Dictionary(Vec<(String, String, Value)>),
}

impl Value {
    /// The number, if it is one.
    pub fn number(&self) -> Option<f64> {
        match self {
            Self::Number(n) => Some(*n),
            Self::Bool(b) => Some(f64::from(u8::from(*b))),
            _ => None,
        }
    }

    /// The string or token, if it is one.
    pub fn text(&self) -> Option<&str> {
        match self {
            Self::Text(t) | Self::Asset(t) => Some(t),
            _ => None,
        }
    }

    /// The items of a tuple or an array.
    pub fn items(&self) -> Option<&[Value]> {
        match self {
            Self::Tuple(v) | Self::Array(v) => Some(v),
            _ => None,
        }
    }

    /// A flat list of numbers, if every item is one.
    pub fn numbers(&self) -> Option<Vec<f64>> {
        self.items()?.iter().map(Self::number).collect()
    }

    /// Three numbers.
    pub fn vec3(&self) -> Option<[f64; 3]> {
        self.numbers()?.try_into().ok()
    }

    /// A list of triples.
    pub fn vec3s(&self) -> Option<Vec<[f64; 3]>> {
        self.items()?.iter().map(Self::vec3).collect()
    }

    /// A triple as a tuple.
    pub fn of_vec3(v: [f64; 3]) -> Self {
        Self::Tuple(v.map(Self::Number).to_vec())
    }

    fn write(&self, out: &mut String) {
        let list = |out: &mut String, items: &[Value], open: char, close: char| {
            out.push(open);
            for (i, v) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                v.write(out);
            }
            out.push(close);
        };
        match self {
            Self::Blocked => out.push_str("None"),
            Self::Number(n) => {
                let _ = write!(out, "{n}");
            }
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Text(t) => {
                if t.contains('\n') {
                    let _ = write!(
                        out,
                        "\"\"\"{}\"\"\"",
                        t.replace('\\', "\\\\").replace('"', "\\\"")
                    );
                } else {
                    let _ = write!(out, "\"{}\"", t.replace('\\', "\\\\").replace('"', "\\\""));
                }
            }
            Self::Asset(p) => {
                let _ = write!(out, "@{p}@");
            }
            Self::Paths(p) if p.len() == 1 => {
                let _ = write!(out, "<{}>", p[0]);
            }
            Self::Paths(p) => {
                let all: Vec<String> = p.iter().map(|p| format!("<{p}>")).collect();
                let _ = write!(out, "[{}]", all.join(", "));
            }
            Self::Tuple(v) => list(out, v, '(', ')'),
            Self::Array(v) => list(out, v, '[', ']'),
            Self::Dictionary(entries) => {
                out.push_str("{ ");
                for (kind, name, value) in entries {
                    let _ = write!(out, "{kind} \"{name}\" = ");
                    value.write(out);
                    out.push_str("; ");
                }
                out.push('}');
            }
        }
    }
}

/// An attribute or a relationship of a prim.
#[derive(Debug, Clone, PartialEq)]
pub struct Attribute {
    /// The declared type with its qualifiers, e.g. `uniform token[]` or `rel`.
    pub kind: String,
    /// The default value. `None` for a declaration without one.
    pub value: Option<Value>,
    /// Time samples `(time code, value)`, in time order.
    pub samples: Vec<(f64, Value)>,
}

/// A prim and its descendants.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Prim {
    /// `def`, `over` or `class`.
    pub specifier: String,
    /// Schema type, e.g. `Mesh`. Empty when untyped.
    pub kind: String,
    /// Name.
    pub name: String,
    /// Metadata.
    pub metadata: BTreeMap<String, Value>,
    /// Attributes and relationships, by name.
    pub attributes: BTreeMap<String, Attribute>,
    /// Children in order.
    pub children: Vec<Prim>,
}

impl Prim {
    /// A defined prim.
    pub fn new(kind: &str, name: &str) -> Self {
        Self {
            specifier: "def".into(),
            kind: kind.into(),
            name: name.into(),
            ..Self::default()
        }
    }

    /// Adds an attribute with a value.
    pub fn with(mut self, kind: &str, name: &str, value: Value) -> Self {
        self.attributes.insert(
            name.into(),
            Attribute {
                kind: kind.into(),
                value: Some(value),
                samples: Vec::new(),
            },
        );
        self
    }

    /// The value of an attribute: its default, or its first time sample.
    pub fn value(&self, name: &str) -> Option<&Value> {
        let a = self.attributes.get(name)?;
        a.value.as_ref().or(a.samples.first().map(|s| &s.1))
    }

    fn write(&self, out: &mut String, depth: usize) {
        let pad = "    ".repeat(depth);
        let _ = write!(out, "{pad}{}", self.specifier);
        if !self.kind.is_empty() {
            let _ = write!(out, " {}", self.kind);
        }
        let _ = write!(out, " \"{}\"", self.name);
        if !self.metadata.is_empty() {
            out.push_str(" (\n");
            write_metadata(&self.metadata, out, depth + 1);
            let _ = write!(out, "{pad})");
        }
        let _ = writeln!(out, "\n{pad}{{");
        for (name, a) in &self.attributes {
            if a.value.is_some() || a.samples.is_empty() {
                let _ = write!(out, "{pad}    {} {name}", a.kind);
                if let Some(v) = &a.value {
                    out.push_str(" = ");
                    v.write(out);
                }
                out.push('\n');
            }
            if !a.samples.is_empty() {
                let _ = writeln!(out, "{pad}    {} {name}.timeSamples = {{", a.kind);
                for (t, v) in &a.samples {
                    let _ = write!(out, "{pad}        {t}: ");
                    v.write(out);
                    out.push_str(",\n");
                }
                let _ = writeln!(out, "{pad}    }}");
            }
        }
        for c in &self.children {
            out.push('\n');
            c.write(out, depth + 1);
        }
        let _ = writeln!(out, "{pad}}}");
    }
}

fn write_metadata(metadata: &BTreeMap<String, Value>, out: &mut String, depth: usize) {
    let pad = "    ".repeat(depth);
    for (name, value) in metadata {
        let _ = write!(out, "{pad}{name} = ");
        value.write(out);
        out.push('\n');
    }
}

/// One `.usda` file.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Layer {
    /// Metadata of the layer, e.g. `metersPerUnit`.
    pub metadata: BTreeMap<String, Value>,
    /// Root prims.
    pub prims: Vec<Prim>,
}

impl Layer {
    /// Reads the text form.
    pub fn parse(text: &str) -> Result<Self, UsdError> {
        parse::layer(text)
    }

    /// Writes the text form.
    pub fn to_usda(&self) -> String {
        let mut out = String::from("#usda 1.0\n");
        if !self.metadata.is_empty() {
            out.push_str("(\n");
            write_metadata(&self.metadata, &mut out, 1);
            out.push_str(")\n");
        }
        for p in &self.prims {
            out.push('\n');
            p.write(&mut out, 0);
        }
        out
    }
}
