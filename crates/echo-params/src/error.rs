//! Error type for loading, parsing and overriding parameters.

use echo_core::units::DimSig;

/// Everything that can go wrong while loading `params/` or applying overrides.
#[derive(Debug, thiserror::Error)]
pub enum ParamError {
    /// A parameter file or directory could not be read.
    #[error("failed to read {path}: {source}")]
    Io {
        /// The path that failed.
        path: String,
        /// The underlying I/O error.
        #[source]
        source: std::io::Error,
    },

    /// A parameter file is not valid TOML.
    #[error("failed to parse {file}: {source}")]
    Toml {
        /// The file name (relative to `params/` when loaded from a directory).
        file: String,
        /// The underlying TOML error.
        #[source]
        source: toml::de::Error,
    },

    /// A parameter definition is malformed.
    #[error("{file}: parameter `{id}`: {message}")]
    Schema {
        /// The file that contains the definition.
        file: String,
        /// The parameter id.
        id: String,
        /// What is wrong.
        message: String,
    },

    /// A unit string is not a valid SI unit expression.
    #[error("invalid unit `{unit}`: {reason}")]
    InvalidUnit {
        /// The unit string as written.
        unit: String,
        /// Why it was rejected.
        reason: String,
    },

    /// The same parameter id is defined twice.
    #[error("duplicate parameter id `{id}` (defined in {first} and {second})")]
    DuplicateId {
        /// The duplicated id.
        id: String,
        /// The first definition.
        first: String,
        /// The second definition.
        second: String,
    },

    /// No parameter has this id.
    #[error("unknown parameter id `{0}`")]
    UnknownId(String),

    /// The requested quantity type has a different dimension from the declared unit.
    #[error("parameter `{id}` is declared as {declared} but was requested as {requested}")]
    DimensionMismatch {
        /// The parameter id.
        id: String,
        /// Dimension of the requested quantity type.
        requested: DimSig,
        /// Dimension declared in the parameter's `unit`.
        declared: DimSig,
    },

    /// A dimensionless accessor was used on a dimensional parameter.
    #[error("parameter `{id}` has unit {unit} and is not dimensionless")]
    NotDimensionless {
        /// The parameter id.
        id: String,
        /// The declared unit string.
        unit: String,
    },

    /// A value lies outside the parameter's allowed range.
    #[error("parameter `{id}`: value {value} is outside the allowed range [{lo}, {hi}]")]
    OutOfRange {
        /// The parameter id.
        id: String,
        /// The offending value.
        value: f64,
        /// Lower bound of the allowed range.
        lo: f64,
        /// Upper bound of the allowed range.
        hi: f64,
    },

    /// A value is NaN or infinite.
    #[error("parameter `{id}`: value {value} is not finite")]
    NotFinite {
        /// The parameter id.
        id: String,
        /// The offending value.
        value: f64,
    },

    /// An override requests a propagation mode the parameter does not declare.
    #[error("parameter `{id}`: propagation mode `{mode}` is not allowed (allowed: {allowed})")]
    PropagationNotAllowed {
        /// The parameter id.
        id: String,
        /// The requested mode.
        mode: String,
        /// The modes the parameter declares, comma-separated.
        allowed: String,
    },

    /// The registry is locked to reality and an override departs from a default.
    #[error("the project is locked to reality, but `{0}` departs from its default")]
    Locked(String),

    /// A derived value cannot be computed from the overridden inputs.
    #[error("parameter `{id}` cannot be derived from {inputs}: the result is {value}")]
    NotDerivable {
        /// The derived parameter.
        id: String,
        /// The inputs, comma-separated.
        inputs: String,
        /// The non-finite result.
        value: f64,
    },

    /// A keyframe track, a preset or a comparison request is malformed.
    #[error("{0}")]
    Invalid(String),
}
