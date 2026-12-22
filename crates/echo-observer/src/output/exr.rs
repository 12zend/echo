//! Spectral OpenEXR output (T-0053).
//!
//! Writes one 32-bit float channel per wavelength bin, following
//! Fichet, Pacanowski and Wilkie, "An OpenEXR Layout for Spectral Images",
//! JCGT 10(3), 2021:
//!
//! - channel name `S0.<value><unit>` for an emissive (unpolarised) component, with
//!   the wavelength written in decimal-comma notation: `S0.560,5nm` (§4.1.2, Table 1,
//!   p.7; Appendix A.2, p.15);
//! - header attributes `spectralLayoutVersion = "1.0"` (Table 2, p.8) and
//!   `emissiveUnits` from the four values in Table 3 (p.8).
//!
//! Units (paper §3.1, p.3): "Le(λ) is expressed in W · m−2 · sr−1 · nm−1". Table 3
//! lists `emissiveUnits` without the spectral part, so the value written is `W.m^-2`.
//! The file stores the per-nanometre value, and the spectral part is recorded in the
//! extra attribute `echoValueUnit = "W.m^-2.nm^-1"`. The API uses SI per metre
//! (`W m^-2 m^-1`); the conversion (×1e-9 on write, ×1e9 on read, in f64 and then
//! rounded to f32) happens at the file boundary. See [`to_file_value`] and
//! [`from_file_value`] for the rules at the ends of the f32 range.
//!
//! No develop stage is applied (ADR-0003 §4). The file stores the physical values.
//!
//! Terms: PH-28-004

use std::fmt;
use std::io::Cursor;
use std::path::Path;

use echo_core::units::{Length, SpectralRadiance};
use exr::image::{AnyChannel, AnyChannels, Encoding, FlatSamples, Image, Layer};
use exr::meta::attribute::{AttributeValue, Text};
use exr::meta::header::LayerAttributes;
use exr::prelude::{ReadChannels, ReadLayers, WritableImage};

/// Spectral irradiance `W m^-2 m^-1` (dimension `W m^-3`).
///
/// Terms: PH-28-004
pub type SpectralIrradiance<T = f64> = SpectralRadiance<T>;

/// Layout version written to `spectralLayoutVersion` (paper Table 2).
pub const LAYOUT_VERSION: &str = "1.0";

/// Value of `emissiveUnits` (paper Table 3, one of the four allowed values).
pub const EMISSIVE_UNITS: &str = "W.m^-2";

/// Extra attribute: the full unit of the stored values, including the per-metre density.
pub const VALUE_UNIT_ATTRIBUTE: &str = "echoValueUnit";

/// Value of [`VALUE_UNIT_ATTRIBUTE`]: the unit of the values stored in the file.
pub const VALUE_UNIT: &str = "W.m^-2.nm^-1";

/// Converts an SI value (`W m^-2 m^-1`) to the file value (`W m^-2 nm^-1`).
///
/// The product is computed in f64 (`v × 1e-9`) and then rounded to f32. Consequences:
/// - Values whose file value is below the f32 subnormal range (`< 1.4e-45`, that is SI
///   values below about `1.4e-36`) become `0`. Subnormal SI values, and SI values whose
///   file value is subnormal (SI below about `1.2e-29`), keep fewer significant bits.
///   The relative round-trip bound holds only for SI values of at least `1.2e-29`.
/// - Overflow cannot happen in this direction (the factor is below 1), so the result
///   is always finite for a finite input.
///
/// Terms: PH-28-004
pub fn to_file_value(si: f32) -> f32 {
    (f64::from(si) * 1e-9) as f32
}

/// Converts a file value (`W m^-2 nm^-1`) to the SI value (`W m^-2 m^-1`).
///
/// The product is computed in f64 (`v × 1e9`) and then rounded to f32. Returns `None`
/// when the SI value does not fit in f32 (file values above about `3.4e29`). This is an
/// error, not a saturation.
///
/// Terms: PH-28-004
pub fn from_file_value(file: f32) -> Option<f32> {
    let si = (f64::from(file) * 1e9) as f32;
    si.is_finite().then_some(si)
}

/// Error from building, writing or reading a spectral EXR.
#[derive(Debug)]
pub enum ExrError {
    /// The value count does not match `width * height * bins`.
    SizeMismatch { expected: usize, actual: usize },
    /// The image has zero width or height, or no bins.
    Empty,
    /// A value is NaN or infinite. `index` is the position in the bin-major value array.
    NonFinite { index: usize },
    /// A file value, converted to SI per metre, does not fit in f32. `index` is the
    /// position in the bin-major value array of the file.
    Overflow { index: usize },
    /// A bin cannot be named or stored (non-positive wavelength, unsorted or duplicate bins).
    InvalidBin(String),
    /// The file is not a spectral EXR of the expected layout.
    Format(String),
    /// Underlying I/O error.
    Io(std::io::Error),
}

impl fmt::Display for ExrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SizeMismatch { expected, actual } => {
                write!(f, "value count mismatch: expected {expected}, got {actual}")
            }
            Self::Empty => write!(f, "image has zero width, zero height or no bins"),
            Self::NonFinite { index } => write!(f, "non-finite value at index {index}"),
            Self::Overflow { index } => {
                write!(f, "value at index {index} overflows f32 in SI units")
            }
            Self::InvalidBin(msg) => write!(f, "invalid spectral bin: {msg}"),
            Self::Format(msg) => write!(f, "invalid spectral EXR: {msg}"),
            Self::Io(e) => write!(f, "I/O error: {e}"),
        }
    }
}

impl std::error::Error for ExrError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for ExrError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<exr::error::Error> for ExrError {
    fn from(e: exr::error::Error) -> Self {
        Self::Format(format!("exr: {e}"))
    }
}

/// One wavelength bin: its centre and its width.
///
/// Terms: PH-28-004
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpectralBin {
    /// Bin centre, typed length (the channel name uses it in nm).
    pub center: Length,
    /// Bin width.
    pub width: Length,
}

/// Capture metadata stored as custom header attributes.
///
/// Terms: PH-28-004
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpectralMetadata {
    /// Scene name (attribute `sceneName`).
    pub scene_name: String,
    /// Random seed of the render (attribute `seed`, decimal).
    pub seed: u64,
    /// Hash of the canonical parameter string (attribute `parameterHash`).
    /// Compute it with [`parameter_hash`].
    pub parameter_hash: String,
}

/// Spectral image: `width * height` pixels in each of the bins.
///
/// Values are bin-major: `values[bin * width * height + y * width + x]`, which is the
/// per-channel order of the file. Bins are stored in strictly ascending order of
/// wavelength.
///
/// Terms: PH-28-004
#[derive(Debug, Clone, PartialEq)]
pub struct SpectralImage {
    width: usize,
    height: usize,
    bins: Vec<SpectralBin>,
    values: Vec<SpectralIrradiance<f32>>,
    metadata: SpectralMetadata,
}

impl SpectralImage {
    /// Builds a spectral image and checks its shape, bins and values.
    ///
    /// # Errors
    /// [`ExrError::Empty`] for zero sizes, [`ExrError::SizeMismatch`] for a wrong value
    /// count, [`ExrError::NonFinite`] for NaN or infinite values, and
    /// [`ExrError::InvalidBin`] for bins that cannot be named exactly or are unsorted.
    ///
    /// Terms: PH-28-004
    pub fn new(
        width: usize,
        height: usize,
        bins: Vec<SpectralBin>,
        values: Vec<SpectralIrradiance<f32>>,
        metadata: SpectralMetadata,
    ) -> Result<Self, ExrError> {
        if width == 0 || height == 0 || bins.is_empty() {
            return Err(ExrError::Empty);
        }
        let expected = width * height * bins.len();
        if values.len() != expected {
            return Err(ExrError::SizeMismatch {
                expected,
                actual: values.len(),
            });
        }
        check_bins(&bins)?;
        if let Some(index) = values.iter().position(|v| !v.value().is_finite()) {
            return Err(ExrError::NonFinite { index });
        }
        Ok(Self {
            width,
            height,
            bins,
            values,
            metadata,
        })
    }

    /// Image width in pixels.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Image height in pixels.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Wavelength bins, strictly ascending.
    pub fn bins(&self) -> &[SpectralBin] {
        &self.bins
    }

    /// Values, bin-major (see the type documentation).
    pub fn values(&self) -> &[SpectralIrradiance<f32>] {
        &self.values
    }

    /// Capture metadata.
    pub fn metadata(&self) -> &SpectralMetadata {
        &self.metadata
    }
}

/// Channel name of the S0 component at `lambda`, following the paper's convention.
///
/// The wavelength is written in nm with a decimal comma and no exponent, for example
/// `S0.560,5nm` for 560.5 nm and `S0.560nm` for 560 nm (Fichet et al. 2021, §4.1.2).
///
/// # Errors
/// [`ExrError::InvalidBin`] for a non-positive or non-finite wavelength.
///
/// Terms: PH-28-004
pub fn channel_name(lambda: Length) -> Result<String, ExrError> {
    let nm = lambda.value() * 1e9;
    if !nm.is_finite() || nm <= 0.0 {
        return Err(ExrError::InvalidBin(format!(
            "wavelength {nm} nm is not positive"
        )));
    }
    Ok(format!("S0.{}nm", format_nm(nm)))
}

/// Formats a positive nm value in the paper's decimal-comma style, with up to six
/// decimals and no trailing zeros.
fn format_nm(nm: f64) -> String {
    let fixed = format!("{nm:.6}");
    let trimmed = fixed.trim_end_matches('0').trim_end_matches('.');
    trimmed.replace('.', ",")
}

/// Parses `S0.<value>nm` back to nm, or `None` if the name is not a spectral channel.
fn parse_channel_nm(name: &str) -> Option<f64> {
    let rest = name.strip_prefix("S0.")?.strip_suffix("nm")?;
    if rest.is_empty()
        || rest.matches(',').count() > 1
        || !rest.chars().all(|c| c.is_ascii_digit() || c == ',')
    {
        return None;
    }
    rest.replace(',', ".").parse::<f64>().ok()
}

/// Checks that bins are positive, strictly ascending, have unique channel names, and
/// that their centres and widths survive the 1e-6 nm name resolution exactly.
fn check_bins(bins: &[SpectralBin]) -> Result<(), ExrError> {
    let mut previous = f64::NEG_INFINITY;
    for bin in bins {
        let nm = bin.center.value() * 1e9;
        let name = channel_name(bin.center)?;
        let stored = parse_channel_nm(&name).unwrap_or(f64::NAN);
        if (stored - nm).abs() > 1e-9 {
            return Err(ExrError::InvalidBin(format!(
                "centre {nm} nm is not representable as {name} (1e-6 nm resolution)"
            )));
        }
        let width_nm = bin.width.value() * 1e9;
        if !width_nm.is_finite() || width_nm <= 0.0 {
            return Err(ExrError::InvalidBin(format!(
                "width {width_nm} nm is not positive"
            )));
        }
        if nm <= previous {
            return Err(ExrError::InvalidBin(format!(
                "bins are not strictly ascending at {nm} nm"
            )));
        }
        previous = nm;
    }
    Ok(())
}

/// FNV-1a 64-bit hash. Used for `parameterHash`; not a cryptographic hash.
///
/// Terms: PH-28-004
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Parameter hash as 16 lowercase hex digits, from the canonical parameter string.
///
/// Terms: PH-28-004
pub fn parameter_hash(canonical: &str) -> String {
    format!("{:016x}", fnv1a64(canonical.as_bytes()))
}

/// Writes `image` to `path` as a spectral OpenEXR file.
///
/// # Errors
/// Propagates [`write_spectral_exr_bytes`] and I/O errors.
///
/// Terms: PH-28-004
pub fn write_spectral_exr(path: impl AsRef<Path>, image: &SpectralImage) -> Result<(), ExrError> {
    std::fs::write(path, write_spectral_exr_bytes(image)?)?;
    Ok(())
}

/// Encodes `image` as a spectral OpenEXR file in memory. The output is deterministic:
/// the same image always gives the same bytes.
///
/// # Errors
/// [`ExrError::Format`] if the `exr` crate rejects the layer.
///
/// Terms: PH-28-004
pub fn write_spectral_exr_bytes(image: &SpectralImage) -> Result<Vec<u8>, ExrError> {
    let pixels = image.width * image.height;
    let mut channels = Vec::with_capacity(image.bins.len());
    for (b, bin) in image.bins.iter().enumerate() {
        let name = channel_name(bin.center)?;
        let mut data = Vec::with_capacity(pixels);
        for (p, v) in image.values[b * pixels..(b + 1) * pixels]
            .iter()
            .enumerate()
        {
            let file = to_file_value(v.value());
            // Reject values that the reader could not return (SI values within about
            // 2.4e-7 of f32::MAX round up to infinity on the way back).
            if from_file_value(file).is_none() {
                return Err(ExrError::Overflow {
                    index: b * pixels + p,
                });
            }
            data.push(file);
        }
        channels.push(AnyChannel::new(name.as_str(), FlatSamples::F32(data)));
    }

    let attributes = layer_attributes(image)?;
    let layer = Layer::new(
        (image.width, image.height),
        attributes,
        Encoding::UNCOMPRESSED,
        AnyChannels::sort(channels.into_iter().collect()),
    );
    let mut buffer = Cursor::new(Vec::new());
    Image::from_layer(layer).write().to_buffered(&mut buffer)?;
    let mut bytes = buffer.into_inner();
    normalize_header_attribute_order(&mut bytes)?;
    Ok(bytes)
}

fn text_attribute(name: &str, value: &str) -> Result<(Text, AttributeValue), ExrError> {
    let key = Text::new_or_none(name)
        .ok_or_else(|| ExrError::Format(format!("attribute name {name} is not valid")))?;
    let text = Text::new_or_none(value)
        .ok_or_else(|| ExrError::Format(format!("attribute value {value} is not valid")))?;
    Ok((key, AttributeValue::Text(text)))
}

fn layer_attributes(image: &SpectralImage) -> Result<LayerAttributes, ExrError> {
    let widths: Vec<String> = image
        .bins
        .iter()
        .map(|b| format_nm(b.width.value() * 1e9))
        .collect();
    let pairs = [
        ("spectralLayoutVersion", LAYOUT_VERSION.to_string()),
        ("emissiveUnits", EMISSIVE_UNITS.to_string()),
        (VALUE_UNIT_ATTRIBUTE, VALUE_UNIT.to_string()),
        ("developStage", "none".to_string()),
        ("spectralBinWidthsNm", widths.join(";")),
        ("sceneName", image.metadata.scene_name.clone()),
        ("seed", image.metadata.seed.to_string()),
        ("parameterHash", image.metadata.parameter_hash.clone()),
    ];
    let mut attributes = LayerAttributes::default();
    for (name, value) in pairs {
        let (key, attribute) = text_attribute(name, &value)?;
        attributes.other.insert(key, attribute);
    }
    Ok(attributes)
}

/// Reads a spectral OpenEXR file.
///
/// # Errors
/// I/O errors, and [`ExrError::Format`] for files that are not in the layout (missing
/// attributes, a layout version other than `1.0`, non-spectral channels, or channels
/// that are not 32-bit float). Values are checked with [`SpectralImage::new`].
///
/// Terms: PH-28-004
pub fn read_spectral_exr(path: impl AsRef<Path>) -> Result<SpectralImage, ExrError> {
    read_spectral_exr_bytes(&std::fs::read(path)?)
}

/// Reads a spectral OpenEXR file from memory. See [`read_spectral_exr`].
///
/// Terms: PH-28-004
pub fn read_spectral_exr_bytes(bytes: &[u8]) -> Result<SpectralImage, ExrError> {
    let image = exr::image::read::read()
        .no_deep_data()
        .largest_resolution_level()
        .all_channels()
        .first_valid_layer()
        .all_attributes()
        .from_buffered(Cursor::new(bytes))?;
    let layer = image.layer_data;
    let attributes = &layer.attributes.other;

    let version = read_text(attributes, "spectralLayoutVersion")?;
    if version != LAYOUT_VERSION {
        return Err(ExrError::Format(format!(
            "spectralLayoutVersion {version} is not {LAYOUT_VERSION}"
        )));
    }
    let seed: u64 = read_text(attributes, "seed")?
        .parse()
        .map_err(|_| ExrError::Format("seed is not an unsigned integer".to_string()))?;
    let metadata = SpectralMetadata {
        scene_name: read_text(attributes, "sceneName")?,
        seed,
        parameter_hash: read_text(attributes, "parameterHash")?,
    };
    let widths_nm: Vec<f64> = read_text(attributes, "spectralBinWidthsNm")?
        .split(';')
        .map(|s| parse_number_nm(s).ok_or_else(|| ExrError::Format(format!("bad width {s}"))))
        .collect::<Result<_, _>>()?;

    // Collect the spectral channels and sort them by wavelength. The file stores channels
    // in name order, which is not numeric order (for example "S0.1000nm" < "S0.360nm").
    let mut spectral: Vec<(f64, Vec<f32>)> = Vec::new();
    for channel in &layer.channel_data.list {
        let name = channel.name.to_string();
        let nm = parse_channel_nm(&name)
            .ok_or_else(|| ExrError::Format(format!("channel {name} is not spectral")))?;
        let FlatSamples::F32(data) = channel.sample_data.clone() else {
            return Err(ExrError::Format(format!(
                "channel {name} is not 32-bit float"
            )));
        };
        spectral.push((nm, data));
    }
    spectral.sort_by(|a, b| a.0.total_cmp(&b.0));
    if spectral.len() != widths_nm.len() {
        return Err(ExrError::Format(format!(
            "{} spectral channels but {} bin widths",
            spectral.len(),
            widths_nm.len()
        )));
    }

    let pixels = layer.size.width() * layer.size.height();
    let bins: Vec<SpectralBin> = spectral
        .iter()
        .zip(&widths_nm)
        .map(|((nm, _), width)| SpectralBin {
            center: Length::new(nm * 1e-9),
            width: Length::new(width * 1e-9),
        })
        .collect();
    let mut values = Vec::with_capacity(pixels * spectral.len());
    for (_, data) in &spectral {
        for &file in data {
            let si = from_file_value(file).ok_or(ExrError::Overflow {
                index: values.len(),
            })?;
            values.push(SpectralRadiance::new(si));
        }
    }
    SpectralImage::new(
        layer.size.width(),
        layer.size.height(),
        bins,
        values,
        metadata,
    )
}

fn read_text(
    attributes: &std::collections::HashMap<Text, AttributeValue>,
    name: &str,
) -> Result<String, ExrError> {
    let key = Text::new_or_none(name)
        .ok_or_else(|| ExrError::Format(format!("attribute name {name} is not valid")))?;
    match attributes.get(&key) {
        Some(AttributeValue::Text(text)) => Ok(text.to_string()),
        Some(_) => Err(ExrError::Format(format!("attribute {name} is not text"))),
        None => Err(ExrError::Format(format!("attribute {name} is missing"))),
    }
}

fn parse_number_nm(s: &str) -> Option<f64> {
    if s.is_empty()
        || s.matches(',').count() > 1
        || !s.chars().all(|c| c.is_ascii_digit() || c == ',')
    {
        return None;
    }
    s.replace(',', ".").parse().ok()
}

/// Sorts the attribute records of the single-part header in place, by name.
///
/// The `exr` crate writes custom attributes from a `HashMap`, so two or more custom
/// attributes can come out in a different order on every run. Permuting the attribute
/// records keeps the header length unchanged, so the chunk offset table that follows
/// the header stays valid. The EXR format does not fix the order of attributes.
fn normalize_header_attribute_order(bytes: &mut [u8]) -> Result<(), ExrError> {
    const MAGIC: [u8; 4] = [0x76, 0x2f, 0x31, 0x01];
    const HEADER_START: usize = 8;
    if bytes.len() < HEADER_START || bytes[..4] != MAGIC {
        return Err(ExrError::Format(
            "output is not an OpenEXR file".to_string(),
        ));
    }
    let nul_from = |bytes: &[u8], from: usize| -> Result<usize, ExrError> {
        bytes
            .get(from..)
            .and_then(|tail| tail.iter().position(|&b| b == 0))
            .map(|offset| from + offset)
            .ok_or_else(|| ExrError::Format("unterminated header string".to_string()))
    };

    // (name, start, end) of each attribute record.
    let mut records: Vec<(Vec<u8>, usize, usize)> = Vec::new();
    let mut pos = HEADER_START;
    loop {
        let name_end = nul_from(bytes, pos)?;
        if name_end == pos {
            break; // the empty name ends the header
        }
        let name = bytes[pos..name_end].to_vec();
        let type_end = nul_from(bytes, name_end + 1)?;
        let size_at = type_end + 1;
        let size_bytes: [u8; 4] = bytes
            .get(size_at..size_at + 4)
            .and_then(|s| s.try_into().ok())
            .ok_or_else(|| ExrError::Format("truncated attribute size".to_string()))?;
        let size = usize::try_from(i32::from_le_bytes(size_bytes))
            .map_err(|_| ExrError::Format("negative attribute size".to_string()))?;
        let end = size_at + 4 + size;
        if end > bytes.len() {
            return Err(ExrError::Format(
                "attribute runs past the end of the file".to_string(),
            ));
        }
        records.push((name, pos, end));
        pos = end;
    }
    // `pos` is the terminator byte; the attribute block is [HEADER_START, pos).
    let block_len = pos - HEADER_START;
    records.sort_by(|a, b| a.0.cmp(&b.0));
    let mut rebuilt = Vec::with_capacity(block_len);
    for (_, start, end) in &records {
        rebuilt.extend_from_slice(&bytes[*start..*end]);
    }
    debug_assert_eq!(rebuilt.len(), block_len);
    bytes[HEADER_START..pos].copy_from_slice(&rebuilt);
    Ok(())
}
