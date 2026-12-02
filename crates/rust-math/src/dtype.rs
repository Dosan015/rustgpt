//! Runtime description of element types.

use std::fmt;

/// Element type tag. Lets code inspect a container's element type at runtime
/// (e.g. when saving weights to disk).
///
/// `BF16` and `FP16` will be added later.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// 32-bit IEEE-754 float.
    F32,
    /// 64-bit IEEE-754 float.
    F64,
    /// 32-bit signed integer.
    I32,
    /// 64-bit signed integer.
    I64,
    /// 8-bit unsigned integer.
    U8,
    /// Boolean (stored as one byte).
    Bool,
}

impl DType {
    /// Every variant, in declaration order.
    pub const ALL: [DType; 6] = [Self::F32, Self::F64, Self::I32, Self::I64, Self::U8, Self::Bool];

    /// Returns the size of one element in bytes.
    pub fn size_in_bytes(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F64 | Self::I64 => 8,
            Self::U8 | Self::Bool => 1,
        }
    }

    /// Returns `true` for floating-point types.
    pub fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }

    /// Returns `true` for integer types (signed or unsigned).
    pub fn is_integer(self) -> bool {
        matches!(self, Self::I32 | Self::I64 | Self::U8)
    }

    /// Returns `true` for types that can represent negative numbers.
    pub fn is_signed(self) -> bool {
        matches!(self, Self::F32 | Self::F64 | Self::I32 | Self::I64)
    }

    /// Returns the Rust-style name of the type, e.g. `"f32"`.
    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::U8 => "u8",
            Self::Bool => "bool",
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}
