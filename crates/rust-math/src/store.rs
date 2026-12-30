//! Read-only element storage that is either owned or shared with another owner, such as a
//! memory-mapped weight file (`rust-llm`'s `mmap` module): [`Store`].
//!
//! ```
//! use std::sync::Arc;
//! use rust_math::store::{Region, Store};
//!
//! struct Fixed(Vec<f32>);
//! impl Region<f32> for Fixed {
//!     fn slice(&self) -> &[f32] {
//!         &self.0
//!     }
//! }
//!
//! let owned: Store<f32> = vec![1.0, 2.0].into();
//! let shared = Store::shared(Arc::new(Fixed(vec![1.0, 2.0])));
//! assert_eq!(owned, shared);
//! assert_eq!(shared.len(), 2);
//! ```

use std::fmt;
use std::ops::Deref;
use std::sync::Arc;

/// Memory that hands out the same slice of `T` for as long as it lives.
///
/// Implementations must return the same contents on every call (a [`Store`] validates its
/// contents once, when it is built, and relies on them afterwards).
pub trait Region<T>: Send + Sync {
    /// The elements.
    fn slice(&self) -> &[T];
}

/// Elements in a `Vec` of their own or in a shared [`Region`]; reads go through
/// [`Deref`] to `[T]`. Cloning a shared store clones only the `Arc`.
pub enum Store<T: 'static> {
    /// Owned elements.
    Owned(Vec<T>),
    /// Elements another owner holds.
    Shared(Arc<dyn Region<T>>),
}

impl<T: 'static> Store<T> {
    /// A store over `region`.
    pub fn shared(region: Arc<dyn Region<T>>) -> Self {
        Self::Shared(region)
    }

    /// Whether the elements are shared (not owned).
    pub fn is_shared(&self) -> bool {
        matches!(self, Self::Shared(_))
    }
}

impl<T: 'static> Deref for Store<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        match self {
            Self::Owned(v) => v,
            Self::Shared(r) => r.slice(),
        }
    }
}

impl<T: 'static> From<Vec<T>> for Store<T> {
    fn from(v: Vec<T>) -> Self {
        Self::Owned(v)
    }
}

impl<T: Clone + 'static> Clone for Store<T> {
    fn clone(&self) -> Self {
        match self {
            Self::Owned(v) => Self::Owned(v.clone()),
            Self::Shared(r) => Self::Shared(Arc::clone(r)),
        }
    }
}

impl<T: PartialEq + 'static> PartialEq for Store<T> {
    fn eq(&self, other: &Self) -> bool {
        **self == **other
    }
}

impl<T: fmt::Debug + 'static> fmt::Debug for Store<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        (**self).fmt(f)
    }
}
