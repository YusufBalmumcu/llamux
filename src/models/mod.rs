//! Model catalog, downloads, GGUF metadata and the installed-model registry.

pub mod catalog;
pub mod download;
pub mod gguf;
pub mod registry;

pub use registry::{ModelEntry, Registry};
