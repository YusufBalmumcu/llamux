//! Everything to do with obtaining and describing models: the curated catalog,
//! HuggingFace downloads, the GGUF metadata reader, and the registry of what is
//! installed.
//!
//! Named `model_handler` rather than `models` so it is never confused with the
//! `models/` directory beside the binary, which holds the actual GGUF files.

pub mod catalog;
pub mod download;
pub mod gguf;
pub mod registry;

pub use registry::{ModelEntry, Registry};
