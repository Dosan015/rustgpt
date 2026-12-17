//! Loading text corpora and turning token streams into training batches.

mod batch;
pub mod csv;
pub mod json;
mod loader;

pub use batch::{Batch, TokenDataset, IGNORE};
pub use loader::{load_corpus, load_csv, load_documents, load_jsonl, load_txt, parse_csv, parse_jsonl};
