//! Writes Arrow batches as Vortex table files and scans them back as Arrow batches.
//!
//! - [`write::write_tablefile`] writes file & computes stats
//! - [`stream::scan`] plans a scan over a [`table::Snapshot`] & streams the matching rows
//! - [`scan`] the request types: [`scan::Projection`] and [`scan::Predicate`]
//! - [`value::Literal`] literal values and their type rules
//! - [`runtime::StorageRuntime`] shared worker thread pool

pub mod block_index;
pub mod compact;
pub mod error;
pub mod ingest;
pub mod ordered;
pub mod plan;
pub mod runtime;
pub mod scan;
pub mod store;
pub mod stream;
pub mod table;
pub mod value;
pub mod write;

pub(crate) mod codec;
pub(crate) mod manifest;
mod mem_filter;
mod pushdown;
pub(crate) mod reclaim;
pub(crate) mod wal;

#[cfg(test)]
mod ingest_tests;
#[cfg(test)]
mod scan_tests;
#[cfg(test)]
mod test_util;
#[cfg(test)]
mod tpch_tests;
