//! Ordered scanning primitives and block-index-driven key-range partitioning.

mod partition;

pub use partition::{KeyBound, KeyRange, SplitAlignment, plan_key_ranges};
