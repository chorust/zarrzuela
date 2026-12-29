//! Core Zarr planning, catalog resolution, storage, codec, and scan runtime library.

#![forbid(unsafe_code)]

pub mod cache;
pub mod catalog;
pub mod codecs;
pub mod layout;
pub mod manifest;
pub mod model;
pub mod planner;
pub mod products;
pub mod runtime;
pub mod scan;
pub mod scheduler;
pub mod selection;
pub mod store;
