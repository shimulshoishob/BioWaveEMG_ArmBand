//! Receive path between the radio/USB and the signal processing:
//!
//! * [`ingest`]: dedicated OS-thread receivers (UDP, USB serial) that hand payloads to the
//!   consumer through a lock-free single-producer/single-consumer ring (`rtrb`).
//! * [`gap_engine`]: packet sequencing and gap detection. Lost packets become explicit
//!   `Valid=0` rows (NaN samples), never invented data.

pub mod gap_engine;
pub mod ingest;

pub use gap_engine::{AssemblerStats, Payload, StreamAssembler, segments_to_payload};
pub use ingest::{Ingest, IngestConfig, Item, TransportStats};
