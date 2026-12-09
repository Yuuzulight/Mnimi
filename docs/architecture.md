# v0.1 architecture

The initial project uses one Cargo package with a library and CLI. The WAV parser locates the PCM data without loading the source into memory. It walks the top-level RIFF chunk headers and accepts one `fmt ` and one `data` chunk in either order. The encoder then reads the source in order. It writes all bytes outside PCM data as raw blocks, including padding and bytes after the declared RIFF boundary. Inside PCM data, the encoder compares fixed integer predictors of orders 0–4 and a small set of Rice parameters. It counts payload bytes including predictor settings and warm-up data, and selects raw storage if that record would be smaller or tied.

The decoder validates format limits before processing any record. Its working buffers are bounded by the 64 KiB block size and the corresponding sample scratch space. The CLI creates a temporary file next to the destination and uses no-clobber publication after verification. Library callers should use the same staging pattern because the decoder emits provisional bytes before reaching the whole-file hash.

The version 1 baseline uses one thread, whole-file integrity, and sequential restore. The archive identifies the original by size and SHA-256. It leaves the original filename and filesystem timestamps to the caller. Future features include RF64 audio coding, adaptive partitioning, profiles, batch jobs, seeking, per-block recovery and a desktop interface.

The optional Drive companion transfers complete, verified archives and retrieves them for local restore. Its JSON receipts, transport and credentials remain outside the codec format and Rust library. See the [archive workflow](drive-archive.md).
