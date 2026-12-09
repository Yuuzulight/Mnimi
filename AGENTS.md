# Mnimi development

- Preserve byte-exact restore for every supported source, including bytes outside the PCM data.
- Treat archive input as untrusted. Validate lengths before allocating or decoding. Keep memory independent of recording length.
- Implement codec algorithms in safe Rust. Use third-party codecs for comparison.
- Keep the CLI and codec offline. Put any future cloud archive integration outside the codec.
- Keep workplace recordings and private benchmark results outside tracked files.
- Update the format specification and tests together for changes that affect decoding. Preserve the version 1 fixture.
- Run `cargo fmt --all -- --check`, `cargo clippy --locked --all-targets -- -D warnings`, and `cargo test --locked`.
