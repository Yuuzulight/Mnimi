# Mnimi

[Browser Studio](https://mashironlabs.com/mnimi/) · [WebAssembly](WASM.md) · [Zenodo DOI 10.5281/zenodo.25441819](https://doi.org/10.5281/zenodo.25441819) · [Mashiron-1.0](LICENSE)

Mnimi is a local, speech-oriented lossless audio codec written in Rust. It archives integer PCM WAV as `.mnimi` and restores the complete original file byte for byte, including unknown RIFF chunks, padding, and trailing bytes.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/mnimi-architecture-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/mnimi-architecture-light.svg">
  <img src="docs/assets/mnimi-architecture-light.svg" width="760" alt="Mnimi predicts PCM samples and entropy-codes residuals into a .mnimi archive. Restore verifies the whole file with SHA-256. Browser Studio uses the zero-import Rust WebAssembly codec.">
</picture>

## Build and run

```sh
cargo build --release --locked
cargo run --release --locked -- compress recording.wav
cargo run --release --locked -- verify recording.mnimi
cargo run --release --locked -- inspect recording.mnimi
cargo run --release --locked -- decompress recording.mnimi -o restored.wav
```

The release executable is `target/release/mnimi` or `target/release/mnimi.exe`. Compress finalized recordings. Encoding verifies the staged archive before publishing it. Restore checks the original length and whole-file SHA-256 before publishing the output. Mnimi requires a new output path and keeps the source. Abrupt process termination can leave a hidden-style `.mnimi-*.tmp` staging file.

## Input support

- Little-endian RIFF/WAVE integer PCM with 8, 16, 24, or 32 bits per sample and 1–32 interleaved channels, including PCM WAVE_FORMAT_EXTENSIBLE.
- Float WAV, RF64, already-compressed audio and other formats require explicit verbatim storage with `compress --store`. This mode adds archive overhead. To retain the original extension, supply an explicit output when restoring a verbatim archive.
- The codec uses fixed-size frame blocks, integer predictors, Rice-coded residuals, and raw blocks when coding would expand the block. Compression and verification stream over the file with bounded buffers. Highly unpredictable input can still grow because of archive framing.

Use `compress --adaptive` to try shorter blocks where they save bytes. The archive format and decoder are unchanged.

The optional [Google Drive archive workflow](docs/drive-archive.md) batch-compresses finalized WAV recordings, verifies uploads, and restores files by archive ID. The Rust codec and its CLI run offline.

See the [format specification](docs/specification/v1.md), [architecture notes](docs/architecture.md), [codec research](docs/research/meeting-codec-comparison.md), and [benchmark instructions](benchmarks/README.md).

## License

Mnimi is available under the [Mashiron License, Version 1.0](LICENSE) (`Mashiron-1.0`). Commercial use is permitted subject to the license terms. Keep the license and [NOTICE](NOTICE) with redistributed copies and prominently identify modified files. Third-party AI training requires prior express written permission from Mashiron Labs.
