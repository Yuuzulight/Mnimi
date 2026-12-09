# Benchmarks

With Python 3.11+, a release build, and FFmpeg installed:

```sh
cargo build --release --locked
python benchmarks/run.py --output benchmarks/results/local/baseline.json
```

The script generates a 60-second periodic voiced signal, a one-hour repetition of the same signal, and 30 seconds of repeated white noise. They check predictable, long, and incompressible data. They are synthetic. Repeat `--wav path/to/file.wav` for additional local inputs. Keep private recordings and result JSON outside tracked folders. Use `--mnimi-only` to skip FFmpeg.

Mnimi rows verify the complete original SHA-256. The FFmpeg FLAC and WavPack rows verify decoded PCM using hashes of interleaved signed 32-bit samples. Their sizes exclude any data needed to reconstruct the original WAV container exactly. The measurements include process startup and disk I/O. Mnimi compression includes a verification decode and disk sync. The FFmpeg encode times exclude the separate comparison decode. Windows peak working sets are sampled per process and include runtime overhead.

These are smoke benchmarks. Competitor CLI archival modes, public multi-speaker meetings and multilingual speech, repeated timing trials, and controlled resource measurements are follow-up work.


See the [v0.1.0 Windows smoke benchmark](results/v0.1.0-windows.md).

Run `python benchmarks/native_archive.py --output new-results.json example.wav` with `mnimi`, `flac`, `wavpack`, and `wvunpack` on PATH to compare whole-file archival. The script checks restored WAV hashes and reports fixed and adaptive Mnimi, FLAC levels 5 and 8, and WavPack default and high. Keep results from private audio outside the repository.
