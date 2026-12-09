# Initial codec research

Established techniques inform the baseline. Mnimi implements its own framing, PCM prediction and Rice bitstream. The initial question is how much room there is beyond a fixed-predictor baseline on long-form speech under a complete-file restore requirement.

| Reference | Relevance to Mnimi |
| --- | --- |
| [FLAC, RFC 9639](https://www.rfc-editor.org/rfc/rfc9639.html) | Fixed and linear predictors, partitioned Rice residuals, verbatim blocks. Include framing and foreign WAV metadata when comparing archival results. |
| [WavPack source](https://github.com/dbry/WavPack) and [wrapper reader](https://github.com/dbry/WavPack/blob/master/src/open_utils.c) | A relevant complete-file baseline. The native implementation has a RIFF wrapper path. Verify it using a fixture with nonstandard metadata and trailing bytes when adding the native CLI benchmark. |
| [Monkey's Audio SDK](https://www.monkeysaudio.com/developers.html), [OptimFROG SDK](https://losslessaudio.org/SDK.php), and [Xiph comparative report](https://www.xiph.org/flac/comparison.pdf) | Candidate high-compression baselines alongside TAK. The report gives historical timing and settings. Re-measure on the same files and host before comparing. |
| [Shorten discussion in Malvar, 2007](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/Malvar_DCC07.pdf) and [MPEG-4 ALS, TU Berlin](https://www.tu.berlin/nue/forschung/forschungsgebiete/datenkompression-und-uebertragung/mpeg-4-audio-lossless-coding-als) | Adaptive prediction and entropy coding predate this project. ALS already includes long-term pitch prediction and channel prediction. |
| [SRLA implementation](https://github.com/aikiriao/SRLA), [HALAC implementation](https://github.com/Hakan-Abbas/HALAC-High-Availability-Lossless-Audio-Compression), and [Squeeze implementation](https://github.com/senhuang42/sqz) | Current candidates for testing decoder throughput and compression. Squeeze specifically explores ANS for LPC residuals. |
| [Zstandard, RFC 8878](https://www.rfc-editor.org/rfc/rfc8878.html) and [LZMA SDK](https://www.7-zip.org/sdk.html) | Whole-file controls for compression without an audio model. |

These references are for research and separately installed benchmarks. No competitor source is linked or incorporated, and a full licence audit is pending for any future redistribution of benchmark tools or datasets. Published papers and repository claims supply hypotheses. A held-out public meeting corpus and exact round-trip tests are needed before claiming a speech advantage.

Follow-up experiments should test partitioned Rice against a shared block parameter first, then compare fixed-predictor, integer LPC, and long-term pitch predictors at equal time and memory budgets. Include mode side information and benchmark on noisy, quiet, and multilingual sources before investigating ANS or learned probability models.
