# Improving compression for meetings

## What existing codecs teach us

| Reference | Implication for Mnimi |
| --- | --- |
| [FLAC RFC 9639](https://www.rfc-editor.org/rfc/rfc9639.html) | Partition residuals so pauses and speech can use different Rice parameters without restarting the predictor. Measure that improvement before adding integer LPC. Include parameter and warm-up costs in the selection. |
| [WavPack encoder and manual](https://github.com/dbry/WavPack/blob/master/doc/wavpack_doc.html) | Reversible stereo decorrelation and adaptive coding make strong baselines. The recordings used for this pilot were mono, so predictor and entropy improvements matter first. Native WavPack can preserve the source wrapper and belongs in whole-file comparisons. |
| [MPEG-4 ALS encoder research](https://aes.org/publications/elibrary/elibrary-page/?id=13703) | Long-term pitch prediction is already an established technique. Test its contribution on voiced meeting audio after establishing a short-term baseline. |
| [SRLA paper and ablations](https://link.springer.com/article/10.1007/s11042-026-21867-6) | Variable frame boundaries can capture changes in local signal statistics. Segmentation and higher prediction orders cost encoder time. Compare measured byte savings with the extra time and memory. |

Mnimi now includes an optional single midpoint split. For each eligible PCM block, it compares one fixed block with two independently coded halves. It counts record headers, warm samples, and residual payloads. It emits the split only if the entire result is smaller. Both representations use version 1 records, so the original decoder can restore either.

## Native archive comparison

The [benchmark script](../../benchmarks/native_archive.py) compares native FLAC 1.5.0 with foreign RIFF metadata retention, native WavPack 5.9.0, and Mnimi's fixed and adaptive modes. It hashes each reconstructed WAV and reports a whole-file match. The [Windows result](../../benchmarks/results/native-speech-windows.json) uses the public LibriSpeech fixture described in the [previous benchmark](../../benchmarks/results/v0.1.0-windows.md).

| Mode | Archive bytes | Reduction from original WAV |
| --- | ---: | ---: |
| Mnimi fixed | 142,870 | 36.78% |
| Mnimi adaptive | 136,069 | 39.79% |
| FLAC level 5 | 136,538 | 39.58% |
| FLAC level 8 | 134,039 | 40.69% |
| WavPack default | 122,940 | 45.60% |
| WavPack high | 121,088 | 46.42% |

All six restored the same 225,998-byte WAV exactly. The adaptive mode improved on the fixed baseline and slightly beat FLAC level 5 on this fixture. The higher FLAC setting and both WavPack settings produced smaller archives. This is a single speech clip. Timings include process startup, and each encode mode uses its own verification behavior.

## Next experiment

Measure partitioned Rice with predictor state retained across partitions. Compare it with fixed blocks and the midpoint split on a held-out corpus of publicly licensed, multi-speaker meetings. Add integer LPC as a separate ablation. Report whole-file restoration, aggregate and per-file archive sizes, median encoding and decoding throughput, peak memory, and worst-case results. Only claim an advantage for workloads and resource budgets where repeated tests support it.
