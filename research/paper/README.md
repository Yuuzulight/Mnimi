# Mnimi research paper

Mnimi is an independent lossless WAV archival codec that restores every byte of the source. The [main paper](mnimi-paper.tex) covers its design and evaluation in ten pages including references. The published [paper PDF](../../output/pdf/mnimi-paper.pdf) and [two-page brief](../../output/pdf/mnimi-brief.pdf) are included. The supplement is omitted.

Mnimi-Base tested transfer to new recordings. The subsequent designs reused the twelve meetings for tuning. Mnimi-Pooled stored 23,040,528 WAV bytes in 7,652,136 bytes (33.21% of source, 66.79% reduction, 5.314 bits per sample). Neural fusion remains a retrospective estimate.

The main paper is dated 19 December 2026. The brief remains at 15 December. Build only the main paper from the repository root in PowerShell. Use Tectonic on PATH. Review the temporary log and all ten pages before copying the PDF into `output/pdf`.

```powershell
$out = New-Item -ItemType Directory -Force "$env:TEMP/mnimi-paper"
& tectonic --keep-logs --outdir $out.FullName research/paper/mnimi-paper.tex
```

## Audit the main paper

| Paper name | Repository builds | Design |
| --- | --- | --- |
| Mnimi-Base | v56 | Frozen multi-predictor search with Rice coding among its options |
| Mnimi-Learned | v67–v70 | Forecast mixture, causal learned error probabilities, packed parameters, then initial and refitted selections |
| Mnimi-Pooled | v118 | Pooled forecast disagreement with a per-file choice of 256 or 1,024 lags |

The tables and plot are static. This release provides the public summaries indexed below. The runner referenced in the paper, source recordings, prior archives, fitting traces and neural records are unavailable here.

Under [benchmarks/results](../../benchmarks/results/), join by fixture and WAV SHA-256 where available. Sum complete archives, with bytes saved defined as Sac High minus Mnimi. Check whole-file flags before ranking.

| Location | Evidence |
| --- | --- |
| Tables 1 and 4 | `public-fresh-v56.json` totals, strict_clip_wins and runs[].rows for the three frozen presets, excluding retune. For Table 1 use the refitted total below and `meeting-v118.json`. Match all 12 WAV hashes, sum fixture bytes and divide eight times each archive total by 11,520,000 samples (12 × 60 × 16,000 mono). |
| Table 2 | `public-rice-pilot.json` fixture and codec pairs, saved_percent and both match flags. The runner only tests PCM separately on file mismatch. |
| Table 3 | `public-heldout-ranking.json` fixtures, rows and encoders (builds and executable SHA-256). Sum by preset, select one per family on all files, then subtotal meetings. |
| Figure 1 | Start with Table 4. Use `public-meeting-predictor-search.json` mixture, distribution and packed totals in order. For the initial and refitted Mnimi-Learned selections use `public-meeting-individual.json` final.totals.archive_bytes and `public-meeting-long96.json` totals.selected. Exclude bundling. Then use `meeting-v73.json`, `meeting-v74.json`, `meeting-v76.json`, `meeting-v80.json`, `meeting-v103.json`, `meeting-v110.json`, `meeting-v118.json`. Divide totals by one million. |
| Page 7 | [Pooled decoder](../../src/meeting_pooled.rs) read, predict, features, observe and update. Neural estimates are discussed below. |
| Tables 5 and 6 | `meeting-v118.json` rows for `sac`, `v118`, `exact`, `decode_seconds`, `candidates` and `fit_method`. `pooled` denotes 256 and `span1024` denotes 1,024. The pair_mode field does not distinguish these. Compare the [subtraction model](../../src/meeting_subtract.rs) in `meeting-v117.json` and `accounting-v117.json` with `accounting-v118.json` for stream and extension costs. Table 6 indexes the records. |

### Neural estimates

The neural estimates rely on local records. Predictor provenance remains unresolved. The estimates exclude shared model transmission and do not establish archive sizes or verified restores.

## Attribution and distribution

The recorded SHA-256 for the [AMI ES2002a headset mix](https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/ES2002a/audio/ES2002a.Mix-Headset.wav) is `9c76866990fcc8b84006dc32d273ad99df439090b748ebe72103bb78c3216ee7`. Credit the AMI Consortium, AMI Meeting Corpus ([corpus license](https://groups.inf.ed.ac.uk/ami/corpus/license.shtml), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Try the [HeadsetAudio mirror](https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/HeadsetAudio/ES2002a.Mix-Headset.wav) as a fallback. If both links fail, select the matching mixed-headset recording in the [official signal chooser](https://groups.inf.ed.ac.uk/ami/download/) and check its source digest before excerpting. The transfer test extracts seconds 120-180 into canonical WAVs.

Credit V. Panayotov, G. Chen, D. Povey and S. Khudanpur, [LibriSpeech, OpenSLR 12](https://www.openslr.org/12/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The pilot converted the tutorial utterance to signed 16-bit PCM. The prepared LibriSpeech fixture and its separate source WAV are described in the [original Windows benchmark](../../benchmarks/results/v0.1.0-windows.md). Its prepared WAV SHA-256 is `d8bc55e5ca766dcc152e0bcb89d22bb380d6f1f7321c2654aca7f050f5d66a69`.

Retain attribution, license links and modification notices with any shared excerpts. Exclude EBU SQAM audio and recoverable archives from redistribution pending rights review. The measured totals include SQAM. Mirror availability alone establishes no redistribution rights.
