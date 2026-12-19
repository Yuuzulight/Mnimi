# Mnimi research paper

The [paper](../../output/pdf/mnimi-paper.pdf) and [TeX source](mnimi-paper.tex) cover the pilot through v118. The [two-page brief](../../output/pdf/mnimi-brief.pdf) is provided as a PDF only. The supplement is omitted. Sac High won the fresh meeting comparison against frozen v56. The v118 comparison reused those meetings for development.

The main paper is dated 19 December 2026. The brief remains at 15 December. Build only the main paper from the repository root in PowerShell. Review the temporary log and all ten pages before copying the PDF into `output/pdf`.

```powershell
$out = New-Item -ItemType Directory -Force "$env:TEMP/mnimi-paper"
& tectonic --keep-logs --outdir $out.FullName research/paper/mnimi-paper.tex
```

## Audit the main paper

The paper uses static tables and figures. This release includes the public result summaries indexed below. The benchmark generators referenced in the paper, neural records and supplement are unavailable here.

Under [benchmarks/results](../../benchmarks/results/), join by fixture and WAV SHA-256 where available. Sum complete archives, with bytes saved defined as Sac High minus Mnimi. Check whole-file flags before ranking.

| Location | Evidence |
| --- | --- |
| Tables 1 and 4 | `public-fresh-v56.json` totals, strict_clip_wins and runs[].rows for the three frozen presets, excluding retune. Compare meeting totals with `meeting-v118.json`. |
| Table 2 | `public-rice-pilot.json` fixture and codec pairs, saved_percent and both match flags. The runner only tests PCM separately on file mismatch. |
| Table 3 | `public-heldout-ranking.json` fixtures, rows and encoders (builds and executable SHA-256). Sum by preset, select one per family on all files, then subtotal meetings. |
| Figure 1 | Start with Table 4. Use `public-meeting-predictor-search.json` mixture, distribution and packed totals for v67-69. For initial and refitted v70 use `public-meeting-individual.json` final.totals.archive_bytes and `public-meeting-long96.json` totals.selected. Exclude bundling. Use totals in `meeting-vNN.json` for 73, 74, 76, 80, 103, 110 and 118. |
| Page 7 | [Pooled decoder](../../src/meeting_pooled.rs) read, predict, features, observe and update. Neural estimates are discussed below. |
| Tables 5 and 6 | `meeting-v118.json` rows for sac, v118, exact, decode_seconds, candidates and fit_method. Pooled denotes 256 and span1024 denotes 1,024. The pair_mode field does not distinguish these. Compare `meeting-v117.json` and `accounting-v117.json` with `accounting-v118.json` for stream and extension costs. Table 6 indexes the records. |

### Neural estimates

The neural estimates rely on local records. Their predictor provenance remains unresolved. The estimates exclude shared model transmission and do not establish archive sizes or verified restores.

## Attribution and distribution

The recorded SHA-256 for the [AMI ES2002a headset mix](https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/ES2002a/audio/ES2002a.Mix-Headset.wav) is `9c76866990fcc8b84006dc32d273ad99df439090b748ebe72103bb78c3216ee7`. Credit the AMI Consortium, AMI Meeting Corpus ([corpus license](https://groups.inf.ed.ac.uk/ami/corpus/license.shtml), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Try the [HeadsetAudio mirror](https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/HeadsetAudio/ES2002a.Mix-Headset.wav) as a fallback. If both links fail, select the matching mixed-headset recording in the [official signal chooser](https://groups.inf.ed.ac.uk/ami/download/) and check its source digest before excerpting. The transfer test extracts seconds 120-180 into canonical WAVs.

Credit V. Panayotov, G. Chen, D. Povey and S. Khudanpur, [LibriSpeech, OpenSLR 12](https://www.openslr.org/12/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The pilot converted the tutorial utterance to signed 16-bit PCM. The prepared LibriSpeech fixture and its separate source WAV are described in the [original Windows benchmark](../../benchmarks/results/v0.1.0-windows.md). Its prepared WAV SHA-256 is `d8bc55e5ca766dcc152e0bcb89d22bb380d6f1f7321c2654aca7f050f5d66a69`.

Retain attribution, license links and modification notices with any shared excerpts. Exclude EBU SQAM audio and recoverable archives from redistribution pending rights review. The measured totals include SQAM. Mirror availability alone establishes no redistribution rights.
