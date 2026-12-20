# Mnimi research paper

Mnimi is an independent lossless WAV archival codec that restores every byte of each accepted prepared input WAV. The [main paper](mnimi-paper.tex) covers its design and evaluation in ten pages including references. The [89-page supplement](mnimi-supplement.tex) preserves the original draft and its trial history. The [two-page brief](mnimi-brief.tex) is independent.

Mnimi-Base tested transfer to new recordings. The subsequent designs reused the twelve meetings for tuning. Mnimi-Pooled stored 23,040,528 WAV bytes in 7,652,136 bytes (33.21% of source, 66.79% reduction, 5.314 bits per sample). Neural fusion remains a retrospective estimate.

Mashiron Labs Technical Reports v1 uses the adjacent `mashiron-paper.sty` with a 10 pt A4 article. The report identifier is ML-TR-2026-03. Use Mashiron Labs as organizational creator and CC BY 4.0 for this report. The report date is 2026-12-20. Record the actual first public date at deposit. This revision does not establish a Zenodo publication date or DOI. The two companion PDFs remain at 15 December. Build only the main paper from the repository root in PowerShell. Use Tectonic on PATH. Review the temporary log and all ten pages before copying the PDF into `output/pdf`.

```powershell
$env:FONTCONFIG_FILE = (Resolve-Path output/pdf/fonts.conf).Path
$out = New-Item -ItemType Directory -Force "$env:TEMP/mnimi-paper"
& tectonic --keep-logs --outdir $out.FullName research/paper/mnimi-paper.tex
```

## Audit the main paper

| Paper name | Repository builds | Design |
| --- | --- | --- |
| Mnimi-Base | v56 | Frozen multi-predictor search with Rice coding among its options |
| Mnimi-Learned | v67–v70 | Forecast mixture, causal learned error probabilities, packed parameters, then initial and refitted selections |
| Mnimi-Pooled | v118 | Pooled forecast disagreement with a per-file choice of 256 or 1,024 lags |

The public evidence baseline is [535d799](https://github.com/Yuuzulight/Mnimi/tree/535d7994f43342000d6ddb5b9a17061d39d067a9). The [JSON summaries](https://github.com/Yuuzulight/Mnimi/tree/535d7994f43342000d6ddb5b9a17061d39d067a9/benchmarks/results) support arithmetic checks of the static tables and plot. The release does not supply the original archives, intermediate fits, full search runners such as `benchmarks/meeting_v118.py`, or neural traces needed to repeat the experiments. The supplement commands below depend on local artifacts. In particular, `public-combined-entropy.json` is local only (5,669,049 B versus 5,672,737 B on the earlier development set). The separate three-byte music retune is recorded publicly in `public-fresh-v56.json`.

Pages 3–7 explain the architecture. Consult the [pinned Rust source](https://github.com/Yuuzulight/Mnimi/tree/535d7994f43342000d6ddb5b9a17061d39d067a9/src) for forecast ordering, integer CDFs, pre-update state and framing. General framing retains non-audio bytes verbatim, including potentially identifying metadata. The compact path in `compact_pcm.rs` reconstructs the canonical mono PCM16 header. Slicing can discard original metadata before coding. SHA-256 checks integrity against a digest and cannot authenticate origin.

The brief calls v67–70 expanded predictors, learned error probabilities, packed parameters and higher precision and refitting (Mnimi-Learned). Figure 1 splits v70 into initial and refitted selections. Its v73, v74, v76, v80 and v103 correspond to probability feedback, multiple prediction histories, waveform matching, samplewise lattice prediction and three error scales. It adds v110 jump modeling before v118 pooled forecast histories (Mnimi-Pooled). The cumulative changes include other design and fitting decisions.

Under `benchmarks/results/` at that revision, join by fixture and WAV SHA-256 where available. Sum complete archives, with bytes saved defined as Sac High minus Mnimi. Check whole-file flags before ranking.

| Location | Evidence |
| --- | --- |
| Tables 1 and 4 | `public-fresh-v56.json` totals, strict_clip_wins and runs[].rows for the three frozen presets, excluding retune. For Table 1 use the refitted total below and `meeting-v118.json`. Match all 12 WAV hashes, sum fixture bytes and divide eight times each archive total by 11,520,000 samples (12 × 60 × 16,000 mono). |
| Table 2 | `public-rice-pilot.json` fixture and codec pairs, saved_percent and both match flags. The runner only tests PCM separately on file mismatch. |
| Table 3 | `public-heldout-ranking.json` fixtures, rows and encoders (builds and executable SHA-256). Sum by preset, select one per family on all files, then subtotal meetings. |
| Figure 1 | Start with Table 4. Use `public-meeting-predictor-search.json` mixture, distribution and packed totals in order. For the initial and refitted Mnimi-Learned selections use `public-meeting-individual.json` final.totals.archive_bytes and `public-meeting-long96.json` totals.selected. Exclude bundling. Then use `meeting-v73.json`, `meeting-v74.json`, `meeting-v76.json`, `meeting-v80.json`, `meeting-v103.json`, `meeting-v110.json`, `meeting-v118.json`. Divide totals by one million. |
| Page 7 | [Pooled decoder](../../src/meeting_pooled.rs) read, predict, features, observe and update. Neural evidence is listed below. |
| Tables 5 and 6 | `meeting-v118.json` rows for `sac`, `v118`, `exact`, `decode_seconds`, `candidates` and `fit_method`. `pooled` denotes 256 and `span1024` denotes 1,024. The pair_mode field does not distinguish these. Compare the [subtraction model](../../src/meeting_subtract.rs) in `meeting-v117.json` and `accounting-v117.json` with `accounting-v118.json` for stream and extension costs. Table 6 indexes the records. Subtract 7,652,136 from 7,652,613 for the 477 B step. Sum `candidates.pooled` (7,652,154 B) and subtract the selected total for the 18 B span gain. |

Median decode under concurrent load was 1,728.8 seconds for 60 seconds of audio (28.8×). Encoding and search time are omitted. After the legacy Burg rounding retry was added at `7f2ff7a`, the [push](https://github.com/Yuuzulight/Mnimi/actions/runs/50514723931) and [PR](https://github.com/Yuuzulight/Mnimi/actions/runs/50514730410) runs passed 8/8 jobs on attempt one. The same four jobs ran twice. This gives limited portability evidence, without guaranteeing recovery on arbitrary builds.

The held-out encoder inventory records FLAC 1.5.0, WavPack 5.9.0, HALAC 1.9.9 AVX2 format 5, SRLA Version.18 AVX2, Monkey's Audio 13.60, TAK 2.3.3 32-bit, Shorten 3.6.1, FFmpeg 8.1.2 Gyan full, Augur 0.1.0 (5956b877), Sac 0.7.18 AVX2 and a Mnimi v16 working build. The supplement's SRLA v0.0.14 is a release label. The pilot JSON does not independently identify executable versions.

### Recalculate the paired comparison

Run this Python snippet from a checkout containing the pinned commit. It reads the Git objects directly so working-tree changes cannot alter the totals.

```python
import json
import statistics
import subprocess

def public(name):
    path = f"535d7994f43342000d6ddb5b9a17061d39d067a9:benchmarks/results/{name}.json"
    return json.loads(subprocess.check_output(["git", "show", path]))

rows = public("meeting-v118")["rows"]
wavs = {f["fixture"]: f for f in public("public-fresh-v56")["fixtures"]
        if f["category"] == "meetings"}
assert len(rows) == len(wavs) == 12
assert {r["fixture"] for r in rows} == set(wavs)
for r in rows:
    assert r["exact"] and r["wav_sha256"] == wavs[r["fixture"]]["wav_sha256"]
    assert r["v118"] == min(r["candidates"].values())
total = sum(r["v118"] for r in rows)
print(total, sum(f["bytes"] for f in wavs.values()))
print([sum(r[k] for r in rows) - total for k in ("sac", "v117")])
print(sum(r["candidates"]["pooled"] for r in rows) - total)
print(statistics.median(r["decode_seconds"] for r in rows))
```

### Neural estimates

Stages 6 and 7 are retrospective unnormalized log scores. Both floor neural masses at 1e-9, fit alpha on scored data and omit model costs. The forecast revision remains unresolved.

In the local `fresh-v56-20261213` snapshot, inspect `prior-exp/run_stage6.py`, `stage6_summary.json` and `stage6_fold_{es,is,ts}.json`. Fine-tuning rotates eight training files and four evaluation files by site after LibriSpeech pretraining. These folds cannot remove earlier codec selection on the same twelve. Sum standalone and fusion fields and subtract fusion from Mnimi-Pooled (the recorded `gain_vs_v118` has the opposite sign).

The sibling `wave-probe/*.wav.npz` files contain pcm and pred only. All twelve PCM arrays match the corresponding WAV data and the WAV digests match `meeting-v118.json`. [The cache writer](../../benchmarks/cache_meeting_wave.py) reads `meeting-v67` and asserts `v67-mixture`. The Stage 6 label `v86` is unsupported and the arrays cannot prove the writer or forecast revision. The separate .r118 files contain four little-endian uint32 values per sample. Infer overhead by subtracting the interval score from archive bytes. Floor interval probabilities at 1e-12 and neural masses at 1e-9 without renormalizing. Use 1,000 B per standalone file or inferred overhead plus 2 B for fusion, rounding totals per file. Shared models are uncharged.

In the same prior-exp directory compare `run_stage7_ceiling.py` and `stage7_ceiling.json`. Probe 1 trains on ES and TS and scores only IS1005a and IS1007a. Both whole-file studies fit alpha retrospectively in steps of 0.01 from zero to 0.80 (Stage 6) or 0.50 (Probe 1). Probe 2 trains separately on each first half, adapts online and selects alpha up to 0.80 on the scored second half. Multiply the difference in bits per sample by 480,000/8 before rounding to obtain 54 and 55 B. Double the unrounded results for 108.99 and 109.03 B per minute. This oracle excludes overhead and model transmission. Neither study provides neural archives, verified restores or entropy bounds.

## Attribution and distribution

The recorded SHA-256 for the [AMI ES2002a headset mix](https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/ES2002a/audio/ES2002a.Mix-Headset.wav) is `9c76866990fcc8b84006dc32d273ad99df439090b748ebe72103bb78c3216ee7`. Credit the AMI Consortium, AMI Meeting Corpus ([corpus license](https://groups.inf.ed.ac.uk/ami/corpus/license.shtml), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Try the [HeadsetAudio mirror](https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/HeadsetAudio/ES2002a.Mix-Headset.wav) as a fallback. If both links fail, select the matching mixed-headset recording in the [official signal chooser](https://groups.inf.ed.ac.uk/ami/download/) and check its source digest before excerpting. The transfer test extracts seconds 120-180 into canonical WAVs.

Credit V. Panayotov, G. Chen, D. Povey and S. Khudanpur, [LibriSpeech, OpenSLR 12](https://www.openslr.org/12/), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The pilot converted the tutorial utterance to signed 16-bit PCM. The prepared LibriSpeech fixture and its separate source WAV are described in the [original Windows benchmark](../../benchmarks/results/v0.1.0-windows.md). Its prepared WAV SHA-256 is `d8bc55e5ca766dcc152e0bcb89d22bb380d6f1f7321c2654aca7f050f5d66a69`.

Retain attribution, license links and modification notices with any shared excerpts. Exclude EBU SQAM audio and recoverable archives from redistribution pending rights review. The measured totals include SQAM. Mirror availability alone establishes no redistribution rights.

[codec-inventory.csv](codec-inventory.csv) tracks tested families and implementation gaps. A published comparison should state its inventory cutoff and report every included implementation and preset. Keep unsupported inputs and unavailable executables in the coverage report.

The [held-out public report](../../benchmarks/results/public-heldout-ranking.json)
contains the excerpt manifest and every measured preset. From the repository root,
regenerate the table with
`python research/paper/build_heldout.py benchmarks/results/public-heldout-ranking.json research/paper/public-heldout-results.tex`.

Regenerate the [channel refinement follow-up](../../benchmarks/results/public-channel-followup.json)
table with
`python research/paper/build_channels.py benchmarks/results/public-channel-followup.json research/paper/public-channel-results.tex`.

Generate the regression comparison with
`python research/paper/build_regression.py benchmarks/results/public-regression-followup.json research/paper/public-regression-results.tex`.

Generate the music comparison with
`python research/paper/build_music.py benchmarks/results/public-music-followup.json research/paper/public-music-results.tex`.

Generate the Sac crossover and repack section with
`python research/paper/build_sac_probe.py benchmarks/results/public-sac-residual-probe.json research/paper/public-sac-probe-results.tex`.

Generate the adaptive prediction and sparse mapping table with
`python research/paper/build_adaptive_map.py benchmarks/results/public-adaptive-map-followup.json benchmarks/results/public-sac-residual-probe.json benchmarks/results/public-heldout-ranking.json research/paper/public-adaptive-map-results.tex`.

Generate the two-stage stereo prediction table with
`python research/paper/build_two_stage.py benchmarks/results/public-two-stage-followup.json benchmarks/results/public-adaptive-map-followup.json benchmarks/results/public-heldout-ranking.json research/paper/public-two-stage-results.tex`.

Generate the context mixer table with
`python research/paper/build_context_mixer.py benchmarks/results/public-context-mixer-followup.json benchmarks/results/public-two-stage-followup.json benchmarks/results/public-heldout-ranking.json research/paper/public-context-mixer-results.tex`.

Generate the boundary and predictor search table with
`python research/paper/build_mixed_boundaries.py benchmarks/results/public-mixed-boundaries-followup.json benchmarks/results/public-context-mixer-followup.json benchmarks/results/public-heldout-ranking.json research/paper/public-mixed-boundaries-results.tex`.

Generate the joint sparse prediction table with
`python research/paper/build_joint_sparse.py benchmarks/results/public-joint-sparse-followup.json benchmarks/results/public-mixed-boundaries-followup.json benchmarks/results/public-heldout-ranking.json research/paper/public-joint-sparse-results.tex`.

Generate the three-codec residual comparison and adaptive predictor benchmark with
`python research/paper/build_adaptive_joint.py benchmarks/results/public-v24-residual-crossover.json benchmarks/results/public-adaptive-joint-followup.json benchmarks/results/public-joint-sparse-followup.json benchmarks/results/public-heldout-ranking.json research/paper/public-adaptive-joint-results.tex`.

Generate the directional and longer-history comparison with
`python research/paper/build_directional_joint.py benchmarks/results/public-directional-joint-followup.json benchmarks/results/public-adaptive-joint-followup.json benchmarks/results/public-heldout-ranking.json research/paper/public-directional-joint-results.tex`.

Generate the stereo-lift and multi-codec portfolio table with
`python research/paper/build_portfolio.py benchmarks/results/public-lifted-joint-followup.json benchmarks/results/public-portfolio-followup.json benchmarks/results/public-directional-joint-followup.json benchmarks/results/public-heldout-ranking.json research/paper/public-portfolio-results.tex`.

Generate the sample-level predictor table with
`python research/paper/build_blend_joint.py benchmarks/results/public-blend-joint-followup.json benchmarks/results/public-lifted-joint-followup.json benchmarks/results/public-heldout-ranking.json research/paper/public-blend-joint-results.tex`.

Generate the local refits, temporal prediction, and residual replay tables with
`python research/paper/build_refit_joint.py benchmarks/results/public-refit-joint-followup.json benchmarks/results/public-blend-joint-followup.json benchmarks/results/public-heldout-ranking.json research/paper/public-refit-joint-results.tex`.

Generate the wider integer waveform comparison from a complete `wide-causal-refit` run with
`python research/paper/build_wide_causal_refit.py TRIAL_JSON benchmarks/results/public-causal-refit.json benchmarks/results/public-heldout-ranking.json benchmarks/results/public-wide-causal-refit.json research/paper/public-wide-causal-refit-results.tex`.

The same generator accepts the raw wide causal refit trial with `public-wide-causal-refit.json`
as its baseline. Use `public-dense-causal-refit.json` and
`public-dense-causal-refit-results.tex` as the result and table. Pass
`--screen` once per diagnostic JSON to preserve its checked rows.

Render the speech crossover table with
`python research/paper/build_speech_crossover.py RAW_CROSSOVER_JSON benchmarks/results/public-dense-causal-refit.json benchmarks/results/public-speech-crossover.json research/paper/public-speech-crossover-results.tex`.

Render the combined native comparison with
`python research/paper/build_combined_entropy.py COMBINED_JSON benchmarks/results/public-extended-causal-entropy.json benchmarks/results/public-heldout-ranking.json benchmarks/results/public-combined-entropy.json research/paper/public-combined-entropy-results.tex`.
Pass one `--branch RAW_JSON` for each native branch in the same order used to build
the combined archives.

Render the 24-fixture transfer test with
`python research/paper/build_fresh_v56.py MNIMI_JSON SAC_JSON AUGUR_JSON benchmarks/results/public-combined-entropy.json benchmarks/results/public-fresh-v56.json research/paper/public-fresh-v56-results.tex`.
The three inputs are the `complete.json` files from the [fresh benchmark](../../benchmarks/README.md#fresh-music-and-meetings).
Add `--retune RETUNE_JSON` to include the exploratory entropy pass and
`--audit-artifacts FIXTURES` to cross-check the retained archives and source WAVs.
