use mnimi::{Compression, LongTaps, LpcBlock, LpcCoding, RangeExperiment};
use std::env;
use std::ffi::OsString;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use tempfile::NamedTempFile;

const HELP: &str = "\
Mnimi 0.1.0
Usage:
  mnimi compress <input.wav> [-o <archive.mnimi>] [--adaptive | --partitioned | --lpc | --pitch | --recursive | --store]
  mnimi compress <input.wav> [-o <archive.mnimi>] --meeting-switch
  mnimi compress <input.wav> [-o <archive.mnimi>] --meeting-mixture
  mnimi compress <input.wav> [-o <archive.mnimi>] --lpc-block <frames|midpoint|midpoint-N|wide-N|dyadic-N|grid-N|dense-N|signal-2|signal-4> [--block-coding <pitch|recursive|combined|adaptive|adaptive-expanded|causal|packed|ensemble>]
  mnimi decompress <archive.mnimi> [-o <output.wav>]
  mnimi recode-range <version-10.mnimi> -o <output.mnimi>
  mnimi recode-range <version-11.mnimi> -o <output.mnimi> --long-taps <256|512>
  mnimi recode-range <version-11-or-12.mnimi> -o <output.mnimi> --sparse-history
  mnimi reblock-range <range.mnimi> -o <output.mnimi> [--wide | --four]
  mnimi refine-range <version-15.mnimi> -o <output.mnimi> --experiment <context|predictors|carry|lifting>
  mnimi refine-range <version-16.mnimi> -o <output.mnimi> --experiment channels
  mnimi refine-range <version-17.mnimi> -o <output.mnimi> --experiment regression
  mnimi refine-range <version-18.mnimi> -o <output.mnimi> --experiment wave-packets
  mnimi refine-range <version-18.mnimi> -o <output.mnimi> --experiment direction
  mnimi refine-range <version-18.mnimi> -o <output.mnimi> --experiment <rolling|coupled|calibrated|music>
  mnimi refine-range <version-19.mnimi> -o <output.mnimi> --experiment repack
  mnimi refine-range <version-20.mnimi> -o <output.mnimi> --experiment <sac-predictor|sac-sparse|sparse-map>
  mnimi refine-range <version-21.mnimi> -o <output.mnimi> --experiment two-stage-stereo
  mnimi refine-range <version-22.mnimi> -o <output.mnimi> --experiment context-mixer
  mnimi refine-range <version-23.mnimi> -o <output.mnimi> --experiment <mixed-switches|mixed-boundaries>
  mnimi refine-range <version-23.mnimi> -o <output.mnimi> --experiment joint-sparse
  mnimi refine-range <version-24.mnimi> -o <output.mnimi> --experiment joint-waveform
  mnimi refine-range <version-24.mnimi> -o <output.mnimi> --experiment adapt-joint
  mnimi refine-range <version-25.mnimi> -o <output.mnimi> --experiment <directional-joint|long-joint>
  mnimi refine-range <version-26.mnimi> -o <output.mnimi> --experiment lifted-joint
  mnimi refine-range <version-27.mnimi> -o <output.mnimi> --experiment blend-joint
  mnimi refine-range <version-28.mnimi> -o <output.mnimi> --experiment refit-joint
  mnimi refine-range <version-29.mnimi> -o <output.mnimi> --experiment compact-refit
  mnimi refine-range <version-30.mnimi> -o <output.mnimi> --experiment parity-joint
  mnimi refine-range <version-31.mnimi> -o <output.mnimi> --experiment dense-prediction
  mnimi refine-range <version-35.mnimi> -o <output.mnimi> --experiment codebook
  mnimi refine-range <version-36.mnimi> -o <output.mnimi> --experiment directional-codebook
  mnimi refine-range <version-37.mnimi> -o <output.mnimi> --experiment codebook-packets
  mnimi refine-range <version-38.mnimi> -o <output.mnimi> --experiment long-history-codebook
  mnimi refine-range <version-39.mnimi> -o <output.mnimi> --experiment causal-refit
  mnimi refine-range <version-40.mnimi> -o <output.mnimi> --experiment wide-causal-refit
  mnimi refine-range <version-41.mnimi> -o <output.mnimi> --experiment dense-causal-refit
  mnimi refine-range <version-42.mnimi> -o <output.mnimi> --experiment long-causal-refit
  mnimi refine-range <version-43.mnimi> -o <output.mnimi> --experiment regime-causal-refit
  mnimi refine-range <version-44.mnimi> -o <output.mnimi> --experiment causal-sample-map
  mnimi refine-range <version-45.mnimi> -o <output.mnimi> --experiment fractional-causal-refit
  mnimi refine-range <version-46.mnimi> -o <output.mnimi> --experiment linked-causal-refit
  mnimi refine-range <version-47.mnimi> -o <output.mnimi> --experiment causal-entropy
  mnimi refine-range <version-48.mnimi> -o <output.mnimi> --experiment weighted-causal-refit
  mnimi refine-range <version-49.mnimi> -o <output.mnimi> --experiment difference-causal-refit
  mnimi refine-range <version-50.mnimi> -o <output.mnimi> --experiment extended-causal-entropy
  mnimi refine-range <version-51.mnimi> -o <output.mnimi> --experiment stereo-transfer-refit
  mnimi refine-range <version-52.mnimi> -o <output.mnimi> --experiment causal-packet-search
  mnimi refine-range <version-51-to-53.mnimi> -o <output.mnimi> --experiment residual-dictionary
  mnimi refine-range <version-54.mnimi> -o <output.mnimi> --experiment tune-residual-dictionary
  mnimi refine-range <version-55.mnimi> -o <output.mnimi> --experiment very-wide-refit
  mnimi refine-range <version-56.mnimi> -o <output.mnimi> --experiment retune-entropy
  mnimi refine-range <version-56.mnimi> -o <output.mnimi> --experiment meeting-refit
  mnimi refine-range <version-57.mnimi> -o <output.mnimi> --experiment meeting-entropy
  mnimi refine-range <version-56.mnimi> -o <output.mnimi> --experiment meeting-regimes
  mnimi refine-range <version-56.mnimi> -o <output.mnimi> --experiment meeting-direction
  mnimi refine-range <version-56.mnimi> -o <output.mnimi> --experiment meeting-tuned
  mnimi refine-range <version-56.mnimi> -o <output.mnimi> --experiment meeting-histogram
  mnimi refine-range <version-56.mnimi> -o <output.mnimi> --experiment meeting-guided
  mnimi refine-range <version-56.mnimi> -o <output.mnimi> --experiment meeting-bias
  mnimi refine-range <version-64.mnimi> -o <output.mnimi> --experiment meeting-switch-entropy
  mnimi refine-range <version-64.mnimi> -o <output.mnimi> --experiment meeting-cascade
  mnimi refine-distribution <meeting.mnimi> -o <output.mnimi> --model <parameters.bin> [--precise | --experts]
  mnimi refine-distribution <version-72.mnimi> -o <output.mnimi> --model <weights.stack> --stack
  mnimi refine-range <version-72.mnimi> -o <output.mnimi> --experiment meeting-feedback
  mnimi refine-range <version-71.mnimi> -o <output.mnimi> --experiment meeting-pack-experts
  mnimi refine-range <version-68.mnimi> -o <output.mnimi> --experiment meeting-pack-model
  mnimi verify <archive.mnimi>
  mnimi inspect <archive.mnimi>

Use --store to archive arbitrary files verbatim. For raw files, specify an
explicit restore path to recover the original extension. Outputs must be new.";

fn usage_error(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn lpc_block(value: &str) -> io::Result<LpcBlock> {
    if let Ok(frames) = value.parse::<usize>() {
        return Ok(LpcBlock::Fixed(frames));
    }
    if value == "midpoint" {
        return Ok(LpcBlock::Midpoint);
    }
    if let Some((mode, count)) = value.split_once('-')
        && let Ok(count) = count.parse::<usize>()
    {
        match mode {
            "midpoint" => return Ok(LpcBlock::WideMidpoint(count)),
            "wide" => return Ok(LpcBlock::WideGrid(count)),
            "dyadic" => return Ok(LpcBlock::Dyadic(count)),
            "grid" => return Ok(LpcBlock::Grid(count)),
            "dense" => return Ok(LpcBlock::Dense(count)),
            "signal" if matches!(count, 2 | 4) => return Ok(LpcBlock::Signal(count as u8)),
            _ => {}
        }
    }
    Err(usage_error("unknown LPC block layout"))
}

fn staged(output: &Path) -> io::Result<NamedTempFile> {
    if output.symlink_metadata().is_ok() {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "output already exists",
        ));
    }
    let parent = output.parent().filter(|path| !path.as_os_str().is_empty());
    tempfile::Builder::new()
        .prefix(".mnimi-")
        .suffix(".tmp")
        .tempfile_in(parent.unwrap_or_else(|| Path::new(".")))
}

fn open_input(path: &Path) -> io::Result<File> {
    if !path.metadata()?.is_file() {
        return Err(usage_error("input must be a regular file"));
    }
    File::open(path)
}

fn compress(path: &Path, output: &Path, compression: Compression) -> io::Result<()> {
    let file = open_input(path)?;
    let original = file.metadata()?;
    let mut input = BufReader::new(file);
    let mut temp = staged(output)?;
    let digest = {
        let mut buffer = BufWriter::new(temp.as_file_mut());
        let digest = mnimi::encode_with(&mut input, &mut buffer, compression)?;
        buffer.flush()?;
        digest
    };
    let info = mnimi::decode(&mut BufReader::new(temp.reopen()?), &mut io::sink())?;
    let current = input.get_ref().metadata()?;
    if info.sha256 != digest
        || info.original_bytes != original.len()
        || current.len() != original.len()
        || current.modified()? != original.modified()?
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "archive verification failed or source changed",
        ));
    }
    let archive_bytes = temp.as_file().metadata()?.len();
    temp.as_file().sync_all()?;
    temp.persist_noclobber(output)?;
    println!(
        "Verified {} ({} -> {} bytes)",
        output.display(),
        info.original_bytes,
        archive_bytes
    );
    Ok(())
}

fn restore(path: &Path, output: &Path) -> io::Result<()> {
    let mut input = BufReader::new(open_input(path)?);
    let mut temp = staged(output)?;
    {
        let mut buffer = BufWriter::new(temp.as_file_mut());
        mnimi::decode(&mut input, &mut buffer)?;
        buffer.flush()?;
    }
    temp.as_file().sync_all()?;
    temp.persist_noclobber(output)?;
    println!("Restored and verified {}", output.display());
    Ok(())
}

fn run(command: &str, mut args: impl Iterator<Item = OsString>) -> io::Result<()> {
    if !matches!(
        command,
        "compress"
            | "decompress"
            | "recode-range"
            | "reblock-range"
            | "refine-range"
            | "refine-distribution"
            | "verify"
            | "inspect"
    ) {
        return Err(usage_error("unknown command"));
    }
    let path = PathBuf::from(
        args.next()
            .ok_or_else(|| usage_error("missing input path"))?,
    );
    let mut output = None;
    let mut compression = Compression::Fixed;
    let mut block_coding = None;
    let mut long_taps = None;
    let mut wide = false;
    let mut four = false;
    let mut experiment = None;
    let mut probability_model = None;
    let mut precise = false;
    let mut experts = false;
    let mut stack = false;
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--precise")
                if command == "refine-distribution" && !precise && !experts && !stack =>
            {
                precise = true
            }
            Some("--experts")
                if command == "refine-distribution" && !precise && !experts && !stack =>
            {
                experts = true
            }
            Some("--stack")
                if command == "refine-distribution" && !precise && !experts && !stack =>
            {
                stack = true
            }
            Some("--model") if command == "refine-distribution" && probability_model.is_none() => {
                probability_model = Some(PathBuf::from(
                    args.next()
                        .ok_or_else(|| usage_error("missing model path"))?,
                ));
            }
            Some("--experiment") if command == "refine-range" && experiment.is_none() => {
                experiment = Some(match args.next().as_deref().and_then(|v| v.to_str()) {
                    Some("context") => RangeExperiment::Context,
                    Some("predictors") => RangeExperiment::Predictors,
                    Some("carry") => RangeExperiment::Carry,
                    Some("lifting") => RangeExperiment::Lifting,
                    Some("channels") => RangeExperiment::Channels,
                    Some("regression") => RangeExperiment::Regression,
                    Some("wave-packets") => RangeExperiment::WavePackets,
                    Some("direction") => RangeExperiment::Direction,
                    Some("rolling") => RangeExperiment::Rolling,
                    Some("coupled") => RangeExperiment::Coupled,
                    Some("calibrated") => RangeExperiment::Calibrated,
                    Some("music") => RangeExperiment::Music,
                    Some("repack") => RangeExperiment::Repack,
                    Some("sac-predictor") => RangeExperiment::SacPredictor,
                    Some("sac-sparse") => RangeExperiment::SacSparse,
                    Some("sparse-map") => RangeExperiment::SparseMap,
                    Some("two-stage-stereo") => RangeExperiment::TwoStageStereo,
                    Some("context-mixer") => RangeExperiment::ContextMixer,
                    Some("mixed-switches") => RangeExperiment::MixedSwitches,
                    Some("mixed-boundaries") => RangeExperiment::MixedBoundaries,
                    Some("joint-sparse") => RangeExperiment::JointSparse,
                    Some("joint-waveform") => RangeExperiment::JointWaveform,
                    Some("adapt-joint") => RangeExperiment::AdaptJoint,
                    Some("directional-joint") => RangeExperiment::DirectionalJoint,
                    Some("long-joint") => RangeExperiment::LongJoint,
                    Some("lifted-joint") => RangeExperiment::LiftedJoint,
                    Some("blend-joint") => RangeExperiment::BlendJoint,
                    Some("refit-joint") => RangeExperiment::RefitJoint,
                    Some("compact-refit") => RangeExperiment::CompactRefit,
                    Some("parity-joint") => RangeExperiment::ParityJoint,
                    Some("dense-prediction") => RangeExperiment::DensePrediction,
                    Some("residual-scale") => RangeExperiment::ResidualScale,
                    Some("residual-correction") => RangeExperiment::ResidualCorrection,
                    Some("extended-correction") => RangeExperiment::ExtendedCorrection,
                    Some("codebook") => RangeExperiment::Codebook,
                    Some("directional-codebook") => RangeExperiment::DirectionalCodebook,
                    Some("codebook-packets") => RangeExperiment::CodebookPackets,
                    Some("long-history-codebook") => RangeExperiment::LongHistoryCodebook,
                    Some("causal-refit") => RangeExperiment::CausalRefit,
                    Some("wide-causal-refit") => RangeExperiment::WideCausalRefit,
                    Some("dense-causal-refit") => RangeExperiment::DenseCausalRefit,
                    Some("long-causal-refit") => RangeExperiment::LongCausalRefit,
                    Some("regime-causal-refit") => RangeExperiment::RegimeCausalRefit,
                    Some("causal-sample-map") => RangeExperiment::CausalSampleMap,
                    Some("fractional-causal-refit") => RangeExperiment::FractionalCausalRefit,
                    Some("linked-causal-refit") => RangeExperiment::LinkedCausalRefit,
                    Some("causal-entropy") => RangeExperiment::CausalEntropy,
                    Some("weighted-causal-refit") => RangeExperiment::WeightedCausalRefit,
                    Some("difference-causal-refit") => RangeExperiment::DifferenceCausalRefit,
                    Some("extended-causal-entropy") => RangeExperiment::ExtendedCausalEntropy,
                    Some("stereo-transfer-refit") => RangeExperiment::StereoTransferRefit,
                    Some("causal-packet-search") => RangeExperiment::CausalPacketSearch,
                    Some("residual-dictionary") => RangeExperiment::ResidualDictionary,
                    Some("tune-residual-dictionary") => RangeExperiment::TuneResidualDictionary,
                    Some("very-wide-refit") => RangeExperiment::VeryWideRefit,
                    Some("retune-entropy") => RangeExperiment::RetuneEntropy,
                    Some("meeting-refit") => RangeExperiment::MeetingRefit,
                    Some("meeting-entropy") => RangeExperiment::MeetingEntropy,
                    Some("meeting-regimes") => RangeExperiment::MeetingRegimes,
                    Some("meeting-direction") => RangeExperiment::MeetingDirection,
                    Some("meeting-tuned") => RangeExperiment::MeetingTuned,
                    Some("meeting-histogram") => RangeExperiment::MeetingHistogram,
                    Some("meeting-guided") => RangeExperiment::MeetingGuided,
                    Some("meeting-bias") => RangeExperiment::MeetingBias,
                    Some("meeting-switch-entropy") => RangeExperiment::MeetingSwitchEntropy,
                    Some("meeting-cascade") => RangeExperiment::MeetingCascade,
                    Some("meeting-feedback") => RangeExperiment::MeetingFeedback,
                    Some("meeting-pack-experts") => RangeExperiment::MeetingPackExperts,
                    Some("meeting-pack-model") => RangeExperiment::MeetingPackModel,
                    _ => return Err(usage_error("unknown range experiment")),
                });
            }
            Some("--wide") if command == "reblock-range" && !wide && !four => wide = true,
            Some("--four") if command == "reblock-range" && !wide && !four => four = true,
            Some("--sparse-history") if command == "recode-range" && long_taps.is_none() => {
                long_taps = Some(LongTaps::Sparse);
            }
            Some("--long-taps") if command == "recode-range" && long_taps.is_none() => {
                long_taps = Some(match args.next().as_deref().and_then(|v| v.to_str()) {
                    Some("256") => LongTaps::Taps256,
                    Some("512") => LongTaps::Taps512,
                    _ => return Err(usage_error("--long-taps expects 256 or 512")),
                });
            }
            Some("-o" | "--output")
                if output.is_none()
                    && matches!(
                        command,
                        "compress"
                            | "decompress"
                            | "recode-range"
                            | "reblock-range"
                            | "refine-range"
                            | "refine-distribution"
                    ) =>
            {
                output = Some(PathBuf::from(
                    args.next()
                        .ok_or_else(|| usage_error("missing output path"))?,
                ));
            }
            Some("--store") if command == "compress" && compression == Compression::Fixed => {
                compression = Compression::Store;
            }
            Some("--meeting-switch")
                if command == "compress" && compression == Compression::Fixed =>
            {
                compression = Compression::MeetingSwitch;
            }
            Some("--meeting-mixture")
                if command == "compress" && compression == Compression::Fixed =>
            {
                compression = Compression::MeetingMixture;
            }
            Some("--adaptive") if command == "compress" && compression == Compression::Fixed => {
                compression = Compression::Adaptive;
            }
            Some("--partitioned") if command == "compress" && compression == Compression::Fixed => {
                compression = Compression::Partitioned;
            }
            Some("--lpc") if command == "compress" && compression == Compression::Fixed => {
                compression = Compression::Linear;
            }
            Some("--lpc-block") if command == "compress" && compression == Compression::Fixed => {
                let value = args
                    .next()
                    .ok_or_else(|| usage_error("missing LPC block layout"))?;
                compression = Compression::LinearBlocks(lpc_block(
                    value
                        .to_str()
                        .ok_or_else(|| usage_error("invalid LPC block layout"))?,
                )?);
            }
            Some("--pitch") if command == "compress" && compression == Compression::Fixed => {
                compression = Compression::Pitch;
            }
            Some("--recursive") if command == "compress" && compression == Compression::Fixed => {
                compression = Compression::Recursive;
            }
            Some("--block-coding") if command == "compress" && block_coding.is_none() => {
                block_coding = Some(
                    match args.next().as_deref().and_then(|value| value.to_str()) {
                        Some("pitch") => LpcCoding::Pitch,
                        Some("recursive") => LpcCoding::Recursive,
                        Some("combined") => LpcCoding::Combined,
                        Some("adaptive") => LpcCoding::Adaptive,
                        Some("adaptive-expanded") => LpcCoding::AdaptiveExpanded,
                        Some("causal") => LpcCoding::Causal,
                        Some("packed") => LpcCoding::Packed,
                        Some("ensemble") => LpcCoding::Ensemble,
                        _ => {
                            return Err(usage_error("unknown block coding"));
                        }
                    },
                );
            }
            _ => return Err(usage_error("unexpected option")),
        }
    }
    if let Some(coding) = block_coding {
        let Compression::LinearBlocks(layout) = compression else {
            return Err(usage_error("--block-coding requires --lpc-block"));
        };
        compression = Compression::CodedBlocks(layout, coding);
    }
    match command {
        "compress" => compress(
            &path,
            &output.unwrap_or_else(|| path.with_extension("mnimi")),
            compression,
        ),
        "decompress" => restore(&path, &output.unwrap_or_else(|| path.with_extension("wav"))),
        "recode-range" | "reblock-range" | "refine-range" | "refine-distribution" => {
            let output =
                output.ok_or_else(|| usage_error("range recoding requires an output path"))?;
            let mut input = BufReader::new(open_input(&path)?);
            let mut temp = staged(&output)?;
            let info = {
                let mut writer = BufWriter::new(temp.as_file_mut());
                let info = match (command, long_taps) {
                    ("refine-distribution", _) => {
                        let model = probability_model
                            .ok_or_else(|| usage_error("refine-distribution requires --model"))?;
                        let mut bytes = Vec::new();
                        open_input(&model)?.take(65_537).read_to_end(&mut bytes)?;
                        if stack {
                            mnimi::refine_stack(&mut input, &mut writer, &bytes)?
                        } else if experts {
                            mnimi::refine_gated_meeting_distribution(
                                &mut input,
                                &mut writer,
                                &bytes,
                            )?
                        } else if precise {
                            mnimi::refine_precise_meeting_distribution(
                                &mut input,
                                &mut writer,
                                &bytes,
                            )?
                        } else {
                            mnimi::refine_meeting_distribution(&mut input, &mut writer, &bytes)?
                        }
                    }
                    ("refine-range", _) => mnimi::refine_range(
                        &mut input,
                        &mut writer,
                        experiment
                            .ok_or_else(|| usage_error("refine-range requires --experiment"))?,
                    )?,
                    ("reblock-range", _) if four => {
                        mnimi::reblock_range_four(&mut input, &mut writer)?
                    }
                    ("reblock-range", _) if wide => {
                        mnimi::reblock_range_wide(&mut input, &mut writer)?
                    }
                    ("reblock-range", _) => mnimi::reblock_range(&mut input, &mut writer)?,
                    (_, Some(taps)) => mnimi::recode_long_range(&mut input, &mut writer, taps)?,
                    _ => mnimi::recode_range(&mut input, &mut writer)?,
                };
                writer.flush()?;
                info
            };
            let verified = mnimi::decode(&mut BufReader::new(temp.reopen()?), &mut io::sink())?;
            if info.original_bytes != verified.original_bytes || info.sha256 != verified.sha256 {
                return Err(usage_error("range recoding changed the original WAV"));
            }
            temp.as_file().sync_all()?;
            temp.persist_noclobber(&output)?;
            println!("Recoded and verified {}", output.display());
            Ok(())
        }
        "verify" | "inspect" => {
            let file = open_input(&path)?;
            let archive_bytes = file.metadata()?.len();
            let info = mnimi::decode(&mut BufReader::new(file), &mut io::sink())?;
            println!("Verified {}", path.display());
            if command == "inspect" {
                let hash: String = info
                    .sha256
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect();
                println!(
                    "Original bytes: {}\nArchive bytes: {archive_bytes}\nSHA-256: {hash}",
                    info.original_bytes
                );
                println!(
                    "Raw blocks: {}\nRice blocks: {}\nPartitioned Rice blocks: {}\nLPC Rice blocks: {}\nPitch Rice blocks: {}\nRecursive Rice blocks: {}\nPitch and recursive Rice blocks: {}",
                    info.raw_blocks,
                    info.rice_blocks,
                    info.partitioned_blocks,
                    info.lpc_blocks,
                    info.pitch_blocks,
                    info.recursive_blocks,
                    info.pitch_recursive_blocks
                );
                println!(
                    "Adaptive predictor blocks: {}",
                    info.adaptive_predictor_blocks
                );
                println!("Causal Golomb blocks: {}", info.causal_golomb_blocks);
                println!("Packed Rice blocks: {}", info.packed_rice_blocks);
                println!("Range blocks: {}", info.range_blocks);
            }
            Ok(())
        }
        _ => unreachable!(),
    }
}

pub(super) fn main() -> ExitCode {
    let mut args = env::args_os().skip(1);
    let Some(command) = args.next() else {
        println!("{HELP}");
        return ExitCode::SUCCESS;
    };
    match command.to_str() {
        Some("-h" | "--help") => println!("{HELP}"),
        Some("-V" | "--version") => println!("mnimi {}", env!("CARGO_PKG_VERSION")),
        Some(command) => {
            if let Err(error) = run(command, args) {
                eprintln!("mnimi: {error}");
                return if error.kind() == io::ErrorKind::InvalidInput {
                    ExitCode::from(2)
                } else {
                    ExitCode::FAILURE
                };
            }
        }
        None => {
            eprintln!("mnimi: invalid command");
            return ExitCode::from(2);
        }
    }
    ExitCode::SUCCESS
}
