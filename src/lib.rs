//! Streaming encoder and decoder for the Mnimi archive formats.
mod adaptive;
mod adaptive_ols;
mod causal;
mod causal_refit;
mod codebook;
mod compact_pcm;
mod sparse_packet;
pub use compact_pcm::compact_pcm_archive;
mod dense_prediction;
mod direction;
mod joint_sparse;
mod lifting;
mod lpc;
mod meeting_alignment;
mod meeting_calibration;
mod meeting_distribution;
mod meeting_energy;
mod meeting_feedback;
mod meeting_matches;
mod meeting_pairs;
mod meeting_regime;
mod meeting_stack;
mod meeting_weights;
mod mix_repack;
mod mixed_blocks;
mod periodic;
mod pitch;
mod range;
mod range_blocks;
mod regression;
mod residual_bias;
mod residual_cascade;
mod residual_dictionary;
mod residual_model;
mod residual_pitch;
mod rice;
mod rolling;
mod sample_map;
mod sizing;
mod sparse;
mod stereo;
mod variable;
mod wav;
mod wavepacket;

use sha2::{Digest, Sha256};
pub use sizing::LpcBlock;
use std::io::{self, Read, Seek, SeekFrom, Write};
use wav::Pcm;

const MAGIC_V1: &[u8; 8] = b"MNIMI\0\x01\0";
const MAGIC_V2: &[u8; 8] = b"MNIMI\0\x02\0";
const MAGIC_V3: &[u8; 8] = b"MNIMI\0\x03\0";
const MAGIC_V4: &[u8; 8] = b"MNIMI\0\x04\0";
const MAGIC_V5: &[u8; 8] = b"MNIMI\0\x05\0";
const MAGIC_V6: &[u8; 8] = b"MNIMI\0\x06\0";
const MAGIC_V7: &[u8; 8] = b"MNIMI\0\x07\0";
const MAGIC_V9: &[u8; 8] = b"MNIMI\0\x09\0";
const MAGIC_V10: &[u8; 8] = b"MNIMI\0\x0a\0";
const MAGIC_V11: &[u8; 8] = b"MNIMI\0\x0b\0";
const MAGIC_V12: &[u8; 8] = b"MNIMI\0\x0c\0";
const MAGIC_V13: &[u8; 8] = b"MNIMI\0\x0d\0";
const MAGIC_V14: &[u8; 8] = b"MNIMI\0\x0e\0";
const MAGIC_V15: &[u8; 8] = b"MNIMI\0\x0f\0";
const MAGIC_V16: &[u8; 8] = b"MNIMI\0\x10\0";
const MAGIC_V17: &[u8; 8] = b"MNIMI\0\x11\0";
const MAGIC_V18: &[u8; 8] = b"MNIMI\0\x12\0";
const MAGIC_V19: &[u8; 8] = b"MNIMI\0\x13\0";
const MAGIC_V20: &[u8; 8] = b"MNIMI\0\x14\0";
const MAGIC_V21: &[u8; 8] = b"MNIMI\0\x15\0";
const MAGIC_V22: &[u8; 8] = b"MNIMI\0\x16\0";
const MAGIC_V23: &[u8; 8] = b"MNIMI\0\x17\0";
const MAGIC_V24: &[u8; 8] = b"MNIMI\0\x18\0";
const MAGIC_V25: &[u8; 8] = b"MNIMI\0\x19\0";
const MAGIC_V26: &[u8; 8] = b"MNIMI\0\x1a\0";
const MAGIC_V27: &[u8; 8] = b"MNIMI\0\x1b\0";
const MAGIC_V28: &[u8; 8] = b"MNIMI\0\x1c\0";
const MAGIC_V29: &[u8; 8] = b"MNIMI\0\x1d\0";
const MAGIC_V30: &[u8; 8] = b"MNIMI\0\x1e\0";
const MAGIC_V31: &[u8; 8] = b"MNIMI\0\x1f\0";
const MAGIC_V32: &[u8; 8] = b"MNIMI\0\x20\0";
const MAGIC_V33: &[u8; 8] = b"MNIMI\0\x21\0";
const MAGIC_V34: &[u8; 8] = b"MNIMI\0\x22\0";
const MAGIC_V35: &[u8; 8] = b"MNIMI\0\x23\0";
const MAGIC_V36: &[u8; 8] = b"MNIMI\0\x24\0";
const MAGIC_V37: &[u8; 8] = b"MNIMI\0\x25\0";
const MAGIC_V38: &[u8; 8] = b"MNIMI\0\x26\0";
const MAGIC_V39: &[u8; 8] = b"MNIMI\0\x27\0";
const MAGIC_V40: &[u8; 8] = b"MNIMI\0\x28\0";
const MAGIC_V41: &[u8; 8] = b"MNIMI\0\x29\0";
const MAGIC_V42: &[u8; 8] = b"MNIMI\0\x2a\0";
const MAGIC_V43: &[u8; 8] = b"MNIMI\0\x2b\0";
const MAGIC_V44: &[u8; 8] = b"MNIMI\0\x2c\0";
const MAGIC_V45: &[u8; 8] = b"MNIMI\0\x2d\0";
const MAGIC_V46: &[u8; 8] = b"MNIMI\0\x2e\0";
const MAGIC_V47: &[u8; 8] = b"MNIMI\0\x2f\0";
const MAGIC_V48: &[u8; 8] = b"MNIMI\0\x30\0";
const MAGIC_V49: &[u8; 8] = b"MNIMI\0\x31\0";
const MAGIC_V50: &[u8; 8] = b"MNIMI\0\x32\0";
const MAGIC_V51: &[u8; 8] = b"MNIMI\0\x33\0";
const MAGIC_V52: &[u8; 8] = b"MNIMI\0\x34\0";
const MAGIC_V53: &[u8; 8] = b"MNIMI\0\x35\0";
const MAGIC_V54: &[u8; 8] = b"MNIMI\0\x36\0";
const MAGIC_V55: &[u8; 8] = b"MNIMI\0\x37\0";
const MAGIC_V56: &[u8; 8] = b"MNIMI\0\x38\0";
const MAGIC_V57: &[u8; 8] = b"MNIMI\0\x39\0";
const MAGIC_V58: &[u8; 8] = b"MNIMI\0\x3a\0";
const MAGIC_V59: &[u8; 8] = b"MNIMI\0\x3b\0";
const MAGIC_V60: &[u8; 8] = b"MNIMI\0\x3c\0";
const MAGIC_V61: &[u8; 8] = b"MNIMI\0\x3d\0";
const MAGIC_V62: &[u8; 8] = b"MNIMI\0\x3e\0";
const MAGIC_V63: &[u8; 8] = b"MNIMI\0\x3f\0";
const MAGIC_V64: &[u8; 8] = b"MNIMI\0\x40\0";
const MAGIC_V65: &[u8; 8] = b"MNIMI\0\x41\0";
const MAGIC_V66: &[u8; 8] = b"MNIMI\0\x42\0";
const MAGIC_V67: &[u8; 8] = b"MNIMI\0\x43\0";
const MAGIC_V68: &[u8; 8] = b"MNIMI\0\x44\0";
const MAGIC_V69: &[u8; 8] = b"MNIMI\0\x45\0";
const MAGIC_V77: &[u8; 8] = b"MNIMI\0\x4d\0";
const MAGIC_V78: &[u8; 8] = b"MNIMI\0\x4e\0";
const MAGIC_V79: &[u8; 8] = b"MNIMI\0\x4f\0";
const MAGIC_V80: &[u8; 8] = b"MNIMI\0\x50\0";
const MAGIC_V81: &[u8; 8] = b"MNIMI\0\x51\0";
const MAGIC_V82: &[u8; 8] = b"MNIMI\0\x52\0";
const MAGIC_V83: &[u8; 8] = b"MNIMI\0\x53\0";
const MAGIC_V84: &[u8; 8] = b"MNIMI\0\x54\0";
const MAGIC_V85: &[u8; 8] = b"MNIMI\0\x55\0";
const MAGIC_V86: &[u8; 8] = b"MNIMI\0\x56\0";
const MAGIC_V87: &[u8; 8] = b"MNIMI\0\x57\0";
const MAGIC_V88: &[u8; 8] = b"MNIMI\0\x58\0";
const MAGIC_V101: &[u8; 8] = b"MNIMI\0\x65\0";
const MAGIC_V100: &[u8; 8] = b"MNIMI\0\x64\0";
const MAGIC_V99: &[u8; 8] = b"MNIMI\0\x63\0";
const MAGIC_V98: &[u8; 8] = b"MNIMI\0\x62\0";
const MAGIC_V97: &[u8; 8] = b"MNIMI\0\x61\0";
const MAGIC_V96: &[u8; 8] = b"MNIMI\0\x60\0";
const MAGIC_V95: &[u8; 8] = b"MNIMI\0\x5f\0";
const MAGIC_V94: &[u8; 8] = b"MNIMI\0\x5e\0";
const MAGIC_V93: &[u8; 8] = b"MNIMI\0\x5d\0";
const MAGIC_V92: &[u8; 8] = b"MNIMI\0\x5c\0";
const MAGIC_V91: &[u8; 8] = b"MNIMI\0\x5b\0";
const MAGIC_V89: &[u8; 8] = b"MNIMI\0\x59\0";
const MAGIC_V76: &[u8; 8] = b"MNIMI\0\x4c\0";
const MAGIC_V75: &[u8; 8] = b"MNIMI\0\x4b\0";
const MAGIC_V74: &[u8; 8] = b"MNIMI\0\x4a\0";
const MAGIC_V73: &[u8; 8] = b"MNIMI\0\x49\0";
const MAGIC_V72: &[u8; 8] = b"MNIMI\0\x48\0";
const MAGIC_V71: &[u8; 8] = b"MNIMI\0\x47\0";
const MAGIC_V70: &[u8; 8] = b"MNIMI\0\x46\0";
const BLOCK_LIMIT: usize = 65_536;
const FRAMES_PER_BLOCK: usize = 4_096;
const END: u8 = 0;
const RAW: u8 = 1;
const RICE: u8 = 2;
const PARTITIONED_RICE: u8 = 3;
const LPC_RICE: u8 = 4;
const PITCH_RICE: u8 = 5;
const RECURSIVE_RICE: u8 = 6;
const PITCH_RECURSIVE_RICE: u8 = 7;
const ADAPTIVE_RICE: u8 = 8;
const LPC_PACKED: u8 = 11;
const ADAPTIVE_PACKED: u8 = 12;
const CAUSAL_GOLOMB: u8 = 13;
const ADAPTIVE_RANGE: u8 = 14;
const LPC_RANGE: u8 = 15;
const STEREO_RANGE: u8 = 16;
const REGRESSION_RANGE: u8 = 17;
const WAVE_PACKET: u8 = 18;
const DIRECTION_RANGE: u8 = 19;
const ROLLING_RANGE: u8 = 20;
const FIXED_RANGE: u8 = 21;
const OLS_RANGE: u8 = 22;
const SPARSE_RANGE: u8 = 23;
const PERIODIC_STEREO: u8 = 24;
const JOINT_SPARSE: u8 = 25;
const ADAPTIVE_SPARSE: u8 = 26;
const DIRECTIONAL_SPARSE: u8 = 27;
const LIFTED_SPARSE: u8 = 28;
const BLENDED_SPARSE: u8 = 29;
const REFITTED_SPARSE: u8 = 30;
const COMPACT_REFIT: u8 = 31;
const PARITY_SPARSE: u8 = 32;
const DENSE_PREDICTION: u8 = 33;
const CODEBOOK: u8 = 34;
const CAUSAL_REFIT: u8 = 35;

fn pcm16_channels(kind: u8, payload: &[u8]) -> Option<u8> {
    match (kind, payload) {
        (
            DIRECTIONAL_SPARSE | BLENDED_SPARSE | REFITTED_SPARSE | COMPACT_REFIT | PARITY_SPARSE,
            [mode, ..],
        ) => Some(if mode & 3 == 0 { 1 } else { 2 }),
        (LIFTED_SPARSE, _) => Some(2),
        (CAUSAL_REFIT, [7..=11, ..]) => Some(1),
        (DENSE_PREDICTION | CAUSAL_REFIT, [layout, ..]) => Some(if *layout == 0 { 1 } else { 2 }),
        (CODEBOOK, [layout, ..]) => Some(if layout & 3 == 0 { 1 } else { 2 }),
        (ADAPTIVE_RANGE | LPC_RANGE | FIXED_RANGE, [channels @ (1 | 2), 2, ..])
        | (SPARSE_RANGE, [_, _, channels @ (1 | 2), 2, ..])
        | (DIRECTION_RANGE, [channels @ (1 | 2), ..]) => Some(*channels),
        (STEREO_RANGE | PERIODIC_STEREO, _)
        | (JOINT_SPARSE | ADAPTIVE_SPARSE, [1 | 2 | 129 | 130, ..])
        | (REGRESSION_RANGE | WAVE_PACKET | OLS_RANGE, [1..=3, ..])
        | (ROLLING_RANGE, [1..=4, ..]) => Some(2),
        (
            REGRESSION_RANGE | WAVE_PACKET | ROLLING_RANGE | OLS_RANGE | JOINT_SPARSE
            | ADAPTIVE_SPARSE,
            [0, ..],
        ) => Some(1),
        _ => None,
    }
}

/// Maximum adaptive FIR length admitted during version 12 recoding.
#[derive(Clone, Copy)]
pub enum LongTaps {
    Taps256,
    Taps512,
    Sparse,
}

impl LongTaps {
    fn presets(self) -> std::ops::Range<usize> {
        match self {
            Self::Taps256 => 56..58,
            Self::Taps512 => 58..60,
            Self::Sparse => 60..66,
        }
    }

    fn count(self) -> usize {
        match self {
            Self::Taps256 => 256,
            Self::Taps512 => 512,
            Self::Sparse => 256,
        }
    }
}

/// Information about the reconstructed original file.
#[derive(Debug, PartialEq, Eq)]
pub struct ArchiveInfo {
    pub original_bytes: u64,
    pub sha256: [u8; 32],
    pub raw_blocks: u64,
    pub rice_blocks: u64,
    pub partitioned_blocks: u64,
    pub lpc_blocks: u64,
    pub pitch_blocks: u64,
    pub recursive_blocks: u64,
    pub pitch_recursive_blocks: u64,
    pub adaptive_predictor_blocks: u64,
    pub causal_golomb_blocks: u64,
    pub packed_rice_blocks: u64,
    pub range_blocks: u64,
}

/// Predictor and Rice choices for an LPC block search.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum LpcCoding {
    Pitch,
    Recursive,
    Combined,
    Adaptive,
    AdaptiveExpanded,
    Causal,
    Packed,
    Ensemble,
}

/// Encoder choices for the supported archive versions.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Compression {
    Fixed,
    Adaptive,
    Partitioned,
    Linear,
    LinearBlocks(LpcBlock),
    CodedBlocks(LpcBlock, LpcCoding),
    Pitch,
    Recursive,
    Store,
    MeetingSwitch,
    MeetingMixture,
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn write_record(
    output: &mut (impl Write + ?Sized),
    mode: u8,
    length: usize,
    payload: &[u8],
) -> io::Result<()> {
    output.write_all(&[mode])?;
    output.write_all(&(length as u32).to_le_bytes())?;
    if matches!(
        mode,
        RICE | PARTITIONED_RICE
            | LPC_RICE
            | PITCH_RICE
            | RECURSIVE_RICE
            | PITCH_RECURSIVE_RICE
            | ADAPTIVE_RICE
            | LPC_PACKED
            | ADAPTIVE_PACKED
            | CAUSAL_GOLOMB
            | ADAPTIVE_RANGE
            | LPC_RANGE
            | STEREO_RANGE
            | REGRESSION_RANGE
            | WAVE_PACKET
            | DIRECTION_RANGE
            | ROLLING_RANGE
            | FIXED_RANGE
            | OLS_RANGE
            | SPARSE_RANGE
            | PERIODIC_STEREO
            | JOINT_SPARSE
            | ADAPTIVE_SPARSE
            | DIRECTIONAL_SPARSE
            | LIFTED_SPARSE
            | BLENDED_SPARSE
            | REFITTED_SPARSE
            | COMPACT_REFIT
            | PARITY_SPARSE
            | DENSE_PREDICTION
            | CODEBOOK
            | CAUSAL_REFIT
    ) {
        output.write_all(&(payload.len() as u32).to_le_bytes())?;
    }
    output.write_all(payload)
}

#[derive(Default)]
struct BlockCoder {
    fixed: rice::Encoder,
    partitioned: rice::Encoder,
    linear: rice::Encoder,
    adaptive: rice::Encoder,
    variable: rice::Encoder,
}

impl BlockCoder {
    fn write_predicted(
        &mut self,
        output: &mut impl Write,
        block: &[u8],
        pcm: Pcm,
        mode: rice::Coding,
    ) -> io::Result<()> {
        let payload = self.fixed.encode(block, pcm);
        let limit = record_size(block, payload).saturating_sub(9);
        let partitioned =
            self.partitioned
                .encode_partitioned(block, pcm, limit, rice::Coding::Partitioned);
        let linear_limit = partitioned.map_or(limit, |(_, bytes)| bytes.len());
        let variable = matches!(mode, rice::Coding::AdaptivePacked | rice::Coding::Ensemble);
        let adaptive = variable
            || matches!(
                mode,
                rice::Coding::Adaptive | rice::Coding::AdaptiveExpanded | rice::Coding::Causal
            );
        let linear_mode = if adaptive { rice::Coding::Linear } else { mode };
        let linear = (mode != rice::Coding::Partitioned)
            .then(|| {
                self.linear
                    .encode_partitioned(block, pcm, linear_limit, linear_mode)
            })
            .flatten();
        if adaptive {
            let best_limit = linear.map_or(linear_limit, |(_, bytes)| bytes.len());
            let candidates = self.adaptive.encode_adaptive(
                block,
                pcm,
                if variable { limit } else { best_limit },
                mode,
            );
            let predicted = [
                (ADAPTIVE_RICE, candidates.partitioned),
                (CAUSAL_GOLOMB, candidates.causal),
            ]
            .into_iter()
            .filter_map(|(kind, bytes)| {
                Some((kind, bytes.filter(|bytes| bytes.len() < best_limit)?))
            })
            .min_by_key(|&(_, bytes)| bytes.len());
            if variable
                && let Some((adaptive, packed)) = self.variable.encode_variable(
                    block,
                    pcm,
                    linear.map(|(_, bytes)| bytes),
                    candidates.partitioned,
                    predicted.map_or(best_limit, |(_, bytes)| bytes.len()),
                )
            {
                return write_record(
                    output,
                    if adaptive {
                        ADAPTIVE_PACKED
                    } else {
                        LPC_PACKED
                    },
                    block.len(),
                    packed,
                );
            }
            if let Some((kind, packed)) = predicted {
                return write_record(output, kind, block.len(), packed);
            }
        }
        if let Some((coding, packed)) = linear {
            let kind = match coding {
                rice::Coding::Pitch => PITCH_RICE,
                rice::Coding::Recursive => RECURSIVE_RICE,
                rice::Coding::Combined => PITCH_RECURSIVE_RICE,
                _ => LPC_RICE,
            };
            return write_record(output, kind, block.len(), packed);
        }
        if let Some((_, packed)) = partitioned {
            return write_record(output, PARTITIONED_RICE, block.len(), packed);
        }
        write_block(output, block, payload)
    }
}

/// Encode a RIFF PCM WAV, or store an arbitrary input verbatim when `store` is set.
/// Verify the resulting archive separately before publishing it.
pub fn encode(
    input: &mut (impl Read + Seek),
    output: &mut impl Write,
    store: bool,
) -> io::Result<[u8; 32]> {
    encode_with(
        input,
        output,
        if store {
            Compression::Store
        } else {
            Compression::Fixed
        },
    )
}

/// Encode with the selected block strategy and return the original file's SHA-256.
pub fn encode_with(
    input: &mut (impl Read + Seek),
    output: &mut impl Write,
    compression: Compression,
) -> io::Result<[u8; 32]> {
    if let Compression::LinearBlocks(layout) | Compression::CodedBlocks(layout, _) = compression
        && !layout.valid()
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid LPC block layout",
        ));
    }
    let length = input.seek(SeekFrom::End(0))?;
    input.rewind()?;
    let wave = if compression == Compression::Store {
        None
    } else {
        Some(wav::read(input, length)?)
    };
    input.rewind()?;
    output.write_all(match compression {
        Compression::Partitioned => MAGIC_V2,
        Compression::Linear | Compression::LinearBlocks(_) => MAGIC_V3,
        Compression::Pitch | Compression::CodedBlocks(_, LpcCoding::Pitch) => MAGIC_V4,
        Compression::Recursive | Compression::CodedBlocks(_, LpcCoding::Recursive) => MAGIC_V5,
        Compression::CodedBlocks(_, LpcCoding::Combined) => MAGIC_V6,
        Compression::CodedBlocks(_, LpcCoding::Adaptive) => MAGIC_V7,
        Compression::CodedBlocks(_, LpcCoding::AdaptiveExpanded | LpcCoding::Causal) => MAGIC_V10,
        Compression::CodedBlocks(_, LpcCoding::Packed | LpcCoding::Ensemble) => MAGIC_V10,
        Compression::MeetingSwitch => MAGIC_V64,
        Compression::MeetingMixture => MAGIC_V67,
        _ => MAGIC_V1,
    })?;
    output.write_all(&length.to_le_bytes())?;

    let mut coder = BlockCoder::default();
    let mut search = sizing::Search::default();
    let mut left_encoder = rice::Encoder::default();
    let mut right_encoder = rice::Encoder::default();
    let frame_limit = match compression {
        Compression::LinearBlocks(LpcBlock::Fixed(frames))
        | Compression::CodedBlocks(LpcBlock::Fixed(frames), _)
        | Compression::LinearBlocks(LpcBlock::WideMidpoint(frames))
        | Compression::CodedBlocks(LpcBlock::WideMidpoint(frames), _) => frames,
        Compression::LinearBlocks(LpcBlock::WideGrid(step))
        | Compression::CodedBlocks(LpcBlock::WideGrid(step), _) => step * 4,
        _ => FRAMES_PER_BLOCK,
    };
    type MeetingEncoder = fn(&[u8]) -> Option<Vec<u8>>;
    let meeting_encoder: Option<MeetingEncoder> = match compression {
        Compression::MeetingSwitch => Some(causal_refit::encode_meeting_switch),
        Compression::MeetingMixture => Some(causal_refit::encode_meeting_mixture),
        _ => None,
    };
    let mut original = vec![
        0;
        if meeting_encoder.is_some() {
            codebook::LIMIT
        } else {
            BLOCK_LIMIT
        }
    ];
    let mut hash = Sha256::new();
    let mut offset = 0;
    while offset < length {
        let (available, pcm) = match wave.as_ref() {
            Some(wave) if offset < wave.data_start => (wave.data_start - offset, None),
            Some(wave) if offset < wave.data_start + wave.data_len => {
                (wave.data_start + wave.data_len - offset, Some(wave.pcm))
            }
            _ => (length - offset, None),
        };
        let meeting =
            meeting_encoder.filter(|_| pcm.is_some_and(|pcm| pcm.channels == 1 && pcm.width == 2));
        let limit = if meeting.is_some() {
            codebook::LIMIT
        } else {
            pcm.map_or(BLOCK_LIMIT, |pcm| {
                let frame_bytes = pcm.frame_bytes();
                (BLOCK_LIMIT / frame_bytes).min(frame_limit) * frame_bytes
            })
        };
        let block_len = available.min(limit as u64) as usize;
        let block = &mut original[..block_len];
        input.read_exact(block)?;
        hash.update(&*block);
        if let Some(encode) = meeting {
            if let Some(candidate) = encode(block) {
                write_record(output, CAUSAL_REFIT, block_len, &candidate)?;
            } else {
                for chunk in block.chunks(BLOCK_LIMIT) {
                    write_block(output, chunk, None)?;
                }
            }
            offset += block_len as u64;
            continue;
        }
        if let Some(pcm) = pcm {
            let predicted = match compression {
                Compression::Partitioned => Some(rice::Coding::Partitioned),
                Compression::Linear | Compression::LinearBlocks(LpcBlock::Fixed(_)) => {
                    Some(rice::Coding::Linear)
                }
                Compression::Pitch => Some(rice::Coding::Pitch),
                Compression::Recursive => Some(rice::Coding::Recursive),
                Compression::LinearBlocks(layout) | Compression::CodedBlocks(layout, _) => {
                    let coding = match compression {
                        Compression::CodedBlocks(_, LpcCoding::Pitch) => rice::Coding::Pitch,
                        Compression::CodedBlocks(_, LpcCoding::Recursive) => {
                            rice::Coding::Recursive
                        }
                        Compression::CodedBlocks(_, LpcCoding::Combined) => rice::Coding::Combined,
                        Compression::CodedBlocks(_, LpcCoding::Adaptive) => rice::Coding::Adaptive,
                        Compression::CodedBlocks(_, LpcCoding::AdaptiveExpanded) => {
                            rice::Coding::AdaptiveExpanded
                        }
                        Compression::CodedBlocks(_, LpcCoding::Causal) => rice::Coding::Causal,
                        Compression::CodedBlocks(_, LpcCoding::Packed) => {
                            rice::Coding::AdaptivePacked
                        }
                        Compression::CodedBlocks(_, LpcCoding::Ensemble) => rice::Coding::Ensemble,
                        _ => rice::Coding::Linear,
                    };
                    search.write(&mut coder, output, block, pcm, layout, coding)?;
                    offset += block_len as u64;
                    continue;
                }
                _ => None,
            };
            if let Some(mode) = predicted {
                coder.write_predicted(output, block, pcm, mode)?;
                offset += block_len as u64;
                continue;
            }
        }
        let payload = pcm.and_then(|pcm| coder.fixed.encode(block, pcm));
        if let Some(pcm) = pcm.filter(|pcm| {
            compression == Compression::Adaptive && block_len >= 512 * pcm.frame_bytes()
        }) {
            let frame_bytes = pcm.frame_bytes();
            let (left, right) = block.split_at((block_len / frame_bytes / 2) * frame_bytes);
            let left_payload = left_encoder.encode(left, pcm);
            let right_payload = right_encoder.encode(right, pcm);
            if record_size(left, left_payload) + record_size(right, right_payload)
                < record_size(block, payload)
            {
                write_block(output, left, left_payload)?;
                write_block(output, right, right_payload)?;
                offset += block_len as u64;
                continue;
            }
        }
        write_block(output, block, payload)?;
        offset += block_len as u64;
    }
    if input.read(&mut [0])? != 0 {
        return Err(invalid("input grew while being archived"));
    }
    let digest: [u8; 32] = hash.finalize().into();
    output.write_all(&[END])?;
    output.write_all(&digest)?;
    Ok(digest)
}

fn record_size(block: &[u8], encoded: Option<&[u8]>) -> usize {
    encoded.map_or(5 + block.len(), |payload| 9 + payload.len())
}

fn write_block(output: &mut impl Write, block: &[u8], encoded: Option<&[u8]>) -> io::Result<()> {
    match encoded {
        Some(payload) => write_record(output, RICE, block.len(), payload),
        None => write_record(output, RAW, block.len(), block),
    }
}

fn read_u32(input: &mut impl Read) -> io::Result<usize> {
    let mut bytes = [0; 4];
    input.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes) as usize)
}

/// Decode and validate the complete archive. Treat emitted bytes as provisional until this
/// returns successfully. For verification without writing a file, pass `io::sink()`.
pub fn decode(input: &mut impl Read, output: &mut impl Write) -> io::Result<ArchiveInfo> {
    read_archive(input, output, None)
}

/// Recode the selected residuals of a version 10 archive without searching predictors or boundaries.
/// Treat the output as provisional until the source archive has passed whole-file validation.
pub fn recode_range(input: &mut impl Read, output: &mut impl Write) -> io::Result<ArchiveInfo> {
    read_archive(input, &mut io::sink(), Some((output, Recode::Residuals)))
}

/// Admit the specified adaptive predictor length on a frozen version 11 archive.
pub fn recode_long_range(
    input: &mut impl Read,
    output: &mut impl Write,
    taps: LongTaps,
) -> io::Result<ArchiveInfo> {
    read_archive(input, &mut io::sink(), Some((output, Recode::Long(taps))))
}

/// Search new boundaries in pairs of range-coded records using actual encoded byte costs.
pub fn reblock_range(input: &mut impl Read, output: &mut impl Write) -> io::Result<ArchiveInfo> {
    read_archive(
        input,
        &mut io::sink(),
        Some((output, Recode::Boundaries(BoundarySearch::Pair))),
    )
}

/// Search with a 128 KiB decoded limit on range-coded records.
pub fn reblock_range_wide(
    input: &mut impl Read,
    output: &mut impl Write,
) -> io::Result<ArchiveInfo> {
    read_archive(
        input,
        &mut io::sink(),
        Some((output, Recode::Boundaries(BoundarySearch::WidePair))),
    )
}

/// Search over up to four existing range records with a 256 KiB record limit.
pub fn reblock_range_four(
    input: &mut impl Read,
    output: &mut impl Write,
) -> io::Result<ArchiveInfo> {
    read_archive(
        input,
        &mut io::sink(),
        Some((output, Recode::Boundaries(BoundarySearch::Four))),
    )
}

/// One isolated experiment on the range records of a frozen archive.
#[derive(Clone, Copy)]
pub enum RangeExperiment {
    Context,
    Predictors,
    Carry,
    Lifting,
    Channels,
    Regression,
    WavePackets,
    Direction,
    Rolling,
    Coupled,
    Calibrated,
    Music,
    Repack,
    SacPredictor,
    SacSparse,
    SparseMap,
    TwoStageStereo,
    ContextMixer,
    MixedSwitches,
    MixedBoundaries,
    JointSparse,
    JointWaveform,
    AdaptJoint,
    DirectionalJoint,
    LongJoint,
    LiftedJoint,
    BlendJoint,
    RefitJoint,
    CompactRefit,
    ParityJoint,
    DensePrediction,
    ResidualScale,
    ResidualCorrection,
    ExtendedCorrection,
    Codebook,
    DirectionalCodebook,
    CodebookPackets,
    LongHistoryCodebook,
    CausalRefit,
    WideCausalRefit,
    DenseCausalRefit,
    LongCausalRefit,
    RegimeCausalRefit,
    CausalSampleMap,
    FractionalCausalRefit,
    LinkedCausalRefit,
    CausalEntropy,
    WeightedCausalRefit,
    DifferenceCausalRefit,
    ExtendedCausalEntropy,
    StereoTransferRefit,
    CausalPacketSearch,
    ResidualDictionary,
    TuneResidualDictionary,
    VeryWideRefit,
    RetuneEntropy,
    MeetingRefit,
    MeetingEntropy,
    MeetingRegimes,
    MeetingDirection,
    MeetingTuned,
    MeetingHistogram,
    MeetingGuided,
    MeetingBias,
    MeetingSwitchEntropy,
    MeetingCascade,
    MeetingPackModel,
    MeetingPackExperts,
    MeetingFeedback,
}

pub fn refine_range(
    input: &mut impl Read,
    output: &mut impl Write,
    experiment: RangeExperiment,
) -> io::Result<ArchiveInfo> {
    read_archive(
        input,
        &mut io::sink(),
        Some((output, Recode::Experiment(experiment))),
    )
}

pub fn refine_meeting_distribution(
    input: &mut impl Read,
    output: &mut impl Write,
    specification: &[u8],
) -> io::Result<ArchiveInfo> {
    refine_distribution(input, output, specification, 68)
}

pub fn refine_precise_meeting_distribution(
    input: &mut impl Read,
    output: &mut impl Write,
    specification: &[u8],
) -> io::Result<ArchiveInfo> {
    refine_distribution(input, output, specification, 70)
}

pub fn refine_gated_meeting_distribution(
    input: &mut impl Read,
    output: &mut impl Write,
    specification: &[u8],
) -> io::Result<ArchiveInfo> {
    refine_distribution(input, output, specification, 71)
}

pub fn refine_stack(
    input: &mut impl Read,
    output: &mut impl Write,
    spec: &[u8],
) -> io::Result<ArchiveInfo> {
    // Tagged raw v82 model requests lossless weight packing.
    let packed = spec.len() >= 711 && spec.starts_with(b"MW83");
    let aligned = spec.len() >= 760 && spec.starts_with(b"MW84");
    let zero_mass = spec.len() >= 902 && spec.starts_with(b"M100");
    let delay = spec.len() >= 895 && spec.starts_with(b"MW99");
    let expert = spec.len() >= 895 && spec.starts_with(b"MW98");
    let fusion = spec.len() >= 895 && spec.starts_with(b"MW97");
    let online = spec.len() >= 895 && spec.starts_with(b"MW96");
    let mixture = spec.len() >= 891 && spec.starts_with(b"MW95");
    let burg = spec.len() >= 891 && spec.starts_with(b"MW94");
    let latent = spec.len() >= 890 && spec.starts_with(b"MW93");
    let polarity = spec.len() >= 886 && spec.starts_with(b"MW92");
    let trees = spec.len() >= 885 && spec.starts_with(b"MW91");
    let expanded = spec.len() >= 883 && spec.starts_with(b"MW89");
    let pairs = zero_mass
        || delay
        || expert
        || fusion
        || online
        || mixture
        || burg
        || latent
        || polarity
        || trees
        || expanded
        || (spec.len() >= 883 && spec.starts_with(b"MW88"));
    let hierarchical = pairs || (spec.len() >= 879 && spec.starts_with(b"MW87"));
    let extended = hierarchical || (spec.len() >= 879 && spec.starts_with(b"MW86"));
    let energy = extended || (spec.len() >= 879 && spec.starts_with(b"MW85"));
    let model = if packed || aligned || energy {
        &spec[4..]
    } else {
        spec
    };
    let spec = if energy {
        let (head, rest) = meeting_energy::split(if pairs {
            meeting_pairs::Pairs::read_version(
                model,
                if zero_mass {
                    100
                } else if delay {
                    99
                } else if expert {
                    98
                } else if fusion {
                    97
                } else if online {
                    96
                } else if mixture {
                    95
                } else if burg {
                    94
                } else if latent {
                    93
                } else if polarity {
                    92
                } else if trees {
                    91
                } else if expanded {
                    89
                } else {
                    88
                },
            )
            .ok_or_else(|| invalid("bad pair model"))?
            .1
        } else {
            model
        })
        .ok_or_else(|| invalid("bad energy header"))?;
        meeting_energy::Energy::new(head).ok_or_else(|| invalid("bad energy scales"))?;
        rest.get(49..).ok_or_else(|| invalid("missing alignment"))?
    } else if aligned {
        &model[49..]
    } else {
        model
    };
    let (version, base) = match spec.len() {
        62 => (74, spec),
        136 => (75, spec),
        341 if spec[0] <= 8 => (76, &spec[1..137]),
        651..=905
            if spec[0] <= 8 && meeting_calibration::Calibrator::new(&spec[341..]).is_some() =>
        {
            (
                if meeting_calibration::has_internal(&spec[341..]) {
                    82
                } else {
                    81
                },
                &spec[1..137],
            )
        }
        650 if spec[0] <= 8 && meeting_calibration::Calibrator::new(&spec[341..]).is_some() => {
            (80, &spec[1..137])
        }
        617 if spec[0] <= 8 && meeting_calibration::Calibrator::new(&spec[341..]).is_some() => {
            (79, &spec[1..137])
        }
        584 if spec[0] <= 8 && meeting_calibration::Calibrator::new(&spec[341..]).is_some() => {
            (78, &spec[1..137])
        }
        535 if spec[0] <= 8 && meeting_calibration::Calibrator::new(&spec[341..]).is_some() => {
            (77, &spec[1..137])
        }
        _ => return Err(invalid("invalid stack size or zero boost")),
    };
    let version = if packed || aligned || energy {
        if version != 82 {
            return Err(invalid("expected v82 weights"));
        }
        if zero_mass {
            100
        } else if delay {
            99
        } else if expert {
            98
        } else if fusion {
            97
        } else if online {
            96
        } else if mixture {
            95
        } else if burg {
            94
        } else if latent {
            93
        } else if polarity {
            92
        } else if trees {
            91
        } else if expanded {
            89
        } else if pairs {
            88
        } else if hierarchical {
            87
        } else if extended {
            86
        } else if energy {
            85
        } else if aligned {
            84
        } else {
            83
        }
    } else {
        version
    };
    if meeting_stack::Stack::new(base).is_none() {
        return Err(invalid("invalid stack coefficients"));
    }
    read_archive(
        input,
        &mut io::sink(),
        Some((output, Recode::Distribution(model, version))),
    )
}

fn refine_distribution(
    input: &mut impl Read,
    output: &mut impl Write,
    specification: &[u8],
    distribution_version: u8,
) -> io::Result<ArchiveInfo> {
    let mut parameters = specification;
    if specification.len() > 65_536
        || meeting_distribution::Model::read(&mut parameters).is_none()
        || parameters.is_empty()
    {
        return Err(invalid("invalid meeting distribution specification"));
    }
    read_archive(
        input,
        &mut io::sink(),
        Some((
            output,
            Recode::Distribution(specification, distribution_version),
        )),
    )
}

#[derive(Clone, Copy)]
enum BoundarySearch {
    Pair,
    WidePair,
    Four,
}

impl BoundarySearch {
    fn search(self) -> range_blocks::Search {
        let (limit, records) = match self {
            Self::Pair => (BLOCK_LIMIT, 2),
            Self::WidePair => (2 * BLOCK_LIMIT, 2),
            Self::Four => (4 * BLOCK_LIMIT, 4),
        };
        range_blocks::Search::new(limit, records)
    }
}

#[derive(Clone, Copy)]
enum Recode<'a> {
    Residuals,
    Long(LongTaps),
    Boundaries(BoundarySearch),
    Experiment(RangeExperiment),
    Distribution(&'a [u8], u8),
}

fn read_archive(
    input: &mut impl Read,
    output: &mut impl Write,
    mut recoded: Option<(&mut dyn Write, Recode<'_>)>,
) -> io::Result<ArchiveInfo> {
    let mut header = [0; 16];
    input.read_exact(&mut header)?;
    if &header[..8] == compact_pcm::MAGIC
        || &header[..8] == compact_pcm::REGIME
        || &header[..8] == compact_pcm::POOLED
        || &header[..8] == compact_pcm::SUBTRACT
        || &header[..8] == compact_pcm::PACKET
        || &header[..8] == compact_pcm::TRUST
        || &header[..8] == compact_pcm::WEIGHTED
        || &header[..8] == compact_pcm::KERNEL
        || &header[..8] == compact_pcm::ROTATE
        || &header[..8] == compact_pcm::BANDS
        || &header[..8] == compact_pcm::JUMP
        || &header[..8] == compact_pcm::HYBRID
        || &header[..8] == compact_pcm::JOINT
        || &header[..8] == compact_pcm::BEAM
        || &header[..8] == compact_pcm::PITCH
        || &header[..8] == compact_pcm::ATTENTION
        || &header[..8] == compact_pcm::CROSS
    {
        if recoded.is_some() {
            return Err(invalid("cannot recode a compact PCM archive"));
        }
        let expanded = compact_pcm::unpack(&header, input)?;
        return read_archive(&mut io::Cursor::new(expanded), output, None);
    }
    let version = match &header[..8] {
        bytes if bytes == MAGIC_V1 => 1,
        bytes if bytes == MAGIC_V2 => 2,
        bytes if bytes == MAGIC_V3 => 3,
        bytes if bytes == MAGIC_V4 => 4,
        bytes if bytes == MAGIC_V5 => 5,
        bytes if bytes == MAGIC_V6 => 6,
        bytes if bytes == MAGIC_V7 => 7,
        bytes if bytes == MAGIC_V9 => 9,
        bytes if bytes == MAGIC_V10 => 10,
        bytes if bytes == MAGIC_V11 => 11,
        bytes if bytes == MAGIC_V12 => 12,
        bytes if bytes == MAGIC_V13 => 13,
        bytes if bytes == MAGIC_V14 => 14,
        bytes if bytes == MAGIC_V15 => 15,
        bytes if bytes == MAGIC_V16 => 16,
        bytes if bytes == MAGIC_V17 => 17,
        bytes if bytes == MAGIC_V18 => 18,
        bytes if bytes == MAGIC_V19 => 19,
        bytes if bytes == MAGIC_V20 => 20,
        bytes if bytes == MAGIC_V21 => 21,
        bytes if bytes == MAGIC_V22 => 22,
        bytes if bytes == MAGIC_V23 => 23,
        bytes if bytes == MAGIC_V24 => 24,
        bytes if bytes == MAGIC_V25 => 25,
        bytes if bytes == MAGIC_V26 => 26,
        bytes if bytes == MAGIC_V27 => 27,
        bytes if bytes == MAGIC_V28 => 28,
        bytes if bytes == MAGIC_V29 => 29,
        bytes if bytes == MAGIC_V30 => 30,
        bytes if bytes == MAGIC_V31 => 31,
        bytes if bytes == MAGIC_V32 => 32,
        bytes if bytes == MAGIC_V33 => 33,
        bytes if bytes == MAGIC_V34 => 34,
        bytes if bytes == MAGIC_V35 => 35,
        bytes if bytes == MAGIC_V36 => 36,
        bytes if bytes == MAGIC_V37 => 37,
        bytes if bytes == MAGIC_V38 => 38,
        bytes if bytes == MAGIC_V39 => 39,
        bytes if bytes == MAGIC_V40 => 40,
        bytes if bytes == MAGIC_V41 => 41,
        bytes if bytes == MAGIC_V42 => 42,
        bytes if bytes == MAGIC_V43 => 43,
        bytes if bytes == MAGIC_V44 => 44,
        bytes if bytes == MAGIC_V45 => 45,
        bytes if bytes == MAGIC_V46 => 46,
        bytes if bytes == MAGIC_V47 => 47,
        bytes if bytes == MAGIC_V48 => 48,
        bytes if bytes == MAGIC_V49 => 49,
        bytes if bytes == MAGIC_V50 => 50,
        bytes if bytes == MAGIC_V51 => 51,
        bytes if bytes == MAGIC_V52 => 52,
        bytes if bytes == MAGIC_V53 => 53,
        bytes if bytes == MAGIC_V54 => 54,
        bytes if bytes == MAGIC_V55 => 55,
        bytes if bytes == MAGIC_V56 => 56,
        bytes if bytes == MAGIC_V57 => 57,
        bytes if bytes == MAGIC_V58 => 58,
        bytes if bytes == MAGIC_V59 => 59,
        bytes if bytes == MAGIC_V60 => 60,
        bytes if bytes == MAGIC_V61 => 61,
        bytes if bytes == MAGIC_V62 => 62,
        bytes if bytes == MAGIC_V63 => 63,
        bytes if bytes == MAGIC_V64 => 64,
        bytes if bytes == MAGIC_V65 => 65,
        bytes if bytes == MAGIC_V66 => 66,
        bytes if bytes == MAGIC_V67 => 67,
        bytes if bytes == MAGIC_V68 => 68,
        bytes if bytes == MAGIC_V69 => 69,
        bytes if bytes == MAGIC_V70 => 70,
        bytes if bytes == MAGIC_V71 => 71,
        bytes if bytes == MAGIC_V72 => 72,
        bytes if bytes == MAGIC_V73 => 73,
        bytes if bytes == MAGIC_V74 => 74,
        bytes if bytes == MAGIC_V75 => 75,
        bytes if bytes == MAGIC_V76 => 76,
        bytes if bytes == MAGIC_V77 => 77,
        bytes if bytes == MAGIC_V78 => 78,
        bytes if bytes == MAGIC_V79 => 79,
        bytes if bytes == MAGIC_V80 => 80,
        bytes if bytes == MAGIC_V81 => 81,
        bytes if bytes == MAGIC_V82 => 82,
        bytes if bytes == MAGIC_V83 => 83,
        bytes if bytes == MAGIC_V84 => 84,
        bytes if bytes == MAGIC_V85 => 85,
        bytes if bytes == MAGIC_V86 => 86,
        bytes if bytes == MAGIC_V87 => 87,
        bytes if bytes == MAGIC_V88 => 88,
        bytes if bytes == MAGIC_V101 => 101,
        bytes if bytes == compact_pcm::POOLED_RAW => 118,
        bytes if bytes == compact_pcm::SUBTRACT_RAW => 117,
        bytes if bytes == compact_pcm::TRUST_RAW => 115,
        bytes if bytes == compact_pcm::WEIGHTED_RAW => 114,
        bytes if bytes == compact_pcm::KERNEL_RAW => 113,
        bytes if bytes == compact_pcm::ROTATE_RAW => 112,
        bytes if bytes == compact_pcm::BANDS_RAW => 111,
        bytes if bytes == compact_pcm::JUMP_RAW => 110,
        bytes if bytes == compact_pcm::HYBRID_RAW => 109,
        bytes if bytes == compact_pcm::JOINT_RAW => 108,
        bytes if bytes == compact_pcm::BEAM_RAW => 107,
        bytes if bytes == compact_pcm::PITCH_RAW => 106,
        bytes if bytes == compact_pcm::ATTENTION_RAW => 105,
        bytes if bytes == compact_pcm::CROSS_RAW => 104,
        bytes if bytes == compact_pcm::EXPANDED => 103,
        bytes if bytes == MAGIC_V100 => 100,
        bytes if bytes == MAGIC_V99 => 99,
        bytes if bytes == MAGIC_V98 => 98,
        bytes if bytes == MAGIC_V97 => 97,
        bytes if bytes == MAGIC_V96 => 96,
        bytes if bytes == MAGIC_V95 => 95,
        bytes if bytes == MAGIC_V94 => 94,
        bytes if bytes == MAGIC_V93 => 93,
        bytes if bytes == MAGIC_V92 => 92,
        bytes if bytes == MAGIC_V91 => 91,
        bytes if bytes == MAGIC_V89 => 89,
        _ => return Err(invalid("unknown Mnimi archive signature or version")),
    };
    if let Some((writer, recode)) = &mut recoded {
        let magic = match (version, recode) {
            (10, Recode::Residuals) => MAGIC_V11,
            (11 | 12, Recode::Long(LongTaps::Sparse)) => MAGIC_V13,
            (11, Recode::Long(LongTaps::Taps256 | LongTaps::Taps512)) => MAGIC_V12,
            (11..=13, Recode::Boundaries(BoundarySearch::Pair)) => MAGIC_V13,
            (11..=13, Recode::Boundaries(BoundarySearch::WidePair)) => MAGIC_V14,
            (11..=13, Recode::Boundaries(BoundarySearch::Four)) => MAGIC_V15,
            (16, Recode::Experiment(RangeExperiment::Channels)) => MAGIC_V17,
            (17, Recode::Experiment(RangeExperiment::Regression)) => MAGIC_V18,
            (19, Recode::Experiment(RangeExperiment::Repack)) => MAGIC_V20,
            (21, Recode::Experiment(RangeExperiment::TwoStageStereo)) => MAGIC_V22,
            (22, Recode::Experiment(RangeExperiment::ContextMixer)) => MAGIC_V23,
            (23, Recode::Experiment(RangeExperiment::JointSparse)) => MAGIC_V24,
            (24, Recode::Experiment(RangeExperiment::JointWaveform)) => MAGIC_V24,
            (24, Recode::Experiment(RangeExperiment::AdaptJoint)) => MAGIC_V25,
            (25, Recode::Experiment(RangeExperiment::DirectionalJoint)) => MAGIC_V26,
            (25 | 26, Recode::Experiment(RangeExperiment::LongJoint)) => MAGIC_V26,
            (26, Recode::Experiment(RangeExperiment::LiftedJoint)) => MAGIC_V27,
            (27, Recode::Experiment(RangeExperiment::BlendJoint)) => MAGIC_V28,
            (28, Recode::Experiment(RangeExperiment::RefitJoint)) => MAGIC_V29,
            (29, Recode::Experiment(RangeExperiment::CompactRefit)) => MAGIC_V30,
            (30, Recode::Experiment(RangeExperiment::ParityJoint)) => MAGIC_V31,
            (31, Recode::Experiment(RangeExperiment::DensePrediction)) => MAGIC_V32,
            (32, Recode::Experiment(RangeExperiment::ResidualScale)) => MAGIC_V33,
            (33, Recode::Experiment(RangeExperiment::ResidualCorrection)) => MAGIC_V34,
            (34, Recode::Experiment(RangeExperiment::ExtendedCorrection)) => MAGIC_V35,
            (35, Recode::Experiment(RangeExperiment::Codebook)) => MAGIC_V36,
            (36, Recode::Experiment(RangeExperiment::DirectionalCodebook)) => MAGIC_V37,
            (37, Recode::Experiment(RangeExperiment::CodebookPackets)) => MAGIC_V38,
            (38, Recode::Experiment(RangeExperiment::LongHistoryCodebook)) => MAGIC_V39,
            (39, Recode::Experiment(RangeExperiment::CausalRefit)) => MAGIC_V40,
            (40, Recode::Experiment(RangeExperiment::WideCausalRefit)) => MAGIC_V41,
            (41, Recode::Experiment(RangeExperiment::DenseCausalRefit)) => MAGIC_V42,
            (42, Recode::Experiment(RangeExperiment::LongCausalRefit)) => MAGIC_V43,
            (43, Recode::Experiment(RangeExperiment::RegimeCausalRefit)) => MAGIC_V44,
            (44, Recode::Experiment(RangeExperiment::CausalSampleMap)) => MAGIC_V45,
            (45, Recode::Experiment(RangeExperiment::FractionalCausalRefit)) => MAGIC_V46,
            (46, Recode::Experiment(RangeExperiment::LinkedCausalRefit)) => MAGIC_V47,
            (47, Recode::Experiment(RangeExperiment::CausalEntropy)) => MAGIC_V48,
            (48, Recode::Experiment(RangeExperiment::WeightedCausalRefit)) => MAGIC_V49,
            (49, Recode::Experiment(RangeExperiment::DifferenceCausalRefit)) => MAGIC_V50,
            (50, Recode::Experiment(RangeExperiment::ExtendedCausalEntropy)) => MAGIC_V51,
            (51, Recode::Experiment(RangeExperiment::StereoTransferRefit)) => MAGIC_V52,
            (52, Recode::Experiment(RangeExperiment::CausalPacketSearch)) => MAGIC_V53,
            (51..=53, Recode::Experiment(RangeExperiment::ResidualDictionary)) => MAGIC_V54,
            (54, Recode::Experiment(RangeExperiment::TuneResidualDictionary)) => MAGIC_V55,
            (54..=55, Recode::Experiment(RangeExperiment::VeryWideRefit)) => MAGIC_V56,
            (56, Recode::Experiment(RangeExperiment::RetuneEntropy)) => MAGIC_V56,
            (56..=57, Recode::Experiment(RangeExperiment::MeetingRefit)) => MAGIC_V57,
            (56..=57, Recode::Experiment(RangeExperiment::MeetingEntropy)) => MAGIC_V57,
            (56..=58, Recode::Experiment(RangeExperiment::MeetingRegimes)) => MAGIC_V58,
            (56..=59, Recode::Experiment(RangeExperiment::MeetingDirection)) => MAGIC_V59,
            (56..=60, Recode::Experiment(RangeExperiment::MeetingTuned)) => MAGIC_V60,
            (56..=61, Recode::Experiment(RangeExperiment::MeetingHistogram)) => MAGIC_V61,
            (62, Recode::Experiment(RangeExperiment::MeetingHistogram)) => MAGIC_V62,
            (56..=62, Recode::Experiment(RangeExperiment::MeetingGuided)) => MAGIC_V62,
            (56..=63, Recode::Experiment(RangeExperiment::MeetingBias)) => MAGIC_V63,
            (63..=65, Recode::Experiment(RangeExperiment::MeetingSwitchEntropy)) => MAGIC_V65,
            (63..=66, Recode::Experiment(RangeExperiment::MeetingCascade)) => MAGIC_V66,
            (64..=68, Recode::Distribution(_, 68)) => MAGIC_V68,
            (64..=67, Recode::Distribution(_, 70)) => MAGIC_V70,
            (64..=67, Recode::Distribution(_, 71)) => MAGIC_V71,
            (72, Recode::Distribution(_, 74)) => MAGIC_V74,
            (72, Recode::Distribution(_, 75)) => MAGIC_V75,
            (72, Recode::Distribution(_, 76)) => MAGIC_V76,
            (72, Recode::Distribution(_, 77)) => MAGIC_V77,
            (72, Recode::Distribution(_, 78)) => MAGIC_V78,
            (72, Recode::Distribution(_, 79)) => MAGIC_V79,
            (72, Recode::Distribution(_, 80)) => MAGIC_V80,
            (72, Recode::Distribution(_, 81)) => MAGIC_V81,
            (72, Recode::Distribution(_, 82)) => MAGIC_V82,
            (72, Recode::Distribution(_, 83)) => MAGIC_V83,
            (72, Recode::Distribution(_, 84)) => MAGIC_V84,
            (72, Recode::Distribution(_, 85)) => MAGIC_V85,
            (72, Recode::Distribution(_, 86)) => MAGIC_V86,
            (72, Recode::Distribution(_, 87)) => MAGIC_V87,
            (72, Recode::Distribution(_, 88)) => MAGIC_V88,
            (72, Recode::Distribution(_, 100)) => MAGIC_V100,
            (72, Recode::Distribution(_, 99)) => MAGIC_V99,
            (72, Recode::Distribution(_, 98)) => MAGIC_V98,
            (72, Recode::Distribution(_, 97)) => MAGIC_V97,
            (72, Recode::Distribution(_, 96)) => MAGIC_V96,
            (72, Recode::Distribution(_, 95)) => MAGIC_V95,
            (72, Recode::Distribution(_, 94)) => MAGIC_V94,
            (72, Recode::Distribution(_, 93)) => MAGIC_V93,
            (72, Recode::Distribution(_, 92)) => MAGIC_V92,
            (72, Recode::Distribution(_, 91)) => MAGIC_V91,
            (72, Recode::Distribution(_, 89)) => MAGIC_V89,
            (72, Recode::Experiment(RangeExperiment::MeetingFeedback)) => MAGIC_V73,
            (71, Recode::Experiment(RangeExperiment::MeetingPackExperts)) => MAGIC_V72,
            (68..=69, Recode::Experiment(RangeExperiment::MeetingPackModel)) => MAGIC_V69,
            (
                23,
                Recode::Experiment(
                    RangeExperiment::MixedSwitches | RangeExperiment::MixedBoundaries,
                ),
            ) => MAGIC_V23,
            (
                20,
                Recode::Experiment(
                    RangeExperiment::SacPredictor
                    | RangeExperiment::SacSparse
                    | RangeExperiment::SparseMap,
                ),
            ) => MAGIC_V21,
            (
                18,
                Recode::Experiment(
                    RangeExperiment::WavePackets
                    | RangeExperiment::Direction
                    | RangeExperiment::Rolling
                    | RangeExperiment::Coupled
                    | RangeExperiment::Calibrated
                    | RangeExperiment::Music,
                ),
            ) => MAGIC_V19,
            (
                15,
                Recode::Experiment(
                    RangeExperiment::Context
                    | RangeExperiment::Predictors
                    | RangeExperiment::Carry
                    | RangeExperiment::Lifting,
                ),
            ) => MAGIC_V16,
            _ => {
                return Err(invalid(
                    "unsupported source archive version for this range recoding mode",
                ));
            }
        };
        writer.write_all(magic)?;
        writer.write_all(&header[8..])?;
    }
    let original_bytes = u64::from_le_bytes(header[8..].try_into().unwrap());
    let mut remaining = original_bytes;
    let mut raw_blocks = 0;
    let mut rice_blocks = 0;
    let mut partitioned_blocks = 0;
    let mut lpc_blocks = 0;
    let mut pitch_blocks = 0;
    let mut recursive_blocks = 0;
    let mut pitch_recursive_blocks = 0;
    let mut adaptive_predictor_blocks = 0;
    let mut causal_golomb_blocks = 0;
    let mut packed_rice_blocks = 0;
    let mut range_blocks = 0;
    let mut hash = Sha256::new();
    let mut decoder = rice::Decoder::default();
    decoder.freeze_fixed = matches!(
        recoded,
        Some((_, Recode::Experiment(RangeExperiment::Repack)))
    );
    decoder.freeze = matches!(
        recoded,
        Some((
            _,
            Recode::Residuals | Recode::Experiment(RangeExperiment::Repack)
        ))
    );
    decoder.entropy_version = version;
    let carry_history = version >= 16
        || matches!(
            recoded,
            Some((_, Recode::Experiment(RangeExperiment::Carry)))
        );
    let mut long_encoder = rice::Encoder::default();
    let mut stereo_encoder = stereo::Search::default();
    let mut stereo_decoder = stereo::StereoDecoder::default();
    let mut regression_pcm = Vec::new();
    let mut boundary_search = if let Some((_, Recode::Boundaries(layout))) = &recoded {
        Some(layout.search())
    } else {
        None
    };
    let mut mixed_search = match &recoded {
        Some((_, Recode::Experiment(RangeExperiment::MixedBoundaries))) => {
            Some(mixed_blocks::Search::new(true))
        }
        Some((_, Recode::Experiment(RangeExperiment::MixedSwitches))) => {
            Some(mixed_blocks::Search::new(false))
        }
        _ => None,
    };
    let mut codebook_search = matches!(
        recoded,
        Some((
            _,
            Recode::Experiment(
                RangeExperiment::Codebook
                    | RangeExperiment::DirectionalCodebook
                    | RangeExperiment::LongHistoryCodebook
                    | RangeExperiment::CausalRefit
                    | RangeExperiment::WideCausalRefit
                    | RangeExperiment::DenseCausalRefit
                    | RangeExperiment::LongCausalRefit
                    | RangeExperiment::RegimeCausalRefit
                    | RangeExperiment::FractionalCausalRefit
                    | RangeExperiment::LinkedCausalRefit
                    | RangeExperiment::WeightedCausalRefit
            )
        ))
    )
    .then(codebook::Search::default);
    if let Some(search) = &mut codebook_search {
        search.extended = version >= 36;
        search.profiled = version >= 38;
        search.causal_source = if version >= 39 { version } else { 0 };
    }
    let (mut candidate, mut best) = (Vec::new(), Vec::new());
    let range_limit = match version {
        15.. => 4 * BLOCK_LIMIT,
        14 => 2 * BLOCK_LIMIT,
        _ => BLOCK_LIMIT,
    };
    let mut buffer = vec![
        0;
        if version >= 36 {
            codebook::LIMIT
        } else {
            range_limit
        }
    ];
    loop {
        let mut mode = [0];
        input.read_exact(&mut mode)?;
        if mode[0] == END {
            break;
        }
        let length = read_u32(input)?;
        let mut packed_length = 0;
        let range_record = matches!(mode[0], ADAPTIVE_RANGE | LPC_RANGE);
        if carry_history && !range_record {
            decoder.reset_range_history();
        }
        let limit = if (mode[0] == CODEBOOK && version >= 36)
            || (mode[0] == CAUSAL_REFIT && version >= 40)
        {
            codebook::LIMIT
        } else if matches!(
            mode[0],
            ADAPTIVE_RANGE
                | LPC_RANGE
                | STEREO_RANGE
                | REGRESSION_RANGE
                | WAVE_PACKET
                | DIRECTION_RANGE
                | ROLLING_RANGE
                | FIXED_RANGE
                | OLS_RANGE
                | SPARSE_RANGE
                | PERIODIC_STEREO
                | JOINT_SPARSE
                | ADAPTIVE_SPARSE
                | DIRECTIONAL_SPARSE
                | LIFTED_SPARSE
                | BLENDED_SPARSE
                | REFITTED_SPARSE
                | COMPACT_REFIT
                | PARITY_SPARSE
                | DENSE_PREDICTION
        ) {
            range_limit
        } else {
            BLOCK_LIMIT
        };
        if !(1..=limit).contains(&length) || length as u64 > remaining {
            return Err(invalid("invalid decoded block length"));
        }
        let block = match mode[0] {
            RAW => {
                raw_blocks += 1;
                input.read_exact(&mut buffer[..length])?;
                &buffer[..length]
            }
            kind @ (RICE | PARTITIONED_RICE | LPC_RICE | PITCH_RICE | RECURSIVE_RICE
            | PITCH_RECURSIVE_RICE | ADAPTIVE_RICE | LPC_PACKED | ADAPTIVE_PACKED
            | CAUSAL_GOLOMB) => {
                let coding = match kind {
                    RICE => {
                        rice_blocks += 1;
                        rice::Coding::Fixed
                    }
                    PARTITIONED_RICE if version >= 2 => {
                        partitioned_blocks += 1;
                        rice::Coding::Partitioned
                    }
                    LPC_RICE if version >= 3 => {
                        lpc_blocks += 1;
                        rice::Coding::Linear
                    }
                    PITCH_RICE if version >= 4 => {
                        pitch_blocks += 1;
                        rice::Coding::Pitch
                    }
                    RECURSIVE_RICE if version >= 5 => {
                        recursive_blocks += 1;
                        rice::Coding::Recursive
                    }
                    PITCH_RECURSIVE_RICE if version >= 6 => {
                        pitch_recursive_blocks += 1;
                        rice::Coding::Combined
                    }
                    ADAPTIVE_RICE if version >= 7 => {
                        adaptive_predictor_blocks += 1;
                        rice::Coding::Adaptive
                    }
                    CAUSAL_GOLOMB if version >= 10 => {
                        causal_golomb_blocks += 1;
                        rice::Coding::Causal
                    }
                    LPC_PACKED if version >= 9 => {
                        packed_rice_blocks += 1;
                        rice::Coding::LinearPacked
                    }
                    ADAPTIVE_PACKED if version >= 9 => {
                        packed_rice_blocks += 1;
                        rice::Coding::AdaptivePacked
                    }
                    _ => return Err(invalid("unsupported block type for archive version")),
                };
                let packed = read_u32(input)?;
                if !(5..length).contains(&packed) {
                    return Err(invalid("invalid Rice payload length"));
                }
                input.read_exact(&mut buffer[..packed])?;
                packed_length = packed;
                if matches!(kind, ADAPTIVE_RICE | ADAPTIVE_PACKED)
                    && version < 10
                    && usize::from(buffer[2]) >= adaptive::BASE_PRESETS
                {
                    return Err(invalid(
                        "adaptive predictor preset requires archive version 10",
                    ));
                }
                if (matches!(kind, ADAPTIVE_RICE | ADAPTIVE_PACKED)
                    && usize::from(buffer[2]) >= adaptive::LEGACY_PRESETS)
                    || (kind == CAUSAL_GOLOMB
                        && usize::from(buffer[2]) >= 128 + adaptive::LEGACY_PRESETS)
                {
                    return Err(invalid("invalid legacy adaptive predictor preset"));
                }
                decoder
                    .decode(&buffer[..packed], length, coding)
                    .ok_or_else(|| invalid("invalid Rice-coded block"))?
            }
            kind @ (ADAPTIVE_RANGE | LPC_RANGE) if version >= 11 => {
                let packed = read_u32(input)?;
                if !(10..length).contains(&packed) {
                    return Err(invalid("invalid range payload length"));
                }
                input.read_exact(&mut buffer[..packed])?;
                packed_length = packed;
                let preset_limit = match version {
                    11 => adaptive::LEGACY_PRESETS,
                    12 => adaptive::DENSE_PRESETS,
                    _ => adaptive::PRESETS.len(),
                };
                if kind == ADAPTIVE_RANGE && usize::from(buffer[2]) >= preset_limit {
                    return Err(invalid(
                        "adaptive predictor preset exceeds the archive version",
                    ));
                }
                if version < 16 && buffer[3] >= range::MODES {
                    return Err(invalid(
                        "experimental range mode requires archive version 16",
                    ));
                }
                if version < 17 && buffer[3] >= 18 {
                    return Err(invalid(
                        "partitioned range mode requires archive version 17",
                    ));
                }
                if version < 18 && buffer[3] >= 19 {
                    return Err(invalid("bitplane range mode requires archive version 18"));
                }
                if version < 19 && buffer[3] == 24 {
                    return Err(invalid("calibrated range mode requires archive version 19"));
                }
                if version < 20 && matches!(buffer[3], 20 | 21 | 25..=27) {
                    return Err(invalid("repacked range mode requires archive version 20"));
                }
                if version < 23 && buffer[3] == range::mixer::MODE {
                    return Err(invalid("context mixer requires archive version 23"));
                }
                if matches!(
                    recoded,
                    Some((
                        _,
                        Recode::Experiment(
                            RangeExperiment::Channels
                                | RangeExperiment::Regression
                                | RangeExperiment::WavePackets
                                | RangeExperiment::Direction
                                | RangeExperiment::Rolling
                                | RangeExperiment::Coupled
                                | RangeExperiment::Calibrated
                                | RangeExperiment::Music
                                | RangeExperiment::Repack
                                | RangeExperiment::SacPredictor
                                | RangeExperiment::SacSparse
                                | RangeExperiment::SparseMap
                                | RangeExperiment::TwoStageStereo
                                | RangeExperiment::ContextMixer
                                | RangeExperiment::MixedSwitches
                                | RangeExperiment::MixedBoundaries
                                | RangeExperiment::JointSparse
                                | RangeExperiment::AdaptJoint
                                | RangeExperiment::DirectionalJoint
                                | RangeExperiment::LongJoint
                                | RangeExperiment::LiftedJoint
                                | RangeExperiment::BlendJoint
                                | RangeExperiment::RefitJoint
                                | RangeExperiment::CompactRefit
                                | RangeExperiment::ParityJoint
                                | RangeExperiment::DensePrediction
                                | RangeExperiment::Codebook
                                | RangeExperiment::DirectionalCodebook
                                | RangeExperiment::LongHistoryCodebook
                                | RangeExperiment::CausalRefit
                                | RangeExperiment::WideCausalRefit
                                | RangeExperiment::DenseCausalRefit
                                | RangeExperiment::LongCausalRefit
                                | RangeExperiment::RegimeCausalRefit
                                | RangeExperiment::FractionalCausalRefit
                                | RangeExperiment::LinkedCausalRefit
                                | RangeExperiment::WeightedCausalRefit
                        )
                    ))
                ) && matches!(buffer[3], 10 | 11)
                {
                    return Err(invalid(
                        "channel refinement requires independently coded source records",
                    ));
                }
                if carry_history {
                    decoder.begin_range([buffer[0], buffer[1]]);
                }
                range_blocks += 1;
                decoder
                    .decode_range(&buffer[..packed], length, kind == LPC_RANGE)
                    .ok_or_else(|| invalid("invalid range-coded block"))?
            }
            STEREO_RANGE if version >= 17 => {
                let packed = read_u32(input)?;
                if !(10..length).contains(&packed) {
                    return Err(invalid("invalid stereo payload length"));
                }
                input.read_exact(&mut buffer[..packed])?;
                packed_length = packed;
                range_blocks += 1;
                stereo_decoder
                    .decode(&buffer[..packed], length, version)
                    .ok_or_else(|| invalid("invalid stereo range block"))?
            }
            REGRESSION_RANGE if version >= 18 => {
                let packed = read_u32(input)?;
                if !(10..length).contains(&packed) {
                    return Err(invalid("invalid regression payload length"));
                }
                input.read_exact(&mut buffer[..packed])?;
                packed_length = packed;
                regression::decode(&buffer[..packed], length, &mut regression_pcm, version)
                    .ok_or_else(|| invalid("invalid regression range block"))?;
                range_blocks += 1;
                &regression_pcm
            }
            kind @ (WAVE_PACKET | DIRECTION_RANGE | ROLLING_RANGE) if version >= 19 => {
                let packed = read_u32(input)?;
                if !(3..length).contains(&packed) {
                    return Err(invalid("invalid music payload length"));
                }
                input.read_exact(&mut buffer[..packed])?;
                packed_length = packed;
                let payload = &buffer[..packed];
                match kind {
                    WAVE_PACKET => wavepacket::decode(payload, length, &mut regression_pcm),
                    DIRECTION_RANGE => {
                        direction::decode(payload, length, &mut regression_pcm, version)
                    }
                    _ => rolling::decode(payload, length, &mut regression_pcm, version),
                }
                .ok_or_else(|| invalid("invalid music block"))?;
                range_blocks += 1;
                &regression_pcm
            }
            FIXED_RANGE if version >= 20 => {
                let packed = read_u32(input)?;
                if !(10..length).contains(&packed) {
                    return Err(invalid("invalid fixed range payload length"));
                }
                input.read_exact(&mut buffer[..packed])?;
                packed_length = packed;
                range_blocks += 1;
                if version < 23 && buffer[3] == range::mixer::MODE {
                    return Err(invalid("context mixer requires archive version 23"));
                }
                decoder
                    .decode_fixed_range(&buffer[..packed], length)
                    .ok_or_else(|| invalid("invalid fixed range record"))?
            }
            kind @ (OLS_RANGE | PERIODIC_STEREO)
                if version >= if kind == OLS_RANGE { 21 } else { 22 } =>
            {
                let packed = read_u32(input)?;
                if !(17..length).contains(&packed) {
                    return Err(invalid("invalid adaptive OLS payload length"));
                }
                input.read_exact(&mut buffer[..packed])?;
                packed_length = packed;
                adaptive_ols::decode(
                    &buffer[..packed],
                    length,
                    &mut regression_pcm,
                    kind == PERIODIC_STEREO,
                    version,
                )
                .ok_or_else(|| invalid("invalid adaptive OLS record"))?;
                range_blocks += 1;
                &regression_pcm
            }
            SPARSE_RANGE if version >= 21 => {
                let packed = read_u32(input)?;
                if !(17..length).contains(&packed) {
                    return Err(invalid("invalid sparse range payload length"));
                }
                input.read_exact(&mut buffer[..packed])?;
                range_blocks += 1;
                decoder
                    .decode_sparse_range(&buffer[..packed], length)
                    .ok_or_else(|| invalid("invalid sparse range record"))?
            }
            kind @ (JOINT_SPARSE | ADAPTIVE_SPARSE)
                if version >= if kind == JOINT_SPARSE { 24 } else { 25 } =>
            {
                let packed = read_u32(input)?;
                if !(8..length).contains(&packed) {
                    return Err(invalid("invalid joint sparse payload length"));
                }
                input.read_exact(&mut buffer[..packed])?;
                packed_length = packed;
                joint_sparse::decode(
                    &buffer[..packed],
                    length,
                    &mut regression_pcm,
                    kind == ADAPTIVE_SPARSE,
                )
                .ok_or_else(|| invalid("invalid joint sparse record"))?;
                range_blocks += 1;
                &regression_pcm
            }
            kind @ (DIRECTIONAL_SPARSE | LIFTED_SPARSE)
                if version >= if kind == DIRECTIONAL_SPARSE { 26 } else { 27 } =>
            {
                let packed = read_u32(input)?;
                if !(9..length).contains(&packed) {
                    return Err(invalid("invalid directional sparse payload length"));
                }
                input.read_exact(&mut buffer[..packed])?;
                packed_length = packed;
                let decoded = if kind == DIRECTIONAL_SPARSE {
                    joint_sparse::decode_directional(
                        &buffer[..packed],
                        length,
                        &mut regression_pcm,
                        false,
                    )
                } else {
                    joint_sparse::decode_lifted(&buffer[..packed], length, &mut regression_pcm)
                };
                decoded.ok_or_else(|| invalid("invalid transformed sparse record"))?;
                range_blocks += 1;
                &regression_pcm
            }
            BLENDED_SPARSE if version >= 28 => {
                let packed = read_u32(input)?;
                if !(9..length).contains(&packed) {
                    return Err(invalid("invalid blended sparse payload length"));
                }
                input.read_exact(&mut buffer[..packed])?;
                packed_length = packed;
                joint_sparse::decode_directional(
                    &buffer[..packed],
                    length,
                    &mut regression_pcm,
                    true,
                )
                .ok_or_else(|| invalid("invalid blended sparse record"))?;
                range_blocks += 1;
                &regression_pcm
            }
            kind @ (REFITTED_SPARSE | COMPACT_REFIT)
                if version >= if kind == REFITTED_SPARSE { 29 } else { 30 } =>
            {
                let packed = read_u32(input)?;
                if !(9..length).contains(&packed) {
                    return Err(invalid("invalid refitted sparse payload length"));
                }
                input.read_exact(&mut buffer[..packed])?;
                packed_length = packed;
                joint_sparse::decode_refitted(
                    &buffer[..packed],
                    length,
                    &mut regression_pcm,
                    kind == COMPACT_REFIT,
                    version,
                )
                .ok_or_else(|| invalid("invalid refitted sparse record"))?;
                range_blocks += 1;
                &regression_pcm
            }
            PARITY_SPARSE if version >= 31 => {
                let packed = read_u32(input)?;
                if !(9..length).contains(&packed) {
                    return Err(invalid("invalid parity prediction payload length"));
                }
                input.read_exact(&mut buffer[..packed])?;
                packed_length = packed;
                joint_sparse::decode_parity(
                    &buffer[..packed],
                    length,
                    &mut regression_pcm,
                    version,
                )
                .ok_or_else(|| invalid("invalid parity prediction record"))?;
                range_blocks += 1;
                &regression_pcm
            }
            DENSE_PREDICTION if version >= 32 => {
                let packed = read_u32(input)?;
                if !(9..length).contains(&packed) {
                    return Err(invalid("invalid dense predictor payload length"));
                }
                input.read_exact(&mut buffer[..packed])?;
                packed_length = packed;
                dense_prediction::decode(&buffer[..packed], length, &mut regression_pcm, version)
                    .ok_or_else(|| invalid("invalid dense predictor record"))?;
                range_blocks += 1;
                &regression_pcm
            }
            CODEBOOK if version >= 36 => {
                let packed = read_u32(input)?;
                if !(9..length).contains(&packed) {
                    return Err(invalid("invalid codebook payload length"));
                }
                input.read_exact(&mut buffer[..packed])?;
                packed_length = packed;
                codebook::decode(&buffer[..packed], length, &mut regression_pcm, version)
                    .ok_or_else(|| invalid("invalid codebook prediction record"))?;
                range_blocks += 1;
                &regression_pcm
            }
            CAUSAL_REFIT if version >= 40 => {
                let packed = read_u32(input)?;
                if !(9..length).contains(&packed) {
                    return Err(invalid("invalid causal refit payload length"));
                }
                input.read_exact(&mut buffer[..packed])?;
                packed_length = packed;
                causal_refit::decode(&buffer[..packed], length, &mut regression_pcm, version)
                    .ok_or_else(|| invalid("invalid causal refit record"))?;
                range_blocks += 1;
                &regression_pcm
            }
            _ => return Err(invalid("unknown block type")),
        };
        hash.update(block);
        output.write_all(block)?;
        if let Some((writer, recode)) = &mut recoded {
            if let Some(search) = &mut codebook_search {
                let payload = &buffer[..packed_length];
                if let Some(channels) = pcm16_channels(mode[0], payload) {
                    search.add(*writer, mode[0], payload, block, channels)?;
                } else {
                    search.flush(*writer)?;
                    write_record(
                        writer,
                        mode[0],
                        length,
                        if mode[0] == RAW { block } else { payload },
                    )?;
                }
            } else if let Some(search) = &mut mixed_search {
                let payload = &buffer[..packed_length];
                let channels = pcm16_channels(mode[0], payload);
                if let Some(channels) = channels {
                    search.add(*writer, mode[0], payload, block, channels)?;
                } else {
                    search.flush(*writer)?;
                    let payload = if mode[0] == RAW { block } else { payload };
                    write_record(writer, mode[0], length, payload)?;
                }
            } else if let Some(boundary_search) = &mut boundary_search {
                if matches!(mode[0], ADAPTIVE_RANGE | LPC_RANGE) {
                    boundary_search.add(*writer, mode[0], &buffer[..packed_length], block)?;
                } else {
                    boundary_search.flush(*writer)?;
                    let stored = if mode[0] == RAW {
                        length
                    } else {
                        packed_length
                    };
                    write_record(writer, mode[0], length, &buffer[..stored])?;
                }
            } else if mode[0] == RAW {
                write_record(writer, RAW, length, &buffer[..length])?;
            } else if let Recode::Distribution(specification, distribution_version) = *recode {
                let payload = &buffer[..packed_length];
                let candidate = (mode[0] == CAUSAL_REFIT)
                    .then(|| {
                        if matches!(distribution_version, 88 | 89 | 91..=100) {
                            return causal_refit::recode_pairs(
                                payload,
                                block,
                                specification,
                                distribution_version,
                            );
                        }
                        if distribution_version == 87 {
                            let base =
                                causal_refit::recode_extended(payload, block, specification)?;
                            return causal_refit::repack_hierarchy(base, block.len() / 2);
                        }
                        if distribution_version == 86 {
                            return causal_refit::recode_extended(payload, block, specification);
                        }
                        if distribution_version == 85 {
                            return causal_refit::recode_energy(payload, block, specification);
                        }
                        if distribution_version == 84 {
                            return causal_refit::recode_aligned(payload, block, specification);
                        }
                        if distribution_version >= 74 {
                            let candidate =
                                causal_refit::recode_feedback(payload, block, Some(specification))?;
                            return if distribution_version == 83 {
                                causal_refit::pack_weights(candidate, specification)
                            } else {
                                Some(candidate)
                            };
                        }
                        causal_refit::recode_meeting_distribution(
                            payload,
                            block,
                            specification,
                            distribution_version,
                        )
                    })
                    .flatten();
                write_record(
                    writer,
                    mode[0],
                    length,
                    candidate.as_deref().unwrap_or(payload),
                )?;
            } else if let Recode::Experiment(experiment) = *recode {
                let payload = &buffer[..packed_length];
                if matches!(
                    experiment,
                    RangeExperiment::MeetingPackModel
                        | RangeExperiment::MeetingPackExperts
                        | RangeExperiment::MeetingFeedback
                ) {
                    let candidate = (mode[0] == CAUSAL_REFIT)
                        .then(|| {
                            if matches!(experiment, RangeExperiment::MeetingFeedback) {
                                causal_refit::recode_feedback(payload, block, None)
                            } else if matches!(experiment, RangeExperiment::MeetingPackExperts) {
                                causal_refit::repack_experts(payload, length / 2)
                            } else {
                                causal_refit::pack_meeting_distribution(payload, length / 2)
                            }
                        })
                        .flatten();
                    write_record(
                        writer,
                        mode[0],
                        length,
                        candidate.as_deref().unwrap_or(payload),
                    )?;
                } else if matches!(experiment, RangeExperiment::MeetingTuned) {
                    let candidate = (!range_record && pcm16_channels(mode[0], payload) == Some(1))
                        .then(|| causal_refit::tune_meeting(block, payload.len()))
                        .flatten();
                    if let Some(candidate) = candidate {
                        write_record(writer, CAUSAL_REFIT, length, &candidate)?;
                    } else {
                        write_record(writer, mode[0], length, payload)?;
                    }
                } else if matches!(
                    experiment,
                    RangeExperiment::MeetingRefit | RangeExperiment::MeetingRegimes
                ) {
                    let activity = matches!(experiment, RangeExperiment::MeetingRegimes);
                    let candidate = (!range_record && pcm16_channels(mode[0], payload) == Some(1))
                        .then(|| causal_refit::refit_meeting(block, payload.len(), activity))
                        .flatten();
                    if let Some(candidate) = candidate {
                        write_record(writer, CAUSAL_REFIT, length, &candidate)?;
                    } else {
                        write_record(writer, mode[0], length, payload)?;
                    }
                } else if matches!(experiment, RangeExperiment::MeetingDirection) {
                    let candidate = (mode[0] == CAUSAL_REFIT)
                        .then(|| causal_refit::recode_meeting_direction(payload, block))
                        .flatten();
                    write_record(
                        writer,
                        mode[0],
                        length,
                        candidate.as_deref().unwrap_or(payload),
                    )?;
                } else if matches!(
                    experiment,
                    RangeExperiment::MeetingSwitchEntropy | RangeExperiment::MeetingCascade
                ) {
                    let cascade = matches!(experiment, RangeExperiment::MeetingCascade);
                    let candidate = (mode[0] == CAUSAL_REFIT)
                        .then(|| {
                            causal_refit::recode_meeting_switch_entropy(payload, block, cascade)
                        })
                        .flatten();
                    write_record(
                        writer,
                        mode[0],
                        length,
                        candidate.as_deref().unwrap_or(payload),
                    )?;
                } else if matches!(experiment, RangeExperiment::MeetingBias) {
                    let candidate = (mode[0] == CAUSAL_REFIT)
                        .then(|| causal_refit::recode_meeting_bias(payload, block))
                        .flatten();
                    write_record(
                        writer,
                        mode[0],
                        length,
                        candidate.as_deref().unwrap_or(payload),
                    )?;
                } else if matches!(experiment, RangeExperiment::MeetingHistogram) {
                    let candidate = (mode[0] == CAUSAL_REFIT)
                        .then(|| causal_refit::recode_meeting_histogram(payload, block))
                        .flatten();
                    write_record(
                        writer,
                        mode[0],
                        length,
                        candidate.as_deref().unwrap_or(payload),
                    )?;
                } else if matches!(
                    experiment,
                    RangeExperiment::MeetingEntropy | RangeExperiment::MeetingGuided
                ) {
                    let settings: &[u8] = if matches!(experiment, RangeExperiment::MeetingGuided) {
                        &[12, 13, 14]
                    } else {
                        &[3, 4, 5, 7, 9, 10, 11]
                    };
                    let candidate = (mode[0] == CAUSAL_REFIT)
                        .then(|| causal_refit::recode_meeting_entropy(payload, block, settings))
                        .flatten();
                    write_record(
                        writer,
                        mode[0],
                        length,
                        candidate.as_deref().unwrap_or(payload),
                    )?;
                } else if matches!(
                    experiment,
                    RangeExperiment::StereoTransferRefit | RangeExperiment::VeryWideRefit
                ) {
                    let candidate = if mode[0] == CAUSAL_REFIT {
                        if matches!(experiment, RangeExperiment::VeryWideRefit) {
                            causal_refit::recode_very_wide(payload, block)
                        } else {
                            causal_refit::repack_transfer(payload, block)
                        }
                    } else {
                        None
                    };
                    write_record(
                        writer,
                        mode[0],
                        length,
                        candidate.as_deref().unwrap_or(payload),
                    )?;
                } else if matches!(
                    experiment,
                    RangeExperiment::DifferenceCausalRefit
                        | RangeExperiment::ExtendedCausalEntropy
                        | RangeExperiment::CausalPacketSearch
                        | RangeExperiment::ResidualDictionary
                        | RangeExperiment::TuneResidualDictionary
                        | RangeExperiment::RetuneEntropy
                ) {
                    let candidate = if mode[0] == CAUSAL_REFIT {
                        if matches!(experiment, RangeExperiment::DifferenceCausalRefit) {
                            causal_refit::repack_difference(payload, block)
                        } else {
                            let search = match experiment {
                                RangeExperiment::CausalPacketSearch => {
                                    causal_refit::EntropySearch::AdaptiveWidths
                                }
                                RangeExperiment::ResidualDictionary => {
                                    causal_refit::EntropySearch::Dictionary
                                }
                                RangeExperiment::TuneResidualDictionary => {
                                    causal_refit::EntropySearch::DictionaryTune
                                }
                                RangeExperiment::RetuneEntropy => {
                                    causal_refit::EntropySearch::AllLaneTune
                                }
                                _ => causal_refit::EntropySearch::FixedWidths,
                            };
                            causal_refit::repack_extended(payload, block, search)
                        }
                    } else {
                        None
                    };
                    write_record(
                        writer,
                        mode[0],
                        length,
                        candidate.as_deref().unwrap_or(payload),
                    )?;
                } else if matches!(
                    experiment,
                    RangeExperiment::CausalSampleMap | RangeExperiment::CausalEntropy
                ) {
                    let candidate = if mode[0] == CAUSAL_REFIT {
                        let variant = if matches!(experiment, RangeExperiment::CausalSampleMap) {
                            causal_refit::PacketMode::Mapped
                        } else {
                            causal_refit::PacketMode::Sector
                        };
                        causal_refit::repack(payload, block, variant)
                    } else {
                        None
                    };
                    write_record(
                        writer,
                        mode[0],
                        length,
                        candidate.as_deref().unwrap_or(payload),
                    )?;
                } else if matches!(experiment, RangeExperiment::CodebookPackets) {
                    let candidate = if mode[0] == CODEBOOK {
                        codebook::repack(payload, length)
                    } else {
                        None
                    };
                    write_record(
                        writer,
                        mode[0],
                        length,
                        candidate.as_deref().unwrap_or(payload),
                    )?;
                } else if matches!(
                    experiment,
                    RangeExperiment::ResidualScale | RangeExperiment::ResidualCorrection
                ) {
                    let correction = matches!(experiment, RangeExperiment::ResidualCorrection);
                    let candidate = match mode[0] {
                        COMPACT_REFIT | PARITY_SPARSE => joint_sparse::refine_entropy(
                            payload,
                            length,
                            mode[0] == PARITY_SPARSE,
                            correction,
                        ),
                        DENSE_PREDICTION => {
                            dense_prediction::refine_entropy(payload, length, correction)
                        }
                        _ => None,
                    };
                    write_record(
                        writer,
                        mode[0],
                        length,
                        candidate.as_deref().unwrap_or(payload),
                    )?;
                } else if matches!(
                    experiment,
                    RangeExperiment::ParityJoint | RangeExperiment::DensePrediction
                ) {
                    let dense = matches!(experiment, RangeExperiment::DensePrediction);
                    let candidate = pcm16_channels(mode[0], payload).and_then(|channels| {
                        if dense {
                            dense_prediction::encode(block, usize::from(channels), packed_length)
                        } else {
                            joint_sparse::encode_parity(block, usize::from(channels), packed_length)
                        }
                    });
                    if let Some(candidate) = candidate {
                        let kind = if dense {
                            DENSE_PREDICTION
                        } else {
                            PARITY_SPARSE
                        };
                        write_record(writer, kind, length, &candidate)?;
                    } else {
                        write_record(writer, mode[0], length, payload)?;
                    }
                } else if matches!(
                    experiment,
                    RangeExperiment::BlendJoint
                        | RangeExperiment::RefitJoint
                        | RangeExperiment::CompactRefit
                ) {
                    let kind = match experiment {
                        RangeExperiment::CompactRefit => COMPACT_REFIT,
                        RangeExperiment::RefitJoint => REFITTED_SPARSE,
                        _ => BLENDED_SPARSE,
                    };
                    let candidate = pcm16_channels(mode[0], payload).and_then(|channels| {
                        if kind != BLENDED_SPARSE {
                            joint_sparse::encode_refitted(
                                block,
                                usize::from(channels),
                                packed_length,
                                kind == COMPACT_REFIT,
                            )
                        } else {
                            joint_sparse::encode_blended(
                                block,
                                usize::from(channels),
                                packed_length,
                            )
                        }
                    });
                    if let Some(candidate) = candidate {
                        write_record(writer, kind, length, &candidate)?;
                    } else {
                        write_record(writer, mode[0], length, payload)?;
                    }
                } else if matches!(
                    experiment,
                    RangeExperiment::DirectionalJoint
                        | RangeExperiment::LongJoint
                        | RangeExperiment::LiftedJoint
                ) {
                    let lifted = matches!(experiment, RangeExperiment::LiftedJoint);
                    let candidate = pcm16_channels(mode[0], payload).and_then(|channels| {
                        if lifted {
                            if channels == 2 {
                                joint_sparse::encode_lifted(block, packed_length)
                            } else {
                                None
                            }
                        } else if matches!(experiment, RangeExperiment::LongJoint) {
                            joint_sparse::encode_long(block, usize::from(channels), packed_length)
                        } else {
                            joint_sparse::encode_directional(
                                block,
                                usize::from(channels),
                                packed_length,
                            )
                        }
                    });
                    if let Some(candidate) = candidate {
                        let kind = if lifted {
                            LIFTED_SPARSE
                        } else {
                            DIRECTIONAL_SPARSE
                        };
                        write_record(writer, kind, length, &candidate)?;
                    } else {
                        write_record(writer, mode[0], length, payload)?;
                    }
                } else if matches!(experiment, RangeExperiment::JointWaveform) {
                    let candidate = (mode[0] == JOINT_SPARSE)
                        .then(|| joint_sparse::guide(payload, length))
                        .flatten();
                    write_record(
                        writer,
                        mode[0],
                        length,
                        candidate.as_deref().unwrap_or(payload),
                    )?;
                } else if matches!(
                    experiment,
                    RangeExperiment::JointSparse | RangeExperiment::AdaptJoint
                ) {
                    let adaptive = matches!(experiment, RangeExperiment::AdaptJoint);
                    let candidate = pcm16_channels(mode[0], payload).and_then(|channels| {
                        joint_sparse::encode(block, usize::from(channels), packed_length, adaptive)
                    });
                    if let Some(candidate) = candidate {
                        let kind = if adaptive {
                            ADAPTIVE_SPARSE
                        } else {
                            JOINT_SPARSE
                        };
                        write_record(writer, kind, length, &candidate)?;
                    } else {
                        write_record(writer, mode[0], length, payload)?;
                    }
                } else if matches!(
                    experiment,
                    RangeExperiment::ContextMixer | RangeExperiment::ExtendedCorrection
                ) {
                    let correction = matches!(experiment, RangeExperiment::ExtendedCorrection);
                    let mut changed = match (mode[0], correction) {
                        (ADAPTIVE_RANGE | LPC_RANGE, true) => {
                            decoder.corrected_candidate(payload, mode[0] == LPC_RANGE, &mut best)
                        }
                        (ADAPTIVE_RANGE | LPC_RANGE, false) => {
                            decoder.mixed_candidate(payload, mode[0] == LPC_RANGE, &mut best)
                        }
                        (FIXED_RANGE, true) => {
                            decoder.corrected_fixed_candidate(payload, &mut best)
                        }
                        (FIXED_RANGE, false) => decoder.mixed_fixed_candidate(payload, &mut best),
                        (STEREO_RANGE, true) => stereo_decoder
                            .corrected_candidate(payload, &mut best)
                            .is_some(),
                        (STEREO_RANGE, false) => {
                            stereo_decoder.mixed_candidate(payload, &mut best).is_some()
                        }
                        _ => false,
                    };
                    let compound = match mode[0] {
                        REGRESSION_RANGE => mix_repack::regression(payload, length, correction),
                        DIRECTION_RANGE => mix_repack::direction(payload, length, correction),
                        ROLLING_RANGE => mix_repack::rolling(payload, length, correction),
                        OLS_RANGE | PERIODIC_STEREO => {
                            mix_repack::ols(payload, length, mode[0] == PERIODIC_STEREO, correction)
                        }
                        _ => None,
                    };
                    if let Some(compound) = compound {
                        best = compound;
                        changed = true;
                    }
                    if changed && best.len() < payload.len() {
                        write_record(writer, mode[0], length, &best)?;
                    } else {
                        write_record(writer, mode[0], length, payload)?;
                    }
                } else if matches!(experiment, RangeExperiment::SparseMap) {
                    if matches!(mode[0], ADAPTIVE_RANGE | LPC_RANGE | FIXED_RANGE)
                        && decoder.sparse_candidate(mode[0], payload, &mut best)
                    {
                        write_record(writer, SPARSE_RANGE, length, &best)?;
                    } else {
                        write_record(writer, mode[0], length, payload)?;
                    }
                } else if matches!(
                    experiment,
                    RangeExperiment::SacPredictor
                        | RangeExperiment::SacSparse
                        | RangeExperiment::TwoStageStereo
                ) {
                    let channels = match (mode[0], payload) {
                        (STEREO_RANGE, _)
                        | (OLS_RANGE, [1..=3, ..])
                        | (SPARSE_RANGE, [_, _, 2, ..])
                        | (REGRESSION_RANGE | WAVE_PACKET, [1 | 2, ..])
                        | (ROLLING_RANGE, [1..=4, ..])
                        | (DIRECTION_RANGE, [2, ..]) => Some(2),
                        (REGRESSION_RANGE | WAVE_PACKET | ROLLING_RANGE, [0, ..])
                        | (DIRECTION_RANGE, [1, ..]) => Some(1),
                        (ADAPTIVE_RANGE | LPC_RANGE | FIXED_RANGE, [channels @ (1 | 2), 2, ..]) => {
                            Some(usize::from(*channels))
                        }
                        _ => None,
                    };
                    let (coding, record) = match experiment {
                        RangeExperiment::TwoStageStereo => {
                            (adaptive_ols::Mode::Periodic, PERIODIC_STEREO)
                        }
                        RangeExperiment::SacSparse => (adaptive_ols::Mode::Mapped, OLS_RANGE),
                        _ => (adaptive_ols::Mode::Plain, OLS_RANGE),
                    };
                    if channels
                        .filter(|&channels| record != PERIODIC_STEREO || channels == 2)
                        .is_some_and(|channels| {
                            adaptive_ols::encode(block, channels, coding, packed_length, &mut best)
                        })
                    {
                        write_record(writer, record, length, &best)?;
                    } else {
                        write_record(writer, mode[0], length, payload)?;
                    }
                } else if matches!(experiment, RangeExperiment::Repack) {
                    let replacement = match mode[0] {
                        ADAPTIVE_RANGE | LPC_RANGE => decoder
                            .repack_candidate(payload, mode[0] == LPC_RANGE, &mut best)
                            .then_some(mode[0]),
                        STEREO_RANGE => stereo_decoder
                            .repack_candidate(payload, &mut best)
                            .map(|()| STEREO_RANGE),
                        REGRESSION_RANGE | WAVE_PACKET | DIRECTION_RANGE | ROLLING_RANGE => None,
                        RICE | PARTITIONED_RICE => decoder
                            .repack_legacy(packed_length, &mut candidate, &mut best)
                            .map(|_| FIXED_RANGE),
                        _ => decoder
                            .repack_legacy(packed_length, &mut candidate, &mut best)
                            .map(|linear| if linear { LPC_RANGE } else { ADAPTIVE_RANGE }),
                    };
                    if let Some(kind) = replacement {
                        write_record(writer, kind, length, &best)?;
                    } else {
                        write_record(writer, mode[0], length, payload)?;
                    }
                } else if matches!(
                    experiment,
                    RangeExperiment::WavePackets
                        | RangeExperiment::Direction
                        | RangeExperiment::Rolling
                        | RangeExperiment::Coupled
                        | RangeExperiment::Calibrated
                        | RangeExperiment::Music
                ) {
                    let channels = match (mode[0], payload) {
                        (STEREO_RANGE, _) | (REGRESSION_RANGE, [1 | 2, ..]) => Some(2),
                        (REGRESSION_RANGE, [0, ..]) => Some(1),
                        (ADAPTIVE_RANGE | LPC_RANGE, [channels @ (1 | 2), 2, ..]) => {
                            Some(usize::from(*channels))
                        }
                        _ => None,
                    };
                    let mut selected = None;
                    if let Some(channels) = channels {
                        let mut limit = packed_length;
                        if matches!(
                            experiment,
                            RangeExperiment::WavePackets | RangeExperiment::Music
                        ) && wavepacket::encode(block, channels, limit, &mut candidate)
                        {
                            selected = Some(WAVE_PACKET);
                            limit = candidate.len();
                            std::mem::swap(&mut candidate, &mut best);
                        }
                        if matches!(
                            experiment,
                            RangeExperiment::Rolling | RangeExperiment::Music
                        ) && rolling::encode(block, channels, limit, &mut candidate)
                        {
                            selected = Some(ROLLING_RANGE);
                            limit = candidate.len();
                            std::mem::swap(&mut candidate, &mut best);
                        }
                        if matches!(
                            experiment,
                            RangeExperiment::Coupled | RangeExperiment::Music
                        ) && rolling::coupled(block, channels, limit, &mut candidate)
                        {
                            selected = Some(ROLLING_RANGE);
                            limit = candidate.len();
                            std::mem::swap(&mut candidate, &mut best);
                        }
                        if matches!(
                            experiment,
                            RangeExperiment::Direction | RangeExperiment::Music
                        ) && direction::encode(block, channels, limit, &mut candidate)
                        {
                            selected = Some(DIRECTION_RANGE);
                            std::mem::swap(&mut candidate, &mut best);
                        }
                    }
                    if matches!(
                        experiment,
                        RangeExperiment::Calibrated | RangeExperiment::Music
                    ) {
                        let has_entropy = match mode[0] {
                            STEREO_RANGE => stereo_decoder
                                .calibrated_candidate(payload, &mut candidate)
                                .is_some(),
                            ADAPTIVE_RANGE | LPC_RANGE => decoder.calibrated_candidate(
                                payload,
                                mode[0] == LPC_RANGE,
                                &mut candidate,
                            ),
                            _ => false,
                        };
                        if has_entropy && (selected.is_none() || candidate.len() < best.len()) {
                            selected = Some(mode[0]);
                            std::mem::swap(&mut candidate, &mut best);
                        }
                    }
                    if let Some(kind) = selected {
                        write_record(writer, kind, length, &best)?;
                    } else {
                        write_record(writer, mode[0], length, payload)?;
                    }
                } else if matches!(experiment, RangeExperiment::Regression) {
                    let channels = match (mode[0], payload) {
                        (STEREO_RANGE, _) => Some(2),
                        (ADAPTIVE_RANGE | LPC_RANGE, [channels @ (1 | 2), 2, ..]) => {
                            Some(usize::from(*channels))
                        }
                        _ => None,
                    };
                    let has_regression = channels.is_some_and(|channels| {
                        regression::encode(block, channels, packed_length, &mut best)
                    });
                    let has_entropy = match mode[0] {
                        STEREO_RANGE => stereo_decoder
                            .entropy_candidate(payload, &mut candidate)
                            .is_some(),
                        ADAPTIVE_RANGE | LPC_RANGE => {
                            decoder.entropy_candidate(payload, mode[0] == LPC_RANGE, &mut candidate)
                        }
                        _ => false,
                    };
                    if has_entropy && (!has_regression || candidate.len() < best.len()) {
                        write_record(writer, mode[0], length, &candidate)?;
                    } else if has_regression {
                        write_record(writer, REGRESSION_RANGE, length, &best)?;
                    } else {
                        write_record(writer, mode[0], length, payload)?;
                    }
                } else if range_record
                    && matches!(experiment, RangeExperiment::Channels)
                    && payload.starts_with(&[2, 2])
                {
                    if stereo_encoder.encode(block, packed_length, &mut best) {
                        write_record(writer, STEREO_RANGE, length, &best)?;
                    } else {
                        write_record(writer, mode[0], length, payload)?;
                    }
                } else if range_record && matches!(experiment, RangeExperiment::Predictors) {
                    let mut winning_size = packed_length;
                    for predictor in [45, 48, 54, 56, 61] {
                        if mode[0] == ADAPTIVE_RANGE && payload[2] == predictor {
                            continue;
                        }
                        if long_encoder.encode_range_edge(
                            block,
                            [payload[0], payload[1]],
                            predictor,
                            payload[3],
                            winning_size,
                            &mut candidate,
                        ) {
                            winning_size = candidate.len();
                            std::mem::swap(&mut candidate, &mut best);
                        }
                    }
                    if winning_size < packed_length {
                        write_record(writer, ADAPTIVE_RANGE, length, &best)?;
                    } else {
                        write_record(writer, mode[0], length, payload)?;
                    }
                } else if range_record
                    && decoder.refine_range(
                        payload,
                        mode[0] == LPC_RANGE,
                        experiment,
                        &mut candidate,
                        &mut best,
                    )
                {
                    write_record(writer, mode[0], length, &best)?;
                } else {
                    write_record(writer, mode[0], length, payload)?;
                }
            } else if let Recode::Long(taps) = *recode {
                if matches!(mode[0], ADAPTIVE_RANGE | LPC_RANGE)
                    && long_encoder.encode_long_range(
                        block,
                        [buffer[0], buffer[1]],
                        taps,
                        packed_length,
                        &mut candidate,
                        &mut best,
                    )
                {
                    write_record(writer, ADAPTIVE_RANGE, length, &best)?;
                } else {
                    write_record(writer, mode[0], length, &buffer[..packed_length])?;
                }
            } else if let Some(linear) =
                decoder.recode_range(packed_length, &mut candidate, &mut best)
            {
                let kind = if linear { LPC_RANGE } else { ADAPTIVE_RANGE };
                write_record(writer, kind, length, &best)?;
            } else {
                write_record(writer, mode[0], length, &buffer[..packed_length])?;
            }
        }
        if carry_history && range_record {
            decoder.finish_range();
        }
        remaining -= length as u64;
    }
    let mut expected = [0; 32];
    input.read_exact(&mut expected)?;
    let sha256: [u8; 32] = hash.finalize().into();
    if remaining != 0 || expected != sha256 {
        return Err(invalid("original file length or SHA-256 mismatch"));
    }
    if input.read(&mut [0])? != 0 {
        return Err(invalid("unexpected bytes after archive trailer"));
    }
    if let Some((writer, _)) = recoded {
        if let Some(search) = &mut codebook_search {
            search.flush(writer)?;
        }
        if let Some(search) = &mut mixed_search {
            search.flush(writer)?;
        }
        if let Some(boundary_search) = &mut boundary_search {
            boundary_search.flush(writer)?;
        }
        writer.write_all(&[END])?;
        writer.write_all(&expected)?;
    }
    Ok(ArchiveInfo {
        original_bytes,
        sha256,
        raw_blocks,
        rice_blocks,
        partitioned_blocks,
        lpc_blocks,
        pitch_blocks,
        recursive_blocks,
        pitch_recursive_blocks,
        adaptive_predictor_blocks,
        causal_golomb_blocks,
        packed_rice_blocks,
        range_blocks,
    })
}

#[cfg(target_arch = "wasm32")]
mod wasm;

#[cfg(any(target_arch = "wasm32", test))]
fn fits_wasm_limit(bytes: u64) -> bool {
    bytes <= 512 * 1024 * 1024
}

#[test]
fn wasm_size_limit_is_inclusive() {
    assert!(fits_wasm_limit(536_870_912));
    assert!(!fits_wasm_limit(536_870_913));
    assert!(!fits_wasm_limit(u64::MAX));
}

/// Encode a complete WAV using the default fixed predictor.
pub fn compress_wav_bytes(wav: &[u8]) -> io::Result<Vec<u8>> {
    let mut archive = Vec::new();
    encode(&mut io::Cursor::new(wav), &mut archive, false)?;
    Ok(archive)
}

/// Restore the original bytes only after full archive validation.
/// Use streaming decode for large files. The Wasm API limits output to 512 MiB.
pub fn decompress_mnimi_bytes(mut archive: &[u8]) -> io::Result<Vec<u8>> {
    #[cfg(target_arch = "wasm32")]
    if let Some(size) = archive.get(8..16)
        && !fits_wasm_limit(u64::from_le_bytes(size.try_into().unwrap()))
    {
        return Err(io::Error::other("Wasm output limit exceeded"));
    }
    let mut wav = Vec::new();
    decode(&mut archive, &mut wav)?;
    Ok(wav)
}
