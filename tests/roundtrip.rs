use mnimi::{decode, encode};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{Cursor, sink};
use std::process::Command;

fn chunk(id: &[u8; 4], bytes: &[u8], output: &mut Vec<u8>) {
    output.extend_from_slice(id);
    output.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    output.extend_from_slice(bytes);
    if !bytes.len().is_multiple_of(2) {
        output.push(0xa7);
    }
}

fn wave(channels: u16, width: u16, samples: &[u8], extensible: bool) -> Vec<u8> {
    let sample_rate = 48_000u32;
    let align = channels * width;
    let mut fmt = Vec::new();
    fmt.extend_from_slice(&if extensible { 0xfffeu16 } else { 1 }.to_le_bytes());
    fmt.extend_from_slice(&channels.to_le_bytes());
    fmt.extend_from_slice(&sample_rate.to_le_bytes());
    fmt.extend_from_slice(&(sample_rate * u32::from(align)).to_le_bytes());
    fmt.extend_from_slice(&align.to_le_bytes());
    fmt.extend_from_slice(&(width * 8).to_le_bytes());
    if extensible {
        fmt.extend_from_slice(&22u16.to_le_bytes());
        fmt.extend_from_slice(&(width * 8 - 1).to_le_bytes());
        fmt.extend_from_slice(&0u32.to_le_bytes());
        fmt.extend_from_slice(&[
            1, 0, 0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71,
        ]);
    }
    let mut bytes = b"RIFF\0\0\0\0WAVE".to_vec();
    chunk(b"JUNK", b"odd", &mut bytes);
    chunk(b"data", samples, &mut bytes);
    chunk(b"fmt ", &fmt, &mut bytes);
    chunk(b"zzzz", b"opaque", &mut bytes);
    let riff_size = bytes.len() as u32 - 8;
    bytes[4..8].copy_from_slice(&riff_size.to_le_bytes());
    bytes.extend_from_slice(b"trailing bytes");
    bytes
}

fn archive(source: &[u8], store: bool) -> Vec<u8> {
    let mut bytes = Vec::new();
    let digest = encode(&mut Cursor::new(source), &mut bytes, store).unwrap();
    assert_eq!(digest, <[u8; 32]>::from(Sha256::digest(source)));
    bytes
}

fn restore(input: &[u8], packed: &[u8]) -> mnimi::ArchiveInfo {
    let mut restored = Vec::new();
    let info = decode(&mut Cursor::new(packed), &mut restored).unwrap();
    assert_eq!(restored, input);
    assert_eq!(info.sha256, <[u8; 32]>::from(Sha256::digest(input)));
    info
}

#[test]
fn preserves_headers_unknown_chunks_padding_trailer_and_all_pcm_widths() {
    for width in 1..=4u16 {
        for channels in [1, 2, 6, 32] {
            let mut samples = Vec::new();
            for frame in 0..5_001i32 {
                for channel in 0..i32::from(channels) {
                    let value = (frame / 16 + channel * 4) % 102 - 51;
                    samples.extend_from_slice(&value.to_le_bytes()[..usize::from(width)]);
                }
            }
            for extensible in [false, true] {
                let input = wave(channels, width, &samples, extensible);
                let packed = archive(&input, false);
                assert!(
                    packed.len() < input.len(),
                    "width {width}, channels {channels}"
                );
                assert!(restore(&input, &packed).rice_blocks > 1);
                assert_eq!(archive(&input, false), packed);
            }
        }
    }
}

#[test]
fn round_trips_extremes_and_impulses() {
    let samples: Vec<u8> = [i32::MIN, i32::MAX, 0, 0, -1, 1]
        .into_iter()
        .cycle()
        .take(16_006)
        .flat_map(i32::to_le_bytes)
        .collect();
    let input = wave(2, 4, &samples, true);
    restore(&input, &archive(&input, false));
}

#[test]
fn noisy_audio_uses_raw_blocks() {
    let mut state = 0xf00d_u32;
    let samples: Vec<u8> = (0..4096)
        .flat_map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state.to_le_bytes()
        })
        .collect();
    let input = wave(1, 4, &samples, false);
    let info = restore(&input, &archive(&input, false));
    assert_eq!((info.raw_blocks, info.rice_blocks), (3, 0));
}

#[test]
fn adaptive_mode_splits_when_smaller_and_keeps_version_one_restore() {
    let mut state = 0xf00d_u32;
    let samples: Vec<u8> = (0..4096)
        .flat_map(|frame| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let sample = if frame < 2048 { 0 } else { state as i16 };
            sample.to_le_bytes()
        })
        .collect();
    let input = wave(1, 2, &samples, false);
    let fixed = archive(&input, false);
    let mut adaptive = Vec::new();
    mnimi::encode_with(
        &mut Cursor::new(&input),
        &mut adaptive,
        mnimi::Compression::Adaptive,
    )
    .unwrap();
    assert!(adaptive.len() < fixed.len());
    assert_eq!(&adaptive[..8], &fixed[..8]);
    assert!(restore(&input, &adaptive).rice_blocks > 0);
}

#[test]
fn partitioned_rice_restores_and_rejects_invalid_settings() {
    let mut state = 0x9eed_u32;
    let samples: Vec<u8> = (0..4097)
        .flat_map(|frame| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let noise = if (frame / 256) % 2 == 0 { 7 } else { 4095 };
            let value = (frame * 3) as i16 + (state & noise) as i16;
            [value, -value].into_iter().flat_map(i16::to_le_bytes)
        })
        .collect();
    let input = wave(2, 2, &samples, true);
    let mut packed = Vec::new();
    mnimi::encode_with(
        &mut Cursor::new(&input),
        &mut packed,
        mnimi::Compression::Partitioned,
    )
    .unwrap();
    assert_eq!(packed[6], 2);
    assert!(packed.len() < archive(&input, false).len());
    assert!(restore(&input, &packed).partitioned_blocks > 0);
    let first_raw_len = u32::from_le_bytes(packed[17..21].try_into().unwrap()) as usize;
    let first_partition = 21 + first_raw_len;
    assert_eq!(packed[first_partition], 3);
    for (offset, value) in [
        (6, 1),
        (first_partition + 12, 7),
        (first_partition + 13, 37),
    ] {
        let mut invalid = packed.clone();
        invalid[offset] = value;
        assert!(decode(&mut Cursor::new(invalid), &mut sink()).is_err());
    }
}

#[test]
fn integer_lpc_keeps_whole_wav_and_validates_coefficients() {
    let (mut previous, mut older, mut state) = (0_i64, 0_i64, 0x532e_u32);
    let samples: Vec<u8> = (0..8193)
        .flat_map(|i| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let noise = if i < 3072 { 63 } else { 255 };
            let impulse = if i % 47 == 0 { 100_000 } else { 0 };
            let value = ((6800 * previous - 3600 * older) >> 12) + (state & noise) as i64 + impulse;
            (older, previous) = (previous, value);
            [
                (value as i32).to_le_bytes(),
                (-(value as i32)).to_le_bytes(),
            ]
            .into_iter()
            .flatten()
        })
        .collect();
    let input = wave(2, 4, &samples, true);
    let mut packed = Vec::new();
    mnimi::encode_with(
        &mut Cursor::new(&input),
        &mut packed,
        mnimi::Compression::Linear,
    )
    .unwrap();
    assert_eq!(packed[6], 3);
    assert!(restore(&input, &packed).lpc_blocks > 0);

    let mut partitioned = Vec::new();
    mnimi::encode_with(
        &mut Cursor::new(&input),
        &mut partitioned,
        mnimi::Compression::Partitioned,
    )
    .unwrap();
    assert!(packed.len() < partitioned.len());

    let raw_len = u32::from_le_bytes(packed[17..21].try_into().unwrap()) as usize;
    let record = 21 + raw_len;
    assert_eq!(packed[record], 4);
    let coefficient_offset = record + 13 + (1usize << packed[record + 12]);
    let mut old_version = packed.clone();
    old_version[6] = 2;
    assert!(decode(&mut Cursor::new(old_version), &mut sink()).is_err());
    packed[coefficient_offset..coefficient_offset + 4].copy_from_slice(&[255, 127, 255, 127]);
    assert_eq!(
        decode(&mut Cursor::new(packed), &mut sink())
            .unwrap_err()
            .to_string(),
        "invalid Rice-coded block"
    );
}

#[test]
fn pitch_prediction_restores_periodic_residuals_and_rejects_invalid_lags() {
    let mut state = 0x72b9_u32;
    let excitation: Vec<i64> = (0..240)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            i64::from(state & 1023) - 512
        })
        .collect();
    let (mut previous, mut older) = (0_i64, 0_i64);
    let samples: Vec<u8> = (0..8193)
        .flat_map(|index| {
            let value =
                ((6800 * previous - 3600 * older) >> 12) + excitation[index % excitation.len()];
            (older, previous) = (previous, value);
            (value as i16).to_le_bytes()
        })
        .collect();
    let input = wave(1, 2, &samples, false);
    let compress = |mode| {
        let mut encoded = Vec::new();
        mnimi::encode_with(&mut Cursor::new(&input), &mut encoded, mode).unwrap();
        encoded
    };
    let mut packed = compress(mnimi::Compression::Pitch);
    assert_eq!(packed[6], 4);
    assert!(restore(&input, &packed).pitch_blocks > 0);
    assert!(packed.len() < compress(mnimi::Compression::Linear).len());

    let raw_len = u32::from_le_bytes(packed[17..21].try_into().unwrap()) as usize;
    let record = 21 + raw_len;
    assert_eq!(packed[record], 5);
    let pitch_offset =
        record + 13 + (1usize << packed[record + 12]) + 2 * usize::from(packed[record + 11]);
    let mut old_version = packed.clone();
    old_version[6] = 3;
    assert!(decode(&mut Cursor::new(old_version), &mut sink()).is_err());
    packed[pitch_offset + 1..pitch_offset + 3].copy_from_slice(&u16::MAX.to_le_bytes());
    assert_eq!(
        decode(&mut Cursor::new(packed), &mut sink())
            .unwrap_err()
            .to_string(),
        "invalid Rice-coded block"
    );
}

#[test]
fn recursive_rice_preserves_lpc_outliers_and_checks_parameters() {
    let (mut previous, mut older, mut state) = (0_i64, 0_i64, 0xd7af_u32);
    let samples: Vec<u8> = (0..8093)
        .flat_map(|i| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let noise = i64::from(state & 7) - 4;
            let impulse = if i % 71 == 0 { 1600 } else { 0 };
            let value = ((6800 * previous - 3600 * older) >> 12) + noise + impulse;
            (older, previous) = (previous, value);
            (value as i16).to_le_bytes()
        })
        .collect();
    let input = wave(1, 2, &samples, false);
    let compress = |mode| {
        let mut packed = Vec::new();
        mnimi::encode_with(&mut Cursor::new(&input), &mut packed, mode).unwrap();
        packed
    };
    let packed = compress(mnimi::Compression::Recursive);
    assert_eq!(packed[6], 5);
    assert!(restore(&input, &packed).recursive_blocks > 0);
    assert!(packed.len() < compress(mnimi::Compression::Linear).len());

    let raw_len = u32::from_le_bytes(packed[17..21].try_into().unwrap()) as usize;
    let record = 21 + raw_len;
    assert_eq!(packed[record], 6);
    for (offset, replacement) in [(6, 4), (record + 13, 255)] {
        let mut invalid = packed.clone();
        invalid[offset] = replacement;
        assert!(decode(&mut Cursor::new(invalid), &mut sink()).is_err());
    }
}

#[test]
fn adaptive_predictor_restores_and_validates_record_settings() {
    use mnimi::{Compression, LpcBlock, LpcCoding};

    let mut phase = 0.0f64;
    let samples: Vec<u8> = (0..8_197)
        .flat_map(|frame| {
            phase += 0.05 + f64::from(frame % 1024) * 0.0006;
            ((phase.sin() * 14_000.0) as i16).to_le_bytes()
        })
        .collect();
    let input = wave(1, 2, &samples, true);
    let mut packed = Vec::new();
    mnimi::encode_with(
        &mut Cursor::new(&input),
        &mut packed,
        Compression::CodedBlocks(LpcBlock::Grid(512), LpcCoding::Adaptive),
    )
    .unwrap();
    assert_eq!(packed[6], 7);
    assert!(restore(&input, &packed).adaptive_predictor_blocks > 0);

    let mut record = 16;
    while packed[record] != 8 {
        let length_offset = record + if packed[record] == 1 { 1 } else { 5 };
        let length =
            u32::from_le_bytes(packed[length_offset..length_offset + 4].try_into().unwrap());
        record = length_offset + 4 + length as usize;
    }
    let count = 1usize << packed[record + 12];
    for (offset, replacement) in [
        (6, 6),
        (record + 11, 255),
        (record + 12, 255),
        (record + 13, 37),
        (record + 13 + count, 65),
    ] {
        let mut bad = packed.clone();
        bad[offset] = replacement;
        assert!(decode(&mut Cursor::new(bad), &mut sink()).is_err());
    }
}

#[test]
fn ensemble_retains_the_smallest_record_candidate_and_restores() {
    use mnimi::{Compression, LpcBlock, LpcCoding};

    let mut phase = 0.0f64;
    let samples: Vec<u8> = (0..321)
        .flat_map(|frame| {
            phase += 0.08 + f64::from(frame % 128) * 0.002;
            ((phase.sin() * 14_000.0) as i16).to_le_bytes()
        })
        .collect();
    let input = wave(1, 2, &samples, true);
    let encode = |coding| {
        let mut packed = Vec::new();
        mnimi::encode_with(
            &mut Cursor::new(&input),
            &mut packed,
            Compression::CodedBlocks(LpcBlock::WideMidpoint(32_768), coding),
        )
        .unwrap();
        assert_eq!(packed[6], 10);
        restore(&input, &packed);
        packed.len()
    };
    let ensemble = encode(LpcCoding::Ensemble);
    for coding in [
        LpcCoding::AdaptiveExpanded,
        LpcCoding::Causal,
        LpcCoding::Packed,
    ] {
        assert!(ensemble <= encode(coding));
    }
}

#[test]
fn range_recoding_preserves_the_frozen_archive_and_wav() {
    use mnimi::{Compression, LongTaps, LpcBlock, LpcCoding};

    let mut phase = 0.0f64;
    let samples: Vec<u8> = (0..913)
        .flat_map(|frame| {
            phase += 0.08 + f64::from(frame % 128) * 0.002;
            ((phase.sin() * 14_000.0) as i16).to_le_bytes()
        })
        .collect();
    let input = wave(1, 2, &samples, true);
    let mut frozen = Vec::new();
    mnimi::encode_with(
        &mut Cursor::new(&input),
        &mut frozen,
        Compression::CodedBlocks(LpcBlock::WideMidpoint(32_768), LpcCoding::Ensemble),
    )
    .unwrap();
    let mut recoded = Vec::new();
    mnimi::recode_range(&mut Cursor::new(&frozen), &mut recoded).unwrap();
    assert_eq!(recoded[6], 11);
    assert!(recoded.len() <= frozen.len());
    assert!(restore(&input, &recoded).range_blocks > 0);
    for taps in [LongTaps::Taps256, LongTaps::Taps512] {
        let mut longer = Vec::new();
        mnimi::recode_long_range(&mut Cursor::new(&recoded), &mut longer, taps).unwrap();
        assert_eq!(longer[6], 12);
        assert!(longer.len() <= recoded.len());
        restore(&input, &longer);
    }
    let last = frozen.len() - 1;
    frozen[last] ^= 1;
    assert!(mnimi::recode_range(&mut Cursor::new(&frozen), &mut sink()).is_err());
    recoded[6] = 10;
    assert!(decode(&mut Cursor::new(recoded), &mut sink()).is_err());
}

#[test]
fn stereo_refinement_writes_a_versioned_record_and_preserves_metadata() {
    use mnimi::{Compression, LpcBlock, LpcCoding, RangeExperiment};

    let mut phase = 0.0f64;
    let samples: Vec<u8> = (0..3_073)
        .flat_map(|frame| {
            phase += 0.08 + f64::from(frame % 128) * 0.002;
            let left = (phase.sin() * 14_000.0) as i16;
            [left, left + (frame % 3) as i16 - 1].map(i16::to_le_bytes)
        })
        .flatten()
        .collect();
    let input = wave(2, 2, &samples, true);
    let mut archive = Vec::new();
    mnimi::encode_with(
        &mut Cursor::new(&input),
        &mut archive,
        Compression::CodedBlocks(LpcBlock::WideMidpoint(32_768), LpcCoding::Ensemble),
    )
    .unwrap();
    let mut ranged = Vec::new();
    mnimi::recode_range(&mut Cursor::new(archive), &mut ranged).unwrap();
    let mut reblocked = Vec::new();
    mnimi::reblock_range_four(&mut Cursor::new(ranged), &mut reblocked).unwrap();
    let mut baseline = Vec::new();
    mnimi::refine_range(
        &mut Cursor::new(reblocked),
        &mut baseline,
        RangeExperiment::Lifting,
    )
    .unwrap();
    let mut refined = Vec::new();
    mnimi::refine_range(
        &mut Cursor::new(&baseline),
        &mut refined,
        RangeExperiment::Channels,
    )
    .unwrap();
    assert_eq!(refined[6], 17);
    assert!(refined.len() < baseline.len());
    restore(&input, &refined);
    let mut regression = Vec::new();
    mnimi::refine_range(
        &mut Cursor::new(&refined),
        &mut regression,
        RangeExperiment::Regression,
    )
    .unwrap();
    assert_eq!(regression[6], 18);
    assert!(regression.len() <= refined.len());
    restore(&input, &regression);
    refined[6] = 16;
    assert!(decode(&mut Cursor::new(refined), &mut sink()).is_err());
}

#[test]
fn combined_adaptive_records_restore_and_validate_pitch_and_rice_settings() {
    use mnimi::{Compression, LpcBlock, LpcCoding};

    let mut state = 0x72b9_u32;
    let excitation: Vec<i64> = (0..146)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            i64::from(state & 511) - 256
        })
        .collect();
    let (mut previous, mut older) = (0_i64, 0_i64);
    let samples: Vec<u8> = (0..8_193)
        .flat_map(|frame| {
            let impulse = if frame % 71 == 0 { 600 } else { 0 };
            let value = ((6800 * previous - 3600 * older) >> 12)
                + excitation[frame % excitation.len()]
                + impulse;
            (older, previous) = (previous, value);
            (value as i16).to_le_bytes()
        })
        .collect();
    let input = wave(1, 2, &samples, true);
    let compress = |mode| {
        let mut packed = Vec::new();
        mnimi::encode_with(&mut Cursor::new(&input), &mut packed, mode).unwrap();
        packed
    };
    let layout = LpcBlock::Dense(1024);
    let packed = compress(Compression::CodedBlocks(layout, LpcCoding::Combined));
    assert_eq!(packed[6], 6);
    assert!(restore(&input, &packed).pitch_recursive_blocks > 0);
    for coding in [LpcCoding::Pitch, LpcCoding::Recursive] {
        let control = compress(Compression::CodedBlocks(layout, coding));
        assert!(packed.len() <= control.len());
        restore(&input, &control);
    }

    let mut record = 16;
    while packed[record] != 7 {
        let raw = packed[record] == 1;
        let start = record + if raw { 1 } else { 5 };
        let length = u32::from_le_bytes(packed[start..start + 4].try_into().unwrap()) as usize;
        record = start + 4 + length;
    }
    let count = 1usize << packed[record + 12];
    let parameter_offset = record + 13;
    let pitch_offset = parameter_offset + count + 2 * usize::from(packed[record + 11]);
    for (offset, replacement) in [(6, 5), (parameter_offset, 255), (pitch_offset, 0)] {
        let mut invalid = packed.clone();
        invalid[offset] = replacement;
        assert!(decode(&mut Cursor::new(invalid), &mut sink()).is_err());
    }
    let mut invalid = packed;
    for parameter in &mut invalid[parameter_offset..parameter_offset + count] {
        *parameter &= 63;
    }
    assert!(decode(&mut Cursor::new(invalid), &mut sink()).is_err());
}

#[test]
fn lpc_layouts_keep_version_three_and_restore_pcm_with_partial_tail() {
    use mnimi::{Compression, LpcBlock};

    let mut state = 0x4d6b_u32;
    let samples: Vec<u8> = (0..4_713)
        .flat_map(|frame| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let value = if (2048..4096).contains(&frame) {
                state as i16
            } else {
                (frame % 32) as i16
            };
            [value.to_le_bytes(), value.wrapping_neg().to_le_bytes()]
                .into_iter()
                .flatten()
        })
        .collect();
    let input = wave(2, 2, &samples, true);
    let compress = |mode| {
        let mut packed = Vec::new();
        mnimi::encode_with(&mut Cursor::new(&input), &mut packed, mode).unwrap();
        packed
    };
    let baseline = compress(Compression::Linear);
    assert_eq!(
        baseline,
        compress(Compression::LinearBlocks(LpcBlock::Fixed(4096)))
    );
    for layout in [
        LpcBlock::Midpoint,
        LpcBlock::Dyadic(256),
        LpcBlock::Dyadic(512),
        LpcBlock::Dyadic(1024),
        LpcBlock::Grid(256),
        LpcBlock::Grid(512),
        LpcBlock::Grid(1024),
        LpcBlock::Dense(256),
        LpcBlock::Dense(512),
        LpcBlock::Dense(1024),
        LpcBlock::Signal(2),
        LpcBlock::Signal(4),
    ] {
        let packed = compress(Compression::LinearBlocks(layout));
        assert_eq!(packed[6], 3);
        assert!(packed.len() < baseline.len(), "{layout:?}");
        restore(&input, &packed);
    }
    for frames in [128, 8192, 16_384] {
        let packed = compress(Compression::LinearBlocks(LpcBlock::Fixed(frames)));
        restore(&input, &packed);
    }
    let mut invalid = Vec::new();
    assert!(
        mnimi::encode_with(
            &mut Cursor::new(input),
            &mut invalid,
            Compression::LinearBlocks(LpcBlock::Fixed(0))
        )
        .is_err()
    );
    assert!(invalid.is_empty());
}

#[test]
fn zero_length_data_and_verbatim_files() {
    let wav = wave(1, 2, &[], false);
    restore(&wav, &archive(&wav, false));
    for input in [&b""[..], &b"non-WAV source\0"[..]] {
        restore(input, &archive(input, true));
    }
}

#[test]
fn malformed_or_unsupported_wav_is_rejected_without_store() {
    let mut malformed = wave(1, 2, &[1, 2], false);
    malformed[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    let partial_frame = wave(1, 2, &[1], false);
    let mut bad_guid = wave(1, 2, &[1, 2], true);
    let fmt = bad_guid.windows(4).position(|v| v == b"fmt ").unwrap();
    bad_guid[fmt + 8 + 24] = 3;
    for input in [
        &b""[..],
        b"not a WAV",
        &malformed,
        &partial_frame,
        &bad_guid,
    ] {
        assert!(encode(&mut Cursor::new(input), &mut sink(), false).is_err());
        restore(input, &archive(input, true));
    }
}

#[test]
fn manually_encoded_rice_record_is_stable() {
    let samples = [0; 16];
    let mut golden = b"MNIMI\0\x01\0".to_vec();
    golden.extend_from_slice(&16u64.to_le_bytes());
    golden.extend_from_slice(&[2, 16, 0, 0, 0, 5, 0, 0, 0, 1, 2, 0, 0, 255, 0]);
    golden.extend_from_slice(&Sha256::digest(samples));
    assert_eq!(restore(&samples, &golden).rice_blocks, 1);
    let wav = wave(1, 2, &samples, false);
    assert!(
        archive(&wav, false)
            .windows(14)
            .any(|bytes| bytes == &golden[16..30])
    );
}

#[test]
fn catches_truncation_and_invalid_headers_payloads_and_digests() {
    let source = wave(1, 2, &[0; 128], false);
    let valid = archive(&source, false);
    for end in 0..valid.len() {
        assert!(decode(&mut Cursor::new(&valid[..end]), &mut sink()).is_err());
    }
    for (offset, replacement) in [
        (6, u8::MAX), // Unsupported archive version.
        (16, 0xff),
        (20, 0xff),
        (22, b'X'),
        (valid.len() - 1, valid[valid.len() - 1] ^ 1),
    ] {
        let mut corrupt = valid.clone();
        corrupt[offset] = replacement;
        assert!(decode(&mut Cursor::new(corrupt), &mut sink()).is_err());
    }
    let mut appended = valid;
    appended.push(0);
    assert!(decode(&mut Cursor::new(appended), &mut sink()).is_err());
}

#[test]
fn rejects_noncanonical_or_overflowing_rice_records() {
    for payload in [
        vec![1, 2, 0, 0, 0xff, 0],           // Extra full padding byte.
        vec![1, 2, 0, 1, 0x55],              // Too few bits.
        vec![1, 2, 0, 36, 3, 0, 0, 0, 0, 0], // Decoded sample is out of range.
        vec![255, 2, 0, 0, 0xff],
    ] {
        let mut input = b"MNIMI\0\x01\0".to_vec();
        input.extend_from_slice(&16u64.to_le_bytes());
        input.push(2);
        input.extend_from_slice(&16u32.to_le_bytes());
        input.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        input.extend_from_slice(&payload);
        input.push(0);
        input.extend_from_slice(&Sha256::digest([0; 16]));
        assert!(decode(&mut Cursor::new(input), &mut sink()).is_err());
    }
}

#[test]
fn an_oversized_declaration_cannot_allocate_a_large_block() {
    let mut input = b"MNIMI\0\x01\0".to_vec();
    input.extend_from_slice(&u64::MAX.to_le_bytes());
    input.push(1);
    input.extend_from_slice(&u32::MAX.to_le_bytes());
    let error = decode(&mut Cursor::new(input), &mut sink()).unwrap_err();
    assert_eq!(error.to_string(), "invalid decoded block length");
}

#[test]
fn cli_round_trip_and_no_overwrites_or_corrupt_partial_outputs() {
    let dir = tempfile::tempdir().unwrap();
    let cli = env!("CARGO_BIN_EXE_mnimi");
    let source = wave(1, 2, &[0; 10_024], false);
    fs::write(dir.path().join("会議 recording.wav"), &source).unwrap();
    let run = |args: &[&str]| {
        Command::new(cli)
            .current_dir(dir.path())
            .args(args)
            .output()
            .unwrap()
    };
    let result = run(&["compress", "会議 recording.wav"]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(run(&["verify", "会議 recording.mnimi"]).status.success());
    assert!(run(&["inspect", "会議 recording.mnimi"]).status.success());
    let original_archive = fs::read(dir.path().join("会議 recording.mnimi")).unwrap();
    assert!(!run(&["compress", "会議 recording.wav"]).status.success());
    assert_eq!(
        fs::read(dir.path().join("会議 recording.mnimi")).unwrap(),
        original_archive
    );
    assert!(
        !run(&["decompress", "会議 recording.mnimi"])
            .status
            .success()
    );
    assert_eq!(
        fs::read(dir.path().join("会議 recording.wav")).unwrap(),
        source
    );
    assert!(
        run(&["decompress", "会議 recording.mnimi", "-o", "restored.wav"])
            .status
            .success()
    );
    assert_eq!(fs::read(dir.path().join("restored.wav")).unwrap(), source);

    let path = dir.path().join("bad.mnimi");
    fs::write(path, &original_archive[..original_archive.len() - 1]).unwrap();
    assert!(!run(&["decompress", "bad.mnimi"]).status.success());
    assert!(!dir.path().join("bad.wav").exists());
    assert!(!fs::read_dir(dir.path()).unwrap().any(|entry| {
        entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .ends_with(".tmp")
    }));
}

#[test]
fn concurrent_publication_of_same_archive_keeps_one_complete_copy() {
    let dir = tempfile::tempdir().unwrap();
    let source = wave(2, 2, &[0; 400_000], false);
    fs::write(dir.path().join("input.wav"), &source).unwrap();
    let spawn = || {
        Command::new(env!("CARGO_BIN_EXE_mnimi"))
            .current_dir(dir.path())
            .args(["compress", "input.wav"])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .unwrap()
    };
    let (mut first, mut second) = (spawn(), spawn());
    assert_ne!(
        first.wait().unwrap().success(),
        second.wait().unwrap().success()
    );
    restore(&source, &fs::read(dir.path().join("input.mnimi")).unwrap());
}

#[test]
fn memory_api_matches_stream_and_rejects_corruption() {
    let wav = wave(1, 2, &[0; 4096], false);
    let mut expected = Vec::new();
    encode(&mut Cursor::new(&wav), &mut expected, false).unwrap();
    let mut archive = mnimi::compress_wav_bytes(&wav).unwrap();
    assert_eq!(archive, expected);
    assert_eq!(mnimi::decompress_mnimi_bytes(&archive).unwrap(), wav);
    *archive.last_mut().unwrap() ^= 1;
    assert!(mnimi::decompress_mnimi_bytes(&archive).is_err());
    assert!(mnimi::compress_wav_bytes(b"bad").is_err());
}
