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
        (6, 99),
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
