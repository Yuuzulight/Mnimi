//! Streaming encoder and decoder for the Mnimi v0.1 archive format.
mod rice;
mod wav;

use sha2::{Digest, Sha256};
use std::io::{self, Read, Seek, SeekFrom, Write};

const MAGIC: &[u8; 8] = b"MNIMI\0\x01\0";
const BLOCK_LIMIT: usize = 65_536;
const FRAMES_PER_BLOCK: usize = 4_096;
const END: u8 = 0;
const RAW: u8 = 1;
const RICE: u8 = 2;

/// Information about the reconstructed original file.
#[derive(Debug, PartialEq, Eq)]
pub struct ArchiveInfo {
    pub original_bytes: u64,
    pub sha256: [u8; 32],
    pub raw_blocks: u64,
    pub rice_blocks: u64,
}

/// Encoder choices that all produce the same version of the archive format.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Compression {
    Fixed,
    Adaptive,
    Store,
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn write_record(
    output: &mut impl Write,
    mode: u8,
    length: usize,
    payload: &[u8],
) -> io::Result<()> {
    output.write_all(&[mode])?;
    output.write_all(&(length as u32).to_le_bytes())?;
    if mode == RICE {
        output.write_all(&(payload.len() as u32).to_le_bytes())?;
    }
    output.write_all(payload)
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
    let length = input.seek(SeekFrom::End(0))?;
    input.rewind()?;
    let wave = if compression == Compression::Store {
        None
    } else {
        Some(wav::read(input, length)?)
    };
    input.rewind()?;
    output.write_all(MAGIC)?;
    output.write_all(&length.to_le_bytes())?;

    let mut encoder = rice::Encoder::default();
    let mut left_encoder = rice::Encoder::default();
    let mut right_encoder = rice::Encoder::default();
    let mut original = vec![0; BLOCK_LIMIT];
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
        let limit = pcm.map_or(BLOCK_LIMIT, |pcm| {
            let frame_bytes = pcm.frame_bytes();
            (BLOCK_LIMIT / frame_bytes).min(FRAMES_PER_BLOCK) * frame_bytes
        });
        let block_len = available.min(limit as u64) as usize;
        let block = &mut original[..block_len];
        input.read_exact(block)?;
        hash.update(&*block);
        let payload = pcm.and_then(|pcm| encoder.encode(block, pcm));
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
    let mut header = [0; 16];
    input.read_exact(&mut header)?;
    if &header[..8] != MAGIC {
        return Err(invalid("unknown Mnimi archive signature or version"));
    }
    let original_bytes = u64::from_le_bytes(header[8..].try_into().unwrap());
    let mut remaining = original_bytes;
    let mut raw_blocks = 0;
    let mut rice_blocks = 0;
    let mut hash = Sha256::new();
    let mut decoder = rice::Decoder::default();
    let mut buffer = vec![0; BLOCK_LIMIT];
    loop {
        let mut mode = [0];
        input.read_exact(&mut mode)?;
        if mode[0] == END {
            break;
        }
        let length = read_u32(input)?;
        if !(1..=BLOCK_LIMIT).contains(&length) || length as u64 > remaining {
            return Err(invalid("invalid decoded block length"));
        }
        let block = match mode[0] {
            RAW => {
                raw_blocks += 1;
                input.read_exact(&mut buffer[..length])?;
                &buffer[..length]
            }
            RICE => {
                rice_blocks += 1;
                let packed = read_u32(input)?;
                if !(5..length).contains(&packed) {
                    return Err(invalid("invalid Rice payload length"));
                }
                input.read_exact(&mut buffer[..packed])?;
                decoder
                    .decode(&buffer[..packed], length)
                    .ok_or_else(|| invalid("invalid Rice-coded block"))?
            }
            _ => return Err(invalid("unknown block type")),
        };
        hash.update(block);
        output.write_all(block)?;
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
    Ok(ArchiveInfo {
        original_bytes,
        sha256,
        raw_blocks,
        rice_blocks,
    })
}
