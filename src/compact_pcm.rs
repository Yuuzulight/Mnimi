//! Short framing for canonical mono PCM16 WAVs in a single causal record.
//!
//! ## v118 framing specification
//! The eight bytes `MNIMI 00 76 00` (ASCII prefix, hexadecimal suffix)
//! precede two little-endian u32 fields. Sample rate is 1..=2^31-1 Hz and
//! PCM byte length is even, from 64 through 3 MiB. The body ends with the
//! 32-byte SHA-256 of the complete WAV. Expand sparse coefficient rows as
//! specified by sparse_packet::expand before checking the record length.
//! The expanded record starts with layout 172 or 173 and contains at least
//! nine bytes and fewer bytes than the PCM. The expanded envelope uses
//! suffix 00 76 01, the standard raw 44-byte WAV header record, a single
//! causal refit record, END and the unchanged digest.
//!
//! After the v117 subtract extension, two pooled rows precede the range
//! stream. Each starts with a count (0..=32) and shift (0..=30), then
//! count pairs of feature index (0..=191) and signed i8 coefficient scaled
//! by 2^(-shift). The first count's high two bits select a 256 (0) or
//! 1024 (1) sample span. Other modes are invalid.
//!
//! For v117 and v118 regime records with Burg features, legacy encoders
//! may differ in binary32 asinh rounding. If native reconstruction fails,
//! retry once from the initial state with the compensated transform in
//! meeting_burg::compensated_asinh. Both profiles require exact range
//! termination and the same whole-WAV SHA-256.
use super::{CAUSAL_REFIT, END, MAGIC_V101, RAW, codebook, invalid};
use std::io::{self, Read};

pub(super) const MAGIC: &[u8; 8] = b"MNIMI\0\x66\0";

pub(super) const POOLED: &[u8; 8] = b"MNIMI\0\x76\0";
pub(super) const POOLED_RAW: &[u8; 8] = b"MNIMI\0\x76\x01";
pub(super) const SUBTRACT: &[u8; 8] = b"MNIMI\0\x75\0";
pub(super) const SUBTRACT_RAW: &[u8; 8] = b"MNIMI\0\x75\x01";
pub(super) const PACKET: &[u8; 8] = b"MNIMI\0\x74\0";
pub(super) const TRUST: &[u8; 8] = b"MNIMI\0\x73\0";
pub(super) const TRUST_RAW: &[u8; 8] = b"MNIMI\0\x73\x01";
pub(super) const WEIGHTED: &[u8; 8] = b"MNIMI\0\x72\0";
pub(super) const WEIGHTED_RAW: &[u8; 8] = b"MNIMI\0\x72\x01";
pub(super) const KERNEL: &[u8; 8] = b"MNIMI\0\x71\0";
pub(super) const KERNEL_RAW: &[u8; 8] = b"MNIMI\0\x71\x01";
pub(super) const ROTATE: &[u8; 8] = b"MNIMI\0\x70\0";
pub(super) const ROTATE_RAW: &[u8; 8] = b"MNIMI\0\x70\x01";
pub(super) const BANDS: &[u8; 8] = b"MNIMI\0\x6f\0";
pub(super) const BANDS_RAW: &[u8; 8] = b"MNIMI\0\x6f\x01";
pub(super) const JUMP: &[u8; 8] = b"MNIMI\0\x6e\0";
pub(super) const JUMP_RAW: &[u8; 8] = b"MNIMI\0\x6e\x01";
pub(super) const HYBRID: &[u8; 8] = b"MNIMI\0\x6d\0";
pub(super) const HYBRID_RAW: &[u8; 8] = b"MNIMI\0\x6d\x01";
pub(super) const JOINT: &[u8; 8] = b"MNIMI\0\x6c\0";
pub(super) const JOINT_RAW: &[u8; 8] = b"MNIMI\0\x6c\x01";
pub(super) const BEAM: &[u8; 8] = b"MNIMI\0\x6b\0";
pub(super) const BEAM_RAW: &[u8; 8] = b"MNIMI\0\x6b\x01";
pub(super) const PITCH: &[u8; 8] = b"MNIMI\0\x6a\0";
pub(super) const PITCH_RAW: &[u8; 8] = b"MNIMI\0\x6a\x01";
pub(super) const ATTENTION: &[u8; 8] = b"MNIMI\0\x69\0";
pub(super) const ATTENTION_RAW: &[u8; 8] = b"MNIMI\0\x69\x01";
pub(super) const CROSS: &[u8; 8] = b"MNIMI\0\x68\0";
pub(super) const CROSS_RAW: &[u8; 8] = b"MNIMI\0\x68\x01";
pub(super) const REGIME: &[u8; 8] = b"MNIMI\0\x67\0";
pub(super) const EXPANDED: &[u8; 8] = b"MNIMI\0\x67\x01";
fn fields(rate: u32, length: u32) -> io::Result<()> {
    if rate == 0
        || rate > u32::MAX / 2
        || !(64..=codebook::LIMIT).contains(&(length as usize))
        || !length.is_multiple_of(2)
    {
        return Err(invalid("invalid compact PCM fields"));
    }
    Ok(())
}

fn expand(rate: u32, length: u32, body: &[u8]) -> io::Result<Vec<u8>> {
    fields(rate, length)?;
    let n = body
        .len()
        .checked_sub(32)
        .ok_or_else(|| invalid("missing compact digest"))?;
    if !(9..length as usize).contains(&n) {
        return Err(invalid("invalid compact record size"));
    }
    let mut v = Vec::with_capacity(n + 107);
    v.extend(MAGIC_V101);
    v.extend((u64::from(length) + 44).to_le_bytes());
    v.push(RAW);
    v.extend(44u32.to_le_bytes());
    v.extend(b"RIFF");
    v.extend((length + 36).to_le_bytes());
    v.extend(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
    v.extend(rate.to_le_bytes());
    v.extend((rate * 2).to_le_bytes());
    v.extend(b"\x02\0\x10\0data");
    v.extend(length.to_le_bytes());
    v.push(CAUSAL_REFIT);
    v.extend(length.to_le_bytes());
    v.extend((n as u32).to_le_bytes());
    v.extend(&body[..n]);
    v.push(END);
    v.extend(&body[n..]);
    Ok(v)
}

pub(super) fn unpack(header: &[u8; 16], input: &mut impl Read) -> io::Result<Vec<u8>> {
    let rate = u32::from_le_bytes(header[8..12].try_into().unwrap());
    let length = u32::from_le_bytes(header[12..].try_into().unwrap());
    fields(rate, length)?;
    let mut body = Vec::new();
    input.take(u64::from(length) + 32).read_to_end(&mut body)?;
    let packet118 = &header[..8] == POOLED;
    let packet117 = &header[..8] == SUBTRACT;
    let mut normalized = *header;
    if &header[..8] == PACKET || packet117 || packet118 {
        super::sparse_packet::expand(&mut body)?;
        normalized[..8].copy_from_slice(TRUST);
    }
    let header = &normalized;
    let mut v = expand(rate, length, &body)?;
    if &header[..8] == TRUST
        || &header[..8] == WEIGHTED
        || &header[..8] == KERNEL
        || &header[..8] == ROTATE
        || &header[..8] == BANDS
        || &header[..8] == JUMP
        || &header[..8] == HYBRID
        || &header[..8] == JOINT
        || &header[..8] == BEAM
        || &header[..8] == PITCH
        || &header[..8] == ATTENTION
        || &header[..8] == REGIME
        || &header[..8] == CROSS
    {
        if !matches!(body[0], 172 | 173) {
            return Err(invalid("invalid regime record"));
        }
        v[..8].copy_from_slice(if packet118 {
            POOLED_RAW
        } else if packet117 {
            SUBTRACT_RAW
        } else if &header[..8] == TRUST {
            TRUST_RAW
        } else if &header[..8] == WEIGHTED {
            WEIGHTED_RAW
        } else if &header[..8] == KERNEL {
            KERNEL_RAW
        } else if &header[..8] == ROTATE {
            ROTATE_RAW
        } else if &header[..8] == BANDS {
            BANDS_RAW
        } else if &header[..8] == JUMP {
            JUMP_RAW
        } else if &header[..8] == HYBRID {
            HYBRID_RAW
        } else if &header[..8] == JOINT {
            JOINT_RAW
        } else if &header[..8] == BEAM {
            BEAM_RAW
        } else if &header[..8] == PITCH {
            PITCH_RAW
        } else if &header[..8] == ATTENTION {
            ATTENTION_RAW
        } else if &header[..8] == CROSS {
            CROSS_RAW
        } else {
            EXPANDED
        });
    }
    Ok(v)
}

/// Reframe a previously verified v101 archive without recomputing the audio stream.
/// Only accepts an exact canonical wrapper. Decode the result to verify its digest.
pub fn compact_pcm_archive(source: &[u8]) -> io::Result<Vec<u8>> {
    if !(116..codebook::LIMIT + 107).contains(&source.len()) || !source.starts_with(MAGIC_V101) {
        return Err(invalid(
            "expected one v101 PCM record and canonical WAV header",
        ));
    }
    let rate = u32::from_le_bytes(source[45..49].try_into().unwrap());
    let length = u32::from_le_bytes(source[61..65].try_into().unwrap());
    let mut v = Vec::with_capacity(source.len() - 59);
    v.extend(MAGIC);
    v.extend(rate.to_le_bytes());
    v.extend(length.to_le_bytes());
    v.extend(&source[74..source.len() - 33]);
    v.extend(&source[source.len() - 32..]);
    if expand(rate, length, &v[16..])? != source {
        return Err(invalid("noncanonical PCM wrapper"));
    }
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pooled_framing_rejects_invalid_lengths_before_reading() {
        let mut header = [0; 16];
        header[..8].copy_from_slice(POOLED);
        header[8..12].copy_from_slice(&16000u32.to_le_bytes());
        for n in [62u32, 65, codebook::LIMIT as u32 + 2, u32::MAX] {
            header[12..].copy_from_slice(&n.to_le_bytes());
            let mut input = &[0; 64][..];
            assert!(unpack(&header, &mut input).is_err());
            assert_eq!(input.len(), 64);
        }
    }
    #[test]
    fn framing_preserves_header_record_and_digest() {
        for rate in [8000, 16000, 44100, 96000] {
            let v = expand(rate, 1024, &[7; 270]).unwrap();
            let c = compact_pcm_archive(&v).unwrap();
            assert_eq!(c.len() + 59, v.len());
            assert_eq!(
                unpack(c[..16].try_into().unwrap(), &mut &c[16..]).unwrap(),
                v
            );
            for i in [0, 8, 16, 21, 43, 49, 59, 65, 70, v.len() - 33] {
                let mut changed = v.clone();
                changed[i] ^= 1;
                assert!(compact_pcm_archive(&changed).is_err());
            }
        }
        assert!(expand(0, 128, &[0; 60]).is_err());
        assert!(expand(44100, 127, &[0; 60]).is_err());
        assert!(expand(44100, 128, &[0; 160]).is_err());
    }
}
