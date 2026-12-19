//! Raw LZMA2 coding of exact folded PCM16 residual streams.

use std::io::{Read, Write};

use lzma_rust2::{Lzma2Options, Lzma2Reader, Lzma2Writer};

const DICTIONARY: u32 = 2 * 1024 * 1024;
pub(crate) const SELECTOR: u8 = 4;
const CONTEXTS: [[u32; 3]; 6] = [
    [3, 0, 2],
    [0, 0, 0],
    [1, 0, 0],
    [2, 0, 0],
    [1, 1, 0],
    [0, 2, 2],
];

fn compress_context(bytes: &[u8], properties: [u32; 3]) -> Option<Vec<u8>> {
    let mut options = Lzma2Options::with_preset(9);
    options.lzma_options.dict_size = DICTIONARY;
    options.lzma_options.nice_len = 273;
    options.lzma_options.depth_limit = 512;
    let [lc, lp, pb] = properties;
    options.lzma_options.lc = lc;
    options.lzma_options.lp = lp;
    options.lzma_options.pb = pb;
    let mut writer = Lzma2Writer::new(Vec::new(), options);
    writer.write_all(bytes).ok()?;
    writer.finish().ok()
}

fn compress(bytes: &[u8]) -> Option<Vec<u8>> {
    compress_context(bytes, [3, 0, 2])
}

pub(crate) fn decompress(input: &[u8], size: usize) -> Option<Vec<u8>> {
    let mut reader = Lzma2Reader::new(input, DICTIONARY, None);
    let mut bytes = vec![0; size];
    reader.read_exact(&mut bytes).ok()?;
    if reader.read(&mut [0]).ok()? != 0 || !reader.into_inner().is_empty() {
        return None;
    }
    Some(bytes)
}

pub(crate) fn smallest_context(bytes: &[u8]) -> Option<Vec<u8>> {
    let mut best = compress_context(bytes, CONTEXTS[0])?;
    for properties in CONTEXTS.into_iter().skip(1) {
        let candidate = compress_context(bytes, properties)?;
        if candidate.len() < best.len() {
            best = candidate;
        }
    }
    Some(best)
}

pub(crate) fn encode(values: &[u64], limit: usize) -> Option<Vec<u8>> {
    encode_layouts(values, limit, compress)
}

pub(crate) fn encode_with_contexts(values: &[u64], limit: usize) -> Option<Vec<u8>> {
    encode_layouts(values, limit, smallest_context)
}

fn encode_layouts(
    values: &[u64],
    mut limit: usize,
    compress: fn(&[u8]) -> Option<Vec<u8>>,
) -> Option<Vec<u8>> {
    let values = values
        .iter()
        .map(|&code| u16::try_from(code))
        .collect::<Result<Vec<_>, _>>()
        .ok()?;
    let mut best = Vec::new();
    for layout in 0..=2 {
        let mut candidate = vec![0, 0, 0, 0, SELECTOR, layout];
        if layout == 0 {
            let samples: Vec<_> = values.iter().flat_map(|code| code.to_le_bytes()).collect();
            candidate.extend(compress(&samples)?);
        } else {
            let mut first = Vec::with_capacity(values.len());
            let mut second = Vec::with_capacity(values.len());
            for &code in &values {
                if layout == 1 {
                    let [low, high] = code.to_le_bytes();
                    first.push(high);
                    second.push(low);
                } else {
                    first.push(code.min(255) as u8);
                    if code >= 255 {
                        second.extend_from_slice(&code.to_le_bytes());
                    }
                }
            }
            let first = compress(&first)?;
            if candidate.len() + 4 + first.len() >= limit {
                continue;
            }
            let second = compress(&second)?;
            candidate.extend_from_slice(&(first.len() as u32).to_le_bytes());
            candidate.extend(first);
            candidate.extend(second);
        }
        if candidate.len() < limit {
            limit = candidate.len();
            best = candidate;
        }
    }
    (!best.is_empty()).then_some(best)
}

pub(crate) fn encode_tuned(values: &[u64], mut limit: usize) -> Option<Vec<u8>> {
    let mut best = Vec::new();
    for cutoff in [127, 159, 191, 223, 255u16] {
        let mut main = Vec::with_capacity(values.len());
        let mut exceptions = Vec::new();
        for &value in values {
            let code = u16::try_from(value).ok()?;
            main.push(code.min(cutoff) as u8);
            if code >= cutoff {
                exceptions.extend_from_slice(&(code - cutoff).to_le_bytes());
            }
        }
        let main = smallest_context(&main)?;
        if main.len() + 11 >= limit {
            continue;
        }
        let exceptions = smallest_context(&exceptions)?;
        let size = 11 + main.len() + exceptions.len();
        if size < limit {
            best = vec![0, 0, 0, 0, SELECTOR, 3, cutoff as u8];
            best.extend_from_slice(&(main.len() as u32).to_le_bytes());
            best.extend(main);
            best.extend(exceptions);
            limit = size;
        }
    }
    (!best.is_empty()).then_some(best)
}

pub(crate) fn decode(input: &[u8], count: usize, version: u8) -> Option<Vec<u16>> {
    let (&layout, mut input) = input.split_first()?;
    if layout == 0 {
        let raw = decompress(input, count.checked_mul(2)?)?;
        return Some(
            raw.as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(u16::from_le_bytes)
                .collect(),
        );
    }
    let cutoff = if layout == 3 {
        if version < 55 {
            return None;
        }
        let (&cutoff, rest) = input.split_first()?;
        input = rest;
        if cutoff == 0 {
            return None;
        }
        cutoff
    } else if matches!(layout, 1 | 2) {
        255
    } else {
        return None;
    };
    let (first, second) = crate::mix_repack::split(input)?;
    let first = decompress(first, count)?;
    if layout == 1 {
        let second = decompress(second, count)?;
        return Some(
            first
                .into_iter()
                .zip(second)
                .map(|(hi, lo)| u16::from_le_bytes([lo, hi]))
                .collect(),
        );
    }
    let count = first.iter().filter(|&&value| value == cutoff).count();
    let second = decompress(second, count.checked_mul(2)?)?;
    let mut exceptions = second
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(u16::from_le_bytes);
    first
        .into_iter()
        .map(|value| {
            if value == cutoff {
                let code = exceptions.next()?;
                if layout == 3 {
                    code.checked_add(u16::from(cutoff))
                } else {
                    (code >= 255).then_some(code)
                }
            } else {
                (value < cutoff).then_some(u16::from(value))
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coding_round_trips_values_and_checks_the_stream_boundary() {
        let residuals: Vec<_> = (0..8493)
            .map(|i| if i % 71 == 0 { 65_535 } else { (i % 17) as u64 })
            .collect();
        let mut stored = encode(&residuals, 2 * residuals.len()).unwrap();
        let expected: Vec<_> = residuals.iter().map(|&code| code as u16).collect();
        assert_eq!(decode(&stored[5..], residuals.len(), 54), Some(expected));
        assert!(decode(&stored[5..stored.len() - 1], residuals.len(), 54).is_none());
        stored.push(0);
        assert!(decode(&stored[5..], residuals.len(), 54).is_none());
    }
}
