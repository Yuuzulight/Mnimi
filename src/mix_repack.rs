//! Replace entropy payloads while copying all predictor metadata.

use crate::{range, residual_model, rice};

pub(crate) fn checked_mixer(values: &[u64], channels: usize, limit: usize) -> Option<Vec<u8>> {
    let packed = select_mixer(values, channels, limit)?;
    let mut recovered = Vec::new();
    range::mixer::decode(&packed, values.len(), channels, &mut recovered)?;
    (recovered == values).then_some(packed)
}

pub(crate) fn select_mixer(values: &[u64], channels: usize, limit: usize) -> Option<Vec<u8>> {
    let (mut packed, mut candidate) = (Vec::new(), Vec::new());
    for bitplanes in [false, true] {
        candidate.clear();
        range::mixer::encode(values, channels, bitplanes, &mut candidate)?;
        if candidate.len() < limit && (packed.is_empty() || candidate.len() < packed.len()) {
            std::mem::swap(&mut packed, &mut candidate);
        }
    }
    (!packed.is_empty()).then_some(packed)
}

const SCALE_STRIDES: [usize; 3] = [32, 128, 512];
const SCALE_LAYOUT: u8 = 253;

fn scale_guide(keys: &[u8], count: usize, stride: usize) -> Option<Vec<u8>> {
    if keys.iter().any(|key| !(1..=17).contains(key)) {
        return None;
    }
    Some(
        keys.iter()
            .flat_map(|&key| std::iter::repeat_n(key, stride))
            .take(count)
            .collect(),
    )
}

pub(crate) fn scale_stream(settings: &[u8], entropy: &[u8], count: usize) -> Option<Vec<u8>> {
    let mut values = Vec::new();
    range::mixer::decode(entropy, count, 1, &mut values)?;
    if values.iter().any(|&value| value > u64::from(u16::MAX)) {
        return None;
    }
    let mut best = Vec::new();
    let mut limit = entropy.len();
    for (mode, stride) in SCALE_STRIDES.into_iter().enumerate() {
        let keys: Vec<_> = values
            .chunks(stride)
            .map(|chunk| {
                let average = chunk.iter().sum::<u64>().div_ceil(chunk.len() as u64);
                (2 + average.max(1).ilog2()) as u8
            })
            .collect();
        let guide = scale_guide(&keys, count, stride)?;
        for bitplanes in [false, true] {
            let mut packed = vec![SCALE_LAYOUT + mode as u8];
            packed.extend_from_slice(&keys);
            range::mixer::encode_guided(&values, 1, bitplanes, &guide, &mut packed)?;
            if packed.len() < limit {
                limit = packed.len();
                best = packed;
            }
        }
    }
    if best.is_empty() {
        return Some([settings, entropy].concat());
    }
    let mut recovered = Vec::new();
    decode_scaled(&best, count, true, &mut recovered)?;
    (recovered == values).then(|| [settings, &best].concat())
}

pub(crate) fn decode_scaled(
    input: &[u8],
    frames: usize,
    allow_scale: bool,
    out: &mut Vec<u64>,
) -> Option<()> {
    let (&layout, rest) = input.split_first()?;
    if layout < SCALE_LAYOUT {
        return range::mixer::decode(input, frames, 1, out);
    }
    if !allow_scale {
        return None;
    }
    let stride = SCALE_STRIDES[usize::from(layout - SCALE_LAYOUT)];
    let (keys, entropy) = rest.split_at_checked(frames.div_ceil(stride))?;
    let guide = scale_guide(keys, frames, stride)?;
    range::mixer::decode_guided(entropy, frames, 1, &guide, out)
}

pub(crate) fn decode_entropy(
    input: &[u8],
    frames: usize,
    version: u8,
    out: &mut Vec<u64>,
) -> Option<()> {
    if input.first() == Some(&residual_model::LAYOUT) && version >= 34 {
        return residual_model::decode(&input[1..], frames, out, false);
    }
    decode_scaled(input, frames, version >= 33, out)
}

pub(crate) fn decode_mixer(
    input: &[u8],
    count: usize,
    channels: usize,
    version: u8,
    output: &mut Vec<u64>,
) -> Option<()> {
    if version >= 35
        && matches!(
            input.first(),
            Some(&residual_model::LAYOUT | &residual_model::COMPACT_LAYOUT)
        )
    {
        if !(1..=32).contains(&channels) || !count.is_multiple_of(channels) {
            return None;
        }
        return residual_model::decode(
            &input[1..],
            count,
            output,
            input[0] == residual_model::COMPACT_LAYOUT,
        );
    }
    range::mixer::decode(input, count, channels, output)
}

pub(crate) fn refine_stream(
    stream: &[u8],
    entropy: &[u8],
    frames: usize,
    correction: bool,
) -> Option<Vec<u8>> {
    let settings = &stream[..stream.len() - entropy.len()];
    if !correction {
        return scale_stream(settings, entropy, frames);
    }
    let mut values = Vec::new();
    decode_entropy(entropy, frames, 33, &mut values)?;
    let packed = residual_model::encode(&values, entropy.len());
    Some([settings, packed.as_deref().unwrap_or(entropy)].concat())
}

pub(crate) fn embedded(
    header: &[u8],
    input: &mut &[u8],
    fields: (usize, usize, u8),
    count: usize,
    correction: bool,
    output: &mut Vec<u8>,
) -> Option<()> {
    let (mode_at, length_at, bits_in_mode) = fields;
    let flags = header[mode_at] & !bits_in_mode;
    let selected = header[mode_at] & bits_in_mode;
    let seed = if selected == 22 {
        0
    } else {
        header[mode_at + 1]
    };
    let size = u32::from_le_bytes(header[length_at..length_at + 4].try_into().ok()?) as usize;
    let (entropy, rest) = input.split_at_checked(size)?;
    *input = rest;
    // The rolling and regression layouts assign 22 to the ordinary bitplane coder.
    let mode = if selected == 22 { 19 } else { selected };
    let mut values = Vec::new();
    rice::decode_range_values(entropy, 1, count, (mode, seed, 34), &[], &mut values)?;
    let offset = output.len();
    output.extend_from_slice(header);
    let candidate = if correction {
        residual_model::encode_compact(&values, size)
    } else {
        checked_mixer(&values, 1, size)
    };
    if let Some(packed) = candidate {
        output[offset + mode_at] = flags | range::mixer::MODE;
        output[offset + mode_at + 1] = 0;
        output[offset + length_at..offset + length_at + 4]
            .copy_from_slice(&(packed.len() as u32).to_le_bytes());
        output.extend_from_slice(&packed);
    } else {
        output.extend_from_slice(entropy);
    }
    Some(())
}

pub(crate) fn split(input: &[u8]) -> Option<(&[u8], &[u8])> {
    let (&size, rest) = input.split_first_chunk::<4>()?;
    rest.split_at_checked(u32::from_le_bytes(size) as usize)
}

pub(crate) fn pair(output: &mut Vec<u8>, first: &[u8], second: &[u8]) {
    output.extend_from_slice(&(first.len() as u32).to_le_bytes());
    output.extend_from_slice(first);
    output.extend_from_slice(second);
}

pub(crate) fn refine_record(
    payload: &[u8],
    length: usize,
    repack: impl Fn(&[u8], usize, bool) -> Option<Vec<u8>>,
) -> Option<Vec<u8>> {
    let (&layout, input) = payload.split_first()?;
    let mut output = vec![layout];
    if layout == 0 {
        output.extend(repack(input, length / 2, false)?);
    } else {
        let (first, second) = split(input)?;
        pair(
            &mut output,
            &repack(first, length / 4, false)?,
            &repack(second, length / 4, true)?,
        );
    }
    (output.len() < payload.len()).then_some(output)
}

fn regression_stream(input: &[u8], frames: usize, correction: bool) -> Option<Vec<u8>> {
    let (&layout, mut input) = input.split_first()?;
    let window = *crate::regression::WINDOWS.get(usize::from(layout))?;
    let mut output = vec![layout];
    for start in (0..frames).step_by(window) {
        let count = (frames - start).min(window);
        let (&[order, radius], _) = input.split_first_chunk::<2>()?;
        let n = crate::regression::dimensions(usize::from(order), usize::from(radius));
        let (header, rest) = input.split_at_checked(8 + 2 * n)?;
        input = rest;
        embedded(
            header,
            &mut input,
            (2, 4, 31),
            count,
            correction,
            &mut output,
        )?;
    }
    input.is_empty().then_some(output)
}

fn regression_anchor(input: &[u8], frames: usize, correction: bool) -> Option<Vec<u8>> {
    if input.first() == Some(&4) {
        let (even, odd) = split(&input[1..])?;
        let mut output = vec![4];
        pair(
            &mut output,
            &regression_stream(even, frames.div_ceil(2), correction)?,
            &regression_stream(odd, frames / 2, correction)?,
        );
        Some(output)
    } else {
        regression_stream(input, frames, correction)
    }
}

pub(crate) fn regression(input: &[u8], length: usize, correction: bool) -> Option<Vec<u8>> {
    let (&layout, input) = input.split_first()?;
    let mut output = vec![layout];
    if layout == 0 {
        output.extend(regression_anchor(input, length / 2, correction)?);
    } else {
        let (anchor, target) = split(input)?;
        pair(
            &mut output,
            &regression_anchor(anchor, length / 4, correction)?,
            &regression_stream(target, length / 4, correction)?,
        );
    }
    Some(output)
}

pub(crate) fn direction(input: &[u8], length: usize, correction: bool) -> Option<Vec<u8>> {
    let (&[channels, pieces], mut input) = input.split_first_chunk::<2>()?;
    let stride = 2 * usize::from(channels);
    let frames = length / stride;
    let mut output = vec![channels, pieces];
    let pieces = usize::from(pieces);
    for index in 0..pieces {
        let (&mode, rest) = input.split_first()?;
        let (&size, rest) = rest.split_first_chunk::<4>()?;
        let (piece, rest) = rest.split_at_checked(u32::from_le_bytes(size) as usize)?;
        input = rest;
        let piece_frames = (index + 1) * frames / pieces - index * frames / pieces;
        let recoded = if mode == 0 {
            None
        } else {
            regression(piece, piece_frames * stride, correction)
        };
        let piece = recoded.as_deref().unwrap_or(piece);
        output.push(mode);
        output.extend_from_slice(&(piece.len() as u32).to_le_bytes());
        output.extend_from_slice(piece);
    }
    input.is_empty().then_some(output)
}

pub(crate) fn rolling(input: &[u8], length: usize, correction: bool) -> Option<Vec<u8>> {
    let (&layout, mut input) = input.split_first()?;
    let frames = length / if layout == 0 { 2 } else { 4 };
    let mut output = vec![layout];
    let (header, rest) = input.split_at_checked(7)?;
    input = rest;
    embedded(
        header,
        &mut input,
        (1, 3, 255),
        frames,
        correction,
        &mut output,
    )?;
    if layout != 0 {
        let lag = if layout >= 3 { 2 } else { 0 };
        let (header, rest) = input.split_at_checked(7 + lag)?;
        input = rest;
        embedded(
            header,
            &mut input,
            (1 + lag, 3 + lag, 255),
            frames,
            correction,
            &mut output,
        )?;
    }
    input.is_empty().then_some(output)
}

fn ols_stream(input: &[u8], frames: usize, periodic: bool, correction: bool) -> Option<Vec<u8>> {
    let &flag = input.get(1)?;
    if flag != 0 {
        // Leave existing map streams intact, including their transmitted tables.
        return Some(input.to_vec());
    }
    let prefix = if periodic {
        7 + 4 * usize::from(*input.get(6)?)
    } else {
        6
    };
    let (header, mut input) = input.split_at_checked(prefix + 6)?;
    let mut output = Vec::new();
    embedded(
        header,
        &mut input,
        (prefix, prefix + 2, 255),
        frames,
        correction,
        &mut output,
    )?;
    input.is_empty().then_some(output)
}

pub(crate) fn ols(
    input: &[u8],
    length: usize,
    periodic: bool,
    correction: bool,
) -> Option<Vec<u8>> {
    let (&layout, input) = input.split_first()?;
    let (first, second) = split(input)?;
    let frames = length / if layout == 0 { 2 } else { 4 };
    let mut output = vec![layout];
    let first = ols_stream(first, frames, periodic, correction)?;
    let second = if layout == 0 {
        Vec::new()
    } else {
        ols_stream(second, frames, periodic, correction)?
    };
    pair(&mut output, &first, &second);
    Some(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Digest, FIXED_RANGE, MAGIC_V22, RangeExperiment, Sha256, write_record};

    #[test]
    fn scaled_mixer_requires_the_new_version_and_valid_keys() {
        let values: Vec<_> = (0..97).map(|i| if i < 32 { 0 } else { i * 59 }).collect();
        let keys = [1, 13, 14, 14];
        let guide = scale_guide(&keys, values.len(), 32).unwrap();
        let mut payload = vec![SCALE_LAYOUT];
        payload.extend_from_slice(&keys);
        range::mixer::encode_guided(&values, 1, false, &guide, &mut payload).unwrap();
        let mut restored = Vec::new();
        assert!(decode_scaled(&payload, values.len(), false, &mut restored).is_none());
        assert_eq!(
            decode_scaled(&payload, values.len(), true, &mut restored),
            Some(())
        );
        assert_eq!(restored, values);
        payload[1] = 18;
        assert!(decode_scaled(&payload, values.len(), true, &mut restored).is_none());
    }

    #[test]
    fn recoding_keeps_fixed_predictor_and_restore_bytes() {
        let samples: Vec<i16> = (0..4096)
            .map(|i| if i % 3 == 0 { -1000 } else { 1000 })
            .collect();
        let values: Vec<_> = samples
            .iter()
            .map(|&value| {
                let v = i64::from(value);
                ((v << 1) ^ (v >> 63)) as u64
            })
            .collect();
        let pcm: Vec<_> = samples.into_iter().flat_map(i16::to_le_bytes).collect();
        let seed = range::seed(&values, 1);
        let mut payload = vec![1, 2, 0, 6, seed];
        range::encode(&values, 6, seed, &mut payload);
        assert!(payload.len() < pcm.len());
        let mut original = MAGIC_V22.to_vec();
        original.extend_from_slice(&(pcm.len() as u64).to_le_bytes());
        write_record(&mut original, FIXED_RANGE, pcm.len(), &payload).unwrap();
        original.push(0);
        original.extend_from_slice(&Sha256::digest(&pcm));

        let mut packed = Vec::new();
        crate::refine_range(
            &mut original.as_slice(),
            &mut packed,
            RangeExperiment::ContextMixer,
        )
        .unwrap();
        assert!(packed.len() < original.len());
        assert_eq!(packed[16], FIXED_RANGE);
        assert_eq!(&packed[25..28], &payload[..3]);
        assert_eq!(packed[28], range::mixer::MODE);
        let mut restored = Vec::new();
        crate::decode(&mut packed.as_slice(), &mut restored).unwrap();
        assert_eq!(restored, pcm);
        packed[6] = MAGIC_V22[6];
        assert!(crate::decode(&mut packed.as_slice(), &mut Vec::new()).is_err());
    }
}
