//! Integer wavelet packets with independent prediction and entropy modelling per band.
use crate::{lpc, range, stereo};

const DEPTH: u8 = 4;
const RAW: u8 = 0;
const PREDICTED: u8 = 1;
const SPLIT: u8 = 2;

fn predict_odd(low: &[i16], index: usize, kernel: u8) -> i16 {
    let at = |position: usize| i32::from(low[position.min(low.len() - 1)]);
    let a = at(index);
    let b = at(index + 1);
    if kernel == 0 {
        ((a + b) >> 1) as i16
    } else {
        ((9 * (a + b) - at(index.saturating_sub(1)) - at(index + 2) + 8) >> 4) as i16
    }
}

fn update(high: &[i16], index: usize) -> i16 {
    let previous = i32::from(high[index.saturating_sub(1)]);
    let next = i32::from(high[index.min(high.len() - 1)]);
    ((previous + next + 2) >> 2) as i16
}

fn split(input: &[i16], kernel: u8) -> (Vec<i16>, Vec<i16>) {
    let mut low: Vec<_> = input.iter().step_by(2).copied().collect();
    let high: Vec<_> = input
        .iter()
        .skip(1)
        .step_by(2)
        .enumerate()
        .map(|(index, &value)| value.wrapping_sub(predict_odd(&low, index, kernel)))
        .collect();
    for (index, value) in low.iter_mut().enumerate() {
        *value = value.wrapping_add(update(&high, index));
    }
    (low, high)
}

fn join(mut low: Vec<i16>, high: Vec<i16>, kernel: u8) -> Vec<i16> {
    for (index, value) in low.iter_mut().enumerate() {
        *value = value.wrapping_sub(update(&high, index));
    }
    let mut result = Vec::with_capacity(low.len() + high.len());
    for (index, &value) in low.iter().enumerate() {
        result.push(value);
        if let Some(&detail) = high.get(index) {
            result.push(detail.wrapping_add(predict_odd(&low, index, kernel)));
        }
    }
    result
}

fn band(input: &[i16]) -> Vec<u8> {
    let mut best = vec![RAW];
    best.extend(input.iter().flat_map(|value| value.to_le_bytes()));
    let samples: Vec<_> = input.iter().copied().map(i64::from).collect();
    let direct = std::iter::once((0, [0; lpc::MAX_ORDER]));
    let models = lpc::models(&samples, 1).filter(|(order, _)| matches!(order, 2 | 8 | 16));
    let mut residuals = Vec::new();
    let mut candidate = Vec::new();
    for (order, coefficients) in direct.chain(models) {
        if order >= input.len() {
            continue;
        }
        let coefficients = &coefficients[..order];
        residuals.clear();
        for (index, &sample) in input.iter().enumerate().skip(order) {
            let prediction = lpc::predict(&samples, index, 1, coefficients) as i16;
            let error = i32::from(sample.wrapping_sub(prediction));
            residuals.push(((error << 1) ^ (error >> 31)) as u64);
        }
        let seed = range::seed(&residuals, 1);
        for mode in [6, 20, 22] {
            candidate.clear();
            candidate.extend_from_slice(&[PREDICTED, order as u8, mode, seed, 0, 0, 0, 0]);
            candidate.extend(coefficients.iter().flat_map(|value| value.to_le_bytes()));
            candidate.extend(input[..order].iter().flat_map(|value| value.to_le_bytes()));
            let header = candidate.len();
            match mode {
                6 => range::encode(&residuals, 6, seed, &mut candidate),
                20 => range::encode_log(&residuals, 20, seed, &mut candidate),
                _ => {
                    range::encode_planes(&residuals, &mut candidate);
                }
            }
            let size = (candidate.len() - header) as u32;
            candidate[4..8].copy_from_slice(&size.to_le_bytes());
            if candidate.len() < best.len() {
                std::mem::swap(&mut candidate, &mut best);
            }
        }
    }
    best
}

fn tree(input: &[i16], kernel: u8, depth: u8) -> Vec<u8> {
    let leaf = band(input);
    if depth == DEPTH || input.len() < 128 {
        return leaf;
    }
    let (low, high) = split(input, kernel);
    let first = tree(&low, kernel, depth + 1);
    let second = tree(&high, kernel, depth + 1);
    if 1 + first.len() + second.len() >= leaf.len() {
        return leaf;
    }
    let mut result = vec![SPLIT];
    result.extend(first);
    result.extend(second);
    result
}

fn read_band(input: &mut &[u8], count: usize) -> Option<Vec<i16>> {
    let (header, rest) = input.split_at_checked(7)?;
    let (order, mode, seed) = (usize::from(header[0]), header[1], header[2]);
    if !matches!(order, 0 | 2 | 8 | 16) || order >= count {
        return None;
    }
    let (coefficients, rest) = rest.split_at_checked(2 * order)?;
    let (warm, rest) = rest.split_at_checked(2 * order)?;
    let size = u32::from_le_bytes(header[3..7].try_into().ok()?) as usize;
    let (stream, rest) = rest.split_at_checked(size)?;
    *input = rest;
    let coefficients: Vec<_> = coefficients
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(i16::from_le_bytes)
        .collect();
    if !lpc::valid(&coefficients) {
        return None;
    }
    let mut output: Vec<_> = warm
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(i16::from_le_bytes)
        .map(i64::from)
        .collect();
    let mut residuals = Vec::new();
    let count = count - order;
    match mode {
        6 => range::decode(stream, 6, seed, count, &mut residuals)?,
        20 => range::decode_log(stream, 20, seed, count, &mut residuals)?,
        22 => range::decode_planes(stream, count, &mut residuals)?,
        _ => return None,
    }
    for code in residuals {
        if code > u64::from(u16::MAX) {
            return None;
        }
        let error = (code >> 1) as i16 ^ -((code & 1) as i16);
        let predicted = lpc::predict(&output, output.len(), 1, &coefficients) as i16;
        output.push(i64::from(predicted.wrapping_add(error)));
    }
    Some(output.into_iter().map(|value| value as i16).collect())
}

fn read_tree(input: &mut &[u8], count: usize, kernel: u8, depth: u8) -> Option<Vec<i16>> {
    let (&kind, rest) = input.split_first()?;
    *input = rest;
    match kind {
        RAW => {
            let (samples, rest) = rest.split_at_checked(2 * count)?;
            *input = rest;
            Some(
                samples
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .copied()
                    .map(i16::from_le_bytes)
                    .collect(),
            )
        }
        PREDICTED => read_band(input, count),
        SPLIT if depth < DEPTH && count >= 128 => {
            let low = read_tree(input, count.div_ceil(2), kernel, depth + 1)?;
            let high = read_tree(input, count / 2, kernel, depth + 1)?;
            Some(join(low, high, kernel))
        }
        _ => None,
    }
}

pub(crate) fn encode(pcm: &[u8], channels: usize, mut limit: usize, result: &mut Vec<u8>) -> bool {
    result.clear();
    if !(1..=2).contains(&channels)
        || !pcm.len().is_multiple_of(2 * channels)
        || pcm.len() < 2 * channels * 64
    {
        return false;
    }
    let samples: Vec<_> = pcm
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(i16::from_le_bytes)
        .collect();
    let layouts: &[u8] = if channels == 1 { &[0] } else { &[1, 2] };
    for &layout in layouts {
        let (first, second): (Vec<_>, Vec<_>) = if layout == 0 {
            (samples.clone(), Vec::new())
        } else {
            samples
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&[left, right]| stereo::split(left, right, if layout == 1 { 0 } else { 3 }))
                .unzip()
        };
        for kernel in 0..=1 {
            let a = tree(&first, kernel, 0);
            let b = if second.is_empty() {
                Vec::new()
            } else {
                tree(&second, kernel, 0)
            };
            if 2 + a.len() + b.len() < limit {
                result.clear();
                result.extend_from_slice(&[layout, kernel]);
                result.extend(a);
                result.extend(b);
                limit = result.len();
            }
        }
    }
    !result.is_empty()
}

pub(crate) fn decode(input: &[u8], length: usize, output: &mut Vec<u8>) -> Option<()> {
    let (&[layout, kernel], mut input) = input.split_first_chunk::<2>()?;
    let channels = if layout == 0 { 1 } else { 2 };
    if layout > 2 || kernel > 1 || !length.is_multiple_of(2 * channels) || length < 128 * channels {
        return None;
    }
    let count = length / (2 * channels);
    let first = read_tree(&mut input, count, kernel, 0)?;
    output.clear();
    if channels == 1 {
        output.extend(first.into_iter().flat_map(i16::to_le_bytes));
    } else {
        let second = read_tree(&mut input, count, kernel, 0)?;
        for (a, b) in first.into_iter().zip(second) {
            let (left, right) = stereo::join(a, b, if layout == 1 { 0 } else { 3 });
            output.extend_from_slice(&left.to_le_bytes());
            output.extend_from_slice(&right.to_le_bytes());
        }
    }
    input.is_empty().then_some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wavelet_packets_invert_odd_extreme_bands_and_validate_tree() {
        let samples: Vec<_> = (0..257).map(|i| (i * 1051 - 33000) as i16).collect();
        for profile in 0..=1 {
            let (low, high) = split(&samples, profile);
            assert_eq!(join(low, high, profile), samples);
        }
        let pcm: Vec<_> = samples
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let mut packed = Vec::new();
        let mut decoded = Vec::new();
        assert!(encode(&pcm, 1, usize::MAX, &mut packed));
        assert_eq!(decode(&packed, pcm.len(), &mut decoded), Some(()));
        assert_eq!(decoded, pcm);
        packed[2] = 255;
        assert!(decode(&packed, pcm.len(), &mut decoded).is_none());
    }
}
