//! Block-fitted fixed-point regression, including noncausal predictors from a decoded channel.
use crate::range;

const MAX_FEATURES: usize = 81;
const SCALE: i64 = 4096;
pub(crate) const WINDOWS: [usize; 4] = [4096, 16384, usize::MAX, 1024];
const ORDERS: [usize; 3] = [8, 24, 48];
const RADII: [usize; 3] = [2, 8, 16];
type Features = [i32; MAX_FEATURES];

fn sample(signal: &[i16], index: isize) -> i32 {
    i32::from(signal.get(index as usize).copied().unwrap_or(0))
}

fn features(own: &[i16], other: &[i16], index: usize, order: usize, radius: usize) -> Features {
    let index = index as isize;
    let mut result = [0; MAX_FEATURES];
    result[0] = sample(own, index - 1);
    for (lag, value) in result[1..order].iter_mut().enumerate() {
        let at = index - 1 - lag as isize;
        *value = sample(own, at) - sample(own, at - 1);
    }
    if radius != 0 {
        result[order] = sample(other, index);
        for lag in 0..radius {
            let past = index - lag as isize;
            let future = index + lag as isize;
            result[order + 1 + lag] = sample(other, past) - sample(other, past - 1);
            result[order + 1 + radius + lag] = sample(other, future + 1) - sample(other, future);
        }
    }
    result
}

pub(crate) fn dimensions(order: usize, radius: usize) -> usize {
    order + if radius == 0 { 0 } else { 1 + radius * 2 }
}

fn fit(
    signal: &[i16],
    other: &[i16],
    start: usize,
    end: usize,
    order: usize,
    radius: usize,
) -> [i16; MAX_FEATURES] {
    let n = dimensions(order, radius);
    let mut gram = [[0.0f64; MAX_FEATURES]; MAX_FEATURES];
    let mut target = [0.0f64; MAX_FEATURES];
    let step = (end - start).div_ceil(768);
    for index in (start..end).step_by(step) {
        let row = features(signal, other, index, order, radius);
        for j in 0..n {
            let x = f64::from(row[j]);
            target[j] += x * f64::from(signal[index]);
            for (cell, &value) in gram[j][..=j].iter_mut().zip(&row) {
                *cell += x * f64::from(value);
            }
        }
    }
    let ridge = (0..n).map(|i| gram[i][i]).sum::<f64>() / n as f64 * 0.000_001 + 1.0;
    // Cholesky factorization in place, then forward and backward substitution.
    for i in 0..n {
        gram[i][i] += ridge;
        for j in 0..i {
            let dot = (0..j).map(|k| gram[i][k] * gram[j][k]).sum::<f64>();
            gram[i][j] = (gram[i][j] - dot) / gram[j][j];
        }
        let squared = gram[i][..i].iter().map(|x| x * x).sum::<f64>();
        gram[i][i] = (gram[i][i] - squared).max(1.0).sqrt();
        target[i] = (target[i] - (0..i).map(|k| gram[i][k] * target[k]).sum::<f64>()) / gram[i][i];
    }
    for i in (0..n).rev() {
        target[i] =
            (target[i] - (i + 1..n).map(|j| gram[j][i] * target[j]).sum::<f64>()) / gram[i][i];
    }
    target.map(|value| (value * SCALE as f64).round() as i16)
}

fn predict(features: &Features, coefficients: &[i16]) -> i16 {
    let dot = features
        .iter()
        .zip(coefficients)
        .map(|(&value, &coefficient)| i64::from(value) * i64::from(coefficient))
        .sum::<i64>();
    ((dot + SCALE / 2) >> 12) as i16
}

fn fold(value: i16) -> u64 {
    let value = i32::from(value);
    ((value << 1) ^ (value >> 31)) as u64
}

fn unfold(code: u64) -> i16 {
    (code >> 1) as i16 ^ -((code & 1) as i16)
}

pub(crate) struct ResidualFilter {
    history: [i16; 512],
    weights: [i64; 256],
    position: usize,
    energy: i64,
    taps: usize,
    shift: u32,
}

impl ResidualFilter {
    fn new(profile: u8) -> Self {
        let (taps, shift) = match profile {
            1 => (16, 7),
            2 => (64, 7),
            3 => (64, 5),
            _ => (0, 0),
        };
        Self::with_taps(taps, shift)
    }

    pub(crate) fn with_taps(taps: usize, shift: u32) -> Self {
        Self {
            history: [0; 512],
            weights: [0; 256],
            position: 0,
            energy: 0,
            taps,
            shift,
        }
    }

    pub(crate) fn predict(&self) -> i16 {
        let sum: i64 = self.weights[..self.taps]
            .iter()
            .zip(&self.history[self.position..][..self.taps])
            .map(|(&weight, &value)| weight * i64::from(value))
            .sum();
        ((sum + 8192) >> 14) as i16
    }

    pub(crate) fn observe(&mut self, sample: i16, error: i16) {
        if self.taps == 0 {
            return;
        }
        let gain = (i64::from(error) << (24 - self.shift)) / (self.energy + 256);
        let history = &self.history[self.position..][..self.taps];
        for (weight, &value) in self.weights.iter_mut().zip(history) {
            let delta = (gain * i64::from(value) + 512) >> 10;
            *weight = (*weight + delta).clamp(-65_536, 65_536);
        }
        self.position = self.position.wrapping_sub(1) & (self.taps - 1);
        let oldest = i64::from(self.history[self.position]);
        self.energy += i64::from(sample).pow(2) - oldest.pow(2);
        self.history[self.position] = sample;
        self.history[self.position + self.taps] = sample;
    }
}

fn encode_window(settings: [u8; 3], coefficients: &[i16], residuals: &[u64], output: &mut Vec<u8>) {
    let mode = settings[2] & 31;
    let seed = range::seed(residuals, 1);
    output.clear();
    output.extend_from_slice(&settings);
    output.push(seed);
    output.extend_from_slice(&[0; 4]);
    output.extend(coefficients.iter().flat_map(|value| value.to_le_bytes()));
    let entropy = output.len();
    if mode == 22 {
        range::encode_planes(residuals, output);
    } else if mode >= 20 {
        range::encode_log(residuals, mode, seed, output);
    } else {
        range::encode_experiment(residuals, mode, seed, &[], output);
    }
    let size = (output.len() - entropy) as u32;
    output[4..8].copy_from_slice(&size.to_le_bytes());
}

fn encode_stream(signal: &[i16], other: &[i16], limit: usize, result: &mut Vec<u8>) -> bool {
    let (mut candidate, mut segment, mut encoded, mut residuals) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut best_residuals = Vec::new();
    result.clear();
    let mut ceiling = limit;
    for (layout, window) in WINDOWS.into_iter().enumerate() {
        if layout != 2 && signal.len() <= window {
            continue;
        }
        candidate.clear();
        candidate.push(layout as u8);
        for start in (0..signal.len()).step_by(window) {
            let end = start.saturating_add(window).min(signal.len());
            segment.clear();
            let mut chosen = (0, 0, 0, [0; MAX_FEATURES]);
            let radii = if other.is_empty() {
                &[0][..]
            } else if layout == 3 {
                &RADII[..2]
            } else {
                &RADII
            };
            let orders = if layout == 3 { &ORDERS[..2] } else { &ORDERS };
            for &radius in radii {
                for &order in orders {
                    let n = dimensions(order, radius);
                    let coefficients = fit(signal, other, start, end, order, radius);
                    let coefficients = &coefficients[..n];
                    residuals.clear();
                    for index in start..end {
                        let row = features(signal, other, index, order, radius);
                        residuals.push(fold(
                            signal[index].wrapping_sub(predict(&row, coefficients)),
                        ));
                    }
                    for mode in [4, 6, 7, 8, 9, 20, 21, 22] {
                        encode_window(
                            [order as u8, radius as u8, mode],
                            coefficients,
                            &residuals,
                            &mut encoded,
                        );
                        if segment.is_empty() || encoded.len() < segment.len() {
                            std::mem::swap(&mut encoded, &mut segment);
                            chosen.0 = order;
                            chosen.1 = radius;
                            chosen.2 = mode;
                            chosen.3[..n].copy_from_slice(coefficients);
                            best_residuals.clone_from(&residuals);
                        }
                    }
                }
            }
            let (order, radius, mode, coefficients) = chosen;
            let coefficients = &coefficients[..dimensions(order, radius)];
            for profile in 1..=3 {
                let mut filter = ResidualFilter::new(profile);
                residuals.clear();
                for &value in &best_residuals {
                    let value = unfold(value);
                    let error = value.wrapping_sub(filter.predict());
                    filter.observe(value, error);
                    residuals.push(fold(error));
                }
                for entropy in [mode, 6, 20, 22] {
                    encode_window(
                        [order as u8, radius as u8, entropy | (profile << 5)],
                        coefficients,
                        &residuals,
                        &mut encoded,
                    );
                    if encoded.len() < segment.len() {
                        std::mem::swap(&mut segment, &mut encoded);
                    }
                }
            }
            candidate.extend_from_slice(&segment);
            if candidate.len() >= ceiling {
                break;
            }
        }
        if candidate.len() < ceiling {
            ceiling = candidate.len();
            std::mem::swap(&mut candidate, result);
        }
    }
    !result.is_empty()
}

fn decode_stream(
    mut input: &[u8],
    frames: usize,
    reference: &[i16],
    output: &mut Vec<i16>,
    version: u8,
) -> Option<()> {
    let (&layout, rest) = input.split_first()?;
    let window = *WINDOWS.get(usize::from(layout))?;
    input = rest;
    output.clear();
    let mut residuals = Vec::new();
    for start in (0..frames).step_by(window) {
        let (header, rest) = input.split_at_checked(8)?;
        let (order, radius, mode, seed) = (
            header[0] as usize,
            header[1] as usize,
            header[2] & 31,
            header[3],
        );
        let profile = header[2] >> 5;
        if !ORDERS.contains(&order)
            || (radius != 0 && (!RADII.contains(&radius) || reference.is_empty()))
            || (!(4..=9).contains(&mode)
                && !matches!(mode, 20..=22)
                && !(version >= 23 && mode == range::mixer::MODE && seed == 0))
            || profile > 3
        {
            return None;
        }
        let n = dimensions(order, radius);
        let (weights, rest) = rest.split_at_checked(2 * n)?;
        let mut coefficients = [0; MAX_FEATURES];
        for (out, &bytes) in coefficients.iter_mut().zip(weights.as_chunks::<2>().0) {
            *out = i16::from_le_bytes(bytes);
        }
        let bytes = u32::from_le_bytes(header[4..8].try_into().ok()?) as usize;
        let (entropy, rest) = rest.split_at_checked(bytes)?;
        input = rest;
        let count = window.min(frames - start);
        if mode == range::mixer::MODE {
            crate::mix_repack::decode_mixer(entropy, count, 1, version, &mut residuals)?;
        } else if mode == 22 {
            range::decode_planes(entropy, count, &mut residuals)?;
        } else if mode >= 20 {
            range::decode_log(entropy, mode, seed, count, &mut residuals)?;
        } else {
            range::decode_experiment(entropy, mode, seed, count, &[], &mut residuals)?;
        }
        let mut filter = ResidualFilter::new(profile);
        for &code in &residuals {
            if code > u64::from(u16::MAX) {
                return None;
            }
            let error = unfold(code);
            let residual = error.wrapping_add(filter.predict());
            filter.observe(residual, error);
            let row = features(output, reference, output.len(), order, radius);
            output.push(predict(&row, &coefficients[..n]).wrapping_add(residual));
        }
    }
    input.is_empty().then_some(())
}

fn encode_anchor(signal: &[i16], limit: usize, result: &mut Vec<u8>) -> bool {
    let chosen_direct = encode_stream(signal, &[], limit, result);
    let budget = if chosen_direct { result.len() } else { limit };
    if signal.len() < 128 {
        return chosen_direct;
    }
    let even: Vec<_> = signal.iter().step_by(2).copied().collect();
    let odd: Vec<_> = signal.iter().skip(1).step_by(2).copied().collect();
    let (mut first, mut second) = (Vec::new(), Vec::new());
    let budget = budget.saturating_sub(5);
    if !encode_stream(&even, &[], budget, &mut first)
        || !encode_stream(&odd, &even, budget - first.len(), &mut second)
    {
        return chosen_direct;
    }
    result.clear();
    result.push(4);
    result.extend_from_slice(&(first.len() as u32).to_le_bytes());
    result.extend_from_slice(&first);
    result.extend_from_slice(&second);
    true
}

fn decode_anchor(input: &[u8], frames: usize, output: &mut Vec<i16>, version: u8) -> Option<()> {
    if input.first() != Some(&4) {
        return decode_stream(input, frames, &[], output, version);
    }
    if frames < 128 {
        return None;
    }
    let length = u32::from_le_bytes(input.get(1..5)?.try_into().ok()?) as usize;
    let (first, second) = input.get(5..)?.split_at_checked(length)?;
    let (mut even, mut odd) = (Vec::new(), Vec::new());
    decode_stream(first, frames.div_ceil(2), &[], &mut even, version)?;
    decode_stream(second, frames / 2, &even, &mut odd, version)?;
    output.clear();
    for (index, value) in even.into_iter().enumerate() {
        output.push(value);
        output.extend(odd.get(index).copied());
    }
    Some(())
}

fn mixed_stream(signal: &[i16], other: &[i16], mut limit: usize) -> Option<Vec<u8>> {
    let mut output = Vec::new();
    let mut residuals = Vec::with_capacity(signal.len());
    let radius = if other.is_empty() { 0 } else { 2 };
    for (order, profile) in [(8, 1), (24, 2)] {
        let coefficients = fit(signal, other, 0, signal.len(), order, radius);
        let coefficients = &coefficients[..dimensions(order, radius)];
        let mut filter = ResidualFilter::new(profile);
        residuals.clear();
        for (index, &sample) in signal.iter().enumerate() {
            let row = features(signal, other, index, order, radius);
            let error = sample.wrapping_sub(predict(&row, coefficients));
            let filtered = error.wrapping_sub(filter.predict());
            filter.observe(error, filtered);
            residuals.push(fold(filtered));
        }
        let overhead = 9 + 2 * coefficients.len();
        let Some(packed) =
            crate::mix_repack::select_mixer(&residuals, 1, limit.saturating_sub(overhead))
        else {
            continue;
        };
        output.clear();
        // Layout 2 fits one regression window over the complete stream.
        output.extend_from_slice(&[
            2,
            order as u8,
            radius as u8,
            range::mixer::MODE | (profile << 5),
            0,
        ]);
        output.extend_from_slice(&(packed.len() as u32).to_le_bytes());
        output.extend(
            coefficients
                .iter()
                .flat_map(|coefficient| coefficient.to_le_bytes()),
        );
        output.extend_from_slice(&packed);
        limit = output.len();
    }
    (!output.is_empty()).then_some(output)
}

pub(crate) fn mixed_edge(pcm: &[u8], channels: usize, mut limit: usize) -> Option<Vec<u8>> {
    let mut lanes = [Vec::new(), Vec::new()];
    for (index, &sample) in pcm.as_chunks::<2>().0.iter().enumerate() {
        lanes[index % channels].push(i16::from_le_bytes(sample));
    }
    let mut output = Vec::new();
    if channels == 1 {
        output.push(0);
        output.extend(mixed_stream(&lanes[0], &[], limit.saturating_sub(1))?);
    } else {
        for anchor in 0..2 {
            let budget = limit.saturating_sub(5);
            let Some(first) = mixed_stream(&lanes[anchor], &[], budget) else {
                continue;
            };
            let Some(second) =
                mixed_stream(&lanes[1 - anchor], &lanes[anchor], budget - first.len())
            else {
                continue;
            };
            output.clear();
            output.push(1 + anchor as u8);
            crate::mix_repack::pair(&mut output, &first, &second);
            limit = output.len();
        }
    }
    (!output.is_empty()).then_some(output)
}

pub(crate) fn encode(pcm: &[u8], channels: usize, mut limit: usize, best: &mut Vec<u8>) -> bool {
    best.clear();
    if !(1..=2).contains(&channels) || !pcm.len().is_multiple_of(2 * channels) {
        return false;
    }
    let (mut left, mut right) = (Vec::new(), Vec::new());
    for (index, &sample) in pcm.as_chunks::<2>().0.iter().enumerate() {
        let channel = if index.is_multiple_of(channels) {
            &mut left
        } else {
            &mut right
        };
        channel.push(i16::from_le_bytes(sample));
    }
    if left.len() < 64 {
        return false;
    }
    let (mut first, mut second) = (Vec::new(), Vec::new());
    if channels == 1 {
        if encode_anchor(&left, limit.saturating_sub(1), &mut first) {
            best.push(0);
            best.extend_from_slice(&first);
        }
    } else {
        for (layout, (anchor, predicted)) in
            [(&left, &right), (&right, &left)].into_iter().enumerate()
        {
            let budget = limit.saturating_sub(5);
            if !encode_anchor(anchor, budget, &mut first)
                || !encode_stream(predicted, anchor, budget - first.len(), &mut second)
            {
                continue;
            }
            best.clear();
            best.push(1 + layout as u8);
            best.extend_from_slice(&(first.len() as u32).to_le_bytes());
            best.extend_from_slice(&first);
            best.extend_from_slice(&second);
            limit = best.len();
        }
    }
    !best.is_empty()
}

pub(crate) fn decode(input: &[u8], length: usize, pcm: &mut Vec<u8>, version: u8) -> Option<()> {
    let (&layout, input) = input.split_first()?;
    let channels = if layout == 0 { 1 } else { 2 };
    let frames = length / (2 * channels);
    if layout > 2 || frames < 64 || !length.is_multiple_of(2 * channels) {
        return None;
    }
    let (mut first, mut second) = (Vec::new(), Vec::new());
    pcm.clear();
    if layout == 0 {
        decode_anchor(input, frames, &mut first, version)?;
        pcm.extend(first.iter().flat_map(|value| value.to_le_bytes()));
    } else {
        let bytes = u32::from_le_bytes(input.get(..4)?.try_into().ok()?) as usize;
        let (anchor, predicted) = input.get(4..)?.split_at_checked(bytes)?;
        decode_anchor(anchor, frames, &mut first, version)?;
        decode_stream(predicted, frames, &first, &mut second, version)?;
        if layout == 2 {
            std::mem::swap(&mut first, &mut second);
        }
        for (left, right) in first.into_iter().zip(second) {
            pcm.extend_from_slice(&left.to_le_bytes());
            pcm.extend_from_slice(&right.to_le_bytes());
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalized_residual_filter_stays_synchronized_through_wraparound() {
        for profile in 1..=3 {
            let mut encoder = ResidualFilter::new(profile);
            let mut decoder = ResidualFilter::new(profile);
            for i in 0..1024i32 {
                let value = (i * i * 83) as i16;
                let error = value.wrapping_sub(encoder.predict());
                encoder.observe(value, error);
                let reconstructed = error.wrapping_add(decoder.predict());
                assert_eq!(value, reconstructed);
                decoder.observe(reconstructed, error);
            }
        }
    }

    #[test]
    fn fixed_point_models_restore_mono_and_stereo_and_reject_bad_lengths() {
        let anchor: Vec<_> = (0i32..271).map(|i| (1603 * i + i * i) as i16).collect();
        for channels in 1..=2 {
            let mut pcm = Vec::new();
            for (index, &value) in anchor.iter().enumerate() {
                pcm.extend_from_slice(&value.to_le_bytes());
                if channels == 2 {
                    let next = anchor.get(index + 1).copied().unwrap_or(0);
                    let other = (i32::from(value) / 2 + i32::from(next) / 2) as i16;
                    pcm.extend_from_slice(&other.to_le_bytes());
                }
            }
            let mut packed = Vec::new();
            assert!(encode(&pcm, channels, pcm.len(), &mut packed));
            let mut decoded = Vec::new();
            assert_eq!(decode(&packed, pcm.len(), &mut decoded, 0), Some(()));
            assert_eq!(decoded, pcm);
            assert!(decode(&packed[..packed.len() - 1], pcm.len(), &mut decoded, 0).is_none());
            packed[0] = 255;
            assert!(decode(&packed, pcm.len(), &mut decoded, 0).is_none());
        }
    }
}
