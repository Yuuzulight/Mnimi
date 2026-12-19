//! Bounded integer prediction of an existing stream's folded residuals.

use crate::{dense_prediction, mix_repack, range};

pub(crate) const LAYOUT: u8 = 252;
pub(crate) const COMPACT_LAYOUT: u8 = 251;
const LIMIT: usize = 16_384;
const UNIT: i64 = 256;
const WEIGHT_UNIT: i64 = 1 << 10;
const FIT_SHIFT: u32 = 8;
const FEATURES: usize = 56;
const LAGS: [usize; 42] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 28, 32,
    36, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 384, 512, 768,
];
const DIMENSIONS: [usize; 4] = [18, 44, FEATURES, 10];

struct Context {
    power: i32,
    slow: i32,
}

impl Context {
    fn new() -> Self {
        Self {
            power: 256,
            slow: 256,
        }
    }

    fn scale(&self) -> i32 {
        ((self.power + 128) >> 8).max(1)
    }

    fn features(&self, previous: &[i16], profile: usize) -> [i32; FEATURES] {
        let mut row = [0; FEATURES];
        let scale = self.scale();
        row[0] = UNIT as i32;
        row[1] = ((self.slow.max(256)) / scale).min(1024);
        for (cell, &lag) in row[2..DIMENSIONS[profile].min(44)].iter_mut().zip(&LAGS) {
            let sample = previous
                .len()
                .checked_sub(lag)
                .and_then(|index| previous.get(index))
                .copied()
                .unwrap_or(0);
            *cell = (i32::from(sample) * UNIT as i32)
                .div_euclid(scale)
                .clamp(-1024, 1024);
        }
        if profile == 2 {
            for (i, (a, b)) in [(2, 3), (3, 4), (4, 5), (2, 6), (2, 9), (3, 10)]
                .into_iter()
                .enumerate()
            {
                let difference = row[a] - row[b];
                row[44 + 2 * i] = difference.clamp(0, 1024);
                row[45 + 2 * i] = (-difference).clamp(0, 1024);
            }
        }
        row
    }

    fn observe(&mut self, value: i16) {
        let magnitude = i32::from(value).abs() << 8;
        self.power += (magnitude - self.power) >> 5;
        self.slow += (magnitude - self.slow) >> 10;
    }
}

fn estimate(row: &[i32], weights: &[i16], scale: i32) -> i16 {
    let dot: i64 = row
        .iter()
        .zip(weights)
        .map(|(&feature, &weight)| i64::from(feature) * i64::from(weight))
        .sum();
    let limit = UNIT * WEIGHT_UNIT;
    let dot = dot.clamp(-2 * limit, 2 * limit);
    ((dot * i64::from(scale) + limit / 2).div_euclid(limit))
        .clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16
}

fn fold(value: i16) -> u64 {
    let value = i32::from(value);
    ((value << 1) ^ (value >> 31)) as u64
}

fn unfold(value: u64) -> Option<i16> {
    (value <= u64::from(u16::MAX)).then(|| (value >> 1) as i16 ^ -((value & 1) as i16))
}

fn samples(values: &[u64]) -> Option<Vec<i16>> {
    values.iter().copied().map(unfold).collect()
}

fn fit(values: &[i16], profile: usize, robust: bool) -> Vec<i16> {
    let mut context = Context::new();
    let step = values.len().div_ceil(4096).max(1);
    let mut rows = Vec::new();
    for (at, &value) in values.iter().enumerate() {
        if at.is_multiple_of(LIMIT) {
            context = Context::new();
        }
        if at.is_multiple_of(step) {
            let row = context.features(&values[at / LIMIT * LIMIT..at], profile);
            let target = (i32::from(value) * UNIT as i32)
                .div_euclid(context.scale())
                .clamp(-4096, 4096);
            rows.push((row, target));
        }
        context.observe(value);
    }
    let first = dense_prediction::solve(&rows, DIMENSIONS[profile], None);
    let weights = if robust {
        dense_prediction::solve(&rows, DIMENSIONS[profile], Some(&first))
    } else {
        first
    };
    weights
        .into_iter()
        .map(|weight| ((weight + (1 << (FIT_SHIFT - 1))) >> FIT_SHIFT) as i16)
        .collect()
}

pub(crate) fn encode(values: &[u64], limit: usize) -> Option<Vec<u8>> {
    encode_profiles(values, limit, false)
}

pub(crate) fn encode_compact(values: &[u64], limit: usize) -> Option<Vec<u8>> {
    encode_profiles(values, limit, true)
}

fn encode_profiles(values: &[u64], mut limit: usize, allow_compact: bool) -> Option<Vec<u8>> {
    if values.len() < if allow_compact { 512 } else { 2048 } {
        return None;
    }
    let values = samples(values)?;
    let mut best = Vec::new();
    let mut differences = Vec::with_capacity(values.len());
    let profiles = if allow_compact {
        DIMENSIONS.len()
    } else {
        DIMENSIONS.len() - 1
    };
    for profile in 0..profiles {
        for robust in [false, true] {
            let weights = fit(&values, profile, robust);
            let compact: Vec<_> = weights
                .iter()
                .map(|&weight| ((i32::from(weight) + 8) >> 4).clamp(-128, 127) as i8)
                .collect();
            let rounded: Vec<_> = compact
                .iter()
                .map(|&weight| i16::from(weight) << 4)
                .collect();
            for (is_compact, fitted) in [(false, &weights), (true, &rounded)] {
                if (is_compact && !allow_compact)
                    || (!is_compact && (profile == 3 || values.len() < 2048))
                {
                    continue;
                }
                let metadata = 2 + fitted.len() * if is_compact { 1 } else { 2 };
                if metadata >= limit {
                    continue;
                }
                differences.clear();
                for group in values.chunks(LIMIT) {
                    let mut context = Context::new();
                    for (at, &value) in group.iter().enumerate() {
                        let row = context.features(&group[..at], profile);
                        let predicted = estimate(&row, fitted, context.scale());
                        differences.push(fold(value.wrapping_sub(predicted)));
                        context.observe(value);
                    }
                }
                if let Some(data) = mix_repack::select_mixer(&differences, 1, limit - metadata) {
                    best.clear();
                    let layout = if is_compact { COMPACT_LAYOUT } else { LAYOUT };
                    best.extend_from_slice(&[layout, profile as u8]);
                    if is_compact {
                        best.extend(compact.iter().map(|&weight| weight as u8));
                    } else {
                        best.extend(fitted.iter().flat_map(|&weight| weight.to_le_bytes()));
                    }
                    best.extend(data);
                    limit = best.len();
                }
            }
        }
    }
    if best.is_empty() {
        return None;
    }
    let mut restored = Vec::new();
    decode(
        &best[1..],
        values.len(),
        &mut restored,
        best[0] == COMPACT_LAYOUT,
    )?;
    restored
        .iter()
        .copied()
        .eq(values.into_iter().map(fold))
        .then_some(best)
}

pub(crate) fn decode(
    input: &[u8],
    count: usize,
    output: &mut Vec<u64>,
    compact: bool,
) -> Option<()> {
    let (&profile, input) = input.split_first()?;
    let profile = usize::from(profile);
    let dimensions = *DIMENSIONS.get(profile)?;
    if profile == 3 && !compact {
        return None;
    }
    let (header, data) = input.split_at_checked(dimensions * if compact { 1 } else { 2 })?;
    let weights: Vec<_> = if compact {
        header
            .iter()
            .map(|&weight| i16::from(weight as i8) << 4)
            .collect()
    } else {
        header
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(i16::from_le_bytes)
            .collect()
    };
    range::mixer::decode(data, count, 1, output)?;
    for group in output.chunks_mut(LIMIT) {
        let mut context = Context::new();
        let mut restored = Vec::with_capacity(group.len());
        for code in group {
            let difference = unfold(*code)?;
            let row = context.features(&restored, profile);
            let predicted = estimate(&row, &weights, context.scale());
            let value = predicted.wrapping_add(difference);
            restored.push(value);
            *code = fold(value);
            context.observe(value);
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refits_and_restores_correlated_folded_residuals_across_a_reset() {
        let mut random = 271u32;
        let mut sample = 0i16;
        let values: Vec<_> = (0..LIMIT + 1109)
            .map(|_| {
                random = random.wrapping_mul(1664525).wrapping_add(1013904223);
                sample = sample.wrapping_add((random >> 29) as i16 - 4);
                fold(sample)
            })
            .collect();
        let encoded = encode(&values, 2 * values.len()).unwrap();
        let mut output = Vec::new();
        assert_eq!(
            decode(&encoded[1..], values.len(), &mut output, false),
            Some(())
        );
        assert_eq!(output, values);
        assert!(mix_repack::decode_entropy(&encoded, values.len(), 33, &mut output).is_none());
        assert_eq!(
            mix_repack::decode_entropy(&encoded, values.len(), 34, &mut output),
            Some(())
        );
        assert!(
            decode(
                &encoded[1..encoded.len() - 1],
                values.len(),
                &mut output,
                false
            )
            .is_none()
        );

        let short = &values[..768];
        let packed = encode_compact(short, 2 * short.len()).unwrap();
        assert_eq!(packed[0], COMPACT_LAYOUT);
        assert!(mix_repack::decode_mixer(&packed, short.len(), 1, 34, &mut output).is_none());
        assert_eq!(
            mix_repack::decode_mixer(&packed, short.len(), 1, 35, &mut output),
            Some(())
        );
        assert_eq!(output, short);
    }
}
