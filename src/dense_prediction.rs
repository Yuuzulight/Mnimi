//! Dense, locally fitted waveform prediction with a continuous residual cascade.

use crate::{mix_repack, regression::ResidualFilter, stereo};

const Q: i64 = 1 << 18;
const BOUND: i32 = 8 * Q as i32;
const FEATURES: usize = 129;

#[derive(Clone, Copy)]
struct Profile {
    order: usize,
    radius: isize,
    window: usize,
    slow_taps: usize,
    weighted: bool,
}

const PROFILES: [Profile; 4] = [
    Profile {
        order: 48,
        radius: 8,
        window: 8192,
        slow_taps: 64,
        weighted: true,
    },
    Profile {
        order: 96,
        radius: 12,
        window: 16_384,
        slow_taps: 128,
        weighted: true,
    },
    Profile {
        order: 96,
        radius: 16,
        window: usize::MAX,
        slow_taps: 256,
        weighted: true,
    },
    Profile {
        order: 48,
        radius: 8,
        window: usize::MAX,
        slow_taps: 64,
        weighted: false,
    },
];

fn value(pcm: &[i16], index: usize, shift: isize) -> i32 {
    i32::from(
        pcm.get(index.wrapping_add_signed(shift))
            .copied()
            .unwrap_or(0),
    )
}

fn features(own: &[i16], anchor: &[i16], at: usize, profile: Profile, row: &mut [i32; FEATURES]) {
    waveform_features(own, anchor, at, profile.order, profile.radius, row);
}

pub(crate) fn waveform_features(
    own: &[i16],
    anchor: &[i16],
    at: usize,
    order: usize,
    radius: isize,
    row: &mut [i32],
) {
    let previous = value(own, at, -1);
    row[0] = previous;
    for (i, x) in row[1..order].iter_mut().enumerate() {
        let lag = -(i as isize) - 1;
        *x = value(own, at, lag) - value(own, at, lag - 1);
    }
    if !anchor.is_empty() {
        row[order] = value(anchor, at, 0) - previous;
        for (i, shift) in (-radius..radius).enumerate() {
            row[order + 1 + i] = value(anchor, at, shift + 1) - value(anchor, at, shift);
        }
    }
}

fn dimensions(profile: Profile, has_anchor: bool) -> usize {
    profile.order
        + if has_anchor {
            1 + 2 * profile.radius as usize
        } else {
            0
        }
}

fn forecast(previous: i32, row: &[i32], weights: &[i32]) -> i16 {
    let dot: i64 = row
        .iter()
        .zip(weights)
        .map(|(&x, &weight)| i64::from(x) * i64::from(weight))
        .sum();
    (i64::from(previous) + ((dot + Q / 2) >> 18)).clamp(i64::from(i16::MIN), i64::from(i16::MAX))
        as i16
}

pub(crate) fn solve<const N: usize>(
    rows: &[([i32; N], i32)],
    size: usize,
    prior: Option<&[i32]>,
) -> Vec<i32> {
    let scale = prior.map_or(1.0, |weights| {
        rows.iter()
            .map(|(row, y)| {
                let estimate = row
                    .iter()
                    .zip(weights)
                    .map(|(&x, &coef)| f64::from(x) * f64::from(coef))
                    .sum::<f64>()
                    / Q as f64;
                (estimate - f64::from(*y)).abs()
            })
            .sum::<f64>()
            / rows.len() as f64
            + 1.0
    });
    let mut gram = vec![[0.0f64; N]; size];
    let mut response = [0.0; N];
    for (row, y) in rows {
        let weight = prior.map_or(1.0, |weights| {
            let estimate = row
                .iter()
                .zip(weights)
                .map(|(&x, &coef)| f64::from(x) * f64::from(coef))
                .sum::<f64>()
                / Q as f64;
            scale / (scale + (estimate - f64::from(*y)).abs())
        });
        for i in 0..size {
            let x = f64::from(row[i]) * weight;
            response[i] += x * f64::from(*y);
            for (cell, &value) in gram[i][..=i].iter_mut().zip(row) {
                *cell += x * f64::from(value);
            }
        }
    }
    for (i, row) in gram.iter_mut().enumerate() {
        row[i] = row[i] * 1.000002 + 16.0;
    }
    solve_covariance(&mut gram, &mut response);
    response[..size]
        .iter()
        .map(|&coef| ((coef * Q as f64).round() as i32).clamp(-BOUND, BOUND))
        .collect()
}

pub(crate) fn solve_covariance<const N: usize>(gram: &mut [[f64; N]], response: &mut [f64]) {
    let size = gram.len();
    for i in 0..size {
        for j in 0..i {
            let prior: f64 = (0..j).map(|k| gram[i][k] * gram[j][k]).sum();
            gram[i][j] = (gram[i][j] - prior) / gram[j][j];
        }
        let power: f64 = gram[i][..i].iter().map(|&x| x * x).sum();
        gram[i][i] = (gram[i][i] - power).max(1.0).sqrt();
        let prior: f64 = (0..i).map(|j| response[j] * gram[i][j]).sum();
        response[i] = (response[i] - prior) / gram[i][i];
    }
    for i in (0..size).rev() {
        let prior: f64 = (i + 1..size).map(|j| response[j] * gram[j][i]).sum();
        response[i] = (response[i] - prior) / gram[i][i];
    }
}

fn fit(
    own: &[i16],
    anchor: &[i16],
    interval: std::ops::Range<usize>,
    profile: Profile,
) -> Vec<i32> {
    let step = interval.len().div_ceil(512);
    let rows: Vec<_> = interval
        .step_by(step)
        .map(|at| {
            let mut row = [0; FEATURES];
            features(own, anchor, at, profile, &mut row);
            (row, difference(own, at))
        })
        .collect();
    let size = dimensions(profile, !anchor.is_empty());
    let initial = solve(&rows, size, None);
    if profile.weighted {
        solve(&rows, size, Some(&initial))
    } else {
        initial
    }
}

fn difference(pcm: &[i16], at: usize) -> i32 {
    value(pcm, at, 0) - value(pcm, at, -1)
}

fn write_coef(delta: i32, target: &mut Vec<u8>) {
    let mut code = ((delta << 1) ^ (delta >> 31)) as u32;
    while code >= 128 {
        target.push((code as u8 & 127) | 128);
        code >>= 7;
    }
    target.push(code as u8);
}

fn read_coef(input: &mut &[u8], previous: i32) -> Option<i32> {
    let mut code = 0u32;
    for shift in [0, 7, 14, 21] {
        let (&byte, rest) = input.split_first()?;
        *input = rest;
        code |= u32::from(byte & 127) << shift;
        if byte < 128 {
            let delta = (code >> 1) as i32 ^ -((code & 1) as i32);
            let coefficient = previous.checked_add(delta)?;
            return (-BOUND..=BOUND)
                .contains(&coefficient)
                .then_some(coefficient);
        }
    }
    None
}

struct Cascade {
    first: ResidualFilter,
    second: ResidualFilter,
}

impl Cascade {
    fn new(profile: Profile) -> Self {
        Self {
            first: ResidualFilter::with_taps(16, 7),
            second: ResidualFilter::with_taps(profile.slow_taps, 6),
        }
    }

    fn step(&mut self, base: i16, restore: impl FnOnce(i16) -> i16) -> (i16, i16) {
        let first = self.first.predict();
        let second = self.second.predict();
        let predicted = base.wrapping_add(first).wrapping_add(second);
        let sample = restore(predicted);
        let raw = sample.wrapping_sub(base);
        let after_first = raw.wrapping_sub(first);
        self.first.observe(raw, after_first);
        self.second
            .observe(after_first, after_first.wrapping_sub(second));
        (predicted, sample)
    }
}

fn stream(own: &[i16], anchor: &[i16], mut limit: usize) -> Option<Vec<u8>> {
    let mut best = Vec::new();
    for (index, profile) in PROFILES.into_iter().enumerate() {
        if profile.window != usize::MAX && own.len() <= profile.window {
            continue;
        }
        let mut header = vec![index as u8];
        let mut previous = vec![0; dimensions(profile, !anchor.is_empty())];
        let mut cascade = Cascade::new(profile);
        let mut symbols = Vec::with_capacity(own.len());
        let mut row = [0; FEATURES];
        for start in (0..own.len()).step_by(profile.window) {
            let end = start.saturating_add(profile.window).min(own.len());
            let weights = fit(own, anchor, start..end, profile);
            for (&value, &prev) in weights.iter().zip(&previous) {
                write_coef(value - prev, &mut header);
            }
            previous = weights;
            for (at, &sample) in own.iter().enumerate().take(end).skip(start) {
                features(own, anchor, at, profile, &mut row);
                let base = forecast(value(own, at, -1), &row, &previous);
                let (predicted, _) = cascade.step(base, |_| sample);
                let error = i32::from(sample.wrapping_sub(predicted));
                symbols.push(((error << 1) ^ (error >> 31)) as u64);
            }
        }
        if let Some(packed) =
            mix_repack::select_mixer(&symbols, 1, limit.saturating_sub(header.len()))
        {
            header.extend(packed);
            limit = header.len();
            best = header;
        }
    }
    (!best.is_empty()).then_some(best)
}

fn read_models(
    input: &mut &[u8],
    has_anchor: bool,
    count: usize,
) -> Option<(Profile, Vec<Vec<i32>>)> {
    let (&index, rest) = input.split_first()?;
    let profile = *PROFILES.get(usize::from(index))?;
    *input = rest;
    let mut windows = Vec::new();
    let mut weights = vec![0i32; dimensions(profile, has_anchor)];
    for _ in (0..count).step_by(profile.window) {
        for coef in &mut weights {
            *coef = read_coef(input, *coef)?;
        }
        windows.push(weights.clone());
    }
    Some((profile, windows))
}

pub(crate) fn refine_entropy(input: &[u8], length: usize, correction: bool) -> Option<Vec<u8>> {
    mix_repack::refine_record(input, length, |stream, frames, has_anchor| {
        let mut entropy = stream;
        read_models(&mut entropy, has_anchor, frames)?;
        mix_repack::refine_stream(stream, entropy, frames, correction)
    })
}

fn restore(mut input: &[u8], anchor: &[i16], count: usize, version: u8) -> Option<Vec<i16>> {
    let (profile, windows) = read_models(&mut input, !anchor.is_empty(), count)?;
    let mut residuals = Vec::new();
    mix_repack::decode_entropy(input, count, version, &mut residuals)?;
    let mut output = Vec::with_capacity(count);
    let mut cascade = Cascade::new(profile);
    let mut row = [0; FEATURES];
    for (errors, weights) in residuals.chunks(profile.window).zip(&windows) {
        for &code in errors {
            if code > u64::from(u16::MAX) {
                return None;
            }
            let at = output.len();
            features(&output, anchor, at, profile, &mut row);
            let base = forecast(value(&output, at, -1), &row, weights);
            let error = (code >> 1) as i16 ^ -((code & 1) as i16);
            let (_, sample) = cascade.step(base, |prediction| prediction.wrapping_add(error));
            output.push(sample);
        }
    }
    Some(output)
}

pub(crate) fn encode(pcm: &[u8], channels: usize, mut limit: usize) -> Option<Vec<u8>> {
    if !(1..=2).contains(&channels)
        || !pcm.len().is_multiple_of(2 * channels)
        || pcm.len() < 4096 * 2 * channels
    {
        return None;
    }
    if channels == 1 {
        let samples: Vec<_> = pcm
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(i16::from_le_bytes)
            .collect();
        let mut output = vec![0];
        output.extend(stream(&samples, &[], limit.saturating_sub(1))?);
        return Some(output);
    }
    let (mut left, mut right, mut mid, mut side) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for &[a, b, c, d] in pcm.as_chunks::<4>().0 {
        let (x, y) = (i16::from_le_bytes([a, b]), i16::from_le_bytes([c, d]));
        left.push(x);
        right.push(y);
        let (m, s) = stereo::split(x, y, 3);
        mid.push(m);
        side.push(s);
    }
    let mut best = Vec::new();
    for (mode, anchor, other) in [(1, &left, &right), (2, &right, &left), (3, &mid, &side)] {
        let budget = limit.saturating_sub(5);
        let Some(a) = stream(anchor, &[], budget) else {
            continue;
        };
        let Some(b) = stream(other, anchor, budget - a.len()) else {
            continue;
        };
        best.clear();
        best.push(mode);
        mix_repack::pair(&mut best, &a, &b);
        limit = best.len();
    }
    (!best.is_empty()).then_some(best)
}

pub(crate) fn decode(input: &[u8], length: usize, out: &mut Vec<u8>, version: u8) -> Option<()> {
    let (&mode, input) = input.split_first()?;
    let channels = if mode == 0 { 1 } else { 2 };
    if mode > 3 || !length.is_multiple_of(channels * 2) || length < channels * 8192 {
        return None;
    }
    let frames = length / (channels * 2);
    out.clear();
    if mode == 0 {
        out.extend(
            restore(input, &[], frames, version)?
                .into_iter()
                .flat_map(i16::to_le_bytes),
        );
        return Some(());
    }
    let (first, second) = mix_repack::split(input)?;
    let a = restore(first, &[], frames, version)?;
    let b = restore(second, &a, frames, version)?;
    for (x, y) in a.into_iter().zip(b) {
        let (left, right) = match mode {
            2 => (y, x),
            3 => stereo::join(x, y, 3),
            _ => (x, y),
        };
        out.extend_from_slice(&left.to_le_bytes());
        out.extend_from_slice(&right.to_le_bytes());
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_cross_channel_cascade_round_trips() {
        let pcm: Vec<_> = (0i32..8301)
            .flat_map(|t| {
                let x = ((t % 127) * (t % 127) * 7) as i16;
                [x, x.wrapping_add((t % 47) as i16)]
            })
            .flat_map(i16::to_le_bytes)
            .collect();
        let mut encoded = encode(&pcm, 2, pcm.len()).unwrap();
        let mut restored = Vec::new();
        assert_eq!(decode(&encoded, pcm.len(), &mut restored, 32), Some(()));
        assert_eq!(restored, pcm);
        encoded[5] = 255;
        assert!(decode(&encoded, pcm.len(), &mut restored, 32).is_none());
    }
}
