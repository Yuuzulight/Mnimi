//! Fixed-point LPC refitted from a sliding window of reconstructed samples.
use crate::{range, stereo};

const SHIFT: u32 = 20;
const SCALE: i64 = 1 << SHIFT;
const MAX_ORDER: usize = 64;

#[derive(Clone, Copy)]
struct Profile {
    order: usize,
    window: usize,
    interval: usize,
    difference: bool,
}

const PROFILES: [Profile; 6] = [
    Profile {
        order: 16,
        window: 128,
        interval: 16,
        difference: false,
    },
    Profile {
        order: 32,
        window: 256,
        interval: 32,
        difference: false,
    },
    Profile {
        order: 48,
        window: 512,
        interval: 32,
        difference: false,
    },
    Profile {
        order: 64,
        window: 1024,
        interval: 64,
        difference: false,
    },
    Profile {
        order: 64,
        window: 2048,
        interval: 32,
        difference: true,
    },
    Profile {
        order: 24,
        window: 256,
        interval: 16,
        difference: true,
    },
];

struct Predictor {
    profile: Profile,
    history: Vec<i16>,
    cursor: usize,
    frames: usize,
    previous: i16,
    correlation: [i64; MAX_ORDER + 1],
    coefficients: [i64; MAX_ORDER],
}

impl Predictor {
    fn new(profile: Profile) -> Self {
        Self {
            profile,
            history: vec![0; (profile.window + profile.order + 1).next_power_of_two()],
            cursor: 0,
            frames: 0,
            previous: 0,
            correlation: [0; MAX_ORDER + 1],
            coefficients: [0; MAX_ORDER],
        }
    }

    fn last(&self, lag: usize) -> i64 {
        i64::from(self.history[self.cursor.wrapping_sub(lag) & (self.history.len() - 1)])
    }

    fn predict(&self) -> i16 {
        let sum = self.coefficients[..self.profile.order]
            .iter()
            .enumerate()
            .map(|(index, &coefficient)| coefficient * self.last(index + 1))
            .sum::<i64>();
        let value = ((sum + (SCALE >> 1)) >> SHIFT) as i16;
        if self.profile.difference {
            value.wrapping_add(self.previous)
        } else {
            value
        }
    }

    fn observe(&mut self, original: i16) {
        let value = if self.profile.difference {
            original.wrapping_sub(self.previous)
        } else {
            original
        };
        self.previous = original;
        let expired = self.last(self.profile.window);
        self.correlation[0] += i64::from(value).pow(2) - expired.pow(2);
        for lag in 1..=self.profile.order {
            self.correlation[lag] +=
                i64::from(value) * self.last(lag) - expired * self.last(self.profile.window + lag);
        }
        self.history[self.cursor] = value;
        self.cursor = (self.cursor + 1) & (self.history.len() - 1);
        self.frames += 1;
        if self.frames.is_multiple_of(self.profile.interval) {
            self.refit();
        }
    }

    fn refit(&mut self) {
        let energy = self.correlation[0];
        let mut error = i128::from(energy + (energy >> 10) + 1);
        let scale = i128::from(SCALE);
        let mut model = [0i64; MAX_ORDER];
        for order in 0..self.profile.order {
            let known = model[..order]
                .iter()
                .enumerate()
                .map(|(i, &weight)| i128::from(weight) * i128::from(self.correlation[order - i]))
                .sum::<i128>();
            let unexplained = i128::from(self.correlation[order + 1]) * scale - known;
            let reflection = (unexplained / error.max(1)).clamp(-scale + 512, scale - 512);
            let previous = model;
            for i in 0..order {
                model[i] -= ((reflection * i128::from(previous[order - 1 - i])) / scale) as i64;
            }
            model[order] = reflection as i64;
            if model[..=order].iter().map(|value| value.abs()).sum::<i64>() > 16 * SCALE {
                model = previous;
                break;
            }
            error = error * (scale * scale - reflection * reflection) / (scale * scale);
            if error <= 1 {
                break;
            }
        }
        self.coefficients = model;
    }
}

fn errors(input: &[i16], profile: Profile) -> Vec<i16> {
    let mut predictor = Predictor::new(profile);
    input
        .iter()
        .map(|&sample| {
            let error = sample.wrapping_sub(predictor.predict());
            predictor.observe(sample);
            error
        })
        .collect()
}

#[derive(Default)]
struct ReferenceFit {
    cross: i64,
    energy: i64,
}

impl ReferenceFit {
    fn predict(&self, sample: i16) -> i16 {
        let gain = ((self.cross << 12) / (self.energy + 4096)).clamp(-8192, 8192);
        ((gain * i64::from(sample) + 2048) >> 12) as i16
    }

    fn observe(&mut self, sample: i16, error: i16) {
        let sample = i64::from(sample);
        self.cross = self.cross - (self.cross >> 6) + sample * i64::from(error);
        self.energy = self.energy - (self.energy >> 6) + sample * sample;
    }
}

fn at(reference: &[i16], index: usize, lag: i16) -> i16 {
    reference
        .get(index.wrapping_add_signed(isize::from(lag)))
        .copied()
        .unwrap_or(0)
}

fn best_lag(target: &[i16], reference: &[i16]) -> i16 {
    let stride = (target.len() / 384).max(1);
    let bound = (target.len() / 4).min(256) as i16;
    let mut best = (0.0, 0);
    for lag in -bound..=bound {
        let (mut cross, mut energy) = (0.0, 0.0);
        for index in (usize::from(bound as u16)..target.len() - bound as usize).step_by(stride) {
            let anchor = f64::from(at(reference, index, lag));
            cross += f64::from(target[index]) * anchor;
            energy += anchor * anchor;
        }
        // The target energy is constant over the interior samples.
        let score = cross * cross / (energy + 1.0);
        if score > best.0 {
            best = (score, lag);
        }
    }
    best.1
}

fn stream(input: &[i16], reference: &[i16], limit: usize, best: &mut Vec<u8>) -> bool {
    let (mut values, mut candidate) = (Vec::new(), Vec::new());
    best.clear();
    for (id, profile) in PROFILES.into_iter().enumerate() {
        let errors = errors(input, profile);
        let lag = if reference.is_empty() {
            0
        } else {
            best_lag(&errors, reference)
        };
        for lag in [0, lag].into_iter().take(if lag == 0 { 1 } else { 2 }) {
            let mut cross = ReferenceFit::default();
            values.clear();
            for (index, &base) in errors.iter().enumerate() {
                let anchor = at(reference, index, lag);
                let error = i32::from(base.wrapping_sub(cross.predict(anchor)));
                cross.observe(anchor, base);
                values.push(((error << 1) ^ (error >> 31)) as u64);
            }
            let seed = range::seed(&values, 1);
            for mode in [6, 7, 20, 21, 22] {
                candidate.clear();
                if !reference.is_empty() {
                    candidate.extend_from_slice(&lag.to_le_bytes());
                }
                let offset = candidate.len();
                candidate.extend_from_slice(&[id as u8, mode, seed, 0, 0, 0, 0]);
                match mode {
                    6 | 7 => range::encode(&values, mode, seed, &mut candidate),
                    20 | 21 => range::encode_log(&values, mode, seed, &mut candidate),
                    _ => {
                        range::encode_planes(&values, &mut candidate);
                    }
                }
                let len = (candidate.len() - offset - 7) as u32;
                candidate[offset + 3..offset + 7].copy_from_slice(&len.to_le_bytes());
                if candidate.len() < limit && (best.is_empty() || candidate.len() < best.len()) {
                    std::mem::swap(best, &mut candidate);
                }
            }
        }
    }
    !best.is_empty()
}

fn read_stream(
    input: &mut &[u8],
    count: usize,
    reference: &[i16],
    version: u8,
) -> Option<Vec<i16>> {
    let lag = if reference.is_empty() {
        0
    } else {
        let (&bytes, rest) = input.split_first_chunk::<2>()?;
        *input = rest;
        let lag = i16::from_le_bytes(bytes);
        if lag.unsigned_abs() > 256 {
            return None;
        }
        lag
    };
    let (&[id, mode, seed, a, b, c, d], rest) = input.split_first_chunk::<7>()?;
    let profile = *PROFILES.get(id as usize)?;
    let length = u32::from_le_bytes([a, b, c, d]) as usize;
    let (entropy, rest) = rest.split_at_checked(length)?;
    *input = rest;
    let mut residuals = Vec::new();
    match mode {
        6 | 7 => range::decode(entropy, mode, seed, count, &mut residuals)?,
        20 | 21 => range::decode_log(entropy, mode, seed, count, &mut residuals)?,
        22 => range::decode_planes(entropy, count, &mut residuals)?,
        range::mixer::MODE if version >= 23 && seed == 0 => {
            crate::mix_repack::decode_mixer(entropy, count, 1, version, &mut residuals)?
        }
        _ => return None,
    }
    let mut samples = Vec::with_capacity(count);
    let mut predictor = Predictor::new(profile);
    let mut cross = ReferenceFit::default();
    for (index, code) in residuals.into_iter().enumerate() {
        if code > u64::from(u16::MAX) {
            return None;
        }
        let error = (code >> 1) as i16 ^ -((code & 1) as i16);
        let anchor = at(reference, index, lag);
        let base = error.wrapping_add(cross.predict(anchor));
        let sample = base.wrapping_add(predictor.predict());
        cross.observe(anchor, base);
        predictor.observe(sample);
        samples.push(sample);
    }
    Some(samples)
}

pub(crate) fn mixed_edge(pcm: &[u8], channels: usize, limit: usize) -> Option<Vec<u8>> {
    let layout = if channels == 1 { 0 } else { 2 };
    let mut lanes = [Vec::new(), Vec::new()];
    if channels == 1 {
        lanes[0].extend(
            pcm.as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(i16::from_le_bytes),
        );
    } else {
        for &[a, b, c, d] in pcm.as_chunks::<4>().0 {
            let (mid, side) =
                stereo::split(i16::from_le_bytes([a, b]), i16::from_le_bytes([c, d]), 3);
            lanes[0].push(mid);
            lanes[1].push(side);
        }
    }
    let mut output = vec![layout];
    for signal in &lanes[..channels] {
        let mut best = Vec::new();
        let mut budget = limit.saturating_sub(output.len() + 7);
        for id in [1, 5] {
            let values: Vec<_> = errors(signal, PROFILES[id])
                .into_iter()
                .map(|value| {
                    let value = i32::from(value);
                    ((value << 1) ^ (value >> 31)) as u64
                })
                .collect();
            if let Some(packed) = crate::mix_repack::select_mixer(&values, 1, budget) {
                budget = packed.len();
                best.clear();
                best.extend_from_slice(&[id as u8, range::mixer::MODE, 0]);
                best.extend_from_slice(&(packed.len() as u32).to_le_bytes());
                best.extend_from_slice(&packed);
            }
        }
        if best.is_empty() {
            return None;
        }
        output.extend_from_slice(&best);
    }
    Some(output)
}

pub(crate) fn encode(
    input: &[u8],
    channels: usize,
    mut limit: usize,
    result: &mut Vec<u8>,
) -> bool {
    result.clear();
    if !(1..=2).contains(&channels)
        || input.len() < channels * 128
        || !input.len().is_multiple_of(2 * channels)
    {
        return false;
    }
    let mut coded = [Vec::new(), Vec::new()];
    let layout: &[u8] = if channels == 1 { &[0] } else { &[1, 2] };
    for &mode in layout {
        let (mut first, mut second) = (Vec::new(), Vec::new());
        for bytes in input.chunks_exact(2 * channels) {
            let left = i16::from_le_bytes([bytes[0], bytes[1]]);
            if channels == 1 {
                first.push(left);
            } else {
                let right = i16::from_le_bytes([bytes[2], bytes[3]]);
                let (a, b) = stereo::split(left, right, if mode == 2 { 3 } else { 0 });
                first.push(a);
                second.push(b);
            }
        }
        let budget = limit.saturating_sub(1);
        if !stream(&first, &[], budget, &mut coded[0])
            || (channels == 2 && !stream(&second, &[], budget - coded[0].len(), &mut coded[1]))
        {
            continue;
        }
        result.clear();
        result.push(mode);
        result.extend_from_slice(&coded[0]);
        if channels == 2 {
            result.extend_from_slice(&coded[1]);
        }
        limit = result.len();
    }
    !result.is_empty()
}

pub(crate) fn coupled(
    input: &[u8],
    channels: usize,
    mut limit: usize,
    result: &mut Vec<u8>,
) -> bool {
    result.clear();
    if channels != 2 || input.len() < 256 || !input.len().is_multiple_of(4) {
        return false;
    }
    let (left, right): (Vec<_>, Vec<_>) = input
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&[a, b, c, d]| (i16::from_le_bytes([a, b]), i16::from_le_bytes([c, d])))
        .unzip();
    let (mut first, mut second) = (Vec::new(), Vec::new());
    for (index, (anchor, target)) in [(&left, &right), (&right, &left)].into_iter().enumerate() {
        let budget = limit.saturating_sub(1);
        if !stream(anchor, &[], budget, &mut first)
            || !stream(
                target,
                &errors(anchor, PROFILES[usize::from(first[0])]),
                budget - first.len(),
                &mut second,
            )
        {
            continue;
        }
        result.clear();
        result.push(3 + index as u8);
        result.extend_from_slice(&first);
        result.extend_from_slice(&second);
        limit = result.len();
    }
    !result.is_empty()
}

pub(crate) fn decode(input: &[u8], length: usize, output: &mut Vec<u8>, version: u8) -> Option<()> {
    let (&mode, mut input) = input.split_first()?;
    let channels = if mode == 0 { 1 } else { 2 };
    let frames = length / (2 * channels);
    if mode > 4 || frames < 64 || !length.is_multiple_of(2 * channels) {
        return None;
    }
    let profile = *PROFILES.get(usize::from(*input.first()?))?;
    let first = read_stream(&mut input, frames, &[], version)?;
    output.clear();
    if channels == 1 {
        output.extend(first.into_iter().flat_map(i16::to_le_bytes));
    } else {
        let reference = if mode >= 3 {
            errors(&first, profile)
        } else {
            Vec::new()
        };
        let second = read_stream(&mut input, frames, &reference, version)?;
        for (a, b) in first.into_iter().zip(second) {
            let (left, right) = match mode {
                2 => stereo::join(a, b, 3),
                4 => (b, a),
                _ => (a, b),
            };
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
    fn rolling_reference_and_independent_paths_restore_wrapped_stereo() {
        let signal: Vec<_> = (0..513).map(|i| ((i * 7309) ^ (i * 197)) as i16).collect();
        let mut pcm = Vec::new();
        for (i, &sample) in signal.iter().enumerate() {
            pcm.extend_from_slice(&sample.to_le_bytes());
            pcm.extend_from_slice(&signal[(i + 3).min(signal.len() - 1)].to_le_bytes());
        }
        for coder in [encode, coupled] {
            let mut record = Vec::new();
            let mut restored = Vec::new();
            assert!(coder(&pcm, 2, usize::MAX, &mut record));
            assert_eq!(decode(&record, pcm.len(), &mut restored, 0), Some(()));
            assert_eq!(restored, pcm);
            record[1] = 255;
            assert!(decode(&record, pcm.len(), &mut restored, 0).is_none());
        }
    }
}
