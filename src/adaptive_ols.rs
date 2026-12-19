//! Causal full-covariance fixed-point regression with two NLMS residual stages.
use crate::{periodic, range, regression::ResidualFilter, sample_map::SampleMap, stereo};

const DIM: usize = 49;
const SHIFT: u32 = 18;
const SCALE: i64 = 1 << SHIFT;
const FACTOR_SHIFT: u32 = 24;
const STATS_LIMIT: i128 = 1 << 49;

#[derive(Clone, Copy)]
struct Profile {
    order: usize,
    radius: usize,
    stride: usize,
    decay: u32,
    interval: usize,
    long_taps: usize,
    rate: u32,
}

const PROFILES: [Profile; 3] = [
    Profile {
        order: 12,
        radius: 2,
        stride: 1,
        decay: 7,
        interval: 16,
        long_taps: 32,
        rate: 6,
    },
    Profile {
        order: 20,
        radius: 4,
        stride: 2,
        decay: 7,
        interval: 32,
        long_taps: 128,
        rate: 7,
    },
    Profile {
        order: 32,
        radius: 8,
        stride: 4,
        decay: 8,
        interval: 64,
        long_taps: 256,
        rate: 7,
    },
];

fn at(values: &[i16], index: usize, delta: isize) -> i32 {
    i32::from(
        values
            .get(index.wrapping_add_signed(delta))
            .copied()
            .unwrap_or(0),
    )
}

struct Forecast {
    features: [i32; DIM],
    regression: i16,
    fast: i16,
    slow: i16,
    sample: i16,
}

struct Adaptive {
    profile: Profile,
    dimensions: usize,
    reference: bool,
    coefficients: [i64; DIM],
    gram: [[i64; DIM]; DIM],
    response: [i64; DIM],
    fast: ResidualFilter,
    slow: ResidualFilter,
}

impl Adaptive {
    fn new(profile: Profile, reference: bool) -> Self {
        let mut coefficients = [0; DIM];
        coefficients[0] = SCALE;
        Self {
            profile,
            dimensions: profile.order + if reference { 1 + profile.radius * 2 } else { 0 },
            reference,
            coefficients,
            gram: [[0; DIM]; DIM],
            response: [0; DIM],
            fast: ResidualFilter::with_taps(16, 6),
            slow: ResidualFilter::with_taps(profile.long_taps, profile.rate),
        }
    }

    fn predict(&self, own: &[i16], anchor: &[i16], index: usize, bounds: (i16, i16)) -> Forecast {
        let mut features = [0; DIM];
        features[0] = at(own, index, -1);
        for (lag, target) in features[1..self.profile.order].iter_mut().enumerate() {
            let offset = -(lag as isize) - 1;
            *target = at(own, index, offset) - at(own, index, offset - 1);
        }
        if self.reference {
            let order = self.profile.order;
            let radius = self.profile.radius;
            features[order] = at(anchor, index, 0);
            for lag in 0..radius {
                let lag = lag as isize;
                let position = order + 1 + lag as usize;
                features[position] = at(anchor, index, -lag) - at(anchor, index, -lag - 1);
                features[position + radius] = at(anchor, index, lag + 1) - at(anchor, index, lag);
            }
        }
        let dot = self.coefficients[..self.dimensions]
            .iter()
            .zip(&features)
            .map(|(&coefficient, &value)| coefficient * i64::from(value))
            .sum::<i64>();
        let regression =
            ((dot + SCALE / 2) >> SHIFT).clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16;
        let fast = self.fast.predict();
        let slow = self.slow.predict();
        let combined = i32::from(regression) + i32::from(fast) + i32::from(slow);
        let sample = combined.clamp(i32::from(bounds.0), i32::from(bounds.1)) as i16;
        Forecast {
            features,
            regression,
            fast,
            slow,
            sample,
        }
    }

    fn observe(&mut self, forecast: &Forecast, sample: i16, index: usize) {
        let raw = sample.wrapping_sub(forecast.regression);
        let after_fast = raw.wrapping_sub(forecast.fast);
        self.fast.observe(raw, after_fast);
        self.slow
            .observe(after_fast, after_fast.wrapping_sub(forecast.slow));
        if index.is_multiple_of(self.profile.stride) {
            let decay = self.profile.decay;
            for row in 0..self.dimensions {
                let value = i64::from(forecast.features[row]);
                let previous = self.response[row];
                self.response[row] = previous - (previous >> decay) + value * i64::from(sample);
                for (cell, &other) in self.gram[row][..=row].iter_mut().zip(&forecast.features) {
                    let previous = *cell;
                    *cell = previous - (previous >> decay) + value * i64::from(other);
                }
            }
        }
        if (index + 1).is_multiple_of(self.profile.interval) {
            self.refit();
        }
    }

    fn refit(&mut self) {
        let size = self.dimensions;
        let mut matrix = self.gram;
        let mut response = self.response;
        let mut coefficients = [0; DIM];
        for (i, row) in matrix[..size].iter_mut().enumerate() {
            row[i] += (row[i] >> 9).max(0) + 32;
        }
        for pivot in 0..size {
            let diagonal = i128::from(matrix[pivot][pivot].max(32));
            let column: [i64; DIM] = std::array::from_fn(|row| matrix[row][pivot]);
            for row in pivot + 1..size {
                let factor = ((i128::from(column[row]) << FACTOR_SHIFT) / diagonal)
                    .clamp(-(32 << FACTOR_SHIFT), 32 << FACTOR_SHIFT);
                let shift = |value| (factor * i128::from(value)) >> FACTOR_SHIFT;
                for (cell, &prior) in matrix[row][pivot + 1..=row]
                    .iter_mut()
                    .zip(&column[pivot + 1..=row])
                {
                    *cell =
                        (i128::from(*cell) - shift(prior)).clamp(-STATS_LIMIT, STATS_LIMIT) as i64;
                }
                response[row] = (i128::from(response[row]) - shift(response[pivot]))
                    .clamp(-STATS_LIMIT, STATS_LIMIT) as i64;
            }
        }
        for i in (0..size).rev() {
            let known: i128 = (i + 1..size)
                .map(|j| i128::from(matrix[j][i]) * i128::from(coefficients[j]))
                .sum();
            let value =
                ((i128::from(response[i]) << SHIFT) - known) / i128::from(matrix[i][i].max(32));
            coefficients[i] = value.clamp(i128::from(-8 * SCALE), i128::from(8 * SCALE)) as i64;
        }
        self.coefficients = coefficients;
    }
}

fn fold(value: i32) -> u64 {
    ((value << 1) ^ (value >> 31)) as u64
}

fn unfold(code: u64) -> Option<i32> {
    (code <= u64::from(u16::MAX) * 2).then(|| (code >> 1) as i32 ^ -((code & 1) as i32))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode {
    Plain,
    Mapped,
    Periodic,
}

fn corrected(base: i16, periodic: i32, bias: i32, (first, last): (i16, i16)) -> i16 {
    (i32::from(base) + periodic + bias).clamp(i32::from(first), i32::from(last)) as i16
}

fn encode_stream(
    samples: &[i16],
    anchor: &[i16],
    mode: Mode,
    limit: usize,
    best: &mut Vec<u8>,
) -> bool {
    let (Some(first), Some(last)) = (samples.iter().min().copied(), samples.iter().max().copied())
    else {
        return false;
    };
    let bounds = (first, last);
    let mut map_bytes = Vec::new();
    let map = (mode == Mode::Mapped)
        .then(|| SampleMap::prepare(samples, first, last, &mut map_bytes))
        .flatten();
    let (mut raw, mut mapped) = (Vec::new(), Vec::new());
    let (mut forecasts, mut errors, mut side) = (Vec::new(), Vec::new(), Vec::new());
    let (mut scratch, mut coded) = (Vec::new(), Vec::new());
    best.clear();
    for (id, profile) in PROFILES.into_iter().enumerate() {
        let mut predictor = Adaptive::new(profile, !anchor.is_empty());
        raw.clear();
        mapped.clear();
        forecasts.clear();
        errors.clear();
        for (index, &sample) in samples.iter().enumerate() {
            let forecast = predictor.predict(samples, anchor, index, bounds);
            let error = i32::from(sample) - i32::from(forecast.sample);
            if mode == Mode::Periodic {
                forecasts.push(forecast.sample);
                errors.push(error);
            } else {
                raw.push(fold(error));
            }
            if let Some(map) = &map {
                mapped.push(fold(map.difference(sample, forecast.sample)));
            }
            predictor.observe(&forecast, sample, index);
        }
        let mut consider = |symbols: &[u64], side: &[u8], flag| {
            let budget = if best.is_empty() { limit } else { best.len() };
            let settings = [1, 0, 0, 0, 0];
            if !range::select_repack(
                symbols,
                &settings,
                budget.saturating_sub(7 + side.len()),
                &mut scratch,
                &mut coded,
            ) {
                return;
            }
            best.clear();
            best.extend_from_slice(&[id as u8, flag]);
            best.extend_from_slice(&first.to_le_bytes());
            best.extend_from_slice(&last.to_le_bytes());
            best.extend_from_slice(side);
            best.extend_from_slice(&coded[3..5]);
            best.extend_from_slice(&((coded.len() - 5) as u32).to_le_bytes());
            best.extend_from_slice(&coded[5..]);
        };
        if mode == Mode::Periodic {
            for model in periodic::Model::fit(&errors) {
                let mut stage = periodic::Predictor::new(model);
                raw.clear();
                for (index, (&sample, &base)) in samples.iter().zip(&forecasts).enumerate() {
                    let (periodic, bias) = stage.correction(index, base);
                    let value = corrected(base, periodic, bias, bounds);
                    raw.push(fold(i32::from(sample) - i32::from(value)));
                    stage.observe(index, base, periodic, sample);
                }
                side.clear();
                model.write(&mut side);
                consider(&raw, &side, 0);
            }
        } else {
            consider(&raw, &[], 0);
            consider(&mapped, &map_bytes, 1);
        }
    }
    !best.is_empty()
}

fn decode_stream(
    mut input: &[u8],
    frames: usize,
    anchor: &[i16],
    periodic: bool,
    version: u8,
) -> Option<Vec<i16>> {
    let (&[id, flags, a, b, c, d], rest) = input.split_first_chunk::<6>()?;
    input = rest;
    let profile = *PROFILES.get(usize::from(id))?;
    let bounds = (i16::from_le_bytes([a, b]), i16::from_le_bytes([c, d]));
    if bounds.0 > bounds.1 {
        return None;
    }
    let map = match flags {
        0 => None,
        1 if !periodic => Some(SampleMap::read(&mut input, bounds.0, bounds.1)?),
        _ => return None,
    };
    let mut stage = if periodic {
        Some(periodic::Predictor::new(periodic::Model::read(
            &mut input, frames,
        )?))
    } else {
        None
    };
    let mut symbols = Vec::new();
    crate::sample_map::read_entropy(&mut input, frames, &mut symbols, version)?;
    if !input.is_empty() {
        return None;
    }
    let mut samples = Vec::with_capacity(frames);
    let mut predictor = Adaptive::new(profile, !anchor.is_empty());
    for (index, code) in symbols.into_iter().enumerate() {
        let residual = unfold(code)?;
        let forecast = predictor.predict(&samples, anchor, index, bounds);
        let sample = if let Some(stage) = &mut stage {
            let (periodic, bias) = stage.correction(index, forecast.sample);
            let base = corrected(forecast.sample, periodic, bias, bounds);
            let sample = i16::try_from(i32::from(base) + residual).ok()?;
            stage.observe(index, forecast.sample, periodic, sample);
            sample
        } else if let Some(map) = &map {
            map.restore(forecast.sample, residual)?
        } else {
            i16::try_from(i32::from(forecast.sample) + residual).ok()?
        };
        if !(bounds.0..=bounds.1).contains(&sample) {
            return None;
        }
        predictor.observe(&forecast, sample, index);
        samples.push(sample);
    }
    Some(samples)
}

pub(crate) fn encode(
    pcm: &[u8],
    channels: usize,
    mode: Mode,
    mut limit: usize,
    best: &mut Vec<u8>,
) -> bool {
    best.clear();
    if !(1..=2).contains(&channels)
        || !pcm.len().is_multiple_of(2 * channels)
        || pcm.len() < 2 * channels * 64
    {
        return false;
    }
    let mut mono = Vec::new();
    let (mut left, mut right) = (Vec::new(), Vec::new());
    if channels == 1 {
        mono.extend(
            pcm.as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(i16::from_le_bytes),
        );
    } else {
        for &[a, b, c, d] in pcm.as_chunks::<4>().0 {
            left.push(i16::from_le_bytes([a, b]));
            right.push(i16::from_le_bytes([c, d]));
        }
    }
    let (mut mid, mut side) = (Vec::new(), Vec::new());
    for (&left, &right) in left.iter().zip(&right) {
        let (a, b) = stereo::split(left, right, 3);
        mid.push(a);
        side.push(b);
    }
    let layouts: &[(u8, &[i16], &[i16])] = if channels == 1 {
        &[(0, &mono, &[])]
    } else {
        &[(1, &left, &right), (2, &right, &left), (3, &mid, &side)]
    };
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for &(layout, first, second) in layouts {
        if !encode_stream(first, &[], mode, limit.saturating_sub(5), &mut a)
            || (!second.is_empty()
                && !encode_stream(second, first, mode, limit - 5 - a.len(), &mut b))
        {
            continue;
        }
        best.clear();
        best.push(layout);
        best.extend_from_slice(&(a.len() as u32).to_le_bytes());
        best.extend_from_slice(&a);
        if !second.is_empty() {
            best.extend_from_slice(&b);
        }
        limit = best.len();
    }
    !best.is_empty()
}

pub(crate) fn decode(
    input: &[u8],
    length: usize,
    output: &mut Vec<u8>,
    periodic: bool,
    version: u8,
) -> Option<()> {
    let (&[layout, a, b, c, d], rest) = input.split_first_chunk::<5>()?;
    let channels = if layout == 0 { 1 } else { 2 };
    if layout > 3
        || (periodic && layout == 0)
        || !length.is_multiple_of(2 * channels)
        || length < 2 * channels * 64
    {
        return None;
    }
    let frames = length / (2 * channels);
    let (first, second) = rest.split_at_checked(u32::from_le_bytes([a, b, c, d]) as usize)?;
    let first = decode_stream(first, frames, &[], periodic, version)?;
    output.clear();
    if layout == 0 {
        if !second.is_empty() {
            return None;
        }
        output.extend(first.into_iter().flat_map(i16::to_le_bytes));
    } else {
        let second = decode_stream(second, frames, &first, periodic, version)?;
        for (a, b) in first.into_iter().zip(second) {
            let (left, right) = match layout {
                2 => (b, a),
                3 => stereo::join(a, b, 3),
                _ => (a, b),
            };
            output.extend_from_slice(&left.to_le_bytes());
            output.extend_from_slice(&right.to_le_bytes());
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_adaptive_records_restore_stereo_and_select_rank_mapping() {
        let mut state = 0x1459_a8b3u32;
        let samples: Vec<_> = (0..385)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                [-29_000i16, -15_000, 4_000, 29_000][(state >> 30) as usize]
            })
            .collect();
        let mono: Vec<_> = samples.iter().copied().flat_map(i16::to_le_bytes).collect();
        let stereo: Vec<_> = samples
            .iter()
            .enumerate()
            .flat_map(|(index, &first)| [first, samples[(index + 1).min(samples.len() - 1)]])
            .flat_map(i16::to_le_bytes)
            .collect();
        let mut packed = Vec::new();
        let mut restored = Vec::new();
        assert!(encode(&mono, 1, Mode::Mapped, mono.len(), &mut packed));
        assert_eq!(packed[6], 1);
        assert_eq!(
            decode(&packed, mono.len(), &mut restored, false, 0),
            Some(())
        );
        assert_eq!(restored, mono);
        assert!(encode(&stereo, 2, Mode::Mapped, stereo.len(), &mut packed));
        assert_eq!(
            decode(&packed, stereo.len(), &mut restored, false, 0),
            Some(())
        );
        assert_eq!(restored, stereo);
        packed[6] = 255;
        assert!(decode(&packed, stereo.len(), &mut restored, false, 0).is_none());
    }

    #[test]
    fn periodic_stereo_restores_samples_and_rejects_invalid_model_lengths() {
        let stereo: Vec<_> = (0i32..2500)
            .flat_map(|frame| {
                let sample = (frame % 193 * (frame % 193) * 31) as i16;
                [sample, sample.wrapping_add((frame % 71) as i16)]
            })
            .flat_map(i16::to_le_bytes)
            .collect();
        let mut packed = Vec::new();
        let mut restored = Vec::new();
        assert!(encode(
            &stereo,
            2,
            Mode::Periodic,
            stereo.len(),
            &mut packed
        ));
        assert_eq!(
            decode(&packed, stereo.len(), &mut restored, true, 0),
            Some(())
        );
        assert_eq!(restored, stereo);
        packed[11] = 5;
        assert!(decode(&packed, stereo.len(), &mut restored, true, 0).is_none());
    }

    #[test]
    fn two_stage_refinement_can_copy_a_version_21_ols_record() {
        use crate::{
            Digest, MAGIC_V21, OLS_RANGE, RangeExperiment, Sha256, refine_range, write_record,
        };

        let pcm = [0; 1024];
        let mut payload = Vec::new();
        assert!(encode(&pcm, 2, Mode::Plain, pcm.len(), &mut payload));
        let mut old_archive = MAGIC_V21.to_vec();
        old_archive.extend_from_slice(&(pcm.len() as u64).to_le_bytes());
        write_record(&mut old_archive, OLS_RANGE, pcm.len(), &payload).unwrap();
        old_archive.push(0);
        old_archive.extend_from_slice(&Sha256::digest(pcm));
        let mut new_archive = Vec::new();
        refine_range(
            &mut old_archive.as_slice(),
            &mut new_archive,
            RangeExperiment::TwoStageStereo,
        )
        .unwrap();
        assert_eq!(&new_archive[8..], &old_archive[8..]);
        let mut restored = Vec::new();
        crate::decode(&mut new_archive.as_slice(), &mut restored).unwrap();
        assert_eq!(restored, pcm);
    }
}
