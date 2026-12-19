//! Sparse waveform-domain fit pooling own-channel and decoded-anchor taps.

use crate::{mix_repack, range};

const MAX_LAG: usize = 1024;
const MAX_TAPS: usize = 24;
const SHORT_LAGS: i16 = 12;
const ANCHOR_LEVEL: i16 = -18;
const SCALE: i64 = 4096;
const GUIDED: u8 = 128;

fn sample(signal: &[i16], index: usize, offset: isize) -> i32 {
    i32::from(
        signal
            .get(index.wrapping_add_signed(offset))
            .copied()
            .unwrap_or(0),
    )
}

fn difference(signal: &[i16], index: usize, offset: isize) -> i32 {
    sample(signal, index, offset) - sample(signal, index, offset - 1)
}

fn feature(own: &[i16], anchor: &[i16], at: usize, id: i16) -> i32 {
    match id {
        0 => sample(own, at, -1),
        ANCHOR_LEVEL => sample(anchor, at, 0) - sample(own, at, -1),
        ..=-1 => difference(anchor, at, isize::from(id) + 9),
        _ => difference(own, at, -isize::from(id)),
    }
}

fn pool(own: &[i16], anchor: &[i16]) -> Vec<i16> {
    let mut features: Vec<_> = (0..=SHORT_LAGS).collect();
    if !anchor.is_empty() {
        features.extend(ANCHOR_LEVEL..=-1);
    }
    let longest = MAX_LAG.min(own.len() / 4);
    if longest < 24 {
        return features;
    }
    let stride = (own.len() - longest).div_ceil(512);
    let mut candidates: Vec<_> = (24..=longest)
        .map(|lag| {
            let (cross, energy) =
                (longest..own.len())
                    .step_by(stride)
                    .fold((0.0, 0.0), |(cross, energy), at| {
                        let target = f64::from(difference(own, at, 0));
                        let regressor = f64::from(difference(own, at, -(lag as isize)));
                        (cross + target * regressor, energy + regressor * regressor)
                    });
            (cross * cross / (energy + 1.0), lag as i16)
        })
        .collect();
    candidates.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut selected: Vec<i16> = Vec::new();
    for (score, lag) in candidates {
        if score < 1.0 || selected.len() >= 6 {
            break;
        }
        if selected.iter().all(|&prev| prev.abs_diff(lag) > 3) {
            selected.push(lag);
        }
    }
    for id in selected {
        features.extend(id - 1..=(id + 1).min(MAX_LAG as i16));
    }
    features
}

type Tap = (i16, i16);

fn models(own: &[i16], anchor: &[i16]) -> Vec<Vec<Tap>> {
    models_region(own, anchor, 0, own.len())
}

fn models_region(own: &[i16], anchor: &[i16], begin: usize, end: usize) -> Vec<Vec<Tap>> {
    let reference = if anchor.is_empty() {
        &[]
    } else {
        &anchor[begin..end]
    };
    let features = pool(&own[begin..end], reference);
    let n = features.len();
    let mut gram = vec![vec![0.0; n]; n];
    let mut rhs = vec![0.0; n];
    let mut row = vec![0.0; n];
    for at in (begin..end).step_by((end - begin).div_ceil(1024)) {
        let target = f64::from(difference(own, at, 0));
        for (slot, &id) in row.iter_mut().zip(&features) {
            *slot = f64::from(feature(own, anchor, at, id));
        }
        for i in 0..n {
            rhs[i] += row[i] * target;
            for (cell, &value) in gram[i][..=i].iter_mut().zip(&row) {
                *cell += row[i] * value;
            }
        }
    }
    for i in 0..n {
        let (earlier, current) = gram.split_at_mut(i);
        let row = &mut current[0];
        row[i] = row[i] * 1.00005 + 1.0;
        for (j, peer) in earlier.iter_mut().enumerate() {
            peer[i] = row[j];
        }
    }

    // Pivoted Cholesky updates select taps by their incremental error reduction.
    let mut chosen = Vec::new();
    let mut eliminated = vec![false; n];
    let mut factor = vec![[0.0; MAX_TAPS]; n];
    let mut projections = Vec::with_capacity(MAX_TAPS);
    let mut output = Vec::new();
    for stage in 0..n.min(MAX_TAPS) {
        let pivot = (0..n)
            .filter(|&i| !eliminated[i])
            .max_by(|&a, &b| {
                (rhs[a] * rhs[a] / gram[a][a].max(1.0))
                    .total_cmp(&(rhs[b] * rhs[b] / gram[b][b].max(1.0)))
                    .then_with(|| b.cmp(&a))
            })
            .unwrap();
        if rhs[pivot] * rhs[pivot] < gram[pivot][pivot].max(1.0) {
            break;
        }
        let diagonal = gram[pivot][pivot].max(1.0).sqrt();
        let projection = rhs[pivot] / diagonal;
        projections.push(projection);
        factor[pivot][stage] = diagonal;
        eliminated[pivot] = true;
        chosen.push(pivot);
        for j in (0..n).filter(|&j| !eliminated[j]) {
            let col = gram[pivot][j] / diagonal;
            factor[j][stage] = col;
            rhs[j] -= col * projection;
        }
        for i in (0..n).filter(|&i| !eliminated[i]) {
            for j in (0..=i).filter(|&j| !eliminated[j]) {
                let value = gram[i][j] - factor[i][stage] * factor[j][stage];
                gram[i][j] = value;
                gram[j][i] = value;
            }
        }
        if [6, 14, MAX_TAPS].contains(&(stage + 1)) {
            output.push(quantize(&features, &chosen, &factor, &projections));
        }
    }
    if !chosen.is_empty() && ![6, 14, MAX_TAPS].contains(&chosen.len()) {
        output.push(quantize(&features, &chosen, &factor, &projections));
    }
    if output.is_empty() {
        output.push(Vec::new());
    }
    output
}

fn robust_taps(
    own: &[i16],
    anchor: &[i16],
    interval: std::ops::Range<usize>,
    seed: &[Tap],
    sharp: bool,
) -> Vec<Tap> {
    let n = seed.len();
    if n == 0 {
        return Vec::new();
    }
    let step = interval.len().div_ceil(768);
    let error: Vec<_> = interval
        .clone()
        .step_by(step)
        .map(|i| f64::from(i32::from(own[i]) - i32::from(predict(own, anchor, i, seed))))
        .collect();
    let scale = error.iter().map(|value| value.abs()).sum::<f64>() / error.len() as f64 + 1.0;
    let mut gram = [[0.0; MAX_TAPS]; MAX_TAPS];
    let mut target = [0.0; MAX_TAPS];
    for (i, residual) in interval.step_by(step).zip(error) {
        let mut weight = scale / (scale + residual.abs());
        if sharp {
            weight *= weight;
        }
        let y = f64::from(difference(own, i, 0));
        let values: Vec<_> = seed
            .iter()
            .map(|&(id, _)| f64::from(feature(own, anchor, i, id)))
            .collect();
        for j in 0..n {
            let x = values[j] * weight;
            target[j] += x * y;
            for (cell, &value) in gram[j][..=j].iter_mut().zip(&values) {
                *cell += x * value;
            }
        }
    }
    for row in 0..n {
        gram[row][row] = gram[row][row] * 1.00005 + 1.0;
        for col in 0..row {
            let prior: f64 = (0..col).map(|i| gram[row][i] * gram[col][i]).sum();
            gram[row][col] = (gram[row][col] - prior) / gram[col][col];
        }
        let square: f64 = gram[row][..row].iter().map(|x| x * x).sum();
        gram[row][row] = (gram[row][row] - square).max(1.0).sqrt();
        let prior: f64 = (0..row).map(|i| gram[row][i] * target[i]).sum();
        target[row] = (target[row] - prior) / gram[row][row];
    }
    for row in (0..n).rev() {
        let known: f64 = (row + 1..n).map(|i| target[i] * gram[i][row]).sum();
        target[row] = (target[row] - known) / gram[row][row];
    }
    seed.iter()
        .zip(target)
        .filter_map(|(&(id, _), coefficient)| {
            let coefficient = (coefficient * SCALE as f64).round() as i16;
            (coefficient != 0).then_some((id, coefficient))
        })
        .collect()
}

fn quantize(
    features: &[i16],
    chosen: &[usize],
    factor: &[[f64; MAX_TAPS]],
    rhs: &[f64],
) -> Vec<Tap> {
    let mut weights = [0.0; MAX_TAPS];
    for i in (0..chosen.len()).rev() {
        let known: f64 = (i + 1..chosen.len())
            .map(|j| factor[chosen[j]][i] * weights[j])
            .sum();
        weights[i] = (rhs[i] - known) / factor[chosen[i]][i];
    }
    let mut taps: Vec<_> = chosen
        .iter()
        .zip(weights)
        .filter_map(|(&id, weight)| {
            let weight = (weight * SCALE as f64).round() as i16;
            (weight != 0).then_some((features[id], weight))
        })
        .collect();
    taps.sort_unstable_by_key(|&(id, _)| id);
    taps
}

fn predict(own: &[i16], anchor: &[i16], index: usize, taps: &[Tap]) -> i16 {
    let dot: i64 = taps
        .iter()
        .map(|&(id, weight)| i64::from(feature(own, anchor, index, id)) * i64::from(weight))
        .sum();
    (i64::from(sample(own, index, -1)) + ((dot + SCALE / 2) >> 12))
        .clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16
}

struct Tracking {
    weights: [i64; MAX_TAPS],
    rate: Option<u32>,
    energy: i64,
    filter: crate::regression::ResidualFilter,
}

struct Estimate {
    features: [i32; MAX_TAPS],
    base: i16,
    correction: i16,
    sample: i16,
}

impl Tracking {
    fn new(taps: &[Tap], profile: u8) -> Option<Self> {
        let (rate, length) = match profile {
            0 => (None, 64),
            1 => (Some(5), 0),
            2 => (Some(7), 0),
            3 => (Some(7), 64),
            4 => (Some(7), 128),
            5 => (Some(7), 256),
            _ => return None,
        };
        let mut weights = [0; MAX_TAPS];
        for (slot, &(_, weight)) in weights.iter_mut().zip(taps) {
            *slot = i64::from(weight) << 6;
        }
        Some(Self {
            weights,
            rate,
            energy: 0,
            filter: crate::regression::ResidualFilter::with_taps(
                length,
                if length == 0 { 0 } else { 6 },
            ),
        })
    }

    fn predict(&self, own: &[i16], anchor: &[i16], at: usize, taps: &[Tap]) -> Estimate {
        let mut features = [0; MAX_TAPS];
        let mut sum = 0;
        for (i, &(id, _)) in taps.iter().enumerate() {
            let value = feature(own, anchor, at, id);
            features[i] = value;
            sum += self.weights[i] * i64::from(value);
        }
        let base = (i64::from(sample(own, at, -1)) + ((sum + (1 << 17)) >> 18))
            .clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16;
        let correction = self.filter.predict();
        let sample = (i32::from(base) + i32::from(correction))
            .clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        Estimate {
            features,
            base,
            correction,
            sample,
        }
    }

    fn observe(&mut self, forecast: &Estimate, sample: i16, count: usize) {
        let base_error = sample.wrapping_sub(forecast.base);
        self.filter
            .observe(base_error, base_error.wrapping_sub(forecast.correction));
        if let Some(rate) = self.rate {
            let features = &forecast.features[..count];
            let energy: i64 = features.iter().map(|&value| i64::from(value).pow(2)).sum();
            let divisor = energy + self.energy / 4 + 4096;
            self.energy += (energy - self.energy) / 32;
            let target = i64::from(sample) - i64::from(forecast.base);
            let gain = (target << 28) / divisor;
            let divisor = 1 << (10 + rate);
            for (weight, &value) in self.weights.iter_mut().zip(features) {
                let delta = gain * i64::from(value) / divisor;
                *weight = (*weight + delta).clamp(-(8 << 18), 8 << 18);
            }
        }
    }
}

struct Blend {
    experts: [Tracking; 3],
    global: [i32; 3],
    conditional: [[i32; 3]; 4],
    hard: bool,
}

enum Predictor {
    Single(Box<Tracking>),
    Blended(Box<Blend>),
}

impl Predictor {
    fn new(taps: &[Tap], profile: u8) -> Option<Self> {
        if matches!(profile, 6 | 7) {
            Some(Self::Blended(Box::new(Blend {
                experts: [1, 3, 5].map(|id| Tracking::new(taps, id).unwrap()),
                global: [8 * 256; 3],
                conditional: [[8 * 256; 3]; 4],
                hard: profile == 7,
            })))
        } else {
            Tracking::new(taps, profile).map(Box::new).map(Self::Single)
        }
    }

    fn step(
        &mut self,
        own: &[i16],
        anchor: &[i16],
        at: usize,
        taps: &[Tap],
        sample: impl FnOnce(i16) -> i16,
    ) -> (i16, i16) {
        match self {
            Self::Single(model) => {
                let forecast = model.predict(own, anchor, at, taps);
                let value = sample(forecast.sample);
                model.observe(&forecast, value, taps.len());
                (forecast.sample, value)
            }
            Self::Blended(model) => {
                let forecasts: [Estimate; 3] =
                    std::array::from_fn(|i| model.experts[i].predict(own, anchor, at, taps));
                let predictions = forecasts.each_ref().map(|item| item.sample);
                let span = predictions[0]
                    .abs_diff(predictions[1])
                    .max(predictions[1].abs_diff(predictions[2]))
                    .max(predictions[0].abs_diff(predictions[2]));
                let band = (span.max(1).ilog2() as usize / 3).min(3);
                let conditional = &mut model.conditional[band];
                let loss: [i32; 3] = std::array::from_fn(|i| model.global[i] + conditional[i]);
                let prediction = if model.hard {
                    let i = (0..3).min_by_key(|&i| (loss[i], i)).unwrap();
                    predictions[i]
                } else {
                    let weights = loss.map(|value| (1i64 << 29) / (i64::from(value) + 512));
                    let total: i64 = weights.iter().sum();
                    let dot: i64 = weights
                        .into_iter()
                        .zip(predictions)
                        .map(|(weight, prediction)| weight * i64::from(prediction))
                        .sum();
                    (dot / total) as i16
                };
                let value = sample(prediction);
                for i in 0..3 {
                    let error = i32::from(value.wrapping_sub(predictions[i]).unsigned_abs()) * 256;
                    model.global[i] += (error - model.global[i]) / 32;
                    conditional[i] += (error - conditional[i]) / 16;
                    model.experts[i].observe(&forecasts[i], value, taps.len());
                }
                (prediction, value)
            }
        }
    }
}

fn stream(own: &[i16], anchor: &[i16], mut budget: usize, profiles: &[u8]) -> Option<Vec<u8>> {
    let mut best = Vec::new();
    let mut values = Vec::with_capacity(own.len());
    let adaptive = !profiles.is_empty();
    let profiles = if adaptive { profiles } else { &[0] };
    for taps in models(own, anchor) {
        for &profile in profiles {
            let mut model = adaptive.then(|| Predictor::new(&taps, profile).unwrap());
            values.clear();
            values.extend(own.iter().enumerate().map(|(at, &x)| {
                let predicted = if let Some(model) = &mut model {
                    model.step(own, anchor, at, &taps, |_| x).0
                } else {
                    predict(own, anchor, at, &taps)
                };
                let v = i32::from(x.wrapping_sub(predicted));
                ((v << 1) ^ (v >> 31)) as u64
            }));
            let header = 1 + usize::from(adaptive) + 4 * taps.len();
            if let Some(packed) =
                mix_repack::select_mixer(&values, 1, budget.saturating_sub(header))
            {
                best.clear();
                if adaptive {
                    best.push(profile);
                }
                best.push(taps.len() as u8);
                for &(id, weight) in &taps {
                    best.extend_from_slice(&id.to_le_bytes());
                    best.extend_from_slice(&weight.to_le_bytes());
                }
                best.extend_from_slice(&packed);
                budget = best.len();
            }
        }
    }
    (!best.is_empty()).then_some(best)
}

fn waveform_context(anchor: &[i16]) -> Vec<u8> {
    let mut level = 0;
    anchor
        .iter()
        .enumerate()
        .map(|(at, _)| {
            let slope = difference(anchor, at, 0);
            let magnitude = slope.unsigned_abs();
            let band = ((level | 1u32).ilog2() / 2).min(8);
            let context = 1 + 4 * band + 2 * u32::from(slope < 0) + u32::from(magnitude > level);
            level = (15 * level + magnitude + 8) / 16;
            context as u8
        })
        .collect()
}

pub(crate) fn guide(payload: &[u8], length: usize) -> Option<Vec<u8>> {
    let (&layout, body) = payload.split_first()?;
    if !(1..=2).contains(&layout) {
        return None;
    }
    let (first, second) = mix_repack::split(body)?;
    let frames = length / 4;
    let anchor = restore_stream(first, &[], frames, false, None)?;
    let guide = waveform_context(&anchor);
    let (settings, entropy) = second.split_at_checked(1 + 4 * usize::from(*second.first()?))?;
    let mut values = Vec::new();
    range::mixer::decode(entropy, frames, 1, &mut values)?;
    let mut best = Vec::new();
    for bitplanes in [false, true] {
        let mut candidate = Vec::new();
        range::mixer::encode_guided(&values, 1, bitplanes, &guide, &mut candidate)?;
        if candidate.len() < entropy.len() && (best.is_empty() || candidate.len() < best.len()) {
            best = candidate;
        }
    }
    if best.is_empty() {
        return None;
    }
    let mut restored = Vec::new();
    range::mixer::decode_guided(&best, frames, 1, &guide, &mut restored)?;
    if restored != values {
        return None;
    }
    let mut second = settings.to_vec();
    second.extend_from_slice(&best);
    let mut output = vec![layout | GUIDED];
    mix_repack::pair(&mut output, first, &second);
    Some(output)
}

fn restore_stream(
    mut input: &[u8],
    anchor: &[i16],
    frames: usize,
    guided: bool,
    max_profile: Option<u8>,
) -> Option<Vec<i16>> {
    let profile = if let Some(max_profile) = max_profile {
        let (&profile, rest) = input.split_first()?;
        if profile > max_profile {
            return None;
        }
        input = rest;
        Some(profile)
    } else {
        None
    };
    let taps = read_taps(&mut input, !anchor.is_empty())?;
    let mut values = Vec::new();
    if guided {
        range::mixer::decode_guided(input, frames, 1, &waveform_context(anchor), &mut values)?;
    } else {
        range::mixer::decode(input, frames, 1, &mut values)?;
    }
    let mut restored = Vec::with_capacity(frames);
    let mut model = match profile {
        Some(profile) => Some(Predictor::new(&taps, profile)?),
        None => None,
    };
    for (at, value) in values.into_iter().enumerate() {
        if value > u64::from(u16::MAX) {
            return None;
        }
        let error = (value >> 1) as i16 ^ -((value & 1) as i16);
        let sample = if let Some(model) = &mut model {
            model
                .step(&restored, anchor, at, &taps, |prediction| {
                    prediction.wrapping_add(error)
                })
                .1
        } else {
            predict(&restored, anchor, at, &taps).wrapping_add(error)
        };
        restored.push(sample);
    }
    Some(restored)
}

fn read_taps(input: &mut &[u8], has_anchor: bool) -> Option<Vec<Tap>> {
    let (&count, rest) = input.split_first()?;
    *input = rest;
    if usize::from(count) > MAX_TAPS {
        return None;
    }
    let mut last = i16::MIN;
    let mut taps = Vec::with_capacity(usize::from(count));
    for _ in 0..count {
        let (&[a, b, c, d], rest) = input.split_first_chunk::<4>()?;
        let id = i16::from_le_bytes([a, b]);
        let weight = i16::from_le_bytes([c, d]);
        if id <= last
            || id < ANCHOR_LEVEL
            || id > MAX_LAG as i16
            || weight == 0
            || (!has_anchor && id < 0)
        {
            return None;
        }
        taps.push((id, weight));
        last = id;
        *input = rest;
    }
    Some(taps)
}

const REFIT_WINDOWS: [usize; 2] = [2048, 8192];
const REFIT_HISTORY: usize = 128;

fn warmed_predictor(own: &[i16], anchor: &[i16], start: usize, taps: &[Tap]) -> Tracking {
    let mut state = Tracking::new(taps, 3).unwrap();
    for at in start.saturating_sub(REFIT_HISTORY)..start {
        let prediction = state.predict(own, anchor, at, taps);
        state.observe(&prediction, own[at], taps.len());
    }
    state
}

fn local_taps(
    own: &[i16],
    anchor: &[i16],
    start: usize,
    end: usize,
    robust: bool,
    compact: bool,
) -> Vec<Tap> {
    let step = (end - start).div_ceil(768);
    models_region(own, anchor, start, end)
        .into_iter()
        .map(|taps| {
            if robust || compact {
                let fitted = robust_taps(own, anchor, start..end, &taps, false);
                if compact && robust {
                    robust_taps(own, anchor, start..end, &fitted, true)
                } else {
                    fitted
                }
            } else {
                taps
            }
        })
        .min_by_key(|taps| {
            let bits: u64 = (start..end)
                .step_by(step)
                .map(|at| {
                    let residual = own[at].wrapping_sub(predict(own, anchor, at, taps));
                    u64::from((u32::from(residual.unsigned_abs()) + 1).ilog2())
                })
                .sum();
            bits * step as u64 + 32 * taps.len() as u64
        })
        .unwrap_or_default()
}

fn put_var(mut value: u32, output: &mut Vec<u8>) {
    while value >= 128 {
        output.push((value as u8 & 127) | 128);
        value >>= 7;
    }
    output.push(value as u8);
}

fn get_var(input: &mut &[u8]) -> Option<u32> {
    let mut value = 0;
    for shift in [0, 7, 14] {
        let (&byte, rest) = input.split_first()?;
        *input = rest;
        value |= u32::from(byte & 127) << shift;
        if byte < 128 {
            return Some(value);
        }
    }
    None
}

fn previous_tap(taps: &[Tap], id: i16) -> i16 {
    taps.binary_search_by_key(&id, |&(prior, _)| prior)
        .map_or(0, |index| taps[index].1)
}

fn put_delta_taps(taps: &[Tap], previous: &[Tap], data: &mut Vec<u8>) {
    data.push(taps.len() as u8);
    let mut last = ANCHOR_LEVEL - 1;
    for &(id, weight) in taps {
        put_var(i32::from(id - last) as u32, data);
        let delta = i32::from(weight) - i32::from(previous_tap(previous, id));
        put_var(((delta << 1) ^ (delta >> 31)) as u32, data);
        last = id;
    }
}

fn get_delta_taps(input: &mut &[u8], previous: &[Tap], has_anchor: bool) -> Option<Vec<Tap>> {
    let (&count, rest) = input.split_first()?;
    *input = rest;
    if usize::from(count) > MAX_TAPS {
        return None;
    }
    let mut taps = Vec::with_capacity(usize::from(count));
    let mut last = ANCHOR_LEVEL - 1;
    for _ in 0..count {
        let id = i16::try_from(i32::from(last) + i32::try_from(get_var(input)?).ok()?).ok()?;
        if id <= last || id > MAX_LAG as i16 || (!has_anchor && id < 0) {
            return None;
        }
        let code = get_var(input)?;
        let delta = (code >> 1) as i32 ^ -((code & 1) as i32);
        let weight = i16::try_from(i32::from(previous_tap(previous, id)) + delta).ok()?;
        if weight == 0 {
            return None;
        }
        taps.push((id, weight));
        last = id;
    }
    Some(taps)
}

fn refit_stream(own: &[i16], anchor: &[i16], mut limit: usize, compact: bool) -> Option<Vec<u8>> {
    let mut best = Vec::new();
    let mut symbols = Vec::with_capacity(own.len());
    let windows = [REFIT_WINDOWS[0], REFIT_WINDOWS[1], 16_384, own.len()];
    for (index, window) in windows
        .into_iter()
        .take(if compact { 4 } else { 2 })
        .enumerate()
    {
        if (index < 3 && own.len() < window + 128) || own.len() < REFIT_WINDOWS[0] + 128 {
            continue;
        }
        for robust in [false, true] {
            let shift = if compact { 2 } else { 1 };
            let mut data = vec![index as u8 | (u8::from(robust) << shift)];
            symbols.clear();
            let mut previous = Vec::new();
            for start in (0..own.len()).step_by(window) {
                let end = (start + window).min(own.len());
                let taps = local_taps(own, anchor, start, end, robust, compact);
                let mut state = warmed_predictor(own, anchor, start, &taps);
                if compact {
                    put_delta_taps(&taps, &previous, &mut data);
                } else {
                    data.push(taps.len() as u8);
                    for &(id, weight) in &taps {
                        data.extend_from_slice(&id.to_le_bytes());
                        data.extend_from_slice(&weight.to_le_bytes());
                    }
                }
                for (at, &sample) in own.iter().enumerate().take(end).skip(start) {
                    let estimate = state.predict(own, anchor, at, &taps);
                    state.observe(&estimate, sample, taps.len());
                    let difference = i32::from(sample.wrapping_sub(estimate.sample));
                    symbols.push(((difference << 1) ^ (difference >> 31)) as u64);
                }
                previous = taps;
            }
            if let Some(packed) =
                mix_repack::select_mixer(&symbols, 1, limit.saturating_sub(data.len()))
            {
                data.extend(packed);
                limit = data.len();
                best = data;
            }
        }
    }
    (!best.is_empty()).then_some(best)
}

fn refit_models(
    input: &mut &[u8],
    has_anchor: bool,
    frames: usize,
    compact: bool,
) -> Option<(usize, Vec<Vec<Tap>>)> {
    let (&configuration, rest) = input.split_first()?;
    if configuration > if compact { 7 } else { 3 } {
        return None;
    }
    *input = rest;
    let index = usize::from(configuration & if compact { 3 } else { 1 });
    let window = [REFIT_WINDOWS[0], REFIT_WINDOWS[1], 16_384, frames][index];
    if (index < 3 && frames < window + 128) || frames < REFIT_WINDOWS[0] + 128 {
        return None;
    }
    let mut models: Vec<Vec<Tap>> = Vec::new();
    for _ in (0..frames).step_by(window) {
        let taps = if compact {
            get_delta_taps(input, models.last().map_or(&[], Vec::as_slice), has_anchor)?
        } else {
            read_taps(input, has_anchor)?
        };
        models.push(taps);
    }
    Some((window, models))
}

fn restore_refit(
    mut input: &[u8],
    anchor: &[i16],
    frames: usize,
    compact: bool,
    version: u8,
) -> Option<Vec<i16>> {
    let (window, models) = refit_models(&mut input, !anchor.is_empty(), frames, compact)?;
    let mut values = Vec::new();
    mix_repack::decode_entropy(
        input,
        frames,
        if compact { version } else { 29 },
        &mut values,
    )?;
    let mut restored = Vec::with_capacity(frames);
    for (errors, taps) in values.chunks(window).zip(&models) {
        let mut state = warmed_predictor(&restored, anchor, restored.len(), taps);
        for &code in errors {
            if code > u64::from(u16::MAX) {
                return None;
            }
            let at = restored.len();
            let estimate = state.predict(&restored, anchor, at, taps);
            let residual = (code >> 1) as i16 ^ -((code & 1) as i16);
            let sample = estimate.sample.wrapping_add(residual);
            state.observe(&estimate, sample, taps.len());
            restored.push(sample);
        }
    }
    Some(restored)
}

fn scale_refit(stream: &[u8], frames: usize, anchor: bool, correction: bool) -> Option<Vec<u8>> {
    let mut entropy = stream;
    refit_models(&mut entropy, anchor, frames, true)?;
    mix_repack::refine_stream(stream, entropy, frames, correction)
}

pub(crate) fn refine_entropy(
    input: &[u8],
    length: usize,
    parity: bool,
    correction: bool,
) -> Option<Vec<u8>> {
    mix_repack::refine_record(input, length, |data, frames, anchor| {
        if !parity {
            return scale_refit(data, frames, anchor, correction);
        }
        let (&mode, rest) = data.split_first()?;
        let mut lane = vec![mode];
        match mode {
            0 => lane.extend(scale_refit(rest, frames, false, correction)?),
            1 => {
                let (even, odd) = mix_repack::split(rest)?;
                mix_repack::pair(
                    &mut lane,
                    &scale_refit(even, frames.div_ceil(2), false, correction)?,
                    &scale_refit(odd, frames / 2, true, correction)?,
                );
            }
            _ => return None,
        }
        Some(lane)
    })
}

pub(crate) fn encode_refitted(
    pcm: &[u8],
    channels: usize,
    mut limit: usize,
    compact: bool,
) -> Option<Vec<u8>> {
    if !(1..=2).contains(&channels)
        || !pcm.len().is_multiple_of(channels * 2)
        || pcm.len() < (REFIT_WINDOWS[0] + 128) * channels * 2
    {
        return None;
    }
    let [mut left, mut right] = [Vec::new(), Vec::new()];
    if channels == 1 {
        left.extend(
            pcm.as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(i16::from_le_bytes),
        );
        let mut output = vec![0];
        output.extend(refit_stream(&left, &[], limit.saturating_sub(1), compact)?);
        return Some(output);
    }
    let [mut mid, mut side] = [Vec::new(), Vec::new()];
    for &[a, b, c, d] in pcm.as_chunks::<4>().0 {
        let (x, y) = (i16::from_le_bytes([a, b]), i16::from_le_bytes([c, d]));
        left.push(x);
        right.push(y);
        let (m, s) = crate::stereo::split(x, y, 3);
        mid.push(m);
        side.push(s);
    }
    let mut best = Vec::new();
    for (layout, anchor, target) in [(1, &left, &right), (2, &right, &left), (3, &mid, &side)] {
        let budget = limit.saturating_sub(5);
        let Some(first) = refit_stream(anchor, &[], budget, compact) else {
            continue;
        };
        let Some(second) = refit_stream(target, anchor, budget - first.len(), compact) else {
            continue;
        };
        best.clear();
        best.push(layout);
        mix_repack::pair(&mut best, &first, &second);
        limit = best.len();
    }
    (!best.is_empty()).then_some(best)
}

pub(crate) fn decode_refitted(
    input: &[u8],
    length: usize,
    output: &mut Vec<u8>,
    compact: bool,
    version: u8,
) -> Option<()> {
    let (&layout, data) = input.split_first()?;
    output.clear();
    if layout == 0 {
        if !length.is_multiple_of(2) {
            return None;
        }
        output.extend(
            restore_refit(data, &[], length / 2, compact, version)?
                .into_iter()
                .flat_map(i16::to_le_bytes),
        );
        return Some(());
    }
    if layout > 3 || !length.is_multiple_of(4) {
        return None;
    }
    let (first, second) = mix_repack::split(data)?;
    let x = restore_refit(first, &[], length / 4, compact, version)?;
    let y = restore_refit(second, &x, length / 4, compact, version)?;
    for (a, b) in x.into_iter().zip(y) {
        let (left, right) = match layout {
            2 => (b, a),
            3 => crate::stereo::join(a, b, 3),
            _ => (a, b),
        };
        output.extend_from_slice(&left.to_le_bytes());
        output.extend_from_slice(&right.to_le_bytes());
    }
    Some(())
}

fn parity_stream(signal: &[i16], mut limit: usize) -> Option<Vec<u8>> {
    let mut best = Vec::new();
    if let Some(forward) = refit_stream(signal, &[], limit.saturating_sub(1), true) {
        best.push(0);
        best.extend_from_slice(&forward);
        limit = best.len();
    }
    if signal.len() >= 2 * (REFIT_WINDOWS[0] + 128) {
        let even: Vec<_> = signal.iter().step_by(2).copied().collect();
        let odd: Vec<_> = signal[1..].iter().step_by(2).copied().collect();
        let budget = limit.saturating_sub(5);
        if let Some(first) = refit_stream(&even, &[], budget, true)
            && let Some(second) = refit_stream(&odd, &even, budget - first.len(), true)
        {
            best.clear();
            best.push(1);
            mix_repack::pair(&mut best, &first, &second);
        }
    }
    (!best.is_empty()).then_some(best)
}

fn restore_parity(input: &[u8], count: usize, version: u8) -> Option<Vec<i16>> {
    let (&mode, rest) = input.split_first()?;
    match mode {
        0 => restore_refit(rest, &[], count, true, version),
        1 => {
            let (first, second) = mix_repack::split(rest)?;
            let even = restore_refit(first, &[], count.div_ceil(2), true, version)?;
            let odd = restore_refit(second, &even, count / 2, true, version)?;
            let mut output = Vec::with_capacity(count);
            for (i, sample) in even.into_iter().enumerate() {
                output.push(sample);
                output.extend(odd.get(i).copied());
            }
            Some(output)
        }
        _ => None,
    }
}

pub(crate) fn encode_parity(pcm: &[u8], channels: usize, mut limit: usize) -> Option<Vec<u8>> {
    if !(1..=2).contains(&channels)
        || pcm.len() < 4 * channels * (REFIT_WINDOWS[0] + 128)
        || !pcm.len().is_multiple_of(2 * channels)
    {
        return None;
    }
    if channels == 1 {
        let lane: Vec<_> = pcm
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(i16::from_le_bytes)
            .collect();
        let stream = parity_stream(&lane, limit.saturating_sub(1))?;
        if stream[0] != 1 {
            return None;
        }
        let mut output = vec![0];
        output.extend(stream);
        return Some(output);
    }
    let (mut left, mut right, mut mid, mut side) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for &[a, b, c, d] in pcm.as_chunks::<4>().0 {
        let (x, y) = (i16::from_le_bytes([a, b]), i16::from_le_bytes([c, d]));
        let (m, s) = crate::stereo::split(x, y, 3);
        left.push(x);
        right.push(y);
        mid.push(m);
        side.push(s);
    }
    let mut best = Vec::new();
    for (layout, a, b) in [(1, &left, &right), (2, &mid, &side)] {
        let budget = limit.saturating_sub(5);
        let Some(first) = parity_stream(a, budget) else {
            continue;
        };
        let Some(second) = parity_stream(b, budget - first.len()) else {
            continue;
        };
        if first[0] == 0 && second[0] == 0 {
            continue;
        }
        best.clear();
        best.push(layout);
        mix_repack::pair(&mut best, &first, &second);
        limit = best.len();
    }
    (!best.is_empty()).then_some(best)
}

pub(crate) fn decode_parity(
    input: &[u8],
    length: usize,
    output: &mut Vec<u8>,
    version: u8,
) -> Option<()> {
    let (&layout, data) = input.split_first()?;
    output.clear();
    if layout == 0 {
        if !length.is_multiple_of(2) {
            return None;
        }
        output.extend(
            restore_parity(data, length / 2, version)?
                .into_iter()
                .flat_map(i16::to_le_bytes),
        );
        return Some(());
    }
    if layout > 2 || !length.is_multiple_of(4) {
        return None;
    }
    let (first, second) = mix_repack::split(data)?;
    let a = restore_parity(first, length / 4, version)?;
    let b = restore_parity(second, length / 4, version)?;
    for (a, b) in a.into_iter().zip(b) {
        let (left, right) = if layout == 2 {
            crate::stereo::join(a, b, 3)
        } else {
            (a, b)
        };
        output.extend_from_slice(&left.to_le_bytes());
        output.extend_from_slice(&right.to_le_bytes());
    }
    Some(())
}

pub(crate) fn encode(pcm: &[u8], channels: usize, limit: usize, adaptive: bool) -> Option<Vec<u8>> {
    let profiles: &[u8] = if adaptive { &[0, 1, 2, 3] } else { &[] };
    encode_profiles(pcm, channels, limit, profiles)
}

pub(crate) fn encode_long(pcm: &[u8], channels: usize, limit: usize) -> Option<Vec<u8>> {
    encode_profiles(pcm, channels, limit, &[4, 5])
}

pub(crate) fn encode_blended(pcm: &[u8], channels: usize, limit: usize) -> Option<Vec<u8>> {
    encode_profiles(pcm, channels, limit, &[6, 7])
}

fn encode_profiles(
    pcm: &[u8],
    channels: usize,
    mut limit: usize,
    profiles: &[u8],
) -> Option<Vec<u8>> {
    if !(1..=2).contains(&channels)
        || pcm.len() < channels * 256
        || !pcm.len().is_multiple_of(channels * 2)
    {
        return None;
    }
    let mut lanes = [Vec::new(), Vec::new()];
    for (index, &sample) in pcm.as_chunks::<2>().0.iter().enumerate() {
        lanes[index % channels].push(i16::from_le_bytes(sample));
    }
    if channels == 1 {
        let mut best = vec![0];
        best.extend(stream(&lanes[0], &[], limit.saturating_sub(1), profiles)?);
        return Some(best);
    }
    let mut best = Vec::new();
    for anchor in 0..2 {
        let budget = limit.saturating_sub(5);
        let Some(first) = stream(&lanes[anchor], &[], budget, profiles) else {
            continue;
        };
        let Some(second) = stream(
            &lanes[1 - anchor],
            &lanes[anchor],
            budget - first.len(),
            profiles,
        ) else {
            continue;
        };
        best.clear();
        best.push(1 + anchor as u8);
        mix_repack::pair(&mut best, &first, &second);
        limit = best.len();
    }
    (!best.is_empty()).then_some(best)
}

fn direction(signal: &[i16], anchor: &[i16], mut limit: usize) -> Option<(Vec<u8>, bool)> {
    // v25 selected the cascade with slowly adapting taps in most changed streams.
    let profiles = [3];
    let forward = stream(signal, anchor, limit, &profiles);
    if let Some(ref bytes) = forward {
        limit = bytes.len();
    }
    let reverse_signal: Vec<_> = signal.iter().rev().copied().collect();
    let reverse_anchor: Vec<_> = anchor.iter().rev().copied().collect();
    if let Some(bytes) = stream(&reverse_signal, &reverse_anchor, limit, &profiles) {
        Some((bytes, true))
    } else {
        forward.map(|bytes| (bytes, false))
    }
}

pub(crate) fn encode_directional(pcm: &[u8], channels: usize, mut limit: usize) -> Option<Vec<u8>> {
    if !(1..=2).contains(&channels)
        || pcm.len() < channels * 256
        || !pcm.len().is_multiple_of(channels * 2)
    {
        return None;
    }
    let [mut left, mut right] = [Vec::new(), Vec::new()];
    if channels == 1 {
        left.extend(
            pcm.as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(i16::from_le_bytes),
        );
        let reverse: Vec<_> = left.into_iter().rev().collect();
        let payload = stream(&reverse, &[], limit.saturating_sub(1), &[3])?;
        let mut output = vec![4];
        output.extend(payload);
        return Some(output);
    }
    let (mut mid, mut side) = (Vec::new(), Vec::new());
    for &[a, b, c, d] in pcm.as_chunks::<4>().0 {
        let (x, y) = (i16::from_le_bytes([a, b]), i16::from_le_bytes([c, d]));
        left.push(x);
        right.push(y);
        let (m, s) = crate::stereo::split(x, y, 3);
        mid.push(m);
        side.push(s);
    }
    let mut best = Vec::new();
    for (layout, anchor, dependent) in [(1, &left, &right), (2, &right, &left), (3, &mid, &side)] {
        let budget = limit.saturating_sub(5);
        let Some((first, reverse_first)) = direction(anchor, &[], budget) else {
            continue;
        };
        let Some((second, reverse_second)) = direction(dependent, anchor, budget - first.len())
        else {
            continue;
        };
        // The inherited forward layout already competed in v25.
        if layout != 3 && !reverse_first && !reverse_second {
            continue;
        }
        best.clear();
        best.push(layout | (u8::from(reverse_first) << 2) | (u8::from(reverse_second) << 3));
        mix_repack::pair(&mut best, &first, &second);
        limit = best.len();
    }
    (!best.is_empty()).then_some(best)
}

pub(crate) fn decode_directional(
    input: &[u8],
    length: usize,
    output: &mut Vec<u8>,
    blended: bool,
) -> Option<()> {
    let (&mode, payload) = input.split_first()?;
    let layout = mode & 3;
    let reverse_first = mode & 4 != 0;
    let reverse_second = mode & 8 != 0;
    let stride = if layout == 0 { 2 } else { 4 };
    if mode > 15
        || (layout == 0 && reverse_second)
        || length < 128 * stride
        || !length.is_multiple_of(stride)
    {
        return None;
    }
    let frames = length / stride;
    let profiles = Some(if blended { 7 } else { 5 });
    output.clear();
    if layout == 0 {
        let mut samples = restore_stream(payload, &[], frames, false, profiles)?;
        if reverse_first {
            samples.reverse();
        }
        output.extend(samples.into_iter().flat_map(i16::to_le_bytes));
        return Some(());
    }
    let (first, second) = mix_repack::split(payload)?;
    let mut anchor = restore_stream(first, &[], frames, false, profiles)?;
    if reverse_first != reverse_second {
        anchor.reverse();
    }
    let mut dependent = restore_stream(second, &anchor, frames, false, profiles)?;
    if reverse_second {
        anchor.reverse();
        dependent.reverse();
    }
    for (x, y) in anchor.into_iter().zip(dependent) {
        let (left, right) = match layout {
            2 => (y, x),
            3 => crate::stereo::join(x, y, 3),
            _ => (x, y),
        };
        output.extend_from_slice(&left.to_le_bytes());
        output.extend_from_slice(&right.to_le_bytes());
    }
    Some(())
}

fn lift_model(target: &[i16], anchor: &[i16]) -> [Vec<Tap>; 3] {
    const MAX_DELAY: isize = 128;
    let margin = MAX_DELAY as usize + 1;
    let step = (target.len() - 2 * margin).div_ceil(1024).max(1);
    let mut best = (0.0f64, 0_isize, 0.0);
    for lag in -MAX_DELAY..=MAX_DELAY {
        let (dot, energy) =
            (margin..target.len() - margin)
                .step_by(step)
                .fold((0.0, 1.0), |(dot, energy), i| {
                    let x = f64::from(sample(anchor, i, lag));
                    (dot + x * f64::from(target[i]), energy + x * x)
                });
        let score = dot * dot / energy;
        if score > best.0 {
            best = (score, lag, dot / energy);
        }
    }
    let quantize = |weight: f64| (weight * SCALE as f64).round() as i16;
    let mut pair = (0.0f64, Vec::new());
    for delta in [-1, 1] {
        let lag = best.1 + delta;
        if lag.abs() > MAX_DELAY {
            continue;
        }
        let (aa, bb, ab, ay, by) = (margin..target.len() - margin).step_by(step).fold(
            (1.0, 1.0, 0.0, 0.0, 0.0),
            |(aa, bb, ab, ay, by), i| {
                let a = f64::from(sample(anchor, i, best.1));
                let b = f64::from(sample(anchor, i, lag));
                let y = f64::from(target[i]);
                (aa + a * a, bb + b * b, ab + a * b, ay + a * y, by + b * y)
            },
        );
        let (aa, bb) = (aa * 1.0001, bb * 1.0001);
        let determinant = (aa * bb - ab * ab).max(1.0);
        let a = (bb * ay - ab * by) / determinant;
        let b = (aa * by - ab * ay) / determinant;
        let score = a * ay + b * by;
        if score > pair.0 {
            pair = (
                score,
                vec![(best.1 as i16, quantize(a)), (lag as i16, quantize(b))],
            );
        }
    }
    pair.1.sort_unstable_by_key(|&(lag, _)| lag);
    [
        vec![(best.1 as i16, SCALE as i16)],
        vec![(best.1 as i16, quantize(best.2))],
        pair.1,
    ]
}

fn lift(anchor: &[i16], index: usize, taps: &[Tap]) -> i16 {
    let dot: i64 = taps
        .iter()
        .map(|&(lag, gain)| i64::from(sample(anchor, index, isize::from(lag))) * i64::from(gain))
        .sum();
    ((dot + SCALE / 2) >> 12) as i16
}

pub(crate) fn encode_lifted(pcm: &[u8], mut limit: usize) -> Option<Vec<u8>> {
    if !pcm.len().is_multiple_of(4) || pcm.len() < 512 * 4 {
        return None;
    }
    let (mut left, mut right) = (Vec::new(), Vec::new());
    for &[a, b, c, d] in pcm.as_chunks::<4>().0 {
        left.push(i16::from_le_bytes([a, b]));
        right.push(i16::from_le_bytes([c, d]));
    }
    let mut best = Vec::new();
    for (layout, anchor, target) in [(1, &left, &right), (2, &right, &left)] {
        let Some(first) = stream(anchor, &[], limit.saturating_sub(10), &[3, 5]) else {
            continue;
        };
        for taps in lift_model(target, anchor) {
            if taps.is_empty() {
                continue;
            }
            let transformed: Vec<_> = target
                .iter()
                .enumerate()
                .map(|(at, &sample)| sample.wrapping_sub(lift(anchor, at, &taps)))
                .collect();
            let overhead = 6 + taps.len() * 4 + first.len();
            let Some(second) = stream(&transformed, &[], limit.saturating_sub(overhead), &[3, 5])
            else {
                continue;
            };
            best.clear();
            best.extend_from_slice(&[layout, taps.len() as u8]);
            for (lag, weight) in taps {
                best.extend_from_slice(&lag.to_le_bytes());
                best.extend_from_slice(&weight.to_le_bytes());
            }
            mix_repack::pair(&mut best, &first, &second);
            limit = best.len();
        }
    }
    (!best.is_empty()).then_some(best)
}

pub(crate) fn decode_lifted(input: &[u8], length: usize, output: &mut Vec<u8>) -> Option<()> {
    let (&[layout, count], mut input) = input.split_first_chunk::<2>()?;
    if !(1..=2).contains(&layout)
        || !(1..=2).contains(&count)
        || !length.is_multiple_of(4)
        || length < 512 * 4
    {
        return None;
    }
    let mut taps = Vec::new();
    let mut last = i16::MIN;
    for _ in 0..count {
        let (&[a, b, c, d], rest) = input.split_first_chunk::<4>()?;
        let lag = i16::from_le_bytes([a, b]);
        if lag <= last || !(-128..=128).contains(&lag) {
            return None;
        }
        taps.push((lag, i16::from_le_bytes([c, d])));
        last = lag;
        input = rest;
    }
    let (first, second) = mix_repack::split(input)?;
    let anchor = restore_stream(first, &[], length / 4, false, Some(5))?;
    let lifted = restore_stream(second, &[], length / 4, false, Some(5))?;
    output.clear();
    for (i, a) in anchor.iter().copied().enumerate() {
        let b = lifted[i].wrapping_add(lift(&anchor, i, &taps));
        let (left, right) = if layout == 1 { (a, b) } else { (b, a) };
        output.extend_from_slice(&left.to_le_bytes());
        output.extend_from_slice(&right.to_le_bytes());
    }
    Some(())
}

pub(crate) fn decode(
    input: &[u8],
    length: usize,
    output: &mut Vec<u8>,
    adaptive: bool,
) -> Option<()> {
    let (&mode, input) = input.split_first()?;
    let guided = mode & GUIDED != 0;
    let layout = mode & !GUIDED;
    let channels = if layout == 0 { 1 } else { 2 };
    if layout > 2
        || (guided && (layout == 0 || adaptive))
        || length < channels * 256
        || !length.is_multiple_of(channels * 2)
    {
        return None;
    }
    let frames = length / (2 * channels);
    output.clear();
    if layout == 0 {
        output.extend(
            restore_stream(input, &[], frames, false, adaptive.then_some(3))?
                .into_iter()
                .flat_map(i16::to_le_bytes),
        );
    } else {
        let (first, second) = mix_repack::split(input)?;
        let anchor = restore_stream(first, &[], frames, false, adaptive.then_some(3))?;
        let target = restore_stream(second, &anchor, frames, guided, adaptive.then_some(3))?;
        let (left, right) = if layout == 1 {
            (anchor, target)
        } else {
            (target, anchor)
        };
        for (x, y) in left.into_iter().zip(right) {
            output.extend_from_slice(&x.to_le_bytes());
            output.extend_from_slice(&y.to_le_bytes());
        }
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parity_can_restore_an_odd_number_of_frames() {
        let signal: Vec<_> = (0i32..4353)
            .map(|i| ((i % 211) * (i % 211) - 19000) as i16)
            .collect();
        let even: Vec<_> = signal.iter().step_by(2).copied().collect();
        let odd: Vec<_> = signal[1..].iter().step_by(2).copied().collect();
        let first = refit_stream(&even, &[], usize::MAX, true).unwrap();
        let second = refit_stream(&odd, &even, usize::MAX, true).unwrap();
        let mut payload = vec![1];
        mix_repack::pair(&mut payload, &first, &second);
        assert_eq!(restore_parity(&payload, signal.len(), 31), Some(signal));
    }

    #[test]
    fn local_refits_keep_the_reconstructed_history() {
        let left: Vec<_> = (0i32..4251)
            .map(|i| {
                let t = i % 211;
                (if i < 2048 {
                    t * t - 14000
                } else {
                    (211 - t) * 99 - 9000
                }) as i16
            })
            .collect();
        let right: Vec<_> = left
            .iter()
            .enumerate()
            .map(|(i, &x)| x.wrapping_add((i % 171) as i16))
            .collect();
        let pcm: Vec<_> = left
            .iter()
            .zip(&right)
            .flat_map(|(&a, &b)| [a, b])
            .flat_map(i16::to_le_bytes)
            .collect();
        for compact in [false, true] {
            let mut archive = encode_refitted(&pcm, 2, pcm.len(), compact).unwrap();
            let mut wav = Vec::new();
            assert_eq!(
                decode_refitted(&archive, pcm.len(), &mut wav, compact, 30),
                Some(())
            );
            assert_eq!(wav, pcm);
            archive[5] = 255;
            assert!(decode_refitted(&archive, pcm.len(), &mut wav, compact, 30).is_none());
        }
    }

    #[test]
    fn delayed_stereo_lifting_is_reversible() {
        let mut state = 19u32;
        let anchor: Vec<_> = (0..1024)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 16) as i16
            })
            .collect();
        let target: Vec<_> = (0..anchor.len())
            .map(|i| (sample(&anchor, i, -19) / 2 + (i % 7) as i32) as i16)
            .collect();
        assert_eq!(lift_model(&target, &anchor)[1][0].0, -19);
        let pcm: Vec<_> = anchor
            .into_iter()
            .zip(target)
            .flat_map(|(a, b)| [a, b])
            .flat_map(i16::to_le_bytes)
            .collect();
        let mut rec = encode_lifted(&pcm, pcm.len()).unwrap();
        let mut restored = Vec::new();
        assert_eq!(decode_lifted(&rec, pcm.len(), &mut restored), Some(()));
        assert_eq!(restored, pcm);
        rec[1] = 3;
        assert!(decode_lifted(&rec, pcm.len(), &mut restored).is_none());
    }

    #[test]
    fn predictor_mixtures_reconstruct_after_a_signal_change() {
        let signal: Vec<_> = (0i32..1024)
            .map(|i| {
                if i < 431 {
                    (i * 71) as i16
                } else {
                    (i * i * 43) as i16
                }
            })
            .collect();
        for profile in [6, 7] {
            let bytes = stream(&signal, &[], usize::MAX, &[profile]).unwrap();
            assert_eq!(
                restore_stream(&bytes, &[], signal.len(), false, Some(7)),
                Some(signal.clone())
            );
            assert!(restore_stream(&bytes, &[], signal.len(), false, Some(5)).is_none());
        }
    }

    #[test]
    fn directional_streams_align_the_decoded_anchor_in_all_orders() {
        let left: Vec<_> = (0i32..513).map(|i| (i * i * 71) as i16).collect();
        let right: Vec<_> = left
            .iter()
            .enumerate()
            .map(|(i, &value)| value.wrapping_sub((i % 23) as i16 * 17))
            .collect();
        let pcm: Vec<_> = left
            .iter()
            .zip(&right)
            .flat_map(|(&a, &b)| [a, b])
            .flat_map(i16::to_le_bytes)
            .collect();
        for (reverse_first, reverse_second) in [(false, true), (true, false), (true, true)] {
            let mut anchor = left.clone();
            let mut dependent = right.clone();
            for (a, b) in anchor.iter_mut().zip(&mut dependent) {
                (*a, *b) = crate::stereo::split(*a, *b, 3);
            }
            if reverse_first {
                anchor.reverse();
            }
            let first = stream(&anchor, &[], usize::MAX, &[3]).unwrap();
            if reverse_first != reverse_second {
                anchor.reverse();
            }
            if reverse_second {
                dependent.reverse();
            }
            let second = stream(&dependent, &anchor, usize::MAX, &[5]).unwrap();
            let mut record =
                vec![3 | (u8::from(reverse_first) << 2) | (u8::from(reverse_second) << 3)];
            mix_repack::pair(&mut record, &first, &second);
            let mut restored = Vec::new();
            assert_eq!(
                decode_directional(&record, pcm.len(), &mut restored, false),
                Some(())
            );
            assert_eq!(restored, pcm);
            record[0] |= 16;
            assert!(decode_directional(&record, pcm.len(), &mut restored, false).is_none());
        }
    }

    #[test]
    fn fits_cross_channel_dependence_and_restores_the_whole_record() {
        let mut state = 17u32;
        let left: Vec<_> = (0..2000)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((state >> 21) as i16 - 1024) * 8
            })
            .collect();
        let right: Vec<_> = (0..left.len())
            .map(|i| (sample(&left, i, 0) / 2 + sample(&left, i, -2) / 4) as i16)
            .collect();
        let models = models(&right, &left);
        assert!(models.iter().flatten().any(|&(id, _)| id < 0));
        let pcm: Vec<_> = left
            .into_iter()
            .zip(right)
            .flat_map(|(a, b)| [a, b])
            .flat_map(i16::to_le_bytes)
            .collect();
        for adaptive in [false, true] {
            let mut packed = encode(&pcm, 2, pcm.len(), adaptive).unwrap();
            let mut output = Vec::new();
            assert_eq!(decode(&packed, pcm.len(), &mut output, adaptive), Some(()));
            assert_eq!(output, pcm);
            packed[5] = (MAX_TAPS + 1) as u8;
            assert!(decode(&packed, pcm.len(), &mut output, adaptive).is_none());
        }
    }
}
