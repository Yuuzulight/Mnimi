//! Bounded waveform prediction with a shared dictionary of integer fits.

use std::io::{self, Write};

use crate::{
    CAUSAL_REFIT, CODEBOOK, causal_refit, dense_prediction, mix_repack, residual_model, rice,
    stereo, write_record,
};

pub(crate) const LIMIT: usize = 3 * 1024 * 1024;
const ORDER: usize = 96;
const RADIUS: isize = 16;
const FEATURES: usize = 177;
const BASE_FEATURES: usize = ORDER + 2 * RADIUS as usize + 1;
const WINDOW: usize = 1024;
const PACKET: usize = 16_384;
const CENTERS: usize = 64;
const UNIT: i64 = 1024;
const REVERSE_FIRST: u8 = 128;
const REVERSE_SECOND: u8 = 64;
const REPACKED: u8 = 32;
const PROFILED: u8 = 16;
const PACKET_WIDTHS: [usize; 5] = [8192, 16384, 32768, 65536, 131072];
const PACKET_REGION: usize = 65536;
const SPARSE_TERMS: usize = 12;

#[derive(Clone, Copy)]
struct Shape<'a> {
    order: usize,
    radius: isize,
    lags: &'a [u16],
}

impl Shape<'_> {
    const BASE: Self = Self {
        order: ORDER,
        radius: RADIUS,
        lags: &[],
    };
    const LONG: Self = Self {
        order: 128,
        radius: 24,
        lags: &[],
    };

    fn sparse(lags: &[u16]) -> Shape<'_> {
        Shape {
            order: ORDER,
            radius: 24,
            lags,
        }
    }

    fn size(self, anchor: &[i16]) -> usize {
        self.order
            + self.lags.len()
            + if anchor.is_empty() {
                0
            } else {
                2 * self.radius as usize + 1
            }
    }

    fn features(self, signal: &[i16], anchor: &[i16], at: usize, row: &mut [i32; FEATURES]) {
        dense_prediction::waveform_features(signal, anchor, at, self.order, self.radius, row);
        let start = self.size(anchor) - self.lags.len();
        for (&lag, cell) in self.lags.iter().zip(&mut row[start..]) {
            let recent = at.wrapping_sub(usize::from(lag));
            let a = signal.get(recent).copied().unwrap_or(0);
            let b = signal.get(recent.wrapping_sub(1)).copied().unwrap_or(0);
            *cell = i32::from(a) - i32::from(b);
        }
    }
}

struct Moments {
    gram: Vec<[f64; FEATURES]>,
    response: Vec<f64>,
    power: f64,
}

impl Moments {
    fn new(dimensions: usize) -> Self {
        Self {
            gram: vec![[0.0; FEATURES]; dimensions],
            response: vec![0.0; dimensions],
            power: 0.0,
        }
    }

    fn observe(&mut self, row: &[f64; FEATURES], target: f64, weight: f64) {
        self.power += weight * target * target;
        for (i, (cells, response)) in self.gram.iter_mut().zip(&mut self.response).enumerate() {
            let term = row[i] * weight;
            *response += term * target;
            for (cell, &feature) in cells[..=i].iter_mut().zip(row) {
                *cell += term * feature;
            }
        }
    }

    fn ridge(&mut self, absolute: f64, relative: f64) {
        let diagonal: f64 = self.gram.iter().enumerate().map(|(i, row)| row[i]).sum();
        let ridge = absolute.max(diagonal / self.gram.len() as f64 * relative);
        for (i, row) in self.gram.iter_mut().enumerate() {
            row[i] += ridge;
        }
    }

    fn combine(&mut self, other: &Self, weight: f64) {
        for (i, (left, right)) in self.gram.iter_mut().zip(&other.gram).enumerate() {
            for (out, &value) in left[..=i].iter_mut().zip(right) {
                *out += weight * value;
            }
            self.response[i] += weight * other.response[i];
        }
    }

    fn fit(&self) -> Vec<f64> {
        let mut gram = self.gram.clone();
        let mut response = self.response.clone();
        dense_prediction::solve_covariance(&mut gram, &mut response);
        response
    }

    fn cost(&self, model: &Scored) -> f64 {
        let mut total = self.power;
        for (i, &weight) in model.weights.iter().enumerate() {
            let product: f64 = self.gram[i][..=i]
                .iter()
                .zip(&model.products[i])
                .map(|(&a, &b)| a * b)
                .sum();
            total += product - 2.0 * self.response[i] * weight;
        }
        total
    }
}

struct Scored {
    weights: Vec<f64>,
    products: Vec<[f64; FEATURES]>,
}

impl Scored {
    fn new(weights: Vec<f64>) -> Self {
        let products = weights
            .iter()
            .enumerate()
            .map(|(i, &weight)| {
                let mut row = [0.0; FEATURES];
                for (cell, &other) in row[..i].iter_mut().zip(&weights) {
                    *cell = 2.0 * weight * other;
                }
                row[i] = weight * weight;
                row
            })
            .collect();
        Self { weights, products }
    }
}

fn moments(signal: &[i16], anchor: &[i16], start: usize, end: usize, shape: Shape<'_>) -> Moments {
    let mut features = [0; FEATURES];
    let step = (end - start).div_ceil(if shape.order > 96 { 384 } else { 512 });
    let rows: Vec<_> = (start..end)
        .step_by(step)
        .map(|at| {
            shape.features(signal, anchor, at, &mut features);
            let y = (i32::from(signal[at]) - features[0]) as f64 / 32768.0;
            (features.map(|value| f64::from(value) / 32768.0), y)
        })
        .collect();
    let mut first = Moments::new(shape.size(anchor));
    for (row, y) in &rows {
        first.observe(row, *y, 1.0);
    }
    first.ridge(2e-7, 2e-5);
    let initial = first.fit();
    let errors: Vec<_> = rows
        .iter()
        .map(|(row, y)| {
            let prediction: f64 = row.iter().zip(&initial).map(|(&a, &b)| a * b).sum();
            (y - prediction).abs()
        })
        .collect();
    let mut weighted = Moments::new(shape.size(anchor));
    for (at, (row, y)) in rows.iter().enumerate() {
        let neighborhood = &errors[at.saturating_sub(7)..(at + 8).min(rows.len())];
        let scale = neighborhood.iter().sum::<f64>() / neighborhood.len() as f64;
        weighted.observe(row, *y, 1.0 / (scale + 4.0 / 32768.0));
    }
    weighted.ridge(2e-7, 2e-6);
    weighted
}

fn select(stats: &Moments, centers: &[Scored]) -> usize {
    centers
        .iter()
        .enumerate()
        .map(|(i, model)| (i, stats.cost(model)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map_or(0, |(i, _)| i)
}

fn train(signal: &[i16], anchor: &[i16], shape: Shape<'_>) -> (Vec<Vec<i16>>, Vec<u8>) {
    let features = shape.size(anchor);
    let stats: Vec<_> = (0..signal.len())
        .step_by(WINDOW)
        .map(|start| {
            moments(
                signal,
                anchor,
                start,
                (start + WINDOW).min(signal.len()),
                shape,
            )
        })
        .collect();
    let local: Vec<_> = stats.iter().map(|row| Scored::new(row.fit())).collect();
    let minimum: Vec<_> = stats
        .iter()
        .zip(&local)
        .map(|(row, weight)| row.cost(weight).max(1e-7))
        .collect();
    let mut sorted = minimum.clone();
    sorted.sort_unstable_by(|a, b| a.total_cmp(b));
    let floor = sorted[sorted.len() / 10];
    let reliability: Vec<_> = minimum
        .into_iter()
        .map(|score| 1.0 / score.max(floor))
        .collect();
    let mut combined = Moments::new(features);
    for row in &stats {
        combined.combine(row, 1.0);
    }
    let mut centers = vec![Scored::new(combined.fit())];
    let mut costs = vec![f64::INFINITY; stats.len()];
    let mut chosen = vec![false; stats.len()];
    while centers.len() < CENTERS.min(stats.len()) {
        let last = centers.last().unwrap();
        for (cost, row) in costs.iter_mut().zip(&stats) {
            *cost = cost.min(row.cost(last));
        }
        let index = costs
            .iter()
            .zip(&reliability)
            .zip(&chosen)
            .enumerate()
            .filter(|(_, (_, chosen))| !**chosen)
            .map(|(i, ((cost, ratio), _))| (i, cost * ratio))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap()
            .0;
        chosen[index] = true;
        centers.push(Scored::new(local[index].weights.clone()));
    }
    for _ in 0..6 {
        let mut groups: Vec<Option<Moments>> = (0..centers.len()).map(|_| None).collect();
        for (row, &factor) in stats.iter().zip(&reliability) {
            groups[select(row, &centers)]
                .get_or_insert_with(|| Moments::new(features))
                .combine(row, factor);
        }
        for (center, group) in centers.iter_mut().zip(&groups) {
            if let Some(group) = group {
                *center = Scored::new(group.fit());
            }
        }
    }
    let quantized: Vec<Vec<i16>> = centers
        .iter()
        .map(|center| {
            center
                .weights
                .iter()
                .map(|value| (value * UNIT as f64).round().clamp(-2048.0, 2047.0) as i16)
                .collect()
        })
        .collect();
    let centers: Vec<_> = quantized
        .iter()
        .map(|row| {
            Scored::new(
                row.iter()
                    .map(|&value| f64::from(value) / UNIT as f64)
                    .collect(),
            )
        })
        .collect();
    let selected: Vec<_> = stats.iter().map(|row| select(row, &centers)).collect();
    let mut mapping = vec![None; centers.len()];
    let mut dictionary = Vec::new();
    let keys = selected
        .into_iter()
        .map(|i| {
            *mapping[i].get_or_insert_with(|| {
                dictionary.push(quantized[i].clone());
                (dictionary.len() - 1) as u8
            })
        })
        .collect();
    (dictionary, keys)
}

fn fold(value: i32) -> u64 {
    ((value << 1) ^ (value >> 31)) as u64
}

fn pack(dictionary: &[Vec<i16>], keys: &[u8], shift: u8, output: &mut Vec<u8>) {
    let dimensions = dictionary[0].len();
    let zero = vec![0; dimensions];
    let mut order: Vec<usize> = Vec::new();
    let mut parents = Vec::new();
    let mut codes = Vec::new();
    let mut new_index = vec![0; dictionary.len()];
    let mut remaining: Vec<_> = (0..dictionary.len()).collect();
    while !remaining.is_empty() {
        let (mut best, mut parent, mut cost) = (0, 0, u32::MAX);
        for (at, &model) in remaining.iter().enumerate() {
            for (index, reference) in std::iter::once(&zero)
                .chain(order.iter().map(|&previous| &dictionary[previous]))
                .enumerate()
            {
                let score = dictionary[model]
                    .iter()
                    .zip(reference)
                    .map(|(&value, &base)| (fold(i32::from(value) - i32::from(base)) + 2).ilog2())
                    .sum();
                if score < cost {
                    (best, parent, cost) = (at, index, score);
                }
            }
        }
        let model = remaining.swap_remove(best);
        let reference = if parent == 0 {
            &zero
        } else {
            &dictionary[order[parent - 1]]
        };
        codes.extend(
            dictionary[model]
                .iter()
                .zip(reference)
                .map(|(&value, &base)| fold(i32::from(value) - i32::from(base))),
        );
        parents.push(parent as u8);
        new_index[model] = order.len() as u8;
        order.push(model);
    }
    let (bits, parameter) = (0..=12u8)
        .map(|k| {
            (
                codes
                    .iter()
                    .map(|code| (code >> k) as usize + 1 + usize::from(k))
                    .sum::<usize>(),
                k,
            )
        })
        .min()
        .unwrap();
    output.extend_from_slice(&[dictionary.len() as u8, parameter | (shift << 4)]);
    output.extend_from_slice(&parents);
    let size = bits.div_ceil(8);
    output.extend_from_slice(&(size as u32).to_le_bytes());
    let start = output.len();
    output.resize(start + size, 0);
    let mut cursor = 0;
    for code in codes {
        rice::write_residual(&mut output[start..], &mut cursor, code, parameter);
    }
    output.extend(keys.iter().map(|&key| new_index[usize::from(key)]));
}

fn unpack<'a>(
    input: &mut &'a [u8],
    count: usize,
    features: usize,
    version: u8,
) -> Option<(Vec<Vec<i16>>, &'a [u8])> {
    let (&[models, coding], data) = input.split_first_chunk::<2>()?;
    let models = usize::from(models);
    let (parameter, shift) = (coding & 15, coding >> 4);
    if !(1..=CENTERS.min(count)).contains(&models)
        || parameter > 12
        || shift > if version >= 37 { 4 } else { 2 }
    {
        return None;
    }
    let (parents, data) = data.split_at_checked(models)?;
    let (coded, rest) = mix_repack::split(data)?;
    let (keys, rest) = rest.split_at_checked(count)?;
    *input = rest;
    if keys.iter().any(|&key| usize::from(key) >= models) {
        return None;
    }
    let mut bits = rice::Bits::new(coded);
    let mut table: Vec<Vec<i16>> = vec![vec![0; features]];
    for &parent in parents {
        let mut row = Vec::with_capacity(features);
        for &base in table.get(usize::from(parent))? {
            let code = bits.residual(parameter, 8190)?;
            let delta = (code >> 1) as i32 ^ -((code & 1) as i32);
            let value = i32::from(base) + delta;
            if !((-2048 >> shift)..=(2047 >> shift)).contains(&value) {
                return None;
            }
            row.push(value as i16);
        }
        table.push(row);
    }
    if !bits.finished() {
        return None;
    }
    let dictionary = table
        .into_iter()
        .skip(1)
        .map(|mut row| {
            for weight in &mut row {
                *weight <<= shift;
            }
            row
        })
        .collect();
    Some((dictionary, keys))
}

struct Filter {
    history: [i16; 512],
    weight: [i64; 256],
    at: usize,
    power: i64,
}

impl Filter {
    fn new() -> Self {
        Self {
            history: [0; 512],
            weight: [0; 256],
            at: 0,
            power: 1,
        }
    }

    fn step(&mut self, base: i16, sample: impl FnOnce(i16) -> i16) -> (i16, i16) {
        let past = &self.history[self.at..self.at + 256];
        let dot: i64 = self
            .weight
            .iter()
            .zip(past)
            .map(|(&a, &b)| a * i64::from(b))
            .sum();
        let correction = ((dot + (1 << 23)) >> 24).clamp(-32768, 32767) as i16;
        let prediction = base.wrapping_add(correction);
        let value = sample(prediction);
        let raw = value.wrapping_sub(base);
        let gain = (i64::from(raw.wrapping_sub(correction)) << 20).div_euclid(self.power.max(256));
        for (weight, &old) in self.weight.iter_mut().zip(past) {
            *weight = (*weight + gain * i64::from(old)).clamp(-(1 << 25), 1 << 25);
        }
        self.at = self.at.wrapping_sub(1) & 255;
        self.power += i64::from(raw).pow(2) - i64::from(self.history[self.at]).pow(2);
        self.history[self.at] = raw;
        self.history[self.at + 256] = raw;
        (prediction, value)
    }
}

fn predict(signal: &[i16], anchor: &[i16], at: usize, weights: &[i16], shape: Shape<'_>) -> i16 {
    let mut features = [0; FEATURES];
    shape.features(signal, anchor, at, &mut features);
    let dot: i64 = weights
        .iter()
        .zip(&features)
        .map(|(&a, &b)| i64::from(a) * i64::from(b))
        .sum();
    (i64::from(features[0]) + ((dot + UNIT / 2) >> 10)).clamp(-32768, 32767) as i16
}

fn stream(signal: &[i16], anchor: &[i16], limit: usize, extended: bool) -> Option<Vec<u8>> {
    shaped_stream(signal, anchor, limit, extended, Shape::BASE)
}

fn shaped_stream(
    signal: &[i16],
    anchor: &[i16],
    limit: usize,
    extended: bool,
    shape: Shape<'_>,
) -> Option<Vec<u8>> {
    let (dictionary, keys) = train(signal, anchor, shape);
    let mut best = None;
    let mut ceiling = limit;
    let shifts = if extended { 2..=4 } else { 0..=2 };
    for shift in shifts {
        let rounded: Vec<Vec<i16>> = dictionary
            .iter()
            .map(|row| {
                row.iter()
                    .map(|&weight| {
                        ((i32::from(weight) + (1 << shift) / 2) >> shift)
                            .clamp(-2048 >> shift, 2047 >> shift) as i16
                    })
                    .collect()
            })
            .collect();
        if let Some(candidate) = pack_stream(signal, anchor, &rounded, &keys, shift, ceiling, shape)
        {
            ceiling = candidate.len();
            best = Some(candidate);
        }
    }
    best
}

fn pack_stream(
    signal: &[i16],
    anchor: &[i16],
    dictionary: &[Vec<i16>],
    keys: &[u8],
    shift: u8,
    limit: usize,
    shape: Shape<'_>,
) -> Option<Vec<u8>> {
    let mut output = Vec::new();
    pack(dictionary, keys, shift, &mut output);
    let dictionary: Vec<Vec<i16>> = dictionary
        .iter()
        .map(|row| row.iter().map(|&x| x << shift).collect())
        .collect();
    let mut filter = Filter::new();
    for (packet, values) in signal.chunks(PACKET).enumerate() {
        let symbols: Vec<_> = values
            .iter()
            .enumerate()
            .map(|(i, &value)| {
                let at = packet * PACKET + i;
                let weights = &dictionary[usize::from(keys[at / WINDOW])];
                let base = predict(signal, anchor, at, weights, shape);
                let (prediction, _) = filter.step(base, |_| value);
                fold(i32::from(value.wrapping_sub(prediction)))
            })
            .collect();
        let ceiling = limit.checked_sub(output.len() + 4)?;
        let data = pack_residuals(&symbols, ceiling)?;
        if data.len() >= ceiling {
            return None;
        }
        output.extend_from_slice(&(data.len() as u32).to_le_bytes());
        output.extend(data);
    }
    Some(output)
}

pub(crate) fn pack_residuals(symbols: &[u64], ceiling: usize) -> Option<Vec<u8>> {
    let mixed = mix_repack::select_mixer(symbols, 1, usize::MAX)?;
    Some(residual_model::encode_compact(symbols, mixed.len().min(ceiling)).unwrap_or(mixed))
}

fn packet_plan(input: &mut &[u8], count: usize, repacked: bool) -> Option<Vec<usize>> {
    let mut sizes = Vec::new();
    if !repacked {
        sizes.extend((0..count).step_by(PACKET).map(|at| PACKET.min(count - at)));
        return Some(sizes);
    }
    let (&profile, rest) = input.split_first()?;
    *input = rest;
    if let Some(&width) = PACKET_WIDTHS.get(usize::from(profile)) {
        sizes.extend((0..count).step_by(width).map(|at| width.min(count - at)));
    } else if usize::from(profile) == PACKET_WIDTHS.len() {
        let (selectors, rest) = input.split_at_checked(count.div_ceil(PACKET_REGION))?;
        *input = rest;
        for (region, &id) in selectors.iter().enumerate() {
            let width = *PACKET_WIDTHS[..4].get(usize::from(id))?;
            let size = PACKET_REGION.min(count - region * PACKET_REGION);
            sizes.extend((0..size).step_by(width).map(|at| width.min(size - at)));
        }
    } else {
        return None;
    }
    Some(sizes)
}

fn restore(
    mut input: &[u8],
    anchor: &[i16],
    count: usize,
    version: u8,
    repacked: bool,
    profile: u8,
) -> Option<Vec<i16>> {
    let mut lags = [0; SPARSE_TERMS];
    let shape = match profile {
        0 => Shape::BASE,
        1 => Shape::LONG,
        2 => {
            let (data, rest) = input.split_at_checked(2 * SPARSE_TERMS)?;
            input = rest;
            for (lag, &bytes) in lags.iter_mut().zip(data.as_chunks::<2>().0) {
                *lag = u16::from_le_bytes(bytes);
                if !(105..=4096).contains(lag) {
                    return None;
                }
            }
            if !lags.is_sorted_by(|a, b| a < b) {
                return None;
            }
            Shape::sparse(&lags)
        }
        _ => return None,
    };
    let (dictionary, keys) = unpack(
        &mut input,
        count.div_ceil(WINDOW),
        shape.size(anchor),
        version,
    )?;
    let mut output = Vec::with_capacity(count);
    let mut symbols = Vec::new();
    let mut filter = Filter::new();
    for size in packet_plan(&mut input, count, repacked)? {
        let (coded, rest) = mix_repack::split(input)?;
        input = rest;
        mix_repack::decode_mixer(coded, size, 1, 36, &mut symbols)?;
        for &code in &symbols {
            if code > u64::from(u16::MAX) {
                return None;
            }
            let at = output.len();
            let weights = &dictionary[usize::from(keys[at / WINDOW])];
            let base = predict(&output, anchor, at, weights, shape);
            let error = (code >> 1) as i16 ^ -((code & 1) as i16);
            let (_, value) = filter.step(base, |prediction| prediction.wrapping_add(error));
            output.push(value);
        }
    }
    input.is_empty().then_some(output)
}

fn append_packet(output: &mut Vec<u8>, data: &[u8]) {
    output.extend_from_slice(&(data.len() as u32).to_le_bytes());
    output.extend_from_slice(data);
}

fn repack_lane(stream: &[u8], count: usize, features: usize) -> Option<Vec<u8>> {
    let mut source = stream;
    unpack(&mut source, count.div_ceil(WINDOW), features, 37)?;
    let metadata = stream.len() - source.len();
    let mut symbols = Vec::with_capacity(count);
    let mut recovered = Vec::new();
    let original_packets = source;
    let mut original_offsets = vec![1];
    for start in (0..count).step_by(PACKET) {
        let (coded, rest) = mix_repack::split(source)?;
        source = rest;
        original_offsets.push(1 + original_packets.len() - source.len());
        mix_repack::decode_mixer(coded, PACKET.min(count - start), 1, 37, &mut recovered)?;
        symbols.extend_from_slice(&recovered);
    }
    if !source.is_empty() || symbols.len() != count {
        return None;
    }
    let mut best = vec![1];
    best.extend_from_slice(original_packets);
    let mut variants = Vec::with_capacity(PACKET_WIDTHS.len());
    for (id, width) in PACKET_WIDTHS.into_iter().enumerate() {
        if width == PACKET {
            variants.push((
                [&[1][..], original_packets].concat(),
                original_offsets.clone(),
            ));
            continue;
        }
        let mut output = vec![id as u8];
        let mut offsets = vec![1];
        for chunk in symbols.chunks(width) {
            let data = pack_residuals(chunk, usize::MAX)?;
            append_packet(&mut output, &data);
            offsets.push(output.len());
        }
        if output.len() < best.len() {
            best.clone_from(&output);
        }
        variants.push((output, offsets));
    }
    let regions = count.div_ceil(PACKET_REGION);
    let mut adaptive = vec![PACKET_WIDTHS.len() as u8];
    adaptive.resize(1 + regions, 0);
    for region in 0..regions {
        let (id, data) = variants[..4]
            .iter()
            .enumerate()
            .map(|(id, (data, offsets))| {
                let stride = PACKET_REGION / PACKET_WIDTHS[id];
                let start = offsets[region * stride];
                let end = offsets[((region + 1) * stride).min(offsets.len() - 1)];
                (id, &data[start..end])
            })
            .min_by_key(|(_, data)| data.len())?;
        adaptive[region + 1] = id as u8;
        adaptive.extend_from_slice(data);
    }
    if adaptive.len() < best.len() {
        best = adaptive;
    }
    let mut coded = best.as_slice();
    let plan = packet_plan(&mut coded, count, true)?;
    let mut offset = 0;
    for size in plan {
        let (packet, rest) = mix_repack::split(coded)?;
        mix_repack::decode_mixer(packet, size, 1, 38, &mut recovered)?;
        if recovered != symbols[offset..offset + size] {
            return None;
        }
        offset += size;
        coded = rest;
    }
    (coded.is_empty() && offset == count).then(|| [&stream[..metadata], &best].concat())
}

pub(crate) fn repack(input: &[u8], length: usize) -> Option<Vec<u8>> {
    let (&layout, streams) = input.split_first()?;
    let mut output = vec![layout | REPACKED];
    if layout & 63 == 0 {
        output.extend(repack_lane(streams, length / 2, ORDER)?);
    } else {
        let (first, second) = mix_repack::split(streams)?;
        let count = length / 4;
        mix_repack::pair(
            &mut output,
            &repack_lane(first, count, ORDER)?,
            &repack_lane(second, count, BASE_FEATURES)?,
        );
    }
    (output.len() < input.len()).then_some(output)
}

fn choose_lane(
    signal: &[i16],
    anchor: &[i16],
    limit: usize,
    extended: bool,
) -> Option<(Vec<u8>, bool)> {
    let forward = stream(signal, anchor, limit, extended);
    if extended {
        let cap = forward.as_ref().map_or(limit, Vec::len);
        let reversed: Vec<_> = signal.iter().rev().copied().collect();
        let anchor: Vec<_> = anchor.iter().rev().copied().collect();
        if let Some(candidate) = stream(&reversed, &anchor, cap, true) {
            return Some((candidate, true));
        }
    }
    forward.map(|packed| (packed, false))
}

fn encode(pcm: &[u8], channels: usize, limit: usize, extended: bool) -> Option<Vec<u8>> {
    if !pcm.len().is_multiple_of(channels * 2) || pcm.len() < 128 * 1024 {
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
        let (data, reverse) = choose_lane(&samples, &[], limit.checked_sub(1)?, extended)?;
        let mut output = vec![if reverse { REVERSE_FIRST } else { 0 }];
        output.extend(data);
        return Some(output);
    }
    let (left, right): (Vec<_>, Vec<_>) = pcm
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&[a, b, c, d]| (i16::from_le_bytes([a, b]), i16::from_le_bytes([c, d])))
        .unzip();
    let mut result = Vec::new();
    let mut cap = limit.checked_sub(5)?;
    let (mid, side): (Vec<_>, Vec<_>) = left
        .iter()
        .zip(&right)
        .map(|(&a, &b)| stereo::split(a, b, 3))
        .unzip();
    let layouts = [(1, &left, &right), (2, &mid, &side), (3, &right, &left)];
    for &(layout, a, b) in &layouts[..if extended { 3 } else { 2 }] {
        let Some((first, rev_first)) = choose_lane(a, &[], cap, extended) else {
            continue;
        };
        let Some((second, rev_second)) = choose_lane(b, a, cap - first.len(), extended) else {
            continue;
        };
        result.clear();
        result.push(
            layout
                | if rev_first { REVERSE_FIRST } else { 0 }
                | if rev_second { REVERSE_SECOND } else { 0 },
        );
        mix_repack::pair(&mut result, &first, &second);
        cap = result.len() - 5;
    }
    (!result.is_empty()).then_some(result)
}

fn delayed_terms(signal: &[i16]) -> Vec<u16> {
    const WHITEN: usize = 16;
    let mut previous = 0;
    let delta: Vec<_> = signal
        .iter()
        .map(|&value| {
            let difference = i32::from(value) - previous;
            previous = i32::from(value);
            difference
        })
        .collect();
    let rows: Vec<_> = (WHITEN..delta.len())
        .step_by(64)
        .map(|at| {
            (
                std::array::from_fn::<_, WHITEN, _>(|i| delta[at - i - 1]),
                delta[at],
            )
        })
        .collect();
    let weights = dense_prediction::solve(&rows, WHITEN, None);
    let whitened: Vec<_> = delta
        .iter()
        .enumerate()
        .map(|(at, &value)| {
            let dot: i64 = weights
                .iter()
                .enumerate()
                .take(at)
                .map(|(i, &weight)| i64::from(weight) * i64::from(delta[at - i - 1]))
                .sum();
            f64::from(value) - (dot as f64 / (1 << 18) as f64)
        })
        .collect();
    let windows: Vec<_> = whitened
        .chunks(8192)
        .enumerate()
        .filter(|(_, chunk)| chunk.len() >= 4096)
        .collect();
    let mut ranked: Vec<_> = (105..4096)
        .map(|lag| {
            let mut total = 0.0;
            for &(window, chunk) in &windows {
                let (mut cross, mut aa, mut bb) = (0.0, 1.0, 1.0);
                for at in (window % 32..chunk.len()).step_by(48) {
                    let index = window * 8192 + at;
                    if index < lag {
                        continue;
                    }
                    let a = chunk[at];
                    let b = whitened[index - lag];
                    cross += a * b;
                    aa += a * a;
                    bb += b * b;
                }
                let coefficient = cross / (aa * bb).sqrt();
                total += coefficient.abs().powi(3);
            }
            (lag, total / (1.0 + lag as f64 / 8192.0))
        })
        .collect();
    ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut lags = Vec::<u16>::new();
    for (lag, _) in ranked {
        let lag = lag as u16;
        if lags.iter().all(|&old| lag.abs_diff(old) >= 8) {
            lags.extend_from_slice(&[lag, lag + 1]);
            if lags.len() == SPARSE_TERMS {
                break;
            }
        }
    }
    lags.sort_unstable();
    lags
}

fn profiled_lane(signal: &[i16], anchor: &[i16], profile: u8, limit: usize) -> Option<Vec<u8>> {
    let lags = if profile == 2 {
        delayed_terms(signal)
    } else {
        Vec::new()
    };
    let shape = if profile == 2 {
        Shape::sparse(&lags)
    } else {
        Shape::LONG
    };
    let mut output = Vec::new();
    output.extend(lags.iter().flat_map(|lag| lag.to_le_bytes()));
    output.extend(shaped_stream(
        signal,
        anchor,
        limit.checked_sub(output.len())?,
        true,
        shape,
    )?);
    Some(output)
}

fn encode_profiles(pcm: &[u8], channels: usize, limit: usize) -> Option<Vec<u8>> {
    if !pcm.len().is_multiple_of(channels * 2) || pcm.len() < 128 * 1024 {
        return None;
    }
    let mut result = Vec::new();
    if channels == 1 {
        let samples: Vec<_> = pcm
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(i16::from_le_bytes)
            .collect();
        let mut ceiling = limit.checked_sub(2)?;
        for profile in [1, 2] {
            if let Some(lane) = profiled_lane(&samples, &[], profile, ceiling) {
                ceiling = lane.len();
                result = vec![PROFILED, profile];
                result.extend(lane);
            }
        }
    } else {
        let (left, right): (Vec<_>, Vec<_>) = pcm
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&[a, b, c, d]| (i16::from_le_bytes([a, b]), i16::from_le_bytes([c, d])))
            .unzip();
        let (mid, side): (Vec<_>, Vec<_>) = left
            .iter()
            .zip(&right)
            .map(|(&a, &b)| stereo::split(a, b, 3))
            .unzip();
        let mut ceiling = limit.checked_sub(6)?;
        for (layout, profile, a, b) in [
            (1, 1, &left, &right),
            (1, 2, &left, &right),
            (2, 1, &mid, &side),
        ] {
            let Some(first) = profiled_lane(a, &[], profile, ceiling) else {
                continue;
            };
            let Some(second) = profiled_lane(b, a, profile, ceiling - first.len()) else {
                continue;
            };
            ceiling = first.len() + second.len();
            result.clear();
            result.extend_from_slice(&[layout | PROFILED, profile]);
            mix_repack::pair(&mut result, &first, &second);
        }
    }
    (!result.is_empty()).then_some(result)
}

pub(crate) fn decode(input: &[u8], length: usize, output: &mut Vec<u8>, version: u8) -> Option<()> {
    let (&stored_layout, input) = input.split_first()?;
    let (rev_first, rev_second) = (
        stored_layout & REVERSE_FIRST != 0,
        stored_layout & REVERSE_SECOND != 0,
    );
    let repacked = version >= 38 && stored_layout & REPACKED != 0;
    let profiled = version >= 39 && stored_layout & PROFILED != 0;
    let layout = stored_layout
        & !(REVERSE_FIRST
            | REVERSE_SECOND
            | if repacked { REPACKED } else { 0 }
            | if profiled { PROFILED } else { 0 });
    let (profile, input) = if profiled {
        let (&id @ (1 | 2), rest) = input.split_first()? else {
            return None;
        };
        (id, rest)
    } else {
        (0, input)
    };
    let channels = if layout == 0 { 1 } else { 2 };
    if layout > 3
        || (version < 37 && stored_layout > 2)
        || (channels == 1 && rev_second)
        || !(128 * 1024..=LIMIT).contains(&length)
        || !length.is_multiple_of(channels * 2)
    {
        return None;
    }
    let frames = length / (channels * 2);
    output.clear();
    if channels == 1 {
        let mut samples = restore(input, &[], frames, version, repacked, profile)?;
        if rev_first {
            samples.reverse();
        }
        output.extend(samples.into_iter().flat_map(i16::to_le_bytes));
        return Some(());
    }
    let (first, second) = mix_repack::split(input)?;
    let mut a = restore(first, &[], frames, version, repacked, profile)?;
    if rev_first != rev_second {
        a.reverse();
    }
    let mut b = restore(second, &a, frames, version, repacked, profile)?;
    if rev_second {
        a.reverse();
        b.reverse();
    }
    for (x, y) in a.into_iter().zip(b) {
        let (left, right) = match layout {
            2 => stereo::join(x, y, 3),
            3 => (y, x),
            _ => (x, y),
        };
        output.extend_from_slice(&left.to_le_bytes());
        output.extend_from_slice(&right.to_le_bytes());
    }
    Some(())
}

#[derive(Default)]
pub(crate) struct Search {
    pub(crate) extended: bool,
    pub(crate) profiled: bool,
    pub(crate) causal_source: u8,
    channels: u8,
    pcm: Vec<u8>,
    original: Vec<u8>,
}

impl Search {
    pub(crate) fn add(
        &mut self,
        writer: &mut dyn Write,
        kind: u8,
        payload: &[u8],
        pcm: &[u8],
        channels: u8,
    ) -> io::Result<()> {
        if self.channels != channels || self.pcm.len() + pcm.len() > LIMIT {
            self.flush(writer)?;
        }
        self.channels = channels;
        self.pcm.extend_from_slice(pcm);
        write_record(&mut self.original, kind, pcm.len(), payload)
    }

    pub(crate) fn flush(&mut self, writer: &mut dyn Write) -> io::Result<()> {
        if self.pcm.is_empty() {
            return Ok(());
        }
        let budget = self.pcm.len().min(self.original.len().saturating_sub(9));
        let candidate = if self.causal_source != 0 {
            causal_refit::encode(
                &self.pcm,
                usize::from(self.channels),
                budget,
                self.causal_source,
            )
        } else if self.profiled {
            encode_profiles(&self.pcm, usize::from(self.channels), budget)
        } else {
            encode(&self.pcm, usize::from(self.channels), budget, self.extended)
        };
        if let Some(candidate) = candidate {
            let kind = if self.causal_source != 0 {
                CAUSAL_REFIT
            } else {
                CODEBOOK
            };
            write_record(writer, kind, self.pcm.len(), &candidate)?;
        } else {
            writer.write_all(&self.original)?;
        }
        self.pcm.clear();
        self.original.clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dictionary_pack_and_lane_inverse() {
        let signal: Vec<_> = (0..2057).map(|i| (i * 327 % 569 - 320) as i16).collect();
        let anchor: Vec<_> = signal.iter().map(|&x| x.wrapping_mul(9)).collect();
        let packed = stream(&signal, &anchor, signal.len() * 2, false).unwrap();
        assert_eq!(
            restore(&packed, &anchor, signal.len(), 36, false, 0),
            Some(signal.clone())
        );
        assert!(
            restore(
                &packed[..packed.len() - 1],
                &anchor,
                signal.len(),
                36,
                false,
                0
            )
            .is_none()
        );

        let repacked = repack_lane(&packed, signal.len(), BASE_FEATURES).unwrap();
        assert_eq!(
            restore(&repacked, &anchor, signal.len(), 38, true, 0),
            Some(signal)
        );
    }

    #[test]
    fn adaptive_packets_cover_a_short_tail_and_reject_bad_selectors() {
        let plan = packet_plan(&mut [5, 3, 1, 12].as_slice(), 65_537, true).unwrap();
        assert_eq!(plan, [65_536, 1]);
        assert!(packet_plan(&mut [5, 3, 4].as_slice(), 65_537, true).is_none());
    }

    #[test]
    fn wide_and_sparse_waveform_metadata_restore_the_same_lane() {
        let signal: Vec<_> = (0..2067).map(|i| (i * 383 % 761 - 350) as i16).collect();
        let anchor: Vec<_> = signal.iter().map(|&value| value.wrapping_mul(7)).collect();
        let lags: [u16; SPARSE_TERMS] = std::array::from_fn(|i| 110 + i as u16 * 15);
        let keys = vec![0; signal.len().div_ceil(WINDOW)];
        for (profile, shape) in [(1, Shape::LONG), (2, Shape::sparse(&lags))] {
            let mut weights = vec![0; shape.size(&anchor)];
            *weights.last_mut().unwrap() = 30;
            let mut payload: Vec<_> = shape
                .lags
                .iter()
                .flat_map(|&lag| lag.to_le_bytes())
                .collect();
            payload.extend(
                pack_stream(
                    &signal,
                    &anchor,
                    &[weights],
                    &keys,
                    2,
                    signal.len() * 2,
                    shape,
                )
                .unwrap(),
            );
            assert_eq!(
                restore(&payload, &anchor, signal.len(), 39, false, profile),
                Some(signal.clone())
            );
            if profile == 2 {
                payload[2] = payload[0];
                assert!(restore(&payload, &anchor, signal.len(), 39, false, profile).is_none());
            }
        }
    }

    #[test]
    fn precision_gate_and_reverse_order() {
        let signal: Vec<_> = (0..65_537).map(|i| (i % 197 - 41) as i16).collect();
        let reversed: Vec<_> = signal.iter().rev().copied().collect();
        let dictionary = [vec![0; ORDER]];
        let keys = vec![0; signal.len().div_ceil(WINDOW)];
        let mut packed = vec![REVERSE_FIRST];
        packed.extend(
            pack_stream(
                &reversed,
                &[],
                &dictionary,
                &keys,
                3,
                signal.len() * 2,
                Shape::BASE,
            )
            .unwrap(),
        );
        let mut output = Vec::new();
        assert!(decode(&packed, 2 * signal.len(), &mut output, 36).is_none());
        assert_eq!(decode(&packed, 2 * signal.len(), &mut output, 37), Some(()));
        assert!(
            output
                .as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(i16::from_le_bytes)
                .eq(signal)
        );
    }
}
