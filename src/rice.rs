use crate::{
    LongTaps, RangeExperiment, adaptive, causal, lifting, lpc, pitch, range, variable, wav::Pcm,
};

const PREDICTORS: [&[i64]; 5] = [&[], &[1], &[2, -1], &[3, -3, 1], &[4, -6, 4, -1]];
const SETTINGS_BYTES: usize = 4;
const MAX_RICE_K: u32 = 36;
const MAX_PARTITIONS: usize = 32;
const RICE_PARAMETER_MASK: u8 = 63;
const ESCAPE_QUOTIENT: u64 = 3;
const TAIL_SHIFTS: [u32; 4] = [0, 1, 2, 4];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Coding {
    Fixed,
    Partitioned,
    Linear,
    Pitch,
    Recursive,
    Combined,
    Adaptive,
    AdaptiveExpanded,
    Causal,
    LinearPacked,
    AdaptivePacked,
    Ensemble,
}

impl Coding {
    fn uses_lpc(self) -> bool {
        matches!(
            self,
            Self::Linear | Self::Pitch | Self::Recursive | Self::Combined
        )
    }

    fn uses_pitch(self) -> bool {
        matches!(self, Self::Pitch | Self::Combined)
    }

    fn uses_tail(self) -> bool {
        matches!(self, Self::Recursive | Self::Combined)
    }
}

fn partition_end(partition: usize, count: usize, frames: usize, channels: usize) -> usize {
    (partition + 1) * frames / count * channels
}

fn rice_parameter(values: &[u64]) -> (u8, u64) {
    let mean = values.iter().sum::<u64>() / values.len() as u64;
    let estimate = mean.checked_ilog2().unwrap_or(0);
    (estimate.saturating_sub(1)..=(estimate + 1).min(MAX_RICE_K))
        .map(|k| {
            let bits = values
                .iter()
                .map(|value| (value >> k) + u64::from(k + 1))
                .sum();
            (k as u8, bits)
        })
        .min_by_key(|&(_, bits)| bits)
        .unwrap()
}

fn recursive_parameter(values: &[u64]) -> (u8, u64) {
    let mut best = rice_parameter(values);
    let mean = values.iter().sum::<u64>() / values.len() as u64;
    let estimate = mean.checked_ilog2().unwrap_or(0);
    for k in estimate.saturating_sub(3)..=(estimate + 1).min(MAX_RICE_K - 1) {
        let cutoff = ESCAPE_QUOTIENT << k;
        let mut common = 0;
        let mut tail_sums = [0; 3];
        let mut tail_count = 0;
        for &value in values {
            if value < cutoff {
                common += (value >> k) + u64::from(k + 1);
            } else {
                let tail = value - cutoff;
                tail_sums[0] += tail >> (k + 1);
                tail_sums[1] += tail >> (k + 2);
                tail_sums[2] += tail >> (k + 4);
                tail_count += 1;
            }
        }
        if tail_count == 0 {
            continue;
        }
        for (mode, delta) in TAIL_SHIFTS.into_iter().enumerate().skip(1) {
            if k + delta <= MAX_RICE_K {
                let cost = common
                    + tail_count * (ESCAPE_QUOTIENT + u64::from(k + delta + 1))
                    + tail_sums[mode - 1];
                if cost < best.1 {
                    best = ((k as u8) | (mode as u8) << 6, cost);
                }
            }
        }
    }
    best
}

struct Partitions {
    log_count: u8,
    parameters: [u8; MAX_PARTITIONS],
    bits: usize,
    payload_len: usize,
}

fn choose_partitions(
    residuals: &[u64],
    channels: usize,
    header: usize,
    first_log: u32,
    mut limit: usize,
    recursive: bool,
) -> Option<Partitions> {
    let frames = residuals.len() / channels;
    let mut best = None;
    for log_count in first_log..=MAX_PARTITIONS.ilog2() {
        let count = 1usize << log_count;
        if frames / count < 32 {
            break;
        }
        let overhead = header + count;
        let mut parameters = [0; MAX_PARTITIONS];
        let mut start = 0;
        let mut bits = 0;
        for (partition, parameter) in parameters[..count].iter_mut().enumerate() {
            let end = partition_end(partition, count, frames, channels);
            let (k, cost) = if recursive {
                recursive_parameter(&residuals[start..end])
            } else {
                rice_parameter(&residuals[start..end])
            };
            *parameter = k;
            bits += cost;
            start = end;
        }
        if bits.div_ceil(8) < limit.saturating_sub(overhead) as u64 {
            limit = overhead + bits.div_ceil(8) as usize;
            best = Some(Partitions {
                log_count: log_count as u8,
                parameters,
                bits: bits as usize,
                payload_len: limit,
            });
        }
    }
    best
}

fn prediction(samples: &[i64], index: usize, channels: usize, order: usize) -> i64 {
    PREDICTORS[order]
        .iter()
        .enumerate()
        .map(|(lag, coefficient)| coefficient * samples[index - (lag + 1) * channels])
        .sum()
}

fn partition_prediction(
    samples: &[i64],
    index: usize,
    channels: usize,
    order: usize,
    coefficients: Option<&[i16]>,
) -> i64 {
    match coefficients {
        Some(coefficients) => lpc::predict(samples, index, channels, coefficients),
        None => prediction(samples, index, channels, order),
    }
}

pub(crate) fn read_sample(bytes: &[u8]) -> i64 {
    if bytes.len() == 1 {
        return i64::from(bytes[0]) - 128;
    }
    let mut word = [0; 4];
    word[4 - bytes.len()..].copy_from_slice(bytes);
    i64::from(i32::from_le_bytes(word) >> (8 * (4 - bytes.len())))
}

fn append_sample(sample: i64, width: usize, output: &mut Vec<u8>) {
    if width == 1 {
        output.push((sample + 128) as u8);
    } else {
        output.extend_from_slice(&sample.to_le_bytes()[..width]);
    }
}

fn fold(value: i64) -> u64 {
    ((value << 1) ^ (value >> 63)) as u64
}

fn unfold(value: u64) -> i64 {
    ((value >> 1) as i64) ^ -((value & 1) as i64)
}

#[derive(Default)]
pub(crate) struct Encoder {
    samples: Vec<i64>,
    residuals: Vec<u64>,
    payload: Vec<u8>,
    causal_payload: Vec<u8>,
    short_residuals: Vec<i64>,
}

pub(crate) struct AdaptivePayloads<'a> {
    pub(crate) partitioned: Option<&'a [u8]>,
    pub(crate) causal: Option<&'a [u8]>,
}

fn adaptive_residuals(
    samples: &[i64],
    channels: usize,
    preset: &adaptive::Preset,
    residuals: &mut Vec<u64>,
) -> [[i8; 8]; 32] {
    let mut filters = std::array::from_fn::<_, 32, _>(|_| adaptive::Channel::default());
    for filter in &mut filters[..channels] {
        // A previous sample usually accounts for most of the first-stage input.
        let mut weights = filter.weights();
        weights[0] = 56;
        filter.reset(weights);
    }
    for (frame, samples) in samples.chunks_exact(channels).take(256).enumerate() {
        for (filter, &sample) in filters.iter_mut().zip(samples) {
            filter.residual(preset, sample, frame);
        }
    }
    let initial: [_; 32] = std::array::from_fn(|channel| filters[channel].weights());
    for (filter, &weights) in filters.iter_mut().zip(&initial) {
        filter.reset(weights);
    }
    residuals.clear();
    for (frame, samples) in samples.chunks_exact(channels).enumerate() {
        residuals.extend(
            filters
                .iter_mut()
                .zip(samples)
                .map(|(filter, &sample)| fold(filter.residual(preset, sample, frame))),
        );
    }
    initial
}

impl Encoder {
    pub(crate) fn encode_mixed_edge(
        &mut self,
        bytes: &[u8],
        format: [u8; 2],
        mut limit: usize,
        output: &mut Vec<u8>,
    ) -> bool {
        let [channels, width] = format.map(usize::from);
        self.samples.clear();
        self.samples
            .extend(bytes.chunks_exact(width).map(read_sample));
        output.clear();
        for predictor in [45, 57] {
            let preset = &adaptive::PRESETS[predictor];
            let initial = adaptive_residuals(&self.samples, channels, preset, &mut self.residuals);
            let header = 5 + channels * preset.stages();
            let Some(packed) = crate::mix_repack::select_mixer(
                &self.residuals,
                channels,
                limit.saturating_sub(header),
            ) else {
                continue;
            };
            output.clear();
            output.extend_from_slice(&[
                format[0],
                format[1],
                predictor as u8,
                range::mixer::MODE,
                0,
            ]);
            for weights in &initial[..channels] {
                output.extend(
                    weights[..preset.stages()]
                        .iter()
                        .map(|&weight| weight as u8),
                );
            }
            output.extend_from_slice(&packed);
            limit = output.len();
        }
        !output.is_empty()
    }

    pub(crate) fn encode_range_edge(
        &mut self,
        bytes: &[u8],
        format: [u8; 2],
        predictor: u8,
        mode: u8,
        limit: usize,
        output: &mut Vec<u8>,
    ) -> bool {
        let preset = &adaptive::PRESETS[usize::from(predictor)];
        let [channels, width] = format.map(usize::from);
        self.samples.clear();
        self.samples
            .extend(bytes.chunks_exact(width).map(read_sample));
        let initial = adaptive_residuals(&self.samples, channels, preset, &mut self.residuals);
        if self.residuals.iter().any(|&value| value >> 36 != 0) {
            return false;
        }
        let seed = range::seed(&self.residuals, channels);
        let mut limit = limit;
        output.clear();
        for next in [mode, mode ^ 1] {
            self.payload.clear();
            self.payload
                .extend_from_slice(&[format[0], format[1], predictor, next, seed]);
            for weights in &initial[..channels] {
                self.payload.extend(
                    weights[..preset.stages()]
                        .iter()
                        .map(|&weight| weight as u8),
                );
            }
            range::encode(&self.residuals, next, seed, &mut self.payload);
            if self.payload.len() < limit {
                limit = self.payload.len();
                std::mem::swap(&mut self.payload, output);
            }
        }
        !output.is_empty()
    }

    pub(crate) fn encode_long_range(
        &mut self,
        bytes: &[u8],
        format: [u8; 2],
        taps: LongTaps,
        mut limit: usize,
        scratch: &mut Vec<u8>,
        best: &mut Vec<u8>,
    ) -> bool {
        let [channels, width] = format.map(usize::from);
        if bytes.len() / (width * channels) < taps.count() {
            return false;
        }
        self.samples.clear();
        self.samples
            .extend(bytes.chunks_exact(width).map(read_sample));
        best.clear();
        for id in taps.presets() {
            let preset = &adaptive::PRESETS[id];
            let initial = adaptive_residuals(&self.samples, channels, preset, &mut self.residuals);
            if self.residuals.iter().any(|&value| value >> 36 != 0) {
                continue;
            }
            self.payload.clear();
            self.payload
                .extend_from_slice(&[format[0], format[1], id as u8, 0, 0]);
            for weights in &initial[..channels] {
                self.payload.extend(
                    weights[..preset.stages()]
                        .iter()
                        .map(|&weight| weight as u8),
                );
            }
            limit = range::select(&self.residuals, &self.payload, limit, scratch, best);
        }
        !best.is_empty()
    }

    pub(crate) fn encode_variable(
        &mut self,
        bytes: &[u8],
        pcm: Pcm,
        linear: Option<&[u8]>,
        adaptive: Option<&[u8]>,
        mut limit: usize,
    ) -> Option<(bool, &[u8])> {
        let width = usize::from(pcm.width);
        let channels = usize::from(pcm.channels);
        self.payload.clear();
        self.samples.clear();
        self.samples
            .extend(bytes.chunks_exact(width).map(read_sample));
        let mut chosen = None;
        for (adaptive, ordinary) in [(false, linear), (true, adaptive)] {
            let Some(ordinary) = ordinary else {
                continue;
            };
            let start = SETTINGS_BYTES + (1usize << ordinary[3]);
            let order = usize::from(ordinary[2]);
            self.residuals.clear();
            let extra = if adaptive {
                let preset = &adaptive::PRESETS[order];
                let end = start + channels * preset.stages();
                let mut filters = std::array::from_fn::<_, 32, _>(|_| adaptive::Channel::default());
                for (filter, weights) in filters
                    .iter_mut()
                    .zip(ordinary[start..end].chunks_exact(preset.stages()))
                {
                    filter.read_weights(weights)?;
                }
                for (frame, samples) in self.samples.chunks_exact(channels).enumerate() {
                    self.residuals.extend(
                        filters
                            .iter_mut()
                            .zip(samples)
                            .map(|(filter, &sample)| fold(filter.residual(preset, sample, frame))),
                    );
                }
                &ordinary[start..end]
            } else {
                let end = start + 2 * order;
                let mut coefficients = [0; lpc::MAX_ORDER];
                let (parts, _) = ordinary[start..end].as_chunks::<2>();
                for (coefficient, &part) in coefficients.iter_mut().zip(parts) {
                    *coefficient = i16::from_le_bytes(part);
                }
                self.residuals
                    .extend((order * channels..self.samples.len()).map(|index| {
                        fold(
                            self.samples[index]
                                - lpc::predict(
                                    &self.samples,
                                    index,
                                    channels,
                                    &coefficients[..order],
                                ),
                        )
                    }));
                &ordinary[start..end + order * channels * width]
            };
            let frames = self.residuals.len() / channels;
            let plan = variable::plan(&self.residuals, channels);
            if plan.groups.len() > 255 {
                continue;
            }
            let stride = variable::atom_size(frames);
            let run_k = variable::run_parameter(frames.div_ceil(stride), plan.groups.len());
            let mut previous = 0;
            let mut header_bits = 0;
            for &(run, k) in &plan.groups {
                header_bits += ((run - 1) >> run_k) + usize::from(run_k) + 1;
                header_bits += (fold(i64::from(k) - previous) >> 1) as usize + 2;
                previous = i64::from(k);
            }
            let n = SETTINGS_BYTES + extra.len() + (plan.bits + header_bits).div_ceil(8);
            if n >= limit {
                continue;
            }
            limit = n;
            chosen = Some(adaptive);
            self.payload.clear();
            self.payload.extend_from_slice(&[
                pcm.channels,
                pcm.width,
                ordinary[2],
                plan.groups.len() as u8,
            ]);
            self.payload.extend_from_slice(extra);
            let bit_start = self.payload.len();
            self.payload.resize(n, 0);
            let mut cursor = 0;
            let mut previous = 0;
            for &(run, k) in &plan.groups {
                write_residual(
                    &mut self.payload[bit_start..],
                    &mut cursor,
                    (run - 1) as u64,
                    run_k,
                );
                write_residual(
                    &mut self.payload[bit_start..],
                    &mut cursor,
                    fold(i64::from(k) - previous),
                    1,
                );
                previous = i64::from(k);
            }
            let mut start = 0;
            let stride = stride * channels;
            for (run, k) in plan.groups {
                let end = (start + run * stride).min(self.residuals.len());
                for &code in &self.residuals[start..end] {
                    write_residual(&mut self.payload[bit_start..], &mut cursor, code, k);
                }
                start = end;
            }
            debug_assert_eq!(cursor, plan.bits + header_bits);
        }
        chosen.map(|adaptive| (adaptive, self.payload.as_slice()))
    }

    pub(crate) fn encode_adaptive(
        &mut self,
        bytes: &[u8],
        pcm: Pcm,
        mut limit: usize,
        mode: Coding,
    ) -> AdaptivePayloads<'_> {
        let width = usize::from(pcm.width);
        let channels = usize::from(pcm.channels);
        let frames = bytes.len() / (channels * width);
        if frames < 32 {
            return AdaptivePayloads {
                partitioned: None,
                causal: None,
            };
        }
        self.payload.clear();
        self.causal_payload.clear();
        let mut causal_limit = limit;
        let causal_mode = matches!(mode, Coding::Causal | Coding::Ensemble);
        self.samples.clear();
        self.samples
            .extend(bytes.chunks_exact(width).map(read_sample));
        let presets = if mode != Coding::Adaptive {
            &adaptive::PRESETS[..adaptive::LEGACY_PRESETS]
        } else {
            &adaptive::PRESETS[..adaptive::BASE_PRESETS]
        };
        for (id, preset) in presets.iter().enumerate() {
            let initial = adaptive_residuals(&self.samples, channels, preset, &mut self.residuals);
            if self.residuals.iter().any(|&residual| residual >> 36 != 0) {
                continue;
            }
            let header = SETTINGS_BYTES + channels * preset.stages();
            if causal_mode
                && let Some(plan) =
                    causal::Plan::select(&self.residuals, channels, header + 1, causal_limit)
            {
                causal_limit = plan.size;
                self.causal_payload.clear();
                self.causal_payload.extend_from_slice(&[
                    pcm.channels,
                    pcm.width,
                    id as u8 | 128,
                    plan.mode,
                    plan.initial,
                ]);
                for weights in &initial[..channels] {
                    self.causal_payload.extend(
                        weights[..preset.stages()]
                            .iter()
                            .map(|&weight| weight as u8),
                    );
                }
                let bit_start = self.causal_payload.len();
                self.causal_payload.resize(plan.size, 0);
                let mut model = causal::Model::new(usize::from(plan.mode), plan.initial);
                let mut cursor = 0;
                for &value in &self.residuals {
                    let code = causal::code(value, model.divisor());
                    cursor += code.quotient as usize;
                    put_bits(
                        &mut self.causal_payload[bit_start..],
                        &mut cursor,
                        (code.value << 1) | 1,
                        code.bits + 1,
                    );
                    model.observe(value);
                }
                debug_assert_eq!(cursor.div_ceil(8), plan.size - bit_start);
            }
            let Some(plan) = choose_partitions(&self.residuals, channels, header, 0, limit, false)
            else {
                continue;
            };
            limit = plan.payload_len;
            let count = 1usize << plan.log_count;
            self.payload.clear();
            self.payload
                .extend_from_slice(&[pcm.channels, pcm.width, id as u8, plan.log_count]);
            self.payload.extend_from_slice(&plan.parameters[..count]);
            for weights in &initial[..channels] {
                self.payload.extend(
                    weights[..preset.stages()]
                        .iter()
                        .map(|&weight| weight as u8),
                );
            }
            let bit_start = self.payload.len();
            self.payload.resize(plan.payload_len, 0);
            let mut cursor = 0;
            let mut start = 0;
            for (partition, &parameter) in plan.parameters[..count].iter().enumerate() {
                let end = partition_end(partition, count, frames, channels);
                for &residual in &self.residuals[start..end] {
                    write_residual(
                        &mut self.payload[bit_start..],
                        &mut cursor,
                        residual,
                        parameter,
                    );
                }
                start = end;
            }
            debug_assert_eq!(cursor, plan.bits);
        }
        AdaptivePayloads {
            partitioned: (!self.payload.is_empty()).then_some(&self.payload),
            causal: (!self.causal_payload.is_empty()).then_some(&self.causal_payload),
        }
    }

    pub(crate) fn encode_partitioned(
        &mut self,
        bytes: &[u8],
        pcm: Pcm,
        size_limit: usize,
        coding: Coding,
    ) -> Option<(Coding, &[u8])> {
        let linear = coding.uses_lpc();
        let width = usize::from(pcm.width);
        let channels = usize::from(pcm.channels);
        self.samples.clear();
        self.samples
            .extend(bytes.chunks_exact(width).map(read_sample));
        let mut best = None;
        let mut best_len = size_limit;
        let lpc_models = linear.then(|| lpc::models(&self.samples, channels));
        let fixed_models = (0..PREDICTORS.len())
            .filter(|_| !linear)
            .map(|order| (order, None));
        let lpc_models = lpc_models
            .into_iter()
            .flatten()
            .map(|(order, coefficients)| (order, Some(coefficients)));
        for (order, coefficients) in fixed_models.chain(lpc_models) {
            let frames = (self.samples.len() / channels).saturating_sub(order);
            if frames < if linear { 32 } else { 64 } {
                break;
            }
            let warm = order * channels;
            let coeff = coefficients.as_ref().map(|values| &values[..order]);
            self.residuals.clear();
            self.residuals
                .extend((warm..self.samples.len()).map(|index| {
                    fold(
                        self.samples[index]
                            - partition_prediction(&self.samples, index, channels, order, coeff),
                    )
                }));
            let header = SETTINGS_BYTES + warm * width + coeff.map_or(0, |values| 2 * values.len());
            if let Some(plan) = choose_partitions(
                &self.residuals,
                channels,
                header,
                u32::from(!linear),
                best_len,
                false,
            ) {
                best_len = plan.payload_len;
                best = Some((order, plan, coefficients));
            }
        }

        let (order, mut plan, coefficients) = best?;
        let warm = order * channels;
        let frames = self.samples.len() / channels - order;
        let coeff = coefficients.as_ref().map(|values| &values[..order]);
        let mut pitch_plan = None;
        if coding.uses_tail() {
            self.residuals.clear();
            self.residuals
                .extend((warm..self.samples.len()).map(|index| {
                    fold(
                        self.samples[index]
                            - partition_prediction(&self.samples, index, channels, order, coeff),
                    )
                }));
            let header = SETTINGS_BYTES + warm * width + order * 2;
            if let Some(next) =
                choose_partitions(&self.residuals, channels, header, 0, plan.payload_len, true)
            {
                plan = next;
            }
        }
        if coding.uses_pitch() {
            self.short_residuals.clear();
            self.short_residuals
                .extend((warm..self.samples.len()).map(|index| {
                    self.samples[index]
                        - partition_prediction(&self.samples, index, channels, order, coeff)
                }));
            let base_header = SETTINGS_BYTES + warm * width + order * 2;
            for candidate in pitch::candidates(&self.short_residuals, channels, pcm.sample_rate)
                .into_iter()
                .flatten()
            {
                self.residuals.clear();
                self.residuals
                    .extend(
                        self.short_residuals
                            .iter()
                            .enumerate()
                            .map(|(index, &residual)| {
                                fold(
                                    residual
                                        - candidate.predict(
                                            &self.short_residuals,
                                            index,
                                            channels,
                                            frames,
                                        ),
                                )
                            }),
                    );
                if let Some(next) = choose_partitions(
                    &self.residuals,
                    channels,
                    base_header + candidate.size(),
                    0,
                    plan.payload_len,
                    coding.uses_tail(),
                ) {
                    plan = next;
                    pitch_plan = Some(candidate);
                }
            }
        }
        let count = 1usize << plan.log_count;
        self.payload.clear();
        self.payload
            .extend_from_slice(&[pcm.channels, pcm.width, order as u8, plan.log_count]);
        self.payload.extend_from_slice(&plan.parameters[..count]);
        if let Some(coeff) = coeff {
            for coefficient in coeff {
                self.payload.extend_from_slice(&coefficient.to_le_bytes());
            }
        }
        if let Some(pitch) = pitch_plan {
            pitch.write(&mut self.payload);
        }
        self.payload.extend_from_slice(&bytes[..warm * width]);
        let bit_start = self.payload.len();
        self.payload.resize(plan.payload_len, 0);
        let mut cursor = 0;
        let mut start = warm;
        for (partition, &parameter) in plan.parameters[..count].iter().enumerate() {
            let end = warm + partition_end(partition, count, frames, channels);
            for index in start..end {
                let code = match pitch_plan {
                    Some(pitch) => {
                        let i = index - warm;
                        fold(
                            self.short_residuals[i]
                                - pitch.predict(&self.short_residuals, i, channels, frames),
                        )
                    }
                    None => fold(
                        self.samples[index]
                            - partition_prediction(&self.samples, index, channels, order, coeff),
                    ),
                };
                write_residual(&mut self.payload[bit_start..], &mut cursor, code, parameter);
            }
            start = end;
        }
        debug_assert_eq!(cursor, plan.bits);
        let has_tail = plan.parameters[..count].iter().any(|&k| k >> 6 != 0);
        let written = match (pitch_plan.is_some(), has_tail) {
            (true, true) => Coding::Combined,
            (true, false) => Coding::Pitch,
            (false, true) => Coding::Recursive,
            (false, false) if linear => Coding::Linear,
            _ => Coding::Partitioned,
        };
        Some((written, &self.payload))
    }

    pub(crate) fn encode(&mut self, bytes: &[u8], pcm: Pcm) -> Option<&[u8]> {
        let width = usize::from(pcm.width);
        let channels = usize::from(pcm.channels);
        self.samples.clear();
        self.samples
            .extend(bytes.chunks_exact(width).map(read_sample));
        let mut best = None;
        // The Rice record carries four extra bytes for its encoded payload length.
        let mut best_len = bytes.len().saturating_sub(4);

        for order in 0..PREDICTORS.len() {
            let warm = order * channels;
            if warm >= self.samples.len() {
                break;
            }
            self.residuals.clear();
            self.residuals
                .extend((warm..self.samples.len()).map(|index| {
                    fold(self.samples[index] - prediction(&self.samples, index, channels, order))
                }));
            let mean = self.residuals.iter().sum::<u64>() / self.residuals.len() as u64;
            let estimate = mean.checked_ilog2().unwrap_or(0);
            for k in estimate.saturating_sub(1)..=(estimate + 1).min(MAX_RICE_K) {
                let quotient_bits: u64 = self.residuals.iter().map(|value| value >> k).sum();
                let bits = quotient_bits + self.residuals.len() as u64 * u64::from(k + 1);
                let overhead = SETTINGS_BYTES + warm * width;
                if bits.div_ceil(8) < best_len.saturating_sub(overhead) as u64 {
                    best_len = overhead + bits.div_ceil(8) as usize;
                    best = Some((order, k, bits as usize));
                }
            }
        }

        let (order, k, bits) = best?;
        let warm = order * channels;
        self.payload.clear();
        self.payload
            .extend_from_slice(&[pcm.channels, pcm.width, order as u8, k as u8]);
        self.payload.extend_from_slice(&bytes[..warm * width]);
        let bit_start = self.payload.len();
        self.payload.resize(best_len, 0);
        let mut cursor = 0;
        for index in warm..self.samples.len() {
            let code =
                fold(self.samples[index] - prediction(&self.samples, index, channels, order));
            cursor += (code >> k) as usize;
            put_bits(
                &mut self.payload[bit_start..],
                &mut cursor,
                (code << 1) | 1,
                k + 1,
            );
        }
        debug_assert_eq!(cursor, bits);
        Some(&self.payload)
    }
}

pub(crate) fn write_residual(bytes: &mut [u8], cursor: &mut usize, mut code: u64, parameter: u8) {
    let mut k = u32::from(parameter & RICE_PARAMETER_MASK);
    let tail_shift = TAIL_SHIFTS[usize::from(parameter >> 6)];
    let cutoff = ESCAPE_QUOTIENT << k;
    if tail_shift != 0 && code >= cutoff {
        *cursor += ESCAPE_QUOTIENT as usize;
        code -= cutoff;
        k += tail_shift;
    }
    *cursor += (code >> k) as usize;
    put_bits(bytes, cursor, (code << 1) | 1, k + 1);
}

// Bit fields use least-significant bit first, including the remainder after the unary terminator.
fn put_bits(bytes: &mut [u8], cursor: &mut usize, mut value: u64, mut count: u32) {
    while count != 0 {
        let shift = *cursor % 8;
        let take = count.min((8 - shift) as u32);
        let mask = (1u64 << take) - 1;
        bytes[*cursor / 8] |= ((value & mask) as u8) << shift;
        *cursor += take as usize;
        value >>= take;
        count -= take;
    }
}

pub(crate) struct Bits<'a> {
    bytes: &'a [u8],
    cursor: usize,
}

impl<'a> Bits<'a> {
    pub(crate) fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, cursor: 0 }
    }
}

impl Bits<'_> {
    fn causal(&mut self, divisor: u64) -> Option<u64> {
        for quotient in 0..8 {
            if self.take(1)? != 0 {
                let base = divisor.ilog2();
                let cutoff = (2 << base) - divisor;
                let prefix = self.take(base)?;
                let remainder = if prefix < cutoff {
                    prefix
                } else {
                    prefix * 2 + self.take(1)? - cutoff
                };
                let value = quotient * divisor + remainder;
                return (value <= causal::MAX_CODE).then_some(value);
            }
        }
        let scale = divisor.ilog2();
        let extra = self.unary()?;
        let top = u64::from(scale) + extra;
        if top > 36 {
            return None;
        }
        let value = (1 << top) + self.take(top as u32)? + 8 * divisor - (1 << scale);
        (value <= causal::MAX_CODE).then_some(value)
    }

    pub(crate) fn finished(&mut self) -> bool {
        self.cursor.div_ceil(8) == self.bytes.len()
            && self.take((self.cursor.next_multiple_of(8) - self.cursor) as u32) == Some(0)
    }

    pub(crate) fn residual(&mut self, parameter: u8, maximum: u64) -> Option<u64> {
        let mut k = u32::from(parameter & RICE_PARAMETER_MASK);
        let tail_shift = TAIL_SHIFTS[usize::from(parameter >> 6)];
        let mut offset = 0;
        let quotient = if tail_shift == 0 {
            self.unary()?
        } else {
            let mut prefix = 0;
            while prefix < ESCAPE_QUOTIENT && self.take(1)? == 0 {
                prefix += 1;
            }
            if prefix == ESCAPE_QUOTIENT {
                offset = prefix << k;
                k += tail_shift;
                self.unary()?
            } else {
                prefix
            }
        };
        let limit = maximum.checked_sub(offset)?;
        if quotient > limit >> k {
            return None;
        }
        let value = (quotient << k) | self.take(k)?;
        (value <= limit).then_some(offset + value)
    }

    fn unary(&mut self) -> Option<u64> {
        let start = self.cursor;
        loop {
            let shift = self.cursor % 8;
            let byte = self.bytes.get(self.cursor / 8)? >> shift;
            if byte != 0 {
                self.cursor += byte.trailing_zeros() as usize + 1;
                return Some((self.cursor - start - 1) as u64);
            }
            self.cursor += 8 - shift;
        }
    }

    fn take(&mut self, mut count: u32) -> Option<u64> {
        let mut value = 0;
        let mut written = 0;
        while count != 0 {
            let shift = self.cursor % 8;
            let take = count.min((8 - shift) as u32);
            let byte = u64::from(*self.bytes.get(self.cursor / 8)? >> shift);
            value |= (byte & ((1u64 << take) - 1)) << written;
            self.cursor += take as usize;
            written += take;
            count -= take;
        }
        Some(value)
    }
}

#[cfg(test)]
mod causal_tests {
    use super::*;

    #[test]
    fn bounded_golomb_codes_round_trip_at_cutoffs_and_escapes() {
        for divisor in [1, 2, 3, 5, 9, 16, 31, 127, 433, 1024, 1 << 29, 1 << 35] {
            let values = [
                0,
                1,
                divisor - 1,
                divisor,
                divisor + 1,
                8 * divisor - 1,
                8 * divisor,
                8 * divisor + 1,
                causal::MAX_CODE,
            ];
            for value in values.into_iter().filter(|&v| v <= causal::MAX_CODE) {
                let code = causal::code(value, divisor);
                let mut bytes = vec![0; code.bit_len().div_ceil(8) as usize];
                let mut cursor = code.quotient as usize;
                put_bits(
                    &mut bytes,
                    &mut cursor,
                    (code.value << 1) | 1,
                    code.bits + 1,
                );
                assert_eq!(cursor as u64, code.bit_len());
                let mut bits = Bits {
                    bytes: &bytes,
                    cursor: 0,
                };
                assert_eq!(bits.causal(divisor), Some(value));
                assert!(bits.finished());
            }
        }
    }
}

#[derive(Default)]
pub(crate) struct Decoder {
    samples: Vec<i64>,
    bytes: Vec<u8>,
    short_residuals: Vec<i64>,
    pub(crate) freeze: bool,
    pub(crate) freeze_fixed: bool,
    frozen_values: Vec<u64>,
    frozen_settings: Vec<u8>,
    frozen_linear: bool,
    range_history: Vec<u64>,
    range_format: [u8; 2],
    range_records: u8,
    lift_scratch: Vec<u64>,
    pub(crate) entropy_version: u8,
}

pub(crate) fn decode_range_values(
    input: &[u8],
    channels: usize,
    count: usize,
    coding: (u8, u8, u8),
    history: &[u64],
    values: &mut Vec<u64>,
) -> Option<()> {
    let (mode, initial, version) = coding;
    match mode {
        0..=7 => range::decode(input, mode, initial, count, values),
        8..=9 => range::decode_experiment(input, mode, initial, count, &[], values),
        10..=11 if !history.is_empty() && initial == range::seed(history, channels) => {
            range::decode_experiment(input, mode, initial, count, history, values)
        }
        12..=15 if initial == 0 => lifting::decode(input, channels, count, mode, values),
        18 if initial == 0 && channels == 1 => range::decode_partitions(input, count, values),
        19 if initial == 0 => range::decode_planes(input, count, values),
        20 | 21 => {
            range::decode_log(input, mode, initial, count, values)?;
            values
                .iter()
                .all(|&code| code <= u64::from(u16::MAX))
                .then_some(())
        }
        23 if initial == 0 => crate::residual_pitch::decode(input, count, channels, values),
        24 if initial == 0 => range::decode_calibrated(input, count, values),
        25 if initial == 0 => lifting::decode_repacked(input, channels, count, values),
        26 | 27 if initial == 0 => {
            range::decode_repack_packets(input, mode, count, channels, values)
        }
        range::mixer::MODE if initial == 0 => {
            crate::mix_repack::decode_mixer(input, count, channels, version, values)
        }
        _ => None,
    }
}

fn append_sparse_entropy(coded: &[u8], output: &mut Vec<u8>) {
    output.extend_from_slice(&coded[3..5]);
    output.extend_from_slice(&((coded.len() - 5) as u32).to_le_bytes());
    output.extend_from_slice(&coded[5..]);
}

#[cfg(test)]
#[test]
fn maps_sparse_pcm_without_changing_the_fixed_predictor() {
    let mut state = 17u32;
    let pcm: Vec<_> = (0..641)
        .flat_map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            [-30_003i16, -13, 121, 26_021][(state >> 30) as usize].to_le_bytes()
        })
        .collect();
    let residuals: Vec<_> = pcm
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(i16::from_le_bytes)
        .map(|value| fold(i64::from(value)))
        .collect();
    let seed = range::seed(&residuals, 1);
    let mut coded = vec![1, 2, 0, 6, seed];
    range::encode(&residuals, 6, seed, &mut coded);
    let mut decoder = Decoder::default();
    assert_eq!(
        decoder.decode_fixed_range(&coded, pcm.len()),
        Some(pcm.as_slice())
    );
    let mut mapped = Vec::new();
    assert!(decoder.sparse_candidate(crate::FIXED_RANGE, &coded, &mut mapped));
    assert_eq!(
        decoder.decode_sparse_range(&mapped, pcm.len()),
        Some(pcm.as_slice())
    );
    mapped[1] = 0;
    assert!(decoder.decode_sparse_range(&mapped, pcm.len()).is_none());
}

impl Decoder {
    pub(crate) fn sparse_candidate(&self, kind: u8, payload: &[u8], output: &mut Vec<u8>) -> bool {
        use crate::{ADAPTIVE_RANGE, FIXED_RANGE, LPC_RANGE, sample_map::SampleMap};
        let channels = usize::from(payload[0]);
        let order = usize::from(payload[2]);
        if payload[1] != 2 || !(1..=2).contains(&channels) {
            return false;
        }
        let end = match kind {
            ADAPTIVE_RANGE => Self::settings_end(payload, false),
            LPC_RANGE => Self::settings_end(payload, true),
            FIXED_RANGE => 5 + order * channels * 2,
            _ => return false,
        };
        let warm = if kind == ADAPTIVE_RANGE { 0 } else { order };
        let frames = self.frozen_values.len() / channels;
        if frames < 64 || self.bytes.len() != (frames + warm) * channels * 2 {
            return false;
        }
        output.clear();
        output.extend_from_slice(&[kind, 0]);
        output.extend_from_slice(&payload[..end]);
        output[5..7].fill(0);
        let samples = self.bytes[(warm * channels * 2)..].as_chunks::<2>().0;
        let mut mapped_count = 0;
        let (mut candidate, mut raw, mut mapped, mut selected) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for channel in 0..channels {
            let levels: Vec<_> = samples[channel..]
                .iter()
                .step_by(channels)
                .copied()
                .map(i16::from_le_bytes)
                .collect();
            let errors: Vec<_> = self.frozen_values[channel..]
                .iter()
                .step_by(channels)
                .copied()
                .collect();
            let (first, last) = (*levels.iter().min().unwrap(), *levels.iter().max().unwrap());
            let settings = [1, 0, 0, 0, 0];
            if !range::select_repack(&errors, &settings, usize::MAX, &mut candidate, &mut raw) {
                return false;
            }
            let mut map_bytes = Vec::new();
            let sparse = SampleMap::prepare(&levels, first, last, &mut map_bytes);
            if let Some(map) = sparse {
                let mut limit = raw.len().saturating_sub(4 + map_bytes.len());
                let mut choice = 0;
                for mode in 1..=3 {
                    let residues: Vec<_> = levels
                        .iter()
                        .zip(&errors)
                        .map(|(&value, &code)| {
                            let estimate = map.clamp_prediction(i64::from(value) - unfold(code));
                            fold(i64::from(map.mapped_difference(value, estimate, mode)))
                        })
                        .collect();
                    if range::select_repack(
                        &residues,
                        &settings,
                        limit,
                        &mut candidate,
                        &mut mapped,
                    ) {
                        choice = mode;
                        limit = mapped.len();
                        std::mem::swap(&mut mapped, &mut selected);
                    }
                }
                if choice != 0 {
                    output.push(choice);
                    output.extend_from_slice(&first.to_le_bytes());
                    output.extend_from_slice(&last.to_le_bytes());
                    output.extend_from_slice(&map_bytes);
                    append_sparse_entropy(&selected, output);
                    mapped_count += 1;
                    continue;
                }
            }
            output.push(0);
            append_sparse_entropy(&raw, output);
        }
        output[1] = mapped_count;
        mapped_count != 0 && output.len() < payload.len()
    }

    pub(crate) fn decode_sparse_range(&mut self, payload: &[u8], length: usize) -> Option<&[u8]> {
        use crate::{
            ADAPTIVE_RANGE, FIXED_RANGE, LPC_RANGE,
            sample_map::{SampleMap, read_entropy},
        };
        let (&[kind, mapped], rest) = payload.split_first_chunk::<2>()?;
        let &[channels, width, order, 0, 0] = rest.get(..5)? else {
            return None;
        };
        let (channels, order) = (usize::from(channels), usize::from(order));
        if width != 2
            || !(1..=2).contains(&channels)
            || !length.is_multiple_of(2 * channels)
            || !(1..=channels).contains(&usize::from(mapped))
        {
            return None;
        }
        let mut coefficients = [0; lpc::MAX_ORDER];
        let mut filters = std::array::from_fn::<_, 2, _>(|_| adaptive::Channel::default());
        let (end, warm_start, warm, preset) = match kind {
            ADAPTIVE_RANGE => {
                let preset = adaptive::PRESETS.get(order)?;
                let end = 5 + preset.stages() * channels;
                for (filter, weights) in filters
                    .iter_mut()
                    .zip(rest.get(5..end)?.chunks_exact(preset.stages()))
                {
                    filter.read_weights(weights)?;
                }
                (end, end, 0, Some(preset))
            }
            LPC_RANGE if (1..=lpc::MAX_ORDER).contains(&order) => {
                let warm_start = 5 + 2 * order;
                for (coeff, &bytes) in coefficients
                    .iter_mut()
                    .zip(rest.get(5..warm_start)?.as_chunks::<2>().0)
                {
                    *coeff = i16::from_le_bytes(bytes);
                }
                if !lpc::valid(&coefficients[..order]) {
                    return None;
                }
                (warm_start + 2 * channels * order, warm_start, order, None)
            }
            FIXED_RANGE if order < PREDICTORS.len() => (5 + 2 * channels * order, 5, order, None),
            _ => return None,
        };
        let frames = (length / (2 * channels)).checked_sub(warm)?;
        if frames < 64 {
            return None;
        }
        let warm_bytes = rest.get(warm_start..end)?;
        self.bytes.clear();
        self.bytes.extend_from_slice(warm_bytes);
        self.samples.clear();
        self.samples.extend(
            warm_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|bytes| read_sample(bytes)),
        );
        let mut body = rest.get(end..)?;
        let mut maps: [Option<SampleMap>; 2] = [None, None];
        let mut mapping_modes = [0; 2];
        let mut errors = [Vec::new(), Vec::new()];
        for channel in 0..channels {
            let (&flag, remaining) = body.split_first()?;
            body = remaining;
            if (1..=3).contains(&flag) {
                let (&[a, b, c, d], remaining) = body.split_first_chunk::<4>()?;
                body = remaining;
                let first = i16::from_le_bytes([a, b]);
                let last = i16::from_le_bytes([c, d]);
                if first >= last {
                    return None;
                }
                maps[channel] = Some(SampleMap::read(&mut body, first, last)?);
                mapping_modes[channel] = flag;
            } else if flag != 0 {
                return None;
            }
            read_entropy(&mut body, frames, &mut errors[channel], 0)?;
        }
        if !body.is_empty() || maps.iter().flatten().count() != usize::from(mapped) {
            return None;
        }
        let bound = 1 << 15;
        for (frame, &first_code) in errors[0].iter().enumerate() {
            for channel in 0..channels {
                let code = if channel == 0 {
                    first_code
                } else {
                    errors[1][frame]
                };
                if code > range::MAX_CODE {
                    return None;
                }
                let error = unfold(code);
                let restore = |estimate: i64| {
                    if let Some(map) = &maps[channel] {
                        map.restore_mapped(
                            map.clamp_prediction(estimate),
                            i32::try_from(error).ok()?,
                            mapping_modes[channel],
                        )
                        .map(i64::from)
                    } else {
                        estimate.checked_add(error)
                    }
                };
                let index = self.samples.len();
                let sample = match preset {
                    Some(preset) if maps[channel].is_some() => {
                        filters[channel].mapped_sample(preset, frame, bound, restore)?
                    }
                    Some(preset) => filters[channel].sample(preset, error, frame, bound)?,
                    None => {
                        let estimate = if kind == LPC_RANGE {
                            lpc::predict(&self.samples, index, channels, &coefficients[..order])
                        } else {
                            prediction(&self.samples, index, channels, order)
                        };
                        restore(estimate)?
                    }
                };
                if !(-bound..bound).contains(&sample) {
                    return None;
                }
                self.samples.push(sample);
                append_sample(sample, 2, &mut self.bytes);
            }
        }
        Some(&self.bytes)
    }

    fn settings_end(payload: &[u8], linear: bool) -> usize {
        let channels = usize::from(payload[0]);
        let width = usize::from(payload[1]);
        let predictor = usize::from(payload[2]);
        if linear {
            5 + 2 * predictor + predictor * channels * width
        } else {
            5 + channels * adaptive::PRESETS[predictor].stages()
        }
    }

    pub(crate) fn entropy_candidate(
        &self,
        payload: &[u8],
        linear: bool,
        candidate: &mut Vec<u8>,
    ) -> bool {
        let channels = usize::from(payload[0]);
        let end = Self::settings_end(payload, linear);
        candidate.clear();
        candidate.extend_from_slice(&payload[..end]);
        candidate[3] = 19;
        candidate[4] = 0;
        let has_planes =
            range::encode_planes(&self.frozen_values, candidate) && candidate.len() < payload.len();
        let mut pitch = candidate[..end].to_vec();
        pitch[3] = 23;
        if crate::residual_pitch::encode(&self.frozen_values, channels, &mut pitch)
            && pitch.len()
                < if has_planes {
                    candidate.len()
                } else {
                    payload.len()
                }
        {
            std::mem::swap(candidate, &mut pitch);
            true
        } else {
            has_planes
        }
    }

    pub(crate) fn calibrated_candidate(
        &self,
        payload: &[u8],
        linear: bool,
        candidate: &mut Vec<u8>,
    ) -> bool {
        let end = Self::settings_end(payload, linear);
        candidate.clear();
        candidate.extend_from_slice(&payload[..end]);
        candidate[3] = 24;
        candidate[4] = 0;
        range::encode_calibrated(&self.frozen_values, candidate) && candidate.len() < payload.len()
    }

    pub(crate) fn repack_candidate(
        &self,
        payload: &[u8],
        linear: bool,
        best: &mut Vec<u8>,
    ) -> bool {
        let end = Self::settings_end(payload, linear);
        let mut candidate = Vec::new();
        let recoded = range::select_repack(
            &self.frozen_values,
            &payload[..end],
            payload.len(),
            &mut candidate,
            best,
        );
        if (12..=15).contains(&payload[3]) {
            candidate.clear();
            candidate.extend_from_slice(&payload[..end]);
            candidate[3] = 25;
            candidate[4] = 0;
            if lifting::repack(
                &payload[end..],
                usize::from(payload[0]),
                self.frozen_values.len(),
                payload[3],
                &mut candidate,
            )
            .is_some()
                && (!recoded || candidate.len() < best.len())
            {
                std::mem::swap(best, &mut candidate);
                return true;
            }
        }
        recoded
    }

    pub(crate) fn mixed_candidate(
        &self,
        payload: &[u8],
        linear: bool,
        output: &mut Vec<u8>,
    ) -> bool {
        self.mix_values(payload, Self::settings_end(payload, linear), output, false)
    }

    pub(crate) fn mixed_fixed_candidate(&self, payload: &[u8], output: &mut Vec<u8>) -> bool {
        let end = 5 + usize::from(payload[0]) * usize::from(payload[1]) * usize::from(payload[2]);
        self.mix_values(payload, end, output, false)
    }

    pub(crate) fn corrected_candidate(
        &self,
        payload: &[u8],
        linear: bool,
        output: &mut Vec<u8>,
    ) -> bool {
        self.mix_values(payload, Self::settings_end(payload, linear), output, true)
    }

    pub(crate) fn corrected_fixed_candidate(&self, payload: &[u8], output: &mut Vec<u8>) -> bool {
        let end = 5 + usize::from(payload[0]) * usize::from(payload[1]) * usize::from(payload[2]);
        self.mix_values(payload, end, output, true)
    }

    fn mix_values(
        &self,
        payload: &[u8],
        end: usize,
        output: &mut Vec<u8>,
        correction: bool,
    ) -> bool {
        let limit = payload.len() - end;
        let packed = if correction {
            crate::residual_model::encode_compact(&self.frozen_values, limit)
        } else {
            crate::mix_repack::checked_mixer(&self.frozen_values, usize::from(payload[0]), limit)
        };
        let Some(packed) = packed else {
            return false;
        };
        output.clear();
        output.extend_from_slice(&payload[..end]);
        output[3] = range::mixer::MODE;
        output[4] = 0;
        output.extend_from_slice(&packed);
        true
    }

    pub(crate) fn repack_legacy(
        &self,
        size: usize,
        candidate: &mut Vec<u8>,
        best: &mut Vec<u8>,
    ) -> Option<bool> {
        if self.frozen_settings.is_empty() {
            return None;
        }
        range::select_repack(
            &self.frozen_values,
            &self.frozen_settings,
            size,
            candidate,
            best,
        )
        .then_some(self.frozen_linear)
    }

    pub(crate) fn decode_fixed_range(&mut self, payload: &[u8], length: usize) -> Option<&[u8]> {
        let &[channels, width, order, mode, initial] = payload.get(..5)? else {
            return None;
        };
        let (channels, width, order) = (
            usize::from(channels),
            usize::from(width),
            usize::from(order),
        );
        if !(1..=32).contains(&channels)
            || !(1..=4).contains(&width)
            || order >= PREDICTORS.len()
            || !length.is_multiple_of(channels * width)
            || !matches!(mode, 6..=9 | 19..=21 | 24 | 26 | 27 | range::mixer::MODE)
        {
            return None;
        }
        let warm_length = order * channels * width;
        let count = length.checked_sub(warm_length)? / width;
        if count == 0 {
            return None;
        }
        let end = 5 + warm_length;
        let warm = payload.get(5..end)?;
        decode_range_values(
            payload.get(end..)?,
            channels,
            count,
            (mode, initial, self.entropy_version),
            &[],
            &mut self.frozen_values,
        )?;
        self.bytes.clear();
        self.bytes.extend_from_slice(warm);
        self.samples.clear();
        self.samples
            .extend(warm.chunks_exact(width).map(read_sample));
        let bound = 1i64 << (8 * width - 1);
        for &code in &self.frozen_values {
            let sample =
                prediction(&self.samples, self.samples.len(), channels, order) + unfold(code);
            if !(-bound..bound).contains(&sample) {
                return None;
            }
            self.samples.push(sample);
            append_sample(sample, width, &mut self.bytes);
        }
        Some(&self.bytes)
    }

    pub(crate) fn reset_range_history(&mut self) {
        self.range_history.clear();
        self.range_records = 0;
    }

    pub(crate) fn begin_range(&mut self, format: [u8; 2]) {
        if format != self.range_format || self.range_records == 8 {
            self.reset_range_history();
            self.range_format = format;
        }
    }

    pub(crate) fn finish_range(&mut self) {
        self.range_records += 1;
        self.range_history.clear();
        let tail = self.frozen_values.len().saturating_sub(2048);
        self.range_history
            .extend_from_slice(&self.frozen_values[tail..]);
    }

    pub(crate) fn refine_range(
        &mut self,
        payload: &[u8],
        linear: bool,
        experiment: RangeExperiment,
        scratch: &mut Vec<u8>,
        best: &mut Vec<u8>,
    ) -> bool {
        let (channels, width, predictor) = (
            usize::from(payload[0]),
            usize::from(payload[1]),
            usize::from(payload[2]),
        );
        let end = if linear {
            5 + 2 * predictor + predictor * channels * width
        } else {
            5 + channels * adaptive::PRESETS[predictor].stages()
        };
        let limit = payload.len();
        best.clear();
        if matches!(experiment, RangeExperiment::Channels) && channels == 1 {
            return range::encode_partitions(
                &self.frozen_values,
                &payload[..end],
                limit,
                scratch,
                best,
            );
        }
        let modes: &[u8] = match experiment {
            RangeExperiment::Context => &[8, 9, 16, 17],
            RangeExperiment::Carry if !self.range_history.is_empty() => &[10, 11],
            RangeExperiment::Lifting => &[12, 13, 14, 15],
            _ => return false,
        };
        for &mode in modes {
            scratch.clear();
            scratch.extend_from_slice(&payload[..end]);
            scratch[3] = mode;
            if (12..16).contains(&mode) {
                scratch[4] = 0;
                if lifting::encode(
                    &self.frozen_values,
                    channels,
                    mode,
                    scratch,
                    &mut self.lift_scratch,
                )
                .is_none()
                {
                    continue;
                }
            } else {
                let initial = if matches!(mode, 10 | 11) {
                    range::seed(&self.range_history, channels)
                } else {
                    range::seed(&self.frozen_values, channels)
                };
                scratch[4] = initial;
                if mode >= 16 {
                    let start = self.bytes.len() - width * self.frozen_values.len();
                    let waveform = self.bytes[start..].chunks_exact(width).map(read_sample);
                    range::encode_with_waveform(
                        &self.frozen_values,
                        mode,
                        initial,
                        &[],
                        waveform,
                        scratch,
                    );
                } else {
                    range::encode_experiment(
                        &self.frozen_values,
                        mode,
                        initial,
                        &self.range_history,
                        scratch,
                    );
                }
            }
            if scratch.len() < limit && (best.is_empty() || scratch.len() < best.len()) {
                std::mem::swap(scratch, best);
            }
        }
        !best.is_empty()
    }

    fn freeze_settings(
        &mut self,
        channels: u8,
        width: u8,
        predictor: u8,
        linear: bool,
        settings: &[u8],
    ) {
        if self.freeze {
            self.frozen_linear = linear;
            self.frozen_settings
                .extend_from_slice(&[channels, width, predictor, 0, 0]);
            self.frozen_settings.extend_from_slice(settings);
        }
    }

    pub(crate) fn recode_range(
        &mut self,
        limit: usize,
        candidate: &mut Vec<u8>,
        best: &mut Vec<u8>,
    ) -> Option<bool> {
        if self.frozen_values.is_empty() || self.frozen_settings.is_empty() {
            return None;
        }
        best.clear();
        range::select(
            &self.frozen_values,
            &self.frozen_settings,
            limit,
            candidate,
            best,
        );
        (!best.is_empty()).then_some(self.frozen_linear)
    }

    pub(crate) fn decode_range(
        &mut self,
        payload: &[u8],
        length: usize,
        linear: bool,
    ) -> Option<&[u8]> {
        let &[channels, width, predictor, mode, initial] = payload.get(..5)? else {
            return None;
        };
        let (channels, width, predictor) = (
            usize::from(channels),
            usize::from(width),
            usize::from(predictor),
        );
        if !(1..=32).contains(&channels)
            || !(1..=4).contains(&width)
            || !length.is_multiple_of(channels * width)
        {
            return None;
        }
        let frames = length / (channels * width);
        let bound = 1i64 << (8 * width - 1);
        self.bytes.clear();
        if linear {
            if !(1..=lpc::MAX_ORDER).contains(&predictor) || frames <= predictor {
                return None;
            }
            let end = 5 + 2 * predictor;
            let mut coefficients = [0; lpc::MAX_ORDER];
            let (stored, _) = payload.get(5..end)?.as_chunks::<2>();
            for (coefficient, &bytes) in coefficients.iter_mut().zip(stored) {
                *coefficient = i16::from_le_bytes(bytes);
            }
            let coefficients = &coefficients[..predictor];
            if !lpc::valid(coefficients) {
                return None;
            }
            let warm_end = end + predictor * channels * width;
            let warm = payload.get(end..warm_end)?;
            self.bytes.extend_from_slice(warm);
            self.samples.clear();
            self.samples
                .extend(warm.chunks_exact(width).map(read_sample));
            if matches!(mode, 16 | 17) {
                self.frozen_values.clear();
                range::decode_with_waveform(
                    payload.get(warm_end..)?,
                    mode,
                    initial,
                    (frames - predictor) * channels,
                    &[],
                    |value| {
                        let sample =
                            lpc::predict(&self.samples, self.samples.len(), channels, coefficients)
                                + unfold(value);
                        if !(-bound..bound).contains(&sample) {
                            return None;
                        }
                        self.samples.push(sample);
                        self.frozen_values.push(value);
                        append_sample(sample, width, &mut self.bytes);
                        Some(Some(sample))
                    },
                )?;
                return Some(&self.bytes);
            }
            decode_range_values(
                payload.get(warm_end..)?,
                channels,
                (frames - predictor) * channels,
                (mode, initial, self.entropy_version),
                &self.range_history,
                &mut self.frozen_values,
            )?;
            for &value in &self.frozen_values {
                let sample =
                    lpc::predict(&self.samples, self.samples.len(), channels, coefficients)
                        + unfold(value);
                if !(-bound..bound).contains(&sample) {
                    return None;
                }
                self.samples.push(sample);
                append_sample(sample, width, &mut self.bytes);
            }
        } else {
            let preset = adaptive::PRESETS.get(predictor)?;
            let end = 5 + channels * preset.stages();
            let mut filters = std::array::from_fn::<_, 32, _>(|_| adaptive::Channel::default());
            for (filter, weights) in filters
                .iter_mut()
                .zip(payload.get(5..end)?.chunks_exact(preset.stages()))
            {
                filter.read_weights(weights)?;
            }
            if matches!(mode, 16 | 17) {
                self.frozen_values.clear();
                let mut index = 0;
                range::decode_with_waveform(
                    payload.get(end..)?,
                    mode,
                    initial,
                    frames * channels,
                    &[],
                    |value| {
                        let sample = filters[index % channels].sample(
                            preset,
                            unfold(value),
                            index / channels,
                            bound,
                        )?;
                        index += 1;
                        self.frozen_values.push(value);
                        append_sample(sample, width, &mut self.bytes);
                        Some(Some(sample))
                    },
                )?;
                return Some(&self.bytes);
            }
            decode_range_values(
                payload.get(end..)?,
                channels,
                frames * channels,
                (mode, initial, self.entropy_version),
                &self.range_history,
                &mut self.frozen_values,
            )?;
            for (frame, values) in self.frozen_values.chunks_exact(channels).enumerate() {
                for (filter, &value) in filters.iter_mut().zip(values) {
                    let sample = filter.sample(preset, unfold(value), frame, bound)?;
                    append_sample(sample, width, &mut self.bytes);
                }
            }
        }
        Some(&self.bytes)
    }

    fn decode_variable(&mut self, payload: &[u8], length: usize, adaptive: bool) -> Option<&[u8]> {
        let &[channels, width, order, count] = payload.get(..SETTINGS_BYTES)? else {
            return None;
        };
        let (channels, width, order, count) = (
            usize::from(channels),
            usize::from(width),
            usize::from(order),
            usize::from(count),
        );
        if !(1..=32).contains(&channels)
            || !(1..=4).contains(&width)
            || !length.is_multiple_of(channels * width)
            || count == 0
        {
            return None;
        }
        let frames = length / (channels * width);
        let mut start = SETTINGS_BYTES;
        let bound = 1i64 << (8 * width - 1);
        let mut coefficients = [0; lpc::MAX_ORDER];
        let mut filters = std::array::from_fn::<_, 32, _>(|_| adaptive::Channel::default());
        self.bytes.clear();
        self.samples.clear();
        let (warm, preset) = if adaptive {
            let preset = adaptive::PRESETS.get(order)?;
            let end = start + channels * preset.stages();
            for (filter, weights) in filters
                .iter_mut()
                .zip(payload.get(start..end)?.chunks_exact(preset.stages()))
            {
                filter.read_weights(weights)?;
            }
            start = end;
            (0, Some(preset))
        } else {
            if !(1..=lpc::MAX_ORDER).contains(&order) || frames <= order {
                return None;
            }
            let end = start + 2 * order;
            let (stored, _) = payload.get(start..end)?.as_chunks::<2>();
            for (coefficient, &bytes) in coefficients.iter_mut().zip(stored) {
                *coefficient = i16::from_le_bytes(bytes);
            }
            if !lpc::valid(&coefficients[..order]) {
                return None;
            }
            start = end + order * width * channels;
            let bytes = payload.get(end..start)?;
            self.bytes.extend_from_slice(bytes);
            self.samples
                .extend(bytes.chunks_exact(width).map(read_sample));
            (order, None)
        };
        self.freeze_settings(
            channels as u8,
            width as u8,
            order as u8,
            !adaptive,
            &payload[SETTINGS_BYTES..start],
        );
        let stride = variable::atom_size(frames - warm);
        let atoms = (frames - warm).div_ceil(stride);
        if count > atoms {
            return None;
        }
        let mut bits = Bits {
            bytes: payload.get(start..)?,
            cursor: 0,
        };
        let run_k = variable::run_parameter(atoms, count);
        let mut groups = [(0, 0); 255];
        let mut remaining = atoms;
        let mut k = 0;
        for group in &mut groups[..count] {
            let max = remaining.checked_sub(1)?;
            let run = bits.residual(run_k, max as u64)? as usize + 1;
            remaining -= run;
            k += unfold(bits.residual(1, u64::from(MAX_RICE_K) * 2)?);
            if !(0..=i64::from(MAX_RICE_K)).contains(&k) {
                return None;
            }
            *group = (run, k as u8);
        }
        if remaining != 0 {
            return None;
        }
        let mut frame = warm;
        for &(run, k) in &groups[..count] {
            let end = (frame + run * stride).min(frames);
            while frame < end {
                for filter in &mut filters[..channels] {
                    let code = bits.residual(k, (1u64 << 36) - 1)?;
                    if self.freeze {
                        self.frozen_values.push(code);
                    }
                    let residual = unfold(code);
                    let sample = if let Some(preset) = preset {
                        filter.sample(preset, residual, frame, bound)?
                    } else {
                        let value = residual
                            + lpc::predict(
                                &self.samples,
                                self.samples.len(),
                                channels,
                                &coefficients[..order],
                            );
                        if !(-bound..bound).contains(&value) {
                            return None;
                        }
                        self.samples.push(value);
                        value
                    };
                    append_sample(sample, width, &mut self.bytes);
                }
                frame += 1;
            }
        }
        bits.finished().then_some(&self.bytes)
    }

    fn decode_causal(&mut self, payload: &[u8], length: usize) -> Option<&[u8]> {
        let &[channels, width, preset, mode, initial] = payload.get(..5)? else {
            return None;
        };
        let (channels, width, mode) =
            (usize::from(channels), usize::from(width), usize::from(mode));
        if !(1..=32).contains(&channels)
            || !(1..=4).contains(&width)
            || !length.is_multiple_of(channels * width)
            || mode >= causal::MODES
            || initial > 35
        {
            return None;
        }
        let frames = length / (channels * width);
        if frames < 32 {
            return None;
        }
        let preset = adaptive::PRESETS.get(usize::from(preset.checked_sub(128)?))?;
        let end = 5 + channels * preset.stages();
        let mut filters = std::array::from_fn::<_, 32, _>(|_| adaptive::Channel::default());
        for (filter, weights) in filters
            .iter_mut()
            .zip(payload.get(5..end)?.chunks_exact(preset.stages()))
        {
            filter.read_weights(weights)?;
        }
        let mut bits = Bits {
            bytes: payload.get(end..)?,
            cursor: 0,
        };
        self.freeze_settings(
            channels as u8,
            width as u8,
            payload[2] - 128,
            false,
            &payload[5..end],
        );
        let bound = 1i64 << (8 * width - 1);
        let mut model = causal::Model::new(mode, initial);
        self.bytes.clear();
        for frame in 0..frames {
            for filter in &mut filters[..channels] {
                let code = bits.causal(model.divisor())?;
                if self.freeze {
                    self.frozen_values.push(code);
                }
                model.observe(code);
                let sample = filter.sample(preset, unfold(code), frame, bound)?;
                append_sample(sample, width, &mut self.bytes);
            }
        }
        bits.finished().then_some(&self.bytes)
    }

    fn decode_adaptive(&mut self, payload: &[u8], length: usize) -> Option<&[u8]> {
        let &[channels, width, preset, log_count] = payload.get(..SETTINGS_BYTES)? else {
            return None;
        };
        let (channels, width) = (usize::from(channels), usize::from(width));
        if !(1..=32).contains(&channels)
            || !(1..=4).contains(&width)
            || !length.is_multiple_of(channels * width)
            || u32::from(log_count) > MAX_PARTITIONS.ilog2()
        {
            return None;
        }
        let frames = length / (channels * width);
        let count = 1usize << log_count;
        if frames / count < 32 {
            return None;
        }
        let preset = adaptive::PRESETS.get(usize::from(preset))?;
        let parameters = payload.get(SETTINGS_BYTES..SETTINGS_BYTES + count)?;
        if parameters.iter().any(|&k| u32::from(k) > MAX_RICE_K) {
            return None;
        }
        let start = SETTINGS_BYTES + count;
        let end = start + channels * preset.stages();
        let mut filters = std::array::from_fn::<_, 32, _>(|_| adaptive::Channel::default());
        for (filter, weights) in filters
            .iter_mut()
            .zip(payload.get(start..end)?.chunks_exact(preset.stages()))
        {
            filter.read_weights(weights)?;
        }
        let mut bits = Bits {
            bytes: payload.get(end..)?,
            cursor: 0,
        };
        self.freeze_settings(
            channels as u8,
            width as u8,
            payload[2],
            false,
            &payload[start..end],
        );
        let bound = 1i64 << (8 * width - 1);
        self.bytes.clear();
        let mut frame = 0;
        for (partition, &parameter) in parameters.iter().enumerate() {
            let end_frame = partition_end(partition, count, frames, 1);
            while frame < end_frame {
                for filter in &mut filters[..channels] {
                    let code = bits.residual(parameter, (1u64 << 36) - 1)?;
                    if self.freeze {
                        self.frozen_values.push(code);
                    }
                    let sample = filter.sample(preset, unfold(code), frame, bound)?;
                    append_sample(sample, width, &mut self.bytes);
                }
                frame += 1;
            }
        }
        bits.finished().then_some(&self.bytes)
    }

    pub(crate) fn decode(
        &mut self,
        payload: &[u8],
        length: usize,
        coding: Coding,
    ) -> Option<&[u8]> {
        self.frozen_values.clear();
        self.frozen_settings.clear();
        if coding == Coding::Adaptive {
            return self.decode_adaptive(payload, length);
        }
        if coding == Coding::Causal {
            return self.decode_causal(payload, length);
        }
        if matches!(coding, Coding::LinearPacked | Coding::AdaptivePacked) {
            return self.decode_variable(payload, length, coding == Coding::AdaptivePacked);
        }
        let &[channels, width, order, setting] = payload.get(..SETTINGS_BYTES)? else {
            return None;
        };
        let (channels, width, order) = (
            usize::from(channels),
            usize::from(width),
            usize::from(order),
        );
        if !(1..=32).contains(&channels)
            || !(1..=4).contains(&width)
            || !length.is_multiple_of(channels * width)
        {
            return None;
        }
        let linear = coding.uses_lpc();
        if (linear && !(1..=lpc::MAX_ORDER).contains(&order))
            || (!linear && order >= PREDICTORS.len())
        {
            return None;
        }
        let warm_len = order * channels * width;
        if warm_len >= length {
            return None;
        }
        let frames = length / (channels * width) - order;
        let (parameters, mut start) = if coding != Coding::Fixed {
            if !(u32::from(!linear)..=MAX_PARTITIONS.ilog2()).contains(&u32::from(setting)) {
                return None;
            }
            let count = 1usize << setting;
            let end = SETTINGS_BYTES + count;
            if frames < count {
                return None;
            }
            (payload.get(SETTINGS_BYTES..end)?, end)
        } else {
            (&payload[SETTINGS_BYTES - 1..SETTINGS_BYTES], SETTINGS_BYTES)
        };
        let predictor_start = start;
        let recursive = coding.uses_tail();
        if parameters.iter().any(|&parameter| {
            let tail = parameter >> 6;
            (!recursive && tail != 0)
                || u32::from(parameter & RICE_PARAMETER_MASK) + TAIL_SHIFTS[usize::from(tail)]
                    > MAX_RICE_K
        }) || (recursive && parameters.iter().all(|&parameter| parameter >> 6 == 0))
        {
            return None;
        }
        let mut coeff = [0; lpc::MAX_ORDER];
        let coeff = if linear {
            let end = start + order * 2;
            let (encoded, _) = payload.get(start..end)?.as_chunks::<2>();
            for (value, &bytes) in coeff[..order].iter_mut().zip(encoded) {
                *value = i16::from_le_bytes(bytes);
            }
            start = end;
            let coefficients = &coeff[..order];
            if !lpc::valid(coefficients) {
                return None;
            }
            Some(coefficients)
        } else {
            None
        };
        let pitch = if coding.uses_pitch() {
            let plan = pitch::Plan::read(payload.get(start..)?, frames)?;
            start += plan.size();
            self.short_residuals.clear();
            Some(plan)
        } else {
            None
        };
        let warm = payload.get(start..start + warm_len)?;
        let capture_fixed =
            self.freeze_fixed && matches!(coding, Coding::Fixed | Coding::Partitioned);
        if coding == Coding::Linear {
            self.freeze_settings(
                channels as u8,
                width as u8,
                order as u8,
                true,
                &payload[predictor_start..start + warm_len],
            );
        } else if capture_fixed {
            self.freeze_settings(channels as u8, width as u8, order as u8, false, warm);
        }
        let mut bits = Bits {
            bytes: &payload[start + warm_len..],
            cursor: 0,
        };
        let bound = 1i64 << (8 * width - 1);
        self.samples.clear();
        self.samples
            .extend(warm.chunks_exact(width).map(read_sample));
        self.bytes.clear();
        self.bytes.extend_from_slice(warm);
        let residual_max = (1u64 << if pitch.is_some() { 37 } else { 36 }) - 1;
        for (partition, &parameter) in parameters.iter().enumerate() {
            let end =
                order * channels + partition_end(partition, parameters.len(), frames, channels);
            while self.samples.len() < end {
                let code = bits.residual(parameter, residual_max)?;
                if self.freeze && coding == Coding::Linear || capture_fixed {
                    self.frozen_values.push(code);
                }
                let mut residual = unfold(code);
                if let Some(pitch) = pitch {
                    residual += pitch.predict(
                        &self.short_residuals,
                        self.short_residuals.len(),
                        channels,
                        frames,
                    );
                    if !(-(1i64 << 35)..(1i64 << 35)).contains(&residual) {
                        return None;
                    }
                    self.short_residuals.push(residual);
                }
                let sample =
                    partition_prediction(&self.samples, self.samples.len(), channels, order, coeff)
                        + residual;
                if !(-bound..bound).contains(&sample) {
                    return None;
                }
                self.samples.push(sample);
                append_sample(sample, width, &mut self.bytes);
            }
        }
        bits.finished().then_some(&self.bytes)
    }
}
