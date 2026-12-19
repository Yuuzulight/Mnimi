//! Integer inference and cumulative probabilities for a fitted meeting model.

use std::sync::OnceLock;

use crate::range::wide;

const WAVE_LAGS: [usize; 48] = [
    2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
    28, 29, 30, 31, 32, 36, 40, 45, 50, 56, 63, 72, 83, 96, 111, 128, 152, 180, 213, 256, 320, 400,
];
const ERROR_LAGS: [usize; 24] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 24, 32, 48, 64, 96, 128, 192,
];
const WINDOWS: [usize; 7] = [2, 4, 8, 32, 64, 128, 256];
const BASIC: usize = 6 + WAVE_LAGS.len() + ERROR_LAGS.len();
const RICH: usize = BASIC + 17;
const MAX_WIDTH: usize = 64;
const MAX_COMPONENTS: usize = 4;
const Q: i64 = 1 << 12;
const PROB: u64 = 1 << 30;
const SYMBOLS: u32 = 1 << 16;
pub(crate) const TOTAL: u32 = 1 << 24;
pub(crate) const PRECISE_TOTAL: u32 = 1 << 30;

fn exponential_table() -> &'static [u64] {
    static TABLE: OnceLock<Vec<u64>> = OnceLock::new();
    TABLE.get_or_init(|| {
        const ONE: u128 = 1 << 48;
        const STEP: u128 = 281_200_232_977_760;
        let mut value = ONE;
        (0..=24 * 1024)
            .map(|_| {
                let rounded = ((value + (1 << 17)) >> 18) as u64;
                value = (value * STEP + ONE / 2) / ONE;
                rounded
            })
            .collect()
    })
}

fn negative_exp(q12: i64) -> u64 {
    let at = q12.clamp(0, 24 * Q) as usize;
    let table = exponential_table();
    let low = table[at / 4];
    let high = table.get(at / 4 + 1).copied().unwrap_or(low);
    low - ((low - high) * (at % 4) as u64 + 2) / 4
}

fn logistic(q12: i64) -> u64 {
    let tail = negative_exp(q12.abs());
    let left = (PROB * tail) / (PROB + tail);
    if q12 < 0 { left } else { PROB - left }
}

struct Layer<'a> {
    width: usize,
    shift: u8,
    weights: &'a [u8],
}

impl Layer<'_> {
    fn run(&self, input: &[i64], output: &mut [i64], extra_bits: u32, rectified: bool) {
        for (row, dest) in self
            .weights
            .chunks_exact(input.len())
            .zip(&mut output[..self.width])
        {
            let sum = row
                .iter()
                .zip(input)
                .map(|(&weight, &value)| i64::from(weight as i8) * value)
                .sum::<i64>();
            let rounding = (1i64 << self.shift) / 2;
            let rounded = ((sum << extra_bits) + rounding) >> self.shift;
            *dest = if rectified {
                rounded.clamp(0, 1 << 24)
            } else {
                rounded
            };
        }
    }
}

pub(crate) struct Model<'a> {
    rich: bool,
    components: usize,
    first: Layer<'a>,
    middle: Option<Layer<'a>>,
    last: Layer<'a>,
}

impl<'a> Model<'a> {
    pub(crate) fn read(input: &mut &'a [u8]) -> Option<Self> {
        let (&[mode, width, components, shift1, shift2, shift3], mut rest) =
            input.split_first_chunk::<6>()?;
        let width = usize::from(width);
        let components = usize::from(components);
        if mode > 1
            || !(1..=MAX_WIDTH).contains(&width)
            || !(1..=MAX_COMPONENTS).contains(&components)
            || shift1 > 15
            || shift2 > 15
            || shift3 > 15
            || (mode == 0 && shift2 != 0)
        {
            return None;
        }
        let rich = mode == 1;
        let features = if rich { RICH } else { BASIC };
        let (first, next) = rest.split_at_checked(width * features)?;
        rest = next;
        let middle = if rich {
            let (weights, next) = rest.split_at_checked(width * width)?;
            rest = next;
            Some(Layer {
                width,
                shift: shift2,
                weights,
            })
        } else {
            None
        };
        let outputs = 3 * components + if rich { 3 } else { 0 };
        let (last, rest) = rest.split_at_checked(outputs * width)?;
        *input = rest;
        Some(Self {
            rich,
            components,
            middle,
            first: Layer {
                width,
                shift: shift1,
                weights: first,
            },
            last: Layer {
                width: outputs,
                shift: shift3,
                weights: last,
            },
        })
    }

    fn predict(
        &self,
        feature: &[i64; RICH],
        scale: i64,
        temperature: i64,
        layers: &mut [f32; 128],
    ) -> Intervals {
        let mut hidden = [0; MAX_WIDTH];
        let mut scratch = [0; MAX_WIDTH];
        let mut outputs = [0; MAX_COMPONENTS * 3 + 3];
        let features = if self.rich { RICH } else { BASIC };
        self.first.run(&feature[..features], &mut hidden, 0, true);
        let mut layer = &hidden[..self.first.width];
        if let Some(middle) = &self.middle {
            middle.run(layer, &mut scratch, 0, true);
            layer = &scratch[..middle.width];
        }
        for (slot, &v) in layers.iter_mut().zip(hidden.iter().chain(&scratch)) {
            *slot = v as f32;
        }
        self.last.run(layer, &mut outputs, 4, false);
        let components = self.components;
        let mut intervals = Intervals {
            mean: [0; MAX_COMPONENTS],
            spread: [0; MAX_COMPONENTS],
            weights: [0; MAX_COMPONENTS + 3],
            total: 0,
            components,
            atoms: self.rich,
        };
        let logits = &outputs[2 * components..self.last.width];
        let maximum = logits.iter().copied().max().unwrap_or(0);
        for (position, &logit) in logits.iter().enumerate() {
            intervals.weights[position] = negative_exp(maximum - logit);
            intervals.total += intervals.weights[position];
        }
        for i in 0..components {
            intervals.mean[i] = outputs[i].clamp(-3 * Q, 3 * Q) * scale;
            let log_spread = outputs[components + i].clamp(-6 * Q, 3 * Q);
            let negative = negative_exp(log_spread.abs());
            let exp = if log_spread < 0 {
                negative
            } else {
                PROB * PROB / negative
            };
            let spread = ((exp * (scale * Q) as u64) >> 30) as i64 + 410;
            intervals.spread[i] = ((spread * temperature + Q / 2) >> 12).max(1);
        }
        intervals
    }
}

pub(crate) struct Context {
    pub(crate) layers: [f32; 128],
    fast: i64,
    slow: i64,
    residuals: [i16; 192],
    sums: [[i64; 257]; 2],
}

impl Context {
    pub(crate) fn scale_state(&self) -> u32 {
        self.fast as u32
    }
    pub(crate) fn new() -> Self {
        Self {
            layers: [0.; 128],
            fast: 16 << 8,
            slow: 16 << 8,
            residuals: [0; 192],
            sums: [[0; 257]; 2],
        }
    }

    pub(crate) fn predict(
        &mut self,
        model: &Model,
        history: &[i16],
        forecast: i16,
        temperature: i64,
    ) -> Intervals {
        let at = history.len();
        let scale = ((self.fast + 128) >> 8).max(1);
        let sample = |lag| {
            at.checked_sub(lag)
                .map_or(0, |index| i64::from(history[index]))
        };
        let bounded =
            |value: i64, divisor: i64| (value * 256).div_euclid(divisor).clamp(-1024, 1024);
        let forecast = i64::from(forecast);
        let last = sample(1);
        let mut feature = [0; RICH];
        feature[..6].copy_from_slice(&[
            bounded(forecast - last, scale),
            bounded(2 * last - sample(2) - forecast, scale),
            bounded(last, 8 * scale),
            bounded(forecast, 8 * scale),
            bounded(self.slow, self.fast.max(1)),
            256,
        ]);
        let mut previous = last;
        for (i, lag) in WAVE_LAGS.into_iter().enumerate() {
            let current = sample(lag);
            feature[6 + i] = bounded(previous - current, scale);
            previous = current;
        }
        for (i, lag) in ERROR_LAGS.into_iter().enumerate() {
            let value = at
                .checked_sub(lag)
                .map_or(0, |index| self.residuals[index % 192]);
            feature[6 + WAVE_LAGS.len() + i] = bounded(i64::from(value), scale);
        }
        if model.rich {
            for (i, sums) in self.sums.iter().enumerate() {
                for (j, window) in WINDOWS.into_iter().enumerate() {
                    let change = sums[at % 257] - sums[at.saturating_sub(window) % 257];
                    feature[BASIC + i * WINDOWS.len() + j] =
                        (change * 256 / (window as i64 * scale)).clamp(0, 1024);
                }
            }
            for bit in 0..3 {
                feature[BASIC + 2 * WINDOWS.len() + bit] = ((forecast >> bit) & 1) * 256;
            }
        }
        model.predict(&feature, scale, temperature, &mut self.layers)
    }

    pub(crate) fn observe(&mut self, history: &[i16], sample: i16, error: i16) {
        let at = history.len();
        let abs = i64::from(error).abs();
        self.residuals[at % 192] = error;
        self.fast += ((abs << 8) - self.fast) >> 4;
        self.slow += ((abs << 8) - self.slow) >> 9;
        let delta = (i64::from(sample) - i64::from(history.last().copied().unwrap_or(0))).abs();
        for (sums, value) in self.sums.iter_mut().zip([abs, delta]) {
            sums[(at + 1) % 257] = sums[at % 257] + value;
        }
    }
}

#[derive(Clone)]
pub(crate) struct Intervals {
    mean: [i64; MAX_COMPONENTS],
    spread: [i64; MAX_COMPONENTS],
    weights: [u64; MAX_COMPONENTS + 3],
    total: u64,
    components: usize,
    atoms: bool,
}

impl Intervals {
    fn cdf(&self, symbol: u32, total: u32) -> u32 {
        if symbol == 0 {
            return 0;
        }
        if symbol == SYMBOLS {
            return total;
        }
        let value = i64::from(symbol) - 32_768;
        let boundary = value * Q - Q / 2;
        let mut mass = 0;
        for i in 0..self.components {
            let z = ((boundary - self.mean[i]) << 12) / self.spread[i];
            mass += logistic(z) * self.weights[i];
        }
        if self.atoms {
            for (index, point) in (-1..=1).enumerate() {
                if point < value {
                    mass += PROB * self.weights[self.components + index];
                }
            }
        }
        symbol + (((mass / self.total) * u64::from(total - SYMBOLS)) >> 30) as u32
    }

    pub(crate) fn put(&self, coder: &mut wide::Encoder, error: i16, total: u32) {
        let symbol = (i32::from(error) + 32_768) as u32;
        coder.put(self.cdf(symbol, total), self.cdf(symbol + 1, total), total);
    }

    pub(crate) fn get(&self, coder: &mut wide::Decoder, total: u32) -> Option<i16> {
        let target = coder.target(total)?;
        let (mut lower, mut upper) = (0, SYMBOLS);
        while upper - lower > 1 {
            let middle = (upper + lower) / 2;
            if self.cdf(middle, total) <= target {
                lower = middle;
            } else {
                upper = middle;
            }
        }
        coder.advance(self.cdf(lower, total), self.cdf(upper, total))?;
        Some((lower as i32 - 32_768) as i16)
    }
}

/// Three causal experts share the v70 network. Two adjust its dispersion
/// at different speeds. We mix integer CDFs before coding each symbol.
pub(crate) struct Gate {
    pub(crate) pooled: Option<Box<crate::meeting_pairs::pooled::Pooled>>,
    pub(crate) subtract: Option<Box<crate::meeting_pairs::subtract::Subtract>>,
    pub(crate) trust: Option<Box<crate::meeting_pairs::trust::Trust>>,
    pub(crate) weighted: Option<Box<crate::meeting_pairs::weighted::Weighted>>,
    pub(crate) kernel: Option<Box<crate::meeting_pairs::kernel::Kernel>>,
    pub(crate) rotate: Option<Box<crate::meeting_pairs::rotate::Rotate>>,
    pub(crate) bands: Option<Box<crate::meeting_pairs::bands::Bands>>,
    pub(crate) jump: Option<Box<crate::meeting_pairs::jump::Jump>>,
    pub(crate) hybrid: Option<Box<crate::meeting_pairs::hybrid::Hybrid>>,
    pub(crate) beam: Option<Box<crate::meeting_pairs::beam::Beam>>,
    pub(crate) pitch: Option<Box<crate::meeting_pairs::pitch::Pitch>>,
    pub(crate) attention: Option<Box<crate::meeting_pairs::attention::Attention>>,
    pub(crate) cross: Option<crate::meeting_pairs::Map>,
    pub(crate) regime: Option<crate::meeting_regime::Regime>,
    enabled: bool,
    weights: [u64; 3],
    offsets: [i64; 2],
}

impl Intervals {
    fn scaled(&self, factor: i64) -> Self {
        let mut out = self.clone();
        for s in &mut out.spread[..self.components] {
            *s = ((*s * factor + 2048) >> 12).max(1);
        }
        out
    }

    fn frequency(&self, symbol: u32) -> u64 {
        u64::from(self.cdf(symbol + 1, PRECISE_TOTAL) - self.cdf(symbol, PRECISE_TOTAL))
    }
}

impl Gate {
    pub(crate) fn new(enabled: bool) -> Self {
        Self {
            pooled: None,
            subtract: None,
            trust: None,
            weighted: None,
            kernel: None,
            rotate: None,
            bands: None,
            jump: None,
            hybrid: None,
            beam: None,
            pitch: None,
            attention: None,
            cross: None,
            regime: None,
            enabled,
            weights: [49152, 8192, 8192],
            offsets: [0; 2],
        }
    }

    pub(crate) fn parameters(&self, base: &Intervals, temp: i64) -> [f32; 17] {
        let mut out = [0.; 17];
        for i in 0..base.components {
            out[3 * i] = base.mean[i] as f32 / 4096.;
            out[3 * i + 1] = base.spread[i] as f32 / 4096.;
            out[3 * i + 2] = (base.weights[i] as f64 / base.total as f64) as f32;
        }
        out[12..].copy_from_slice(&[
            self.offsets[0] as f32,
            self.offsets[1] as f32,
            self.weights[1] as f32,
            self.weights[2] as f32,
            temp as f32,
        ]);
        out
    }
    fn experts(&self, base: &Intervals) -> [Intervals; 3] {
        [
            base.clone(),
            base.scaled(Q + self.offsets[0]),
            base.scaled(Q + self.offsets[1]),
        ]
    }

    fn cdf(&self, experts: &[Intervals; 3], symbol: u32) -> u32 {
        (experts
            .iter()
            .zip(self.weights)
            .map(|(e, w)| u64::from(e.cdf(symbol, PRECISE_TOTAL)) * w)
            .sum::<u64>()
            >> 16) as u32
    }

    fn learn(&mut self, experts: &[Intervals; 3], symbol: u32) {
        let mut mass = self.weights;
        for (m, e) in mass.iter_mut().zip(experts) {
            *m *= e.frequency(symbol);
        }
        let sum = mass.iter().sum::<u64>();
        // Share 1/128 of posterior mass with the starting prior.
        for i in [1, 2] {
            self.weights[i] = 64 + mass[i] * 65024 / sum;
        }
        self.weights[0] = 65536 - self.weights[1] - self.weights[2];
        // Bounded symmetric scale score from the observed symbol.
        let narrow = experts[0].scaled(3584).frequency(symbol) as i64;
        let wide = experts[0].scaled(4608).frequency(symbol) as i64;
        let target = ((wide - narrow) * 16384 / (wide + narrow)).clamp(-4096, 8192);
        for (offset, rate) in self.offsets.iter_mut().zip([16, 256]) {
            *offset = (*offset + (target - *offset + rate / 2).div_euclid(rate)).clamp(-1536, 4096);
        }
    }

    pub(crate) fn put(
        &mut self,
        base: &Intervals,
        coder: &mut wide::Encoder,
        error: i16,
        total: u32,
    ) {
        if !self.enabled {
            return base.put(coder, error, total);
        }
        let experts = self.experts(base);
        let symbol = (i32::from(error) + 32768) as u32;
        coder.put(
            self.cdf(&experts, symbol),
            self.cdf(&experts, symbol + 1),
            total,
        );
        self.learn(&experts, symbol);
    }

    pub(crate) fn get(
        &mut self,
        base: &Intervals,
        coder: &mut wide::Decoder,
        total: u32,
    ) -> Option<i16> {
        if !self.enabled {
            return base.get(coder, total);
        }
        let experts = self.experts(base);
        let target = coder.target(total)?;
        let (mut lo, mut hi) = (0, SYMBOLS);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if self.cdf(&experts, mid) <= target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        coder.advance(self.cdf(&experts, lo), self.cdf(&experts, hi))?;
        self.learn(&experts, lo);
        Some((lo as i32 - 32768) as i16)
    }
}

impl Gate {
    pub(crate) fn feedback_interval(
        &mut self,
        base: &Intervals,
        forecast: i16,
        sample: i16,
    ) -> [u32; 5] {
        let e = self.experts(base);
        let origin = (32768 + i32::from(forecast.wrapping_neg())) as u32;
        let symbol = (32768 + i32::from(sample.wrapping_sub(forecast))) as u32;
        let zero = self.cdf(&e, origin + 1) - self.cdf(&e, origin);
        let result = [
            self.cdf(&e, symbol),
            self.cdf(&e, symbol + 1),
            zero,
            symbol,
            origin,
        ];
        self.learn(&e, symbol);
        result
    }
    pub(crate) fn feedback_get(
        &mut self,
        base: &Intervals,
        coder: &mut wide::Decoder,
        feedback: &mut crate::meeting_feedback::Feedback,
        forecast: i16,
    ) -> Option<i16> {
        let e = self.experts(base);
        let origin = (32768 + i32::from(forecast.wrapping_neg())) as u32;
        let zero = self.cdf(&e, origin + 1) - self.cdf(&e, origin);
        let p = feedback.predictions();
        let map = crate::meeting_feedback::Map::new(feedback.mode, p, zero);
        let target = coder.target(map.total())?;
        let (mut lo, mut hi) = (0, SYMBOLS);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if map.cdf(self.cdf(&e, mid), mid > origin) <= target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let a = self.cdf(&e, lo);
        let b = self.cdf(&e, hi);
        coder.advance(map.cdf(a, lo > origin), map.cdf(b, hi > origin))?;
        feedback.update(a, b, p);
        self.learn(&e, lo);
        Some((lo as i32 - 32768) as i16)
    }
    pub(crate) fn stack_get(
        &mut self,
        base: &Intervals,
        coder: &mut wide::Decoder,
        stack: &mut crate::meeting_stack::Stack,
        boost: u8,
        forecast: i16,
        shift: Option<(i64, Option<crate::meeting_calibration::Correction>)>,
    ) -> Option<(i16, [u32; 5])> {
        let e = self.experts(base);
        if let Some(p) = &mut self.pitch {
            p.predict();
        }
        let origin = (32768 + i32::from(forecast.wrapping_neg())) as u32;
        let zero = self.cdf(&e, origin + 1) - self.cdf(&e, origin);

        let map = stack.mapping(boost, zero, origin);
        let raw = |v, s| {
            shift.map_or(v, |(d, _)| {
                crate::meeting_matches::cdf(v, map.total(), s, d)
            })
        };
        let adjust = |v, s| {
            let value = raw(v, s);
            shift
                .and_then(|(_, m)| m)
                .map_or(value, |m| m.cdf(value, s))
        };
        let target = coder.target(if shift.is_some() {
            PRECISE_TOTAL
        } else {
            map.total()
        })?;
        let (mut lo, mut hi) = (0, SYMBOLS);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            let v = adjust(map.cdf(self.cdf(&e, mid), mid), mid);
            let v = self.regime.as_ref().map_or(v, |r| r.edges(v, mid)[2]);
            let v = self.cross.map_or(v, |c| c.residual(v, mid));
            let v = self
                .attention
                .as_ref()
                .map_or(v, |s| s.warp.residual(v, mid));
            let v = self.pitch.as_ref().map_or(v, |p| p.warp.residual(v, mid));
            let v = self.beam.as_ref().map_or(v, |b| b.warp.residual(v, mid));
            let v = self.hybrid.as_ref().map_or(v, |b| b.warp.residual(v, mid));
            let v = self.jump.as_ref().map_or(v, |b| b.warp.residual(v, mid));
            let v = self.bands.as_ref().map_or(v, |b| b.warp.residual(v, mid));
            let v = self.rotate.as_ref().map_or(v, |b| b.warp.residual(v, mid));
            let v = self.kernel.as_ref().map_or(v, |b| b.warp.residual(v, mid));
            let v = self
                .weighted
                .as_ref()
                .map_or(v, |b| b.warp.residual(v, mid));
            let v = self.trust.as_ref().map_or(v, |b| b.warp.residual(v, mid));
            let v = self
                .subtract
                .as_ref()
                .map_or(v, |b| b.warp.residual(v, mid));
            let v = self.pooled.as_ref().map_or(v, |b| b.warp.residual(v, mid));
            if v <= target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let a = self.cdf(&e, lo);
        let b = self.cdf(&e, hi);
        let bounds = [
            map.cdf(a, lo),
            map.cdf(b, hi),
            map.total(),
            raw(map.cdf(a, lo), lo),
            raw(map.cdf(b, hi), hi),
        ];
        let l = adjust(bounds[0], lo);
        let h = adjust(bounds[1], hi);
        if let Some(r) = &mut self.regime {
            let a = r.edges(l, lo);
            let b = r.edges(h, hi);
            let left = self.cross.map_or(a[2], |c| c.residual(a[2], lo));
            let right = self.cross.map_or(b[2], |c| c.residual(b[2], hi));
            if let Some(s) = &mut self.attention {
                let l = s.warp.residual(left, lo);
                let h = s.warp.residual(right, hi);
                if let Some(p) = &mut self.pitch {
                    let lower = p.warp.residual(l, lo);
                    let upper = p.warp.residual(h, hi);
                    if let Some(b) = &mut self.beam {
                        let a = b.warp.residual(lower, lo);
                        let z = b.warp.residual(upper, hi);
                        if let Some(s) = &mut self.hybrid {
                            let start = s.warp.residual(a, lo);
                            let end = s.warp.residual(z, hi);
                            if let Some(j) = &mut self.jump {
                                let left = j.warp.residual(start, lo);
                                let right = j.warp.residual(end, hi);
                                if let Some(bank) = &mut self.bands {
                                    let lower = bank.warp.residual(left, lo);
                                    let upper = bank.warp.residual(right, hi);
                                    if let Some(filter) = &mut self.rotate {
                                        let low = filter.warp.residual(lower, lo);
                                        let high = filter.warp.residual(upper, hi);
                                        if let Some(kernel) = &mut self.kernel {
                                            let a = kernel.warp.residual(low, lo);
                                            let b = kernel.warp.residual(high, hi);
                                            if let Some(weighted) = &mut self.weighted {
                                                let start = weighted.warp.residual(a, lo);
                                                let end = weighted.warp.residual(b, hi);
                                                if let Some(trust) = &mut self.trust {
                                                    let left = trust.warp.residual(start, lo);
                                                    let right = trust.warp.residual(end, hi);
                                                    if let Some(next) = &mut self.subtract {
                                                        let low = next.warp.residual(left, lo);
                                                        let high = next.warp.residual(right, hi);
                                                        if let Some(pool) = &mut self.pooled {
                                                            let a = pool.warp.residual(low, lo);
                                                            let b = pool.warp.residual(high, hi);
                                                            coder.advance(a, b)?;
                                                            pool.observe(
                                                                forecast.wrapping_add(
                                                                    (lo as i32 - 32768) as i16,
                                                                ),
                                                                low,
                                                                high,
                                                            );
                                                        } else {
                                                            coder.advance(low, high)?;
                                                        }
                                                        next.observe(
                                                            forecast.wrapping_add(
                                                                (lo as i32 - 32768) as i16,
                                                            ),
                                                            left,
                                                            right,
                                                        );
                                                    } else {
                                                        coder.advance(left, right)?;
                                                    }
                                                    trust.observe(
                                                        forecast.wrapping_add(
                                                            (lo as i32 - 32768) as i16,
                                                        ),
                                                        start,
                                                        end,
                                                    );
                                                } else {
                                                    coder.advance(start, end)?;
                                                }
                                                weighted.observe(
                                                    forecast
                                                        .wrapping_add((lo as i32 - 32768) as i16),
                                                    a,
                                                    b,
                                                );
                                            } else {
                                                coder.advance(a, b)?;
                                            }
                                            kernel.observe(
                                                forecast.wrapping_add((lo as i32 - 32768) as i16),
                                                low,
                                                high,
                                            );
                                        } else {
                                            coder.advance(low, high)?;
                                        }
                                        filter.observe(
                                            forecast.wrapping_add((lo as i32 - 32768) as i16),
                                            lower,
                                            upper,
                                        );
                                    } else {
                                        coder.advance(lower, upper)?;
                                    }
                                    bank.observe(
                                        forecast.wrapping_add((lo as i32 - 32768) as i16),
                                        left,
                                        right,
                                    );
                                } else {
                                    coder.advance(left, right)?;
                                }
                                j.observe(forecast.wrapping_add((lo as i32 - 32768) as i16));
                            } else {
                                coder.advance(start, end)?;
                            }
                            s.observe(forecast.wrapping_add((lo as i32 - 32768) as i16), a, z);
                        } else {
                            coder.advance(a, z)?;
                        }
                        b.observe(
                            forecast.wrapping_add((lo as i32 - 32768) as i16),
                            lower,
                            upper,
                        );
                    } else {
                        coder.advance(lower, upper)?;
                    }
                    p.observe(
                        forecast.wrapping_add((lo as i32 - 32768) as i16),
                        forecast,
                        l,
                        h,
                    );
                } else {
                    coder.advance(l, h)?;
                }
                s.observe(left, right);
            } else {
                coder.advance(left, right)?;
            }
            r.update(a, b, h - l);
        } else {
            coder.advance(l, h)?;
        }
        stack.update(a, b);
        self.learn(&e, lo);
        Some(((lo as i32 - 32768) as i16, bounds))
    }
}
