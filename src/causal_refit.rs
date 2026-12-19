//! Decoder-synchronized robust stereo least squares with two forgetting rates.

use crate::{
    codebook, dense_prediction, mix_repack,
    range::{meeting_histogram, sector_mixer},
    residual_bias, residual_dictionary,
    sample_map::SampleMap,
    stereo,
};

const CAP: usize = 1217;
const LEGACY_PROFILES: usize = 2;
const WIDE_PROFILES: usize = 5;
const DENSE_PROFILES: usize = 8;
const LONG_PROFILES: usize = 10;
const REGIME_PROFILES: usize = 12;
const FRACTIONAL_PROFILES: usize = 14;
const WEIGHTED_PROFILES: usize = 16;
const SHIFT: u32 = 20;
const PACKET: usize = 16_384;
const ENTROPY_WIDTHS: [usize; 3] = [PACKET, 65_536, 262_144];
const ADAPTIVE_WIDTHS: [usize; 7] = [1, 2, 4, 6, 8, 12, 16];
const MAPPED_PACKET: u8 = 250;
const SECTOR_PACKET: u8 = 249;
const LINKED_STEREO: u8 = 3;
const DIFFERENCE_STEREO: u8 = 4;
const TRANSFER_STEREO: u8 = 5;
const WIDE_STEREO: u8 = 6;
const VERY_WIDE_PROFILE: usize = 17;
const MEETING_FORWARD: u8 = 7;
const MEETING_REVERSE: u8 = 8;
const MEETING_SECTIONS: u8 = 9;
const MEETING_TUNED: u8 = 10;
const MEETING_SWITCH: u8 = 11;
const MEETING_MIXTURE: u8 = 12;
const MEETING_DISTRIBUTION: u8 = 13;
const MEETING_PACKED_DISTRIBUTION: u8 = 14;
const MEETING_PRECISE_DISTRIBUTION: u8 = 15;
const MEETING_EXPERTS: u8 = 16;
const MEETING_STRUCTURED: u8 = 17;
const MEETING_FEEDBACK: u8 = 18;
const MEETING_STACK: u8 = 19;
const MEETING_LEVELS: u8 = 20;
const MEETING_MATCHES: u8 = 21;
const MEETING_INTERNAL: u8 = 27;
const MEETING_WEIGHTS: u8 = 28;
const MEETING_ALIGNED: u8 = 29;
const MEETING_ENERGY: u8 = 30;
const MEETING_EXTENDED: u8 = 31;
const MEETING_HIERARCHY: u8 = 32;
const MEETING_PAIRS: u8 = 33;
const MEETING_ZERO_MASS: u8 = 45;
const MEETING_DELAY: u8 = 44;
const MEETING_EXPERT: u8 = 43;
const MEETING_FUSION: u8 = 42;
const MEETING_ONLINE: u8 = 41;
const MEETING_COMPONENTS: u8 = 40;
const MEETING_BURG: u8 = 39;
const MEETING_LATENT: u8 = 38;
const MEETING_POLARITY: u8 = 37;
const MEETING_TREES: u8 = 36;
const MEETING_EXPANDED: u8 = 34;
const MEETING_GATED: u8 = 26;
const MEETING_LATTICE: u8 = 25;
const MEETING_BANK: u8 = 24;
const MEETING_LAGS: u8 = 23;
const MEETING_CALIBRATED: u8 = 22;
#[path = "meeting_metadata.rs"]
mod meeting_metadata;
const SWITCH_WIDTHS: [usize; 3] = [1024, 4096, 16384];
const SWITCH_PROFILES: [usize; 5] = [13, 18, 21, 2, 5];
const MIXTURE_WIDTHS: [usize; 3] = [256, 512, 1024];
const MIXTURE_PROFILES: [usize; 11] = [13, 18, 21, 2, 5, 0, 1, 19, 20, 22, 23];
const MIXTURE_SETTINGS: [(usize, u32, bool); 8] = [
    (5, 3, false),
    (5, 3, true),
    (5, 5, false),
    (5, 5, true),
    (5, 8, false),
    (5, 8, true),
    (11, 4, true),
    (11, 7, true),
];
const MIXTURE_COUNT: usize = MIXTURE_PROFILES.len() + MIXTURE_SETTINGS.len();
const DISTRIBUTION_METADATA_LIMIT: usize = 16_384;
const HISTOGRAM_SELECTOR: u8 = 5;
const BIAS_SELECTOR: u8 = 6;
const MEETING_FIRST_PROFILE: usize = 18;
const MEETING_REGIME_PROFILE: usize = 21;
const TUNED_ORDERS: [usize; 6] = [16, 32, 64, 96, 144, 224];
const TUNED_RETENTION: [(i64, i64, u8); 4] = [
    (64290, 57634, 0),
    (62500, 52000, 1),
    (64900, 62600, 2),
    (61200, 49200, 3),
];
const TRANSFER_RADII: [usize; 3] = [8, 16, 32];
const LINKED_PROFILES: [usize; 2] = [7, 13];
const DIFFERENCE_PROFILES: [usize; 3] = [13, 15, 16];
const TAPS: [usize; 4] = [8, 32, 128, 512];
const GAIN: [i64; 4] = [7864, 5898, 2949, 1835];

#[derive(Clone, Copy)]
struct Profile {
    order: usize,
    radius: isize,
    interval: usize,
    slow_keep: i64,
    fast_keep: i64,
    stride: usize,
    iterations: usize,
    dense_prefix: usize,
    regime_blend: bool,
    precision: u32,
    weighting: u8,
}

const ORDER_192: Profile = Profile {
    order: 192,
    radius: 40,
    interval: 160,
    slow_keep: 60496,
    fast_keep: 47574,
    stride: 4,
    iterations: 24,
    dense_prefix: 0,
    regime_blend: false,
    precision: 0,
    weighting: 0,
};

const ORDER_256: Profile = Profile {
    order: 256,
    radius: 48,
    interval: 224,
    slow_keep: 60593,
    fast_keep: 47884,
    stride: 1,
    iterations: 32,
    dense_prefix: 0,
    regime_blend: false,
    precision: 0,
    weighting: 0,
};

const ORDER_512: Profile = Profile {
    order: 512,
    radius: 64,
    interval: 448,
    slow_keep: 60458,
    fast_keep: 47462,
    stride: 1,
    iterations: 48,
    dense_prefix: 0,
    regime_blend: false,
    precision: 0,
    weighting: 0,
};

const MEETING_16: Profile = Profile {
    order: 16,
    radius: 0,
    interval: 96,
    slow_keep: 64290,
    fast_keep: 57634,
    stride: 1,
    iterations: 8,
    dense_prefix: 0,
    regime_blend: true,
    precision: 8,
    weighting: 0,
};

const PROFILES: [Profile; 24] = [
    Profile {
        order: 64,
        radius: 16,
        interval: 48,
        slow_keep: 62463,
        fast_keep: 54065,
        stride: 2,
        iterations: 0,
        dense_prefix: 0,
        regime_blend: false,
        precision: 0,
        weighting: 0,
    },
    Profile {
        order: 80,
        radius: 20,
        interval: 64,
        slow_keep: 62264,
        fast_keep: 53378,
        stride: 2,
        iterations: 0,
        dense_prefix: 0,
        regime_blend: false,
        precision: 0,
        weighting: 0,
    },
    Profile {
        order: 128,
        radius: 28,
        interval: 96,
        slow_keep: 61275,
        fast_keep: 50070,
        stride: 3,
        iterations: 16,
        dense_prefix: 0,
        regime_blend: false,
        precision: 0,
        weighting: 0,
    },
    Profile {
        order: 160,
        radius: 36,
        interval: 128,
        slow_keep: 60690,
        fast_keep: 48184,
        stride: 4,
        iterations: 24,
        dense_prefix: 0,
        regime_blend: false,
        precision: 0,
        weighting: 0,
    },
    ORDER_192,
    Profile {
        stride: 1,
        ..ORDER_192
    },
    ORDER_256,
    Profile {
        stride: 1,
        dense_prefix: 64,
        ..ORDER_192
    },
    Profile {
        order: 384,
        radius: 56,
        interval: 320,
        slow_keep: 60497,
        fast_keep: 47581,
        stride: 1,
        iterations: 40,
        dense_prefix: 144,
        regime_blend: false,
        precision: 0,
        weighting: 0,
    },
    ORDER_512,
    Profile {
        stride: 1,
        dense_prefix: 64,
        regime_blend: true,
        ..ORDER_192
    },
    Profile {
        regime_blend: true,
        ..ORDER_256
    },
    Profile {
        precision: 8,
        ..ORDER_512
    },
    Profile {
        precision: 8,
        stride: 1,
        dense_prefix: 64,
        regime_blend: true,
        ..ORDER_192
    },
    Profile {
        order: 768,
        radius: 80,
        interval: 640,
        slow_keep: 60691,
        fast_keep: 48198,
        iterations: 60,
        precision: 8,
        weighting: 1,
        ..ORDER_512
    },
    Profile {
        precision: 8,
        stride: 1,
        dense_prefix: 64,
        regime_blend: true,
        weighting: 2,
        ..ORDER_192
    },
    Profile {
        order: 16,
        radius: 64,
        interval: 48,
        slow_keep: 63675,
        fast_keep: 58397,
        stride: 1,
        iterations: 20,
        dense_prefix: 0,
        regime_blend: true,
        precision: 8,
        weighting: 2,
    },
    Profile {
        order: 1024,
        radius: 96,
        interval: 896,
        slow_keep: 60458,
        fast_keep: 47464,
        iterations: 64,
        precision: 8,
        weighting: 1,
        ..ORDER_512
    },
    MEETING_16,
    Profile {
        order: 24,
        interval: 128,
        slow_keep: 64294,
        fast_keep: 56506,
        iterations: 12,
        ..MEETING_16
    },
    Profile {
        order: 40,
        interval: 160,
        slow_keep: 63982,
        fast_keep: 53603,
        iterations: 16,
        weighting: 1,
        ..MEETING_16
    },
    Profile {
        weighting: 3,
        ..MEETING_16
    },
    Profile {
        order: 32,
        weighting: 3,
        interval: 128,
        iterations: 12,
        ..MEETING_16
    },
    Profile {
        order: 48,
        weighting: 4,
        interval: 160,
        iterations: 16,
        ..MEETING_16
    },
];

const WEIGHT_FACTORS: [[i64; 20]; 2] = [
    [
        65536, 70240, 75281, 80684, 86475, 92682, 99334, 106464, 114105, 122295, 131072, 140479,
        150562, 161369, 172951, 185364, 198668, 212927, 228210, 244589,
    ],
    [
        65536, 89525, 122295, 167059, 228210, 311744, 425854, 581734, 794672, 1085554, 1482910,
        2025715, 2767209, 3780118, 5163794, 7053950, 9635980, 13163137, 17981375, 24563282,
    ],
];

fn reliability(scale: i64, weighting: u8) -> i64 {
    if weighting == 0 {
        return (65_536 / scale).clamp(1, 16_384);
    }
    let factors = &WEIGHT_FACTORS[usize::from(weighting - 1)];
    let exponent = (scale.ilog2() as usize).min(factors.len() - 2);
    let unit = 1 << exponent;
    let low = factors[exponent];
    let high = factors[exponent + 1];
    let factor = low + (high - low) * (scale - unit).clamp(0, unit) / unit;
    (factor / scale).clamp(1, 32_768)
}

struct Stats {
    matrix: Vec<i64>,
    response: Vec<i64>,
    weights: Vec<i64>,
}

impl Stats {
    fn new(size: usize) -> Self {
        Self {
            matrix: vec![0; size * size],
            response: vec![0; size],
            weights: vec![0; size],
        }
    }

    fn observe(&mut self, row: &[i32], target: i32, weight: i64) {
        let size = row.len();
        for (i, cells) in self.matrix.chunks_exact_mut(size).enumerate() {
            let lead = i64::from(row[i]) * weight;
            self.response[i] += lead * i64::from(target);
            for (cell, &value) in cells[..=i].iter_mut().zip(row) {
                *cell += lead * i64::from(value);
            }
        }
    }

    fn refit(&mut self, batch: &Self, keep: i64, profile: Profile) {
        let iterations = profile.iterations;
        let update = |current: &mut i64, &new: &i64| {
            *current = ((i128::from(*current) * i128::from(keep)) >> 16) as i64 + new;
        };
        for (current, new) in self.matrix.iter_mut().zip(&batch.matrix) {
            update(current, new);
        }
        for (current, new) in self.response.iter_mut().zip(&batch.response) {
            update(current, new);
        }
        let size = self.response.len();
        let maximum = self
            .matrix
            .iter()
            .map(|x| x.unsigned_abs())
            .max()
            .unwrap_or(0);
        let scale = maximum
            .max(1)
            .ilog2()
            .saturating_sub(if iterations == 0 { 31 } else { 26 });
        let mut matrix: Vec<_> = self.matrix.iter().map(|&x| x >> scale).collect();
        let mut target: Vec<_> = self.response.iter().map(|&x| x >> scale).collect();
        let diagonal: i64 = (0..size).map(|i| matrix[i * size + i]).sum();
        let relative_ridge = diagonal / (size as i64 * 10_000);
        let ridge = if profile.stride == 1 {
            relative_ridge + (219_902_326 >> scale).max(32)
        } else {
            relative_ridge.max(32)
        };
        for i in 0..size {
            matrix[i * size + i] += ridge;
        }
        if iterations != 0 {
            for i in 0..size {
                for j in 0..i {
                    matrix[j * size + i] = matrix[i * size + j];
                }
            }
            self.iterative_refit(&matrix, &target, iterations, profile.stride == 1);
            return;
        }
        let mut column = [0; CAP];
        for pivot in 0..size {
            let divisor = matrix[pivot * size + pivot].max(ridge);
            for i in pivot + 1..size {
                column[i] = matrix[i * size + pivot];
            }
            for (i, cells) in matrix.chunks_exact_mut(size).enumerate().skip(pivot + 1) {
                let factor = ((column[i] << 20) / divisor).clamp(-(32 << 20), 32 << 20);
                for (cell, &value) in cells[pivot + 1..=i].iter_mut().zip(&column[pivot + 1..]) {
                    *cell = (*cell - ((value * factor) >> 20)).clamp(-(1 << 36), 1 << 36);
                }
                target[i] =
                    (target[i] - ((target[pivot] * factor) >> 20)).clamp(-(1 << 36), 1 << 36);
            }
        }
        for i in (0..size).rev() {
            let predicted: i128 = (i + 1..size)
                .map(|j| i128::from(matrix[j * size + i]) * i128::from(self.weights[j]))
                .sum();
            let coefficient = ((i128::from(target[i]) << SHIFT) - predicted)
                / i128::from(matrix[i * size + i].max(ridge));
            self.weights[i] = coefficient.clamp(-(8 << SHIFT), 8 << SHIFT) as i64;
        }
    }

    fn iterative_refit(&mut self, matrix: &[i64], target: &[i64], iterations: usize, full: bool) {
        const EXTRA: u32 = 10;
        const BOUND: i64 = 32 << SHIFT;
        let step = if full { 24 } else { 18 };
        let ratio_bound = if full { 128 } else { 32 };
        let size = target.len();
        let multiply = |input: &[i64], output: &mut [i64]| {
            for (row, value) in matrix.chunks_exact(size).zip(output) {
                let dot: i64 = row.iter().zip(input).map(|(&a, &b)| a * b).sum();
                *value = dot >> (SHIFT - EXTRA);
            }
        };
        let energy = |a: &[i64], b: &[i64]| -> i128 {
            a.iter()
                .zip(b)
                .map(|(&x, &y)| i128::from(x) * i128::from(y))
                .sum()
        };
        let ratio = |a: i128, b: i128| ((a << step) / b).min(ratio_bound << step) as i64;
        let mut product = [0; CAP];
        let mut residual = [0; CAP];
        let mut direction = [0; CAP];
        let mut scaled = [0; CAP];
        let precondition = |residual: &[i64], scaled: &mut [i64]| {
            for (i, (&error, value)) in residual.iter().zip(scaled).enumerate() {
                *value = ((i128::from(error) << (SHIFT - EXTRA)) / i128::from(matrix[i * size + i]))
                    .clamp(-i128::from(BOUND), i128::from(BOUND)) as i64;
            }
        };
        let (product, residual, direction, scaled) = (
            &mut product[..size],
            &mut residual[..size],
            &mut direction[..size],
            &mut scaled[..size],
        );
        multiply(&self.weights, product);
        for ((value, &desired), &prediction) in residual.iter_mut().zip(target).zip(&*product) {
            *value = desired
                .saturating_mul(1 << EXTRA)
                .saturating_sub(prediction);
        }
        precondition(residual, direction);
        let mut rho = energy(residual, direction);
        for _ in 0..iterations {
            multiply(direction, product);
            let denominator = energy(direction, product);
            if rho <= 0 || denominator <= 0 {
                break;
            }
            let alpha = ratio(rho, denominator);
            for (((weight, error), &p), &q) in self
                .weights
                .iter_mut()
                .zip(&mut *residual)
                .zip(&*direction)
                .zip(&*product)
            {
                *weight = (*weight + ((alpha * p) >> step)).clamp(-BOUND, BOUND);
                let change = ((i128::from(alpha) * i128::from(q)) >> step) as i64;
                *error = error.saturating_sub(change);
            }
            precondition(residual, scaled);
            let next = energy(residual, scaled);
            let beta = ratio(next, rho);
            for (value, &z) in direction.iter_mut().zip(&*scaled) {
                *value = (z + ((beta * *value) >> step)).clamp(-BOUND, BOUND);
            }
            rho = next;
        }
        for weight in &mut self.weights {
            *weight = (*weight).clamp(-(8 << SHIFT), 8 << SHIFT);
        }
    }

    fn estimate(&self, row: &[i32], previous: i32, precision: u32) -> i32 {
        let dot: i64 = self
            .weights
            .iter()
            .zip(row)
            .map(|(&a, &b)| a * i64::from(b))
            .sum();
        let shift = SHIFT - precision;
        ((i64::from(previous) << precision) + ((dot + (1 << (shift - 1))) >> shift))
            .clamp(-(262_144 << precision), 262_144 << precision) as i32
    }
}

struct Stage {
    history: [i32; 1024],
    weights: Vec<i64>,
    power: i64,
    position: usize,
    mix: i64,
    precision: u32,
}

impl Stage {
    fn new(taps: usize, precision: u32) -> Self {
        Self {
            history: [0; 1024],
            weights: vec![0; taps],
            power: 256 << (2 * precision),
            position: 0,
            mix: 1024,
            precision,
        }
    }

    fn predict(&self) -> i32 {
        let sum: i64 = self
            .weights
            .iter()
            .zip(&self.history[self.position..])
            .map(|(&a, &b)| a * i64::from(b))
            .sum();
        let limit = 131_072 << self.precision;
        ((sum + (1 << 23)) >> 24).clamp(-limit, limit) as i32
    }

    fn observe(&mut self, input: i32, predicted: i32, gain: i64, error: i32, scale: i64) {
        let limit = 131_072 << self.precision;
        let input = input.clamp(-limit, limit);
        let shift = 2 * self.precision;
        let step =
            ((gain * i64::from(input - predicted)) << (8 + shift)) / self.power.max(256 << shift);
        for (weight, &old) in self.weights.iter_mut().zip(&self.history[self.position..]) {
            *weight = (*weight + ((step * i64::from(old)) >> shift)).clamp(-(8 << 24), 8 << 24);
        }
        let taps = self.weights.len();
        self.position = self.position.wrapping_sub(1) & (taps - 1);
        self.power += i64::from(input).pow(2) - i64::from(self.history[self.position]).pow(2);
        self.history[self.position] = input;
        self.history[self.position + taps] = input;
        let predicted = i64::from(predicted);
        self.mix = (self.mix
            + 12 * i64::from(error) * predicted
                / (scale * scale + predicted * predicted).max(64 << shift))
        .clamp(0, 2048);
    }
}

struct Predictor {
    profile: Profile,
    anchor_delay: Option<usize>,
    slow: Stats,
    fast: Stats,
    batch: Stats,
    scale: i64,
    slow_scale: i64,
    mixture_weights: [[i64; 3]; 8],
    fast_error: i64,
    slow_error: i64,
    stages: [Stage; 4],
    activity_models: Option<Box<[ActivityFit; 4]>>,
}

struct Prediction {
    slow: i32,
    fast: i32,
    base: i32,
    blended_base: i32,
    class: Option<(usize, usize)>,
    activity: usize,
    activity_prediction: Option<i32>,
    corrections: [i32; TAPS.len()],
    sum: i32,
    sample: i16,
}

struct ActivityFit {
    history: Stats,
    batch: Stats,
    samples: usize,
    available: bool,
    baseline_error: i64,
    activity_error: i64,
}

impl ActivityFit {
    fn new(size: usize) -> Self {
        Self {
            history: Stats::new(size),
            batch: Stats::new(size),
            samples: 0,
            available: false,
            baseline_error: 48 * 256,
            activity_error: 48 * 256,
        }
    }

    fn observe(&mut self, row: &[i32], target: i32, weight: i64, profile: Profile) {
        self.batch.observe(row, target, weight);
        self.samples += 1;
        if self.samples == profile.interval {
            self.history.refit(&self.batch, 64_800, profile);
            self.batch.matrix.fill(0);
            self.batch.response.fill(0);
            self.samples = 0;
            self.available = true;
        }
    }
}

impl Predictor {
    fn new(profile: Profile, anchored: bool) -> Self {
        let size = profile.order
            + if anchored {
                2 * profile.radius as usize + 1
            } else {
                0
            };
        Self {
            profile,
            anchor_delay: None,
            slow: Stats::new(size),
            fast: Stats::new(size),
            batch: Stats::new(size),
            scale: 48 * 256,
            slow_scale: 48 * 256,
            mixture_weights: [[1 << 15; 3]; 8],
            fast_error: 48 * 256,
            slow_error: 48 * 256,
            stages: TAPS.map(|taps| Stage::new(taps, profile.precision)),
            activity_models: (profile.weighting >= 3)
                .then(|| Box::new(std::array::from_fn(|_| ActivityFit::new(size)))),
        }
    }

    fn linked(profile: Profile, delay: usize) -> Self {
        let mut predictor = Self::new(profile, true);
        predictor.anchor_delay = Some(delay);
        predictor
    }

    fn step(
        &mut self,
        signal: &[i16],
        anchor: &[i16],
        at: usize,
        actual: impl FnOnce(i16) -> Option<i16>,
    ) -> Option<(i16, i16)> {
        let mut features = [0; CAP];
        let prediction = self.forecast(signal, anchor, at, &mut features);
        let got = actual(prediction.sample)?;
        self.observe(&features, at, &prediction, got);
        Some((prediction.sample, got))
    }

    fn forecast(
        &self,
        signal: &[i16],
        anchor: &[i16],
        at: usize,
        features: &mut [i32; CAP],
    ) -> Prediction {
        let p = self.profile;
        if let Some(delay) = self.anchor_delay {
            dense_prediction::waveform_features(signal, &[], at, p.order, 0, features);
            let side = |lag| {
                at.checked_sub(lag)
                    .and_then(|index| anchor.get(index))
                    .map_or(0, |&value| i32::from(value))
            };
            let mut recent = side(delay);
            features[p.order] = recent - features[0];
            for lag in 1..=2 * p.radius as usize {
                let older = side(delay + lag);
                features[p.order + lag] = recent - older;
                recent = older;
            }
        } else {
            dense_prediction::waveform_features(signal, anchor, at, p.order, p.radius, features);
        }
        if p.dense_prefix != 0 {
            let mut offset = p.dense_prefix;
            let sample = |lag| at.checked_sub(lag).map_or(0, |i| i32::from(signal[i]));
            let mut recent = sample(offset);
            for (term, feature) in features[..p.order]
                .iter_mut()
                .enumerate()
                .skip(p.dense_prefix)
            {
                let width = 1 << (term / p.dense_prefix).min(4);
                offset += width;
                let older = sample(offset);
                *feature = (recent - older) / width as i32;
                recent = older;
            }
        }
        let row = &features[..self.slow.weights.len()];
        let prior = row[0];
        let precision = p.precision;
        let slow = self.slow.estimate(row, prior, precision);
        let fast = self.fast.estimate(row, prior, precision);
        let base = (i64::from(slow) * (self.fast_error + 256)
            + i64::from(fast) * (self.slow_error + 256))
            / (self.slow_error + self.fast_error + 512);
        let class = p.regime_blend.then(|| {
            let level = ((self.scale >> 8).max(1).ilog2() / 2).min(7) as usize;
            let trend = if 2 * self.scale < self.slow_scale {
                0
            } else if self.scale > 2 * self.slow_scale {
                2
            } else {
                1
            };
            (level, trend)
        });
        let difference = i64::from(fast - slow);
        let base = class
            .map_or(base, |(level, trend)| {
                let adaptive =
                    i64::from(slow) + ((self.mixture_weights[level][trend] * difference) >> 16);
                (base + 7 * adaptive) / 8
            })
            .clamp(-(32768 << precision), 32767 << precision) as i32;
        let activity = (((self.scale >> 8).max(1).ilog2() / 2) as usize).min(3);
        let model = self
            .activity_models
            .as_ref()
            .map(|models| &models[activity]);
        let activity_prediction = model.and_then(|model| {
            model
                .available
                .then(|| model.history.estimate(row, prior, precision))
        });
        let blended_base = if let (Some(model), Some(prediction)) = (model, activity_prediction) {
            let weight = (768 * (model.baseline_error + 256)
                / (model.baseline_error + model.activity_error + 512))
                .min(640);
            let adjustment = (weight * i64::from(prediction - base)) >> 10;
            (i64::from(base) + adjustment).clamp(-(32768i64 << precision), 32767i64 << precision)
                as i32
        } else {
            base
        };
        let mut sum = blended_base;
        let corrections = self.stages.each_ref().map(Stage::predict);
        for (stage, &prediction) in self.stages.iter().zip(&corrections) {
            sum += ((i64::from(prediction) * stage.mix + 512) >> 10) as i32;
        }
        let sample = ((sum + ((1 << precision) >> 1)) >> precision).clamp(-32768, 32767) as i16;
        Prediction {
            slow,
            fast,
            base,
            blended_base,
            class,
            activity,
            activity_prediction,
            corrections,
            sum,
            sample,
        }
    }

    fn observe(&mut self, features: &[i32; CAP], at: usize, prediction: &Prediction, got: i16) {
        let &Prediction {
            slow,
            fast,
            base,
            blended_base,
            class,
            activity,
            activity_prediction,
            corrections,
            sum,
            ..
        } = prediction;
        let p = self.profile;
        let row = &features[..self.slow.weights.len()];
        let prior = row[0];
        let precision = p.precision;
        let to_q8 = 8 - precision;
        let difference = i64::from(fast - slow);
        let value = i32::from(got) << precision;
        self.slow_error += ((i64::from((value - slow).abs()) << to_q8) - self.slow_error) >> 7;
        self.fast_error += ((i64::from((value - fast).abs()) << to_q8) - self.fast_error) >> 7;
        let mut raw = value - blended_base;
        let scale = (self.scale >> to_q8).max(1 << precision);
        if let Some((level, trend)) = class {
            let update = 2884 * i64::from(raw) * difference
                / (scale * scale + difference * difference).max(64 << (2 * precision));
            let weight = &mut self.mixture_weights[level][trend];
            *weight = (*weight + update).clamp(0, 1 << 16);
            self.slow_scale += ((i64::from(raw.abs()) << to_q8) - self.slow_scale) / 256;
        }
        for ((stage, correction), gain) in self.stages.iter_mut().zip(corrections).zip(GAIN) {
            stage.observe(raw, correction, gain, value - sum, scale);
            raw -= ((i64::from(correction) * stage.mix + 512) >> 10) as i32;
        }
        self.scale += ((i64::from((value - blended_base).abs()) << to_q8) - self.scale) >> 3;
        if at.is_multiple_of(p.stride) {
            let reliability = reliability((self.scale >> 8) + 3, p.weighting % 3);
            let target = i32::from(got) - prior;
            self.batch.observe(row, target, reliability);
            if let Some(model) = self
                .activity_models
                .as_mut()
                .map(|models| &mut models[activity])
            {
                if let Some(prediction) = activity_prediction {
                    model.baseline_error +=
                        (i64::from((value - base).abs()) - model.baseline_error) >> 7;
                    model.activity_error +=
                        (i64::from((value - prediction).abs()) - model.activity_error) >> 7;
                }
                model.observe(row, target, reliability, p);
            }
        }
        if (at + 1).is_multiple_of(p.interval) {
            self.slow.refit(&self.batch, p.slow_keep, p);
            self.fast.refit(&self.batch, p.fast_keep, p);
            self.batch.matrix.fill(0);
            self.batch.response.fill(0);
        }
    }
}

fn fold(value: i32) -> u64 {
    ((value << 1) ^ (value >> 31)) as u64
}

fn prepare_map(samples: &[i16], header: &mut Vec<u8>) -> Option<SampleMap> {
    let first = *samples.iter().min()?;
    let last = *samples.iter().max()?;
    if first >= last {
        return None;
    }
    let mut packed = Vec::new();
    let map = SampleMap::prepare(samples, first, last, &mut packed)?;
    header.push(MAPPED_PACKET);
    header.extend_from_slice(&first.to_le_bytes());
    header.extend_from_slice(&last.to_le_bytes());
    header.extend(packed);
    Some(map)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PacketMode {
    Standard,
    Mapped,
    Sector,
}

fn waveform_hint(own: &[i16], anchor: &[i16], at: usize, forecast: i16) -> [i32; 3] {
    let sample = |lag| at.checked_sub(lag).map_or(0, |index| i32::from(own[index]));
    let forecast = i32::from(forecast);
    let trend = 2 * sample(1) - sample(2) - forecast;
    let side = anchor
        .get(at)
        .map_or(0, |&value| i32::from(value) - forecast);
    let phase = anchor
        .get(at)
        .map_or(0, |&value| (i32::from(value) & 7) << 5);
    [trend, side, (forecast & 31) | phase]
}

fn sector_packet(
    values: &[u64],
    hints: &[[i32; 3]],
    limit: usize,
    settings: &[u8],
) -> Option<Vec<u8>> {
    let mut best = codebook::pack_residuals(values, limit)?;
    for &setting in settings {
        let mut candidate = vec![SECTOR_PACKET];
        sector_mixer::encode_guided(values, setting, hints, &mut candidate)?;
        if candidate.len() < best.len() {
            best = candidate;
        }
    }
    Some(best)
}

fn encode_lane(
    pcm: &[i16],
    anchor: &[i16],
    profile: Profile,
    limit: usize,
    mode: PacketMode,
) -> Option<Vec<u8>> {
    let mut predictor = Predictor::new(profile, !anchor.is_empty());
    let mut output = Vec::new();
    let mut symbols = Vec::new();
    let mut mapped_symbols = Vec::new();
    let mut map_header = Vec::new();
    let mut hints = Vec::new();
    for (i, packet) in pcm.chunks(PACKET).enumerate() {
        symbols.clear();
        mapped_symbols.clear();
        map_header.clear();
        hints.clear();
        let map = if mode == PacketMode::Mapped {
            prepare_map(packet, &mut map_header)
        } else {
            None
        };
        for (j, &actual) in packet.iter().enumerate() {
            let at = i * PACKET + j;
            let (predicted, _) = predictor.step(pcm, anchor, at, |_| Some(actual))?;
            symbols.push(fold(i32::from(actual.wrapping_sub(predicted))));
            if mode == PacketMode::Sector {
                hints.push(waveform_hint(pcm, anchor, at, predicted));
            }
            if let Some(map) = &map {
                let prediction = map.clamp_prediction(i64::from(predicted));
                mapped_symbols.push(fold(map.mapped_difference(actual, prediction, 2)));
            }
        }
        let remaining = limit.checked_sub(output.len() + 4)?;
        let mut encoded = if mode == PacketMode::Sector {
            sector_packet(&symbols, &hints, remaining, &[0, 1, 6])?
        } else {
            codebook::pack_residuals(&symbols, remaining)?
        };
        if map.is_some()
            && let Some(ceiling) = remaining.min(encoded.len()).checked_sub(map_header.len())
            && ceiling > 0
            && let Some(packed) = codebook::pack_residuals(&mapped_symbols, ceiling)
            && packed.len() < ceiling
        {
            encoded.clear();
            encoded.extend_from_slice(&map_header);
            encoded.extend(packed);
        }
        if encoded.len() >= remaining {
            return None;
        }
        output.extend_from_slice(&(encoded.len() as u32).to_le_bytes());
        output.extend(encoded);
    }
    Some(output)
}

fn decode_lane(
    mut input: &[u8],
    anchor: &[i16],
    frames: usize,
    profile: Profile,
    version: u8,
) -> Option<Vec<i16>> {
    let mut bias = None;
    let raw_residuals =
        if let Some(data) = input.strip_prefix(&[0, 0, 0, 0, residual_dictionary::SELECTOR]) {
            if version < 54 {
                return None;
            }
            Some(residual_dictionary::decode(data, frames, version)?)
        } else if let Some(data) = input.strip_prefix(&[0, 0, 0, 0, HISTOGRAM_SELECTOR]) {
            if version < 61 || !anchor.is_empty() {
                return None;
            }
            Some(meeting_histogram::decode(data, frames)?)
        } else if let Some(data) = input.strip_prefix(&[0, 0, 0, 0, BIAS_SELECTOR]) {
            if version < 63 || !anchor.is_empty() {
                return None;
            }
            let (&[mode, backend], mut input) = data.split_first_chunk::<2>()?;
            bias = Some(residual_bias::Bias::new(residual_bias::Mode::from_id(
                mode,
            )?));
            let residuals = match backend {
                0 => {
                    let mut result = Vec::with_capacity(frames);
                    let mut symbols = Vec::new();
                    for start in (0..frames).step_by(PACKET) {
                        let (packet, rest) = mix_repack::split(input)?;
                        input = rest;
                        mix_repack::decode_mixer(
                            packet,
                            PACKET.min(frames - start),
                            1,
                            36,
                            &mut symbols,
                        )?;
                        for &code in &symbols {
                            result.push(u16::try_from(code).ok()?);
                        }
                    }
                    if !input.is_empty() {
                        return None;
                    }
                    result
                }
                1 => meeting_histogram::decode(input, frames)?,
                _ => return None,
            };
            Some(residuals)
        } else {
            None
        };
    if let Some(residuals) = raw_residuals {
        let mut samples = Vec::with_capacity(frames);
        let mut predictor = Predictor::new(profile, !anchor.is_empty());
        for code in residuals {
            let error = (code >> 1) as i16 ^ -((code & 1) as i16);
            let (_, sample) = predictor.step(&samples, anchor, samples.len(), |p| {
                let error = bias
                    .as_mut()
                    .map_or(error, |model| model.step(p, error, true));
                Some(p.wrapping_add(error))
            })?;
            samples.push(sample);
        }
        return Some(samples);
    }
    let selector = if input.starts_with(&[0; 4]) {
        if version < 51 {
            return None;
        }
        let (&selector, rest) = input[4..].split_first()?;
        input = rest;
        usize::from(selector)
    } else {
        0
    };
    if selector > 3 || (selector == 3 && version < 53) {
        return None;
    }
    let mut samples = Vec::with_capacity(frames);
    let mut predictor = Predictor::new(profile, !anchor.is_empty());
    let mut symbols = Vec::new();
    let mut start = 0;
    while start < frames {
        let width = if selector == 3 {
            let (&width, rest) = input.split_first()?;
            input = rest;
            ADAPTIVE_WIDTHS.get(usize::from(width))? * PACKET
        } else {
            ENTROPY_WIDTHS[selector]
        };
        let (mut packet, rest) = mix_repack::split(input)?;
        input = rest;
        let count = width.min(frames - start);
        start += count;
        if let Some((&SECTOR_PACKET, suffix)) = packet.split_first() {
            if version < 48
                || suffix.first().is_some_and(|&setting| {
                    (version < 62 && setting >= 12)
                        || (version < 57 && setting >= 9)
                        || (version < 51 && setting >= 7)
                })
            {
                return None;
            }
            let mut stream = sector_mixer::StreamDecoder::new(suffix, count)?;
            for _ in 0..count {
                let at = samples.len();
                let (_, sample) = predictor.step(&samples, anchor, at, |p| {
                    let value = stream.next(waveform_hint(&samples, anchor, at, p))?;
                    if value > u64::from(u16::MAX) {
                        return None;
                    }
                    let residual = (value >> 1) as i16 ^ -((value & 1) as i16);
                    Some(p.wrapping_add(residual))
                })?;
                samples.push(sample);
            }
            if !stream.finished() {
                return None;
            }
            continue;
        }
        let map = if packet.first() == Some(&MAPPED_PACKET) {
            if version < 45 {
                return None;
            }
            let (&[_, a, b, c, d], rest) = packet.split_first_chunk::<5>()?;
            let first = i16::from_le_bytes([a, b]);
            let last = i16::from_le_bytes([c, d]);
            if first >= last {
                return None;
            }
            packet = rest;
            Some(SampleMap::read(&mut packet, first, last)?)
        } else {
            None
        };
        mix_repack::decode_mixer(packet, count, 1, 40, &mut symbols)?;
        for &code in &symbols {
            let limit = if map.is_some() { 131_070 } else { 65_535 };
            if code > limit {
                return None;
            }
            let error = (code >> 1) as i32 ^ -((code & 1) as i32);
            let (_, value) = predictor.step(&samples, anchor, samples.len(), |predicted| {
                if let Some(map) = &map {
                    map.restore_mapped(map.clamp_prediction(i64::from(predicted)), error, 2)
                } else {
                    Some(predicted.wrapping_add(error as i16))
                }
            })?;
            samples.push(value);
        }
    }
    input.is_empty().then_some(samples)
}

pub(crate) fn recode_meeting_histogram(input: &[u8], pcm: &[u8]) -> Option<Vec<u8>> {
    let (&[layout, id], lane) = input.split_first_chunk::<2>()?;
    let (profile, reverse) = match layout {
        MEETING_TUNED => (tuned_profile(usize::from(id & 127))?, id & 128 != 0),
        0 | MEETING_FORWARD | MEETING_REVERSE => {
            (*PROFILES.get(usize::from(id))?, layout == MEETING_REVERSE)
        }
        _ => return None,
    };
    let mut samples: Vec<_> = pcm
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(i16::from_le_bytes)
        .collect();
    if reverse {
        samples.reverse();
    }
    let (symbols, _) = collect_residuals(&samples, &[], profile, false)?;
    let payload = [3, 5]
        .into_iter()
        .filter_map(|shift| meeting_histogram::encode(&symbols, shift))
        .min_by_key(Vec::len)?;
    if payload.len() + 5 >= lane.len() {
        return None;
    }
    let mut record = vec![layout, id, 0, 0, 0, 0, HISTOGRAM_SELECTOR];
    record.extend(payload);
    Some(record)
}

pub(crate) fn recode_meeting_bias(input: &[u8], pcm: &[u8]) -> Option<Vec<u8>> {
    let (&[layout, id], lane) = input.split_first_chunk::<2>()?;
    let (profile, reverse) = match layout {
        MEETING_TUNED => (tuned_profile(usize::from(id & 127))?, id & 128 != 0),
        0 | MEETING_FORWARD | MEETING_REVERSE => {
            (*PROFILES.get(usize::from(id))?, layout == MEETING_REVERSE)
        }
        _ => return None,
    };
    let mut samples: Vec<_> = pcm
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(i16::from_le_bytes)
        .collect();
    if reverse {
        samples.reverse();
    }
    let (symbols, _) = collect_residuals(&samples, &[], profile, false)?;
    let mut best = Vec::new();
    let mut limit = lane.len().checked_sub(7)?;
    for mode in 0..3 {
        let mut bias = residual_bias::Bias::new(residual_bias::Mode::from_id(mode)?);
        let values: Vec<_> = samples
            .iter()
            .zip(&symbols)
            .map(|(&sample, &code)| {
                let error = (code >> 1) as i16 ^ -((code & 1) as i16);
                let forecast = sample.wrapping_sub(error);
                fold(i32::from(bias.step(forecast, error, false)))
            })
            .collect();
        let mut packets = Vec::new();
        for chunk in values.chunks(PACKET) {
            let packed = codebook::pack_residuals(chunk, limit)?;
            packets.extend_from_slice(&(packed.len() as u32).to_le_bytes());
            packets.extend(packed);
            if packets.len() >= limit {
                break;
            }
        }
        let mut backend = 0;
        for shift in [3, 5] {
            if let Some(data) = meeting_histogram::encode(&values, shift)
                && data.len() < limit.min(packets.len())
            {
                packets = data;
                backend = 1;
            }
        }
        if packets.len() < limit {
            limit = packets.len();
            best = vec![layout, id, 0, 0, 0, 0, BIAS_SELECTOR, mode, backend];
            best.extend(packets);
        }
    }
    (!best.is_empty()).then_some(best)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum EntropySearch {
    FixedWidths,
    AdaptiveWidths,
    Dictionary,
    DictionaryTune,
    AllLaneTune,
}

fn collect_residuals(
    pcm: &[i16],
    anchor: &[i16],
    profile: Profile,
    with_hints: bool,
) -> Option<(Vec<u64>, Vec<[i32; 3]>)> {
    let mut predictor = Predictor::new(profile, !anchor.is_empty());
    let mut residuals = Vec::with_capacity(pcm.len());
    let mut hints = if with_hints {
        Vec::with_capacity(pcm.len())
    } else {
        Vec::new()
    };
    for (at, &sample) in pcm.iter().enumerate() {
        let (predicted, _) = predictor.step(pcm, anchor, at, |_| Some(sample))?;
        residuals.push(fold(i32::from(sample.wrapping_sub(predicted))));
        if with_hints {
            hints.push(waveform_hint(pcm, anchor, at, predicted));
        }
    }
    Some((residuals, hints))
}

fn extended_entropy_lane(
    pcm: &[i16],
    anchor: &[i16],
    profile: Profile,
    original: &[u8],
    search: EntropySearch,
) -> Option<Vec<u8>> {
    if search == EntropySearch::DictionaryTune
        && !original.starts_with(&[0, 0, 0, 0, residual_dictionary::SELECTOR])
    {
        return Some(original.to_vec());
    }
    let with_hints = matches!(
        search,
        EntropySearch::FixedWidths | EntropySearch::AdaptiveWidths
    );
    let (residuals, hints) = collect_residuals(pcm, anchor, profile, with_hints)?;
    if search == EntropySearch::Dictionary {
        return Some(
            residual_dictionary::encode(&residuals, original.len())
                .unwrap_or_else(|| original.to_vec()),
        );
    }
    if search == EntropySearch::DictionaryTune {
        return Some(
            residual_dictionary::encode_tuned(&residuals, original.len())
                .unwrap_or_else(|| original.to_vec()),
        );
    }
    if search == EntropySearch::AllLaneTune {
        let tuned = residual_dictionary::encode_tuned(&residuals, original.len());
        let budget = tuned.as_ref().map_or(original.len(), Vec::len);
        return Some(
            residual_dictionary::encode_with_contexts(&residuals, budget)
                .or(tuned)
                .unwrap_or_else(|| original.to_vec()),
        );
    }
    if search == EntropySearch::AdaptiveWidths {
        return Some(
            choose_entropy_widths(&residuals, &hints, original.len())
                .unwrap_or_else(|| original.to_vec()),
        );
    }
    Some(
        fixed_entropy_packets(&residuals, &hints, original.len(), &[0, 1, 6, 8])
            .unwrap_or_else(|| original.to_vec()),
    )
}

fn fixed_entropy_packets(
    residuals: &[u64],
    hints: &[[i32; 3]],
    mut limit: usize,
    settings: &[u8],
) -> Option<Vec<u8>> {
    let mut best = Vec::new();
    'candidate: for (selector, width) in ENTROPY_WIDTHS.into_iter().enumerate() {
        if selector > 1 && residuals.len() <= ENTROPY_WIDTHS[selector - 1] {
            continue;
        }
        let mut lane = if selector == 0 {
            Vec::new()
        } else {
            vec![0, 0, 0, 0, selector as u8]
        };
        for (values, guide) in residuals.chunks(width).zip(hints.chunks(width)) {
            let Some(budget) = limit.checked_sub(lane.len() + 4) else {
                continue 'candidate;
            };
            let packet = sector_packet(values, guide, budget, settings)?;
            if packet.len() >= budget {
                continue 'candidate;
            }
            lane.extend_from_slice(&(packet.len() as u32).to_le_bytes());
            lane.extend(packet);
        }
        if lane.len() < limit {
            limit = lane.len();
            best = lane;
        }
    }
    (!best.is_empty()).then_some(best)
}

pub(crate) fn recode_meeting_entropy(input: &[u8], pcm: &[u8], settings: &[u8]) -> Option<Vec<u8>> {
    let (&[layout, id], lane) = input.split_first_chunk::<2>()?;
    let (profile, reverse) = match layout {
        MEETING_TUNED => (tuned_profile(usize::from(id & 127))?, id & 128 != 0),
        0 | MEETING_FORWARD | MEETING_REVERSE => {
            (*PROFILES.get(usize::from(id))?, layout == MEETING_REVERSE)
        }
        _ => return None,
    };
    let mut samples: Vec<_> = pcm
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(i16::from_le_bytes)
        .collect();
    if reverse {
        samples.reverse();
    }
    let (symbols, hints) = collect_residuals(&samples, &[], profile, true)?;
    let candidate = fixed_entropy_packets(&symbols, &hints, lane.len(), settings)?;
    Some([&input[..2], &candidate].concat())
}

struct PacketChoice {
    suffix_bytes: usize,
    next: usize,
    selector: u8,
    packet: Vec<u8>,
}

fn choose_entropy_widths(values: &[u64], hints: &[[i32; 3]], limit: usize) -> Option<Vec<u8>> {
    let count = values.len().div_ceil(PACKET);
    let mut plans: Vec<Option<PacketChoice>> = (0..count).map(|_| None).collect();
    let limit = limit.checked_sub(5)?;
    for start in (0..count).rev() {
        let mut end_before = start;
        let mut best = limit;
        for (selector, blocks) in ADAPTIVE_WIDTHS.into_iter().enumerate() {
            let end = (start + blocks).min(count);
            if end == end_before {
                break;
            }
            end_before = end;
            let suffix = if end == count {
                0
            } else if let Some(suffix) = &plans[end] {
                suffix.suffix_bytes
            } else {
                continue;
            };
            let Some(budget) = best.checked_sub(suffix + 5) else {
                continue;
            };
            let symbols = start * PACKET..(end * PACKET).min(values.len());
            let packet = sector_packet(
                &values[symbols.clone()],
                &hints[symbols],
                budget,
                &[0, 1, 6, 7, 8],
            )?;
            if packet.len() < budget {
                best = packet.len() + suffix + 5;
                plans[start] = Some(PacketChoice {
                    suffix_bytes: best,
                    next: end,
                    selector: selector as u8,
                    packet,
                });
            }
        }
    }
    let mut lane = vec![0, 0, 0, 0, 3];
    let mut start = 0;
    while start < count {
        let choice = plans[start].take()?;
        lane.push(choice.selector);
        lane.extend_from_slice(&(choice.packet.len() as u32).to_le_bytes());
        lane.extend(choice.packet);
        start = choice.next;
    }
    Some(lane)
}

pub(crate) fn repack_extended(input: &[u8], pcm: &[u8], search: EntropySearch) -> Option<Vec<u8>> {
    let (&[layout, id], mut data) = input.split_first_chunk::<2>()?;
    if layout == LINKED_STEREO
        || layout > WIDE_STEREO
        || (layout == WIDE_STEREO && search != EntropySearch::AllLaneTune)
    {
        return None;
    }
    let primary = *PROFILES.get(usize::from(id))?;
    let mut output = vec![layout, id];
    if layout == 0 {
        let samples: Vec<_> = pcm
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(i16::from_le_bytes)
            .collect();
        output.extend(extended_entropy_lane(&samples, &[], primary, data, search)?);
    } else {
        let secondary = if layout >= DIFFERENCE_STEREO {
            let (&side_id, rest) = data.split_first()?;
            data = rest;
            output.push(side_id);
            *PROFILES.get(usize::from(side_id))?
        } else {
            primary
        };
        let transfer = if layout == TRANSFER_STEREO {
            let before = data;
            let parameters = read_transfer(&mut data)?;
            output.extend_from_slice(&before[..before.len() - data.len()]);
            Some(parameters)
        } else {
            None
        };
        let (first, second) = mix_repack::split(data)?;
        let (a, mut b): (Vec<_>, Vec<_>) = pcm
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&[a, b, c, d]| {
                let left = i16::from_le_bytes([a, b]);
                let right = i16::from_le_bytes([c, d]);
                match layout {
                    2 => stereo::split(left, right, 3),
                    DIFFERENCE_STEREO | TRANSFER_STEREO => (left, right.wrapping_sub(left)),
                    _ => (left, right),
                }
            })
            .unzip();
        if let Some((radius, weights)) = transfer {
            let mut row = [0; 66];
            for (at, value) in b.iter_mut().enumerate() {
                transfer_features(&a, at, radius, &mut row[..weights.len()]);
                *value = value.wrapping_sub(transfer_value(&row[..weights.len()], &weights));
            }
        }
        let anchor = extended_entropy_lane(&a, &[], primary, first, search)?;
        let side = extended_entropy_lane(&b, &a, secondary, second, search)?;
        mix_repack::pair(&mut output, &anchor, &side);
    }
    (output.len() < input.len()).then_some(output)
}

pub(crate) fn encode(pcm: &[u8], channels: usize, mut limit: usize, source: u8) -> Option<Vec<u8>> {
    if pcm.len() < 32 * 1024 || !pcm.len().is_multiple_of(channels * 2) {
        return None;
    }
    if source == 46 {
        return (channels == 2).then(|| encode_linked(pcm, limit))?;
    }
    let mut best = Vec::new();
    let profiles = match source {
        39 => 0..LEGACY_PROFILES,
        40 => LEGACY_PROFILES..WIDE_PROFILES,
        41 => WIDE_PROFILES..DENSE_PROFILES,
        42 => DENSE_PROFILES..LONG_PROFILES,
        43 => LONG_PROFILES..REGIME_PROFILES,
        45 => REGIME_PROFILES..FRACTIONAL_PROFILES,
        48 => FRACTIONAL_PROFILES..WEIGHTED_PROFILES,
        _ => return None,
    };
    let packet_mode = if source == 48 {
        PacketMode::Sector
    } else {
        PacketMode::Standard
    };
    if channels == 1 {
        let samples: Vec<_> = pcm
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(i16::from_le_bytes)
            .collect();
        for id in profiles {
            if let Some(lane) = encode_lane(
                &samples,
                &[],
                PROFILES[id],
                limit.checked_sub(2)?,
                packet_mode,
            ) {
                best = vec![0, id as u8];
                best.extend(lane);
                limit = best.len();
            }
        }
    } else {
        let (left, right): (Vec<_>, Vec<_>) = pcm
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&[a, b, c, d]| (i16::from_le_bytes([a, b]), i16::from_le_bytes([c, d])))
            .unzip();
        let mut candidates: Vec<_> = profiles.map(|id| (1, id, &left, &right)).collect();
        let (mid, side);
        if source == 39 {
            (mid, side) = left
                .iter()
                .zip(&right)
                .map(|(&a, &b)| stereo::split(a, b, 3))
                .unzip();
            candidates.push((2, 0, &mid, &side));
        }
        for (layout, id, a, b) in candidates {
            let ceiling = limit.checked_sub(6)?;
            let Some(first) = encode_lane(a, &[], PROFILES[id], ceiling, packet_mode) else {
                continue;
            };
            let Some(second) = encode_lane(b, a, PROFILES[id], ceiling - first.len(), packet_mode)
            else {
                continue;
            };
            best = vec![layout, id as u8];
            mix_repack::pair(&mut best, &first, &second);
            limit = best.len();
        }
    }
    (!best.is_empty()).then_some(best)
}

pub(crate) fn decode(input: &[u8], length: usize, output: &mut Vec<u8>, version: u8) -> Option<()> {
    let (&[layout, id], input) = input.split_first_chunk::<2>()?;
    let (layout, regime, input) =
        if matches!(version, 103..=115 | 117..=118) && matches!(layout, 172 | 173) {
            let (&setting, rest) = input.split_first()?;
            (
                layout & 127,
                Some({
                    let mut r = crate::meeting_regime::Regime::new(setting)?;
                    r.cross = version >= 104;
                    r.attention = version >= 105;
                    r.pitch = version >= 106;
                    r.beam = version >= 107;
                    r.joint = version >= 108;
                    r.hybrid = version >= 109;
                    r.jump = version >= 110;
                    r.bands = version >= 111;
                    r.rotate = version >= 112;
                    r.kernel = version >= 113;
                    r.weighted = version >= 114;
                    r.trust = version >= 115;
                    r.subtract = version >= 117;
                    r.pooled = version >= 118;
                    r
                }),
                rest,
            )
        } else {
            (layout, None, input)
        };
    let id = usize::from(id);
    if layout == MEETING_DISTRIBUTION {
        if version < 68 || !(64..=codebook::LIMIT).contains(&length) || !length.is_multiple_of(2) {
            return None;
        }
        return decode_meeting_distribution(input, length / 2, id as u8, output);
    }
    if matches!(
        layout,
        MEETING_PACKED_DISTRIBUTION
            | MEETING_PRECISE_DISTRIBUTION
            | MEETING_EXPERTS
            | MEETING_STRUCTURED
            | MEETING_FEEDBACK
            | MEETING_STACK
            | MEETING_LEVELS
            | MEETING_MATCHES
            | MEETING_CALIBRATED
            | MEETING_LAGS
            | MEETING_BANK
            | MEETING_LATTICE
            | MEETING_GATED
            | MEETING_INTERNAL
            | MEETING_WEIGHTS
            | MEETING_ALIGNED
            | MEETING_ENERGY
            | MEETING_EXTENDED
            | MEETING_HIERARCHY
            | MEETING_PAIRS
            | MEETING_EXPANDED
            | MEETING_TREES
            | MEETING_POLARITY
            | MEETING_LATENT
            | MEETING_BURG
            | MEETING_COMPONENTS
            | MEETING_ZERO_MASS
            | MEETING_DELAY
            | MEETING_EXPERT
            | MEETING_FUSION
            | MEETING_ONLINE
    ) {
        let coding = 69 + (layout - MEETING_PACKED_DISTRIBUTION);
        // The v101 outer format adds reversible column prediction to the
        // packed v99/v100 metadata. Older formats reserve these modes.
        if coding >= 72
            && (17..24).contains(input.get(4)?)
            && !regime.as_ref().is_some_and(|r| r.joint)
        {
            return None;
        }
        if coding >= 72 && (24..64).contains(input.get(4)?) && (version < 101 || coding < 99) {
            return None;
        }
        if version < coding
            || !(64..=codebook::LIMIT).contains(&length)
            || !length.is_multiple_of(2)
        {
            return None;
        }
        return decode_packed_meeting_distribution(
            input,
            length / 2,
            id as u8,
            output,
            coding,
            regime,
        );
    }
    if layout == MEETING_MIXTURE {
        if version < 67 || !(64..=codebook::LIMIT).contains(&length) || !length.is_multiple_of(2) {
            return None;
        }
        return decode_meeting_mixture(input, length / 2, *MIXTURE_WIDTHS.get(id)?, output);
    }
    if layout == MEETING_SWITCH {
        if version < 64 || !(64..=codebook::LIMIT).contains(&length) || !length.is_multiple_of(2) {
            return None;
        }
        return decode_meeting_switch(input, length / 2, *SWITCH_WIDTHS.get(id)?, output, version);
    }
    if layout == MEETING_TUNED {
        if version < 60 || !(64..=codebook::LIMIT).contains(&length) || !length.is_multiple_of(2) {
            return None;
        }
        let profile = tuned_profile(id & 127)?;
        let mut samples = decode_lane(input, &[], length / 2, profile, version)?;
        if id & 128 != 0 {
            samples.reverse();
        }
        output.clear();
        output.extend(samples.into_iter().flat_map(i16::to_le_bytes));
        return Some(());
    }
    if layout == MEETING_SECTIONS {
        if version < 59
            || id >= WEIGHTED_PROFILES
            || length > codebook::LIMIT
            || !length.is_multiple_of(2)
        {
            return None;
        }
        let (&sections, mut input) = input.split_first()?;
        let sections = usize::from(sections);
        let frames = length / 2;
        if !matches!(sections, 1 | 2) || frames < 32 * sections {
            return None;
        }
        output.clear();
        for section in 0..sections {
            let (&direction, rest) = input.split_first()?;
            let (packet, rest) = mix_repack::split(rest)?;
            input = rest;
            let count = (section + 1) * frames / sections - section * frames / sections;
            let mut samples = decode_lane(packet, &[], count, PROFILES[id], version)?;
            match direction {
                0 => (),
                1 => samples.reverse(),
                _ => return None,
            }
            output.extend(samples.into_iter().flat_map(i16::to_le_bytes));
        }
        return input.is_empty().then_some(());
    }
    if matches!(layout, MEETING_FORWARD | MEETING_REVERSE) {
        if version < 57
            || (version < 58 && id >= MEETING_REGIME_PROFILE)
            || !(MEETING_FIRST_PROFILE..PROFILES.len()).contains(&id)
            || !(64..=codebook::LIMIT).contains(&length)
            || !length.is_multiple_of(2)
        {
            return None;
        }
        let mut samples = decode_lane(input, &[], length / 2, PROFILES[id], version)?;
        if layout == MEETING_REVERSE {
            samples.reverse();
        }
        output.clear();
        output.extend(samples.into_iter().flat_map(i16::to_le_bytes));
        return Some(());
    }
    if (id >= LEGACY_PROFILES && (version < 41 || layout == 2))
        || (id >= WIDE_PROFILES && version < 42)
        || (id >= DENSE_PROFILES && version < 43)
        || (id >= LONG_PROFILES && version < 44)
        || (id >= REGIME_PROFILES && version < 46)
        || (id >= FRACTIONAL_PROFILES && version < 49)
        || (id >= WEIGHTED_PROFILES
            && (id != VERY_WIDE_PROFILE || layout != WIDE_STEREO || version < 56))
    {
        return None;
    }
    let profile = *PROFILES.get(id)?;
    let channels = if layout == 0 { 1 } else { 2 };
    if layout > WIDE_STEREO
        || !(32 * 1024..=codebook::LIMIT).contains(&length)
        || !length.is_multiple_of(channels * 2)
    {
        return None;
    }
    let frames = length / (channels * 2);
    output.clear();
    if layout == WIDE_STEREO {
        if version < 56 || !matches!(id, 14 | VERY_WIDE_PROFILE) {
            return None;
        }
        let (&side_id, lanes) = input.split_first()?;
        let side_id = usize::from(side_id);
        if !matches!(side_id, 14 | VERY_WIDE_PROFILE) {
            return None;
        }
        let (a, b) = mix_repack::split(lanes)?;
        let left = decode_lane(a, &[], frames, profile, version)?;
        let right = decode_lane(b, &left, frames, PROFILES[side_id], version)?;
        for (a, b) in left.into_iter().zip(right) {
            output.extend_from_slice(&a.to_le_bytes());
            output.extend_from_slice(&b.to_le_bytes());
        }
        return Some(());
    }
    if matches!(layout, DIFFERENCE_STEREO | TRANSFER_STEREO) {
        if version < 50 {
            return None;
        }
        let (&side_id, mut data) = input.split_first()?;
        let side_id = usize::from(side_id);
        if !DIFFERENCE_PROFILES.contains(&side_id) {
            return None;
        }
        let transfer = if layout == TRANSFER_STEREO {
            if version < 52 {
                return None;
            }
            Some(read_transfer(&mut data)?)
        } else {
            None
        };
        let (a, b) = mix_repack::split(data)?;
        let anchor = decode_lane(a, &[], frames, profile, version)?;
        let difference = decode_lane(b, &anchor, frames, PROFILES[side_id], version)?;
        let mut row = [0; 66];
        for (at, (&left, delta)) in anchor.iter().zip(difference).enumerate() {
            let adjustment = transfer.as_ref().map_or(0, |(radius, weights)| {
                transfer_features(&anchor, at, *radius, &mut row[..weights.len()]);
                transfer_value(&row[..weights.len()], weights)
            });
            output.extend_from_slice(&left.to_le_bytes());
            output.extend_from_slice(
                &left
                    .wrapping_add(delta)
                    .wrapping_add(adjustment)
                    .to_le_bytes(),
            );
        }
        return Some(());
    }
    if layout == LINKED_STEREO {
        return if version >= 47 && LINKED_PROFILES.contains(&id) {
            decode_linked(input, frames, profile, output)
        } else {
            None
        };
    }
    if layout == 0 {
        output.extend(
            decode_lane(input, &[], frames, profile, version)?
                .into_iter()
                .flat_map(i16::to_le_bytes),
        );
    } else {
        let (a, b) = mix_repack::split(input)?;
        let first = decode_lane(a, &[], frames, profile, version)?;
        let second = decode_lane(b, &first, frames, profile, version)?;
        for (a, b) in first.into_iter().zip(second) {
            let (left, right) = if layout == 2 {
                stereo::join(a, b, 3)
            } else {
                (a, b)
            };
            output.extend_from_slice(&left.to_le_bytes());
            output.extend_from_slice(&right.to_le_bytes());
        }
    }
    Some(())
}

fn write_selectors(selectors: &[u8], output: &mut Vec<u8>) {
    write_selector_bits(selectors, 3, output);
}

fn write_selector_bits(selectors: &[u8], width: usize, output: &mut Vec<u8>) {
    let mut pending = 0u16;
    let mut bits = 0;
    for &selector in selectors {
        pending |= u16::from(selector) << bits;
        bits += width;
        if bits >= 8 {
            output.push(pending as u8);
            pending >>= 8;
            bits -= 8;
        }
    }
    if bits != 0 {
        output.push(pending as u8);
    }
}

fn read_selectors(count: usize, input: &mut &[u8]) -> Option<Vec<usize>> {
    read_selector_bits(count, 3, SWITCH_PROFILES.len(), input)
}

fn read_selector_bits(
    count: usize,
    width: usize,
    options: usize,
    input: &mut &[u8],
) -> Option<Vec<usize>> {
    let (data, rest) = input.split_at_checked((count * width).div_ceil(8))?;
    *input = rest;
    let mut bytes = data.iter();
    let mut pending = 0u16;
    let mut bits = 0;
    let mut selectors = Vec::with_capacity(count);
    for _ in 0..count {
        if bits < width {
            pending |= u16::from(*bytes.next()?) << bits;
            bits += 8;
        }
        let selector = usize::from(pending & ((1 << width) - 1));
        if selector >= options {
            return None;
        }
        selectors.push(selector);
        pending >>= width;
        bits -= width;
    }
    (pending == 0).then_some(selectors)
}

fn encode_switched_lane(values: &[u64]) -> Option<(u8, Vec<u8>)> {
    let mut packet_lane = Vec::new();
    for chunk in values.chunks(PACKET) {
        let encoded = codebook::pack_residuals(chunk, usize::MAX)?;
        packet_lane.extend_from_slice(&(encoded.len() as u32).to_le_bytes());
        packet_lane.extend(encoded);
    }
    let mut setting = 0;
    for shift in [3, 5] {
        if let Some(encoded) = meeting_histogram::encode(values, shift)
            && encoded.len() < packet_lane.len()
        {
            packet_lane = encoded;
            setting = 1;
        }
    }
    Some((setting, packet_lane))
}

pub(crate) fn encode_meeting_switch(pcm: &[u8]) -> Option<Vec<u8>> {
    if !(64..=codebook::LIMIT).contains(&pcm.len()) || !pcm.len().is_multiple_of(2) {
        return None;
    }
    let samples: Vec<_> = pcm
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(i16::from_le_bytes)
        .collect();
    let candidates = SWITCH_PROFILES
        .into_iter()
        .map(|id| collect_residuals(&samples, &[], PROFILES[id], false).map(|(values, _)| values))
        .collect::<Option<Vec<_>>>()?;
    let mut limit = pcm.len().checked_sub(4)?;
    let mut best = Vec::new();
    for (index, width) in SWITCH_WIDTHS.into_iter().enumerate() {
        let mut selectors = Vec::new();
        let mut merged = Vec::with_capacity(samples.len());
        for start in (0..samples.len()).step_by(width) {
            let end = (start + width).min(samples.len());
            let (profile, values) = candidates
                .iter()
                .enumerate()
                .map(|(profile, values)| (profile, &values[start..end]))
                .min_by_key(|(_, values)| estimated_meeting_bits(values))?;
            selectors.push(profile as u8);
            merged.extend_from_slice(values);
        }
        let (setting, packet_lane) = encode_switched_lane(&merged)?;
        let mut candidate = vec![MEETING_SWITCH, index as u8, setting];
        write_selectors(&selectors, &mut candidate);
        candidate.extend(packet_lane);
        if candidate.len() < limit {
            limit = candidate.len();
            best = candidate;
        }
    }
    (!best.is_empty()).then_some(best)
}

struct MeetingMixtures {
    scales: [[i64; MIXTURE_PROFILES.len()]; MIXTURE_SETTINGS.len()],
}

impl MeetingMixtures {
    fn new() -> Self {
        Self {
            scales: [[16 << 8; MIXTURE_PROFILES.len()]; MIXTURE_SETTINGS.len()],
        }
    }

    fn forecast(&self, id: usize, forecasts: &[i16; MIXTURE_PROFILES.len()]) -> i16 {
        if let Some(&forecast) = forecasts.get(id) {
            return forecast;
        }
        let index = id - MIXTURE_PROFILES.len();
        let (count, _, square) = MIXTURE_SETTINGS[index];
        let mut weighted = 0;
        let mut total = 0;
        for (&forecast, &scale) in forecasts[..count].iter().zip(&self.scales[index]) {
            let scale = 8 + (scale >> 6);
            let divisor = if square { scale * scale } else { scale };
            let weight = ((1 << 22) / divisor).max(1);
            weighted += i64::from(forecast) * weight;
            total += weight;
        }
        (weighted + total / 2).div_euclid(total) as i16
    }

    fn observe(&mut self, forecasts: &[i16; MIXTURE_PROFILES.len()], sample: i16) {
        let errors = forecasts.map(|forecast| i64::from(sample.wrapping_sub(forecast)).abs() << 8);
        for ((count, rate, _), scales) in MIXTURE_SETTINGS.into_iter().zip(&mut self.scales) {
            for (scale, error) in scales[..count].iter_mut().zip(errors) {
                *scale += (error - *scale) >> rate;
            }
        }
    }
}

fn mixture_block_costs(values: &[u16]) -> Vec<u64> {
    values
        .chunks(64)
        .map(|part| {
            (0..16)
                .map(|shift| {
                    (part.len() * (shift + 1)) as u64
                        + part.iter().map(|&x| u64::from(x >> shift)).sum::<u64>()
                })
                .min()
                .unwrap_or_default()
        })
        .collect()
}

pub(crate) fn encode_meeting_mixture(pcm: &[u8]) -> Option<Vec<u8>> {
    if !(64..=codebook::LIMIT).contains(&pcm.len()) || !pcm.len().is_multiple_of(2) {
        return None;
    }
    let samples: Vec<_> = pcm
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(i16::from_le_bytes)
        .collect();
    let mut predictors: Vec<_> = MIXTURE_PROFILES
        .into_iter()
        .map(|id| Predictor::new(PROFILES[id], false))
        .collect();
    let mut candidates: Vec<Vec<u16>> = (0..MIXTURE_COUNT)
        .map(|_| Vec::with_capacity(samples.len()))
        .collect();
    let mut mixtures = MeetingMixtures::new();
    let mut forecasts = [0i16; MIXTURE_PROFILES.len()];
    for (at, &sample) in samples.iter().enumerate() {
        for (predictor, forecast) in predictors.iter_mut().zip(&mut forecasts) {
            *forecast = predictor.step(&samples[..at], &[], at, |_| Some(sample))?.0;
        }
        for (id, residuals) in candidates.iter_mut().enumerate() {
            residuals.push(fold(i32::from(
                sample.wrapping_sub(mixtures.forecast(id, &forecasts)),
            )) as u16);
        }
        mixtures.observe(&forecasts, sample);
    }
    let costs: Vec<_> = candidates
        .iter()
        .map(|values| mixture_block_costs(values))
        .collect();
    let mut trials = Vec::new();
    for (id, width) in MIXTURE_WIDTHS.into_iter().enumerate() {
        let units = width / 64;
        for change_penalty in [0, 12] {
            let mut selectors = Vec::new();
            let mut score = 0;
            let mut previous = 0;
            for start in (0..costs[0].len()).step_by(units) {
                let end = (start + units).min(costs[0].len());
                let (next, size) = costs
                    .iter()
                    .enumerate()
                    .map(|(id, values)| (id, values[start..end].iter().sum::<u64>()))
                    .min_by_key(|&(id, cost)| {
                        cost + if id == previous { 0 } else { change_penalty }
                    })?;
                previous = next;
                selectors.push(next as u8);
                score += size;
            }
            trials.push((score + 5 * selectors.len() as u64, id, selectors));
        }
    }
    trials.sort_unstable();
    let mut limit = pcm.len().checked_sub(4)?;
    let mut best = Vec::new();
    for (_, id, selectors) in trials.into_iter().take(2) {
        let width = MIXTURE_WIDTHS[id];
        let mut merged = Vec::with_capacity(samples.len());
        for (index, &selector) in selectors.iter().enumerate() {
            let start = index * width;
            let end = (start + width).min(samples.len());
            merged.extend(
                candidates[usize::from(selector)][start..end]
                    .iter()
                    .copied()
                    .map(u64::from),
            );
        }
        let (setting, lane) = encode_switched_lane(&merged)?;
        let mut payload = vec![MEETING_MIXTURE, id as u8, setting];
        write_selector_bits(&selectors, 5, &mut payload);
        payload.extend(lane);
        if payload.len() < limit {
            limit = payload.len();
            best = payload;
        }
    }
    (!best.is_empty()).then_some(best)
}

fn meeting_compact_values(mut data: &[u8], count: usize) -> Option<Vec<u16>> {
    let mut values = Vec::with_capacity(count);
    let mut decoded = Vec::new();
    for start in (0..count).step_by(PACKET) {
        let (packet, rest) = mix_repack::split(data)?;
        data = rest;
        mix_repack::decode_mixer(packet, PACKET.min(count - start), 1, 36, &mut decoded)?;
        for &code in &decoded {
            values.push(u16::try_from(code).ok()?);
        }
    }
    data.is_empty().then_some(values)
}

fn decode_meeting_mixture(
    input: &[u8],
    count: usize,
    width: usize,
    out: &mut Vec<u8>,
) -> Option<()> {
    let (&setting, mut input) = input.split_first()?;
    let selectors = read_selector_bits(count.div_ceil(width), 5, MIXTURE_COUNT, &mut input)?;
    let values = match setting {
        0 => meeting_compact_values(input, count)?,
        1 => meeting_histogram::decode(input, count)?,
        _ => return None,
    };
    let mut samples = Vec::with_capacity(count);
    let mut bank = MeetingBank::new(MEETING_MIXTURE)?;
    for (at, code) in values.into_iter().enumerate() {
        let forecast = bank.forecast(&samples, selectors[at / width]);
        let error = (code >> 1) as i16 ^ -((code & 1) as i16);
        let sample = forecast.wrapping_add(error);
        bank.observe(at, sample);
        samples.push(sample);
    }
    out.clear();
    out.extend(samples.into_iter().flat_map(i16::to_le_bytes));
    Some(())
}

struct MeetingBank {
    predictors: Vec<Predictor>,
    rows: Vec<[i32; CAP]>,
    forecasts: [i16; MIXTURE_PROFILES.len()],
    pending: Vec<Prediction>,
    mixtures: MeetingMixtures,
}

impl MeetingBank {
    fn intermediate(&self) -> [[i32; 4]; 11] {
        std::array::from_fn(|i| {
            let p = &self.pending[i];
            [p.sum, p.slow, p.fast, p.blended_base]
                .map(|v| v << (8 - self.predictors[i].profile.precision))
        })
    }
    fn new(layout: u8) -> Option<Self> {
        let profiles: &[usize] = match layout {
            MEETING_SWITCH => &SWITCH_PROFILES,
            MEETING_MIXTURE => &MIXTURE_PROFILES,
            _ => return None,
        };
        Some(Self {
            predictors: profiles
                .iter()
                .map(|&id| Predictor::new(PROFILES[id], false))
                .collect(),
            rows: vec![[0; CAP]; profiles.len()],
            forecasts: [0; MIXTURE_PROFILES.len()],
            pending: Vec::with_capacity(profiles.len()),
            mixtures: MeetingMixtures::new(),
        })
    }

    fn forecast(&mut self, samples: &[i16], selector: usize) -> i16 {
        self.pending.clear();
        let at = samples.len();
        for ((predictor, row), forecast) in self
            .predictors
            .iter()
            .zip(&mut self.rows)
            .zip(&mut self.forecasts)
        {
            let prediction = predictor.forecast(samples, &[], at, row);
            *forecast = prediction.sample;
            self.pending.push(prediction);
        }
        self.mixtures.forecast(selector, &self.forecasts)
    }

    fn observe(&mut self, at: usize, sample: i16) {
        for ((predictor, row), prediction) in self
            .predictors
            .iter_mut()
            .zip(&self.rows)
            .zip(&self.pending)
        {
            predictor.observe(row, at, prediction, sample);
        }
        if self.predictors.len() == MIXTURE_PROFILES.len() {
            self.mixtures.observe(&self.forecasts, sample);
        }
    }
}

fn bank_selectors(
    layout: u8,
    width_id: u8,
    count: usize,
    input: &mut &[u8],
) -> Option<(usize, Vec<usize>)> {
    let (widths, bits, options): (&[usize], _, _) = match layout {
        MEETING_SWITCH => (&SWITCH_WIDTHS, 3, SWITCH_PROFILES.len()),
        MEETING_MIXTURE => (&MIXTURE_WIDTHS, 5, MIXTURE_COUNT),
        _ => return None,
    };
    let width = *widths.get(usize::from(width_id))?;
    Some((
        width,
        read_selector_bits(count.div_ceil(width), bits, options, input)?,
    ))
}

struct Temperatures {
    stride: usize,
    entries: Vec<usize>,
}

impl Temperatures {
    fn read(input: &mut &[u8], count: usize) -> Option<Self> {
        let (&kind, tail) = input.split_first()?;
        *input = tail;
        let stride = *[0, 256, 512, 1024, 2048].get(usize::from(kind))?;
        let entries = if stride == 0 {
            Vec::new()
        } else {
            read_selector_bits(count.div_ceil(stride), 3, 7, input)?
        };
        Some(Self { stride, entries })
    }

    fn get(&self, at: usize) -> i64 {
        at.checked_div(self.stride).map_or(4096, |index| {
            [2826, 3277, 3686, 4096, 4547, 5120, 5898][self.entries[index]]
        })
    }
}

pub(crate) fn recode_meeting_distribution(
    input: &[u8],
    pcm: &[u8],
    specification: &[u8],
    coding: u8,
) -> Option<Vec<u8>> {
    let (&[layout, width_id, _], base) = input.split_first_chunk::<3>()?;
    let mut bank = MeetingBank::new(layout)?;
    let samples: Vec<_> = pcm
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(i16::from_le_bytes)
        .collect();
    let mut remainder = base;
    let (width, selectors) = bank_selectors(layout, width_id, samples.len(), &mut remainder)?;
    let mut data = specification;
    let model = crate::meeting_distribution::Model::read(&mut data)?;
    let temperatures = Temperatures::read(&mut data, samples.len())?;
    if !data.is_empty() {
        return None;
    }
    let mut context = crate::meeting_distribution::Context::new();
    let mut coder = crate::range::wide::Encoder::new();
    let total = distribution_total(coding >= 70);
    let mut gate = crate::meeting_distribution::Gate::new(coding == 71);
    for (at, &sample) in samples.iter().enumerate() {
        let history = &samples[..at];
        let forecast = bank.forecast(history, selectors[at / width]);
        let error = sample.wrapping_sub(forecast);
        let intervals = context.predict(&model, history, forecast, temperatures.get(at));
        gate.put(&intervals, &mut coder, error, total);
        context.observe(history, sample, error);
        bank.observe(at, sample);
    }
    let mut metadata = vec![width_id];
    metadata.extend_from_slice(&base[..base.len() - remainder.len()]);
    metadata.extend_from_slice(specification);
    let entropy = coder.finish();
    let payload = if coding >= 70 {
        pack_distribution_metadata(
            if coding == 71 {
                MEETING_EXPERTS
            } else {
                MEETING_PRECISE_DISTRIBUTION
            },
            layout,
            &metadata,
            &entropy,
        )?
    } else {
        let mut payload = vec![MEETING_DISTRIBUTION, layout];
        payload.extend(metadata);
        payload.extend(entropy);
        payload
    };
    (payload.len() < input.len()).then_some(payload)
}

fn distribution_total(precise: bool) -> u32 {
    if precise {
        crate::meeting_distribution::PRECISE_TOTAL
    } else {
        crate::meeting_distribution::TOTAL
    }
}

fn decode_meeting_distribution(
    input: &[u8],
    count: usize,
    layout: u8,
    output: &mut Vec<u8>,
) -> Option<()> {
    let (parameters, input) = distribution_parameters(input, count, layout)?;
    reconstruct_distributed_meeting(&parameters, input, count, layout, output, 68, None)
}

struct DistributionParameters<'a> {
    width: usize,
    selectors: Vec<usize>,
    model: crate::meeting_distribution::Model<'a>,
    temperatures: Temperatures,
}

fn distribution_parameters(
    input: &[u8],
    count: usize,
    layout: u8,
) -> Option<(DistributionParameters<'_>, &[u8])> {
    let (&width_id, mut input) = input.split_first()?;
    let (width, selectors) = bank_selectors(layout, width_id, count, &mut input)?;
    let model = crate::meeting_distribution::Model::read(&mut input)?;
    let temperatures = Temperatures::read(&mut input, count)?;
    Some((
        DistributionParameters {
            width,
            selectors,
            model,
            temperatures,
        },
        input,
    ))
}

fn reconstruct_distributed_meeting(
    parameters: &DistributionParameters,
    body: &[u8],
    count: usize,
    layout: u8,
    output: &mut Vec<u8>,
    coding: u8,
    regime: Option<crate::meeting_regime::Regime>,
) -> Option<()> {
    let mut bank = MeetingBank::new(layout)?;
    let DistributionParameters {
        width,
        selectors,
        model,
        temperatures,
    } = parameters;
    let (mut stack, body) = if coding >= 74 {
        let (&boost, body) = body.split_first()?;
        if boost > 8 {
            return None;
        }
        let (spec, body) = body.split_at_checked(if coding == 74 { 62 } else { 136 })?;
        (Some((crate::meeting_stack::Stack::new(spec)?, boost)), body)
    } else {
        (None, body)
    };
    let (mut matches, body) = if coding >= 76 {
        let (spec, body) = body.split_at_checked(204)?;
        (Some((crate::meeting_matches::History::new(), spec)), body)
    } else {
        (None, body)
    };
    let (mut calibration, body) = if coding >= 77 {
        let (spec, rest) = body.split_at_checked(
            crate::meeting_calibration::SIZE
                + match coding {
                    82 | 84 | 85 | 88 | 89 | 91..=100 => {
                        138 + crate::meeting_calibration::gated_size(*body.get(276)?)?
                    }
                    81 => 82 + crate::meeting_calibration::gated_size(*body.get(276)?)?,
                    80 => 115,
                    79 => 82,
                    78 => 49,
                    _ => 0,
                },
        )?;
        (
            Some(crate::meeting_calibration::Calibrator::new(spec)?),
            rest,
        )
    } else {
        (None, body)
    };
    let body = if matches!(coding, 85 | 88 | 89 | 91..=100) {
        let (head, tail) = crate::meeting_energy::split(body)?;
        calibration.as_mut()?.energy = Some(Box::new(crate::meeting_energy::Energy::new(head)?));
        tail
    } else {
        body
    };
    let body = if coding >= 84 {
        let (weights, tail) = body.split_first_chunk::<49>()?;
        calibration.as_mut()?.align(weights)?;
        tail
    } else {
        body
    };
    let body = if coding >= 88 {
        let (mut pairs, mut tail) = crate::meeting_pairs::Pairs::read_version(body, coding)?;
        if regime.as_ref().is_some_and(|r| r.compensated_burg) {
            pairs.use_compensated_burg()?;
        }
        if regime.as_ref().is_some_and(|r| r.cross) {
            tail = pairs
                .mixture
                .as_mut()?
                .online
                .as_mut()?
                .interactions(tail)?;
        }
        calibration.as_mut()?.pairs = Some(Box::new(pairs));
        tail
    } else {
        body
    };
    let (mut feedback, body) = if coding == 73 {
        let (&mode, body) = body.split_first()?;
        (
            Some(crate::meeting_feedback::Feedback::new(usize::from(mode))?),
            body,
        )
    } else {
        (None, body)
    };
    let mut gate = crate::meeting_distribution::Gate::new(coding == 71);
    let body = if regime.as_ref().is_some_and(|r| r.attention) {
        let (state, tail) = crate::meeting_pairs::attention::Attention::read(body)?;
        gate.attention = Some(Box::new(state));
        tail
    } else {
        body
    };
    let body = if regime.as_ref().is_some_and(|r| r.pitch) {
        let (state, tail) = crate::meeting_pairs::pitch::Pitch::read(body)?;
        gate.pitch = Some(Box::new(state));
        tail
    } else {
        body
    };
    let body = if regime.as_ref().is_some_and(|r| r.beam) {
        let (state, tail) = crate::meeting_pairs::beam::Beam::read(body)?;
        gate.beam = Some(Box::new(state));
        tail
    } else {
        body
    };
    let body = if regime.as_ref().is_some_and(|r| r.hybrid) {
        let (state, tail) = crate::meeting_pairs::hybrid::Hybrid::read(body)?;
        gate.hybrid = Some(Box::new(state));
        tail
    } else {
        body
    };
    let body = if regime.as_ref().is_some_and(|r| r.jump) {
        let (state, tail) = crate::meeting_pairs::jump::Jump::read(body)?;
        gate.jump = Some(Box::new(state));
        tail
    } else {
        body
    };
    let body = if regime.as_ref().is_some_and(|r| r.bands) {
        let (state, tail) = crate::meeting_pairs::bands::Bands::read(body)?;
        gate.bands = Some(Box::new(state));
        tail
    } else {
        body
    };
    let body = if regime.as_ref().is_some_and(|r| r.rotate) {
        let (state, tail) = crate::meeting_pairs::rotate::Rotate::read(body)?;
        gate.rotate = Some(Box::new(state));
        tail
    } else {
        body
    };
    let body = if regime.as_ref().is_some_and(|r| r.kernel) {
        let (state, tail) = crate::meeting_pairs::kernel::Kernel::read(body)?;
        gate.kernel = Some(Box::new(state));
        tail
    } else {
        body
    };
    let body = if regime.as_ref().is_some_and(|r| r.weighted) {
        let (state, tail) = crate::meeting_pairs::weighted::Weighted::read(body)?;
        gate.weighted = Some(Box::new(state));
        tail
    } else {
        body
    };
    let body = if regime.as_ref().is_some_and(|r| r.trust) {
        let (state, tail) = crate::meeting_pairs::trust::Trust::read(body)?;
        gate.trust = Some(Box::new(state));
        tail
    } else {
        body
    };
    let body = if regime.as_ref().is_some_and(|r| r.subtract) {
        let (state, tail) = crate::meeting_pairs::subtract::Subtract::read(body)?;
        gate.subtract = Some(Box::new(state));
        tail
    } else {
        body
    };
    let body = if regime.as_ref().is_some_and(|r| r.pooled) {
        let (state, tail) = crate::meeting_pairs::pooled::Pooled::read(body)?;
        gate.pooled = Some(Box::new(state));
        tail
    } else {
        body
    };
    gate.regime = regime;
    let mut coder = crate::range::wide::Decoder::new(body)?;
    let mut samples = Vec::with_capacity(count);
    let mut context = crate::meeting_distribution::Context::new();
    let total = distribution_total(coding >= 70);
    for at in 0..count {
        let forecast = bank.forecast(&samples, selectors[at / width]);
        let intervals = context.predict(model, &samples, forecast, temperatures.get(at));
        // Capture the prior before the gate learns the current symbol.
        if let Some(mix) = calibration
            .as_mut()
            .and_then(|m| m.pairs.as_mut())
            .and_then(|p| p.mixture.as_mut())
        {
            if let Some(online) = &mut mix.online {
                online.hidden = context.layers;
            }
            mix.parameters = gate.parameters(&intervals, temperatures.get(at));
        }
        let error = if let Some((s, boost)) = stack.as_mut() {
            s.select(context.scale_state());
            let shift = matches.as_ref().map(|(hist, spec)| {
                (
                    crate::meeting_matches::shift(&hist.features, spec, context.scale_state()),
                    calibration.as_mut().map(|m| {
                        m.predict_bank(
                            forecast,
                            context.scale_state(),
                            &bank.forecasts,
                            selectors[at / width],
                            || bank.intermediate(),
                        )
                    }),
                )
            });
            if let Some(state) = gate.pooled.as_mut() {
                state.predict(forecast, &bank.forecasts);
            }
            if let Some(state) = gate.subtract.as_mut() {
                state.predict(forecast);
            }
            if let Some(state) = gate.trust.as_mut() {
                state.predict(forecast);
            }
            if let Some(state) = gate.weighted.as_mut() {
                state.predict(forecast);
            }
            if let Some(state) = gate.kernel.as_mut() {
                state.predict(forecast);
            }
            if let Some(state) = gate.rotate.as_mut() {
                state.predict(forecast);
            }
            if let Some(state) = gate.bands.as_mut() {
                state.predict(forecast);
            }
            if let Some(state) = gate.jump.as_mut() {
                state.predict(forecast, context.scale_state());
            }
            if let Some(state) = gate.hybrid.as_mut() {
                state.predict(forecast);
            }
            if let Some(state) = gate.beam.as_mut() {
                state.predict(forecast, context.scale_state());
            }
            if let Some(state) = gate.attention.as_mut() {
                state.predict(
                    &calibration
                        .as_ref()?
                        .pairs
                        .as_ref()?
                        .mixture
                        .as_ref()?
                        .online
                        .as_ref()?
                        .hidden,
                );
            }
            gate.cross = calibration
                .as_ref()
                .and_then(|c| c.pairs.as_ref()?.mixture.as_ref()?.online.as_ref()?.warp);
            let (err, bounds) =
                gate.stack_get(&intervals, &mut coder, s, *boost, forecast, shift)?;
            if let Some(model) = &mut calibration {
                model.observe(forecast.wrapping_add(err), forecast, bounds[3], bounds[4]);
            }
            if let Some((hist, _)) = &mut matches {
                hist.observe(forecast.wrapping_add(err), bounds[0], bounds[1], bounds[2]);
            }
            err
        } else if let Some(f) = feedback.as_mut() {
            gate.feedback_get(&intervals, &mut coder, f, forecast)?
        } else {
            gate.get(&intervals, &mut coder, total)?
        };
        let sample = forecast.wrapping_add(error);
        context.observe(&samples, sample, error);
        bank.observe(at, sample);
        samples.push(sample);
    }
    if !coder.finished() {
        return None;
    }
    output.clear();
    output.extend(samples.into_iter().flat_map(i16::to_le_bytes));
    Some(())
}

pub(crate) fn pack_meeting_distribution(input: &[u8], count: usize) -> Option<Vec<u8>> {
    let (&[MEETING_DISTRIBUTION, layout], data) = input.split_first_chunk::<2>()? else {
        return None;
    };
    let (_, entropy) = distribution_parameters(data, count, layout)?;
    let plain = &data[..data.len() - entropy.len()];
    pack_distribution_metadata(MEETING_PACKED_DISTRIBUTION, layout, plain, entropy)
}

fn pack_distribution_metadata(
    kind: u8,
    layout: u8,
    plain: &[u8],
    entropy: &[u8],
) -> Option<Vec<u8>> {
    if plain.len() > DISTRIBUTION_METADATA_LIMIT {
        return None;
    }
    let packed = residual_dictionary::smallest_context(plain)?;
    if packed.len() + 4 >= plain.len() {
        return None;
    }
    let mut result = vec![kind, layout];
    result.extend_from_slice(&(plain.len() as u16).to_le_bytes());
    result.extend_from_slice(&(packed.len() as u16).to_le_bytes());
    result.extend(packed);
    result.extend_from_slice(entropy);
    Some(result)
}

fn weights_offset(record: &[u8]) -> usize {
    6 + usize::from(u16::from_le_bytes([record[4], record[5]]))
}

pub(crate) fn pack_weights(mut record: Vec<u8>, spec: &[u8]) -> Option<Vec<u8>> {
    if record.len() < 6 || record[0] != MEETING_INTERNAL {
        return None;
    }
    let start = weights_offset(&record);
    if record.get(start..start + spec.len())? != spec {
        return None;
    }
    let packed = crate::meeting_weights::pack(spec)?;
    if packed.len() + 2 >= spec.len() {
        return None;
    }
    record[0] = MEETING_WEIGHTS;
    record.splice(
        start..start + spec.len(),
        (packed.len() as u16)
            .to_le_bytes()
            .into_iter()
            .chain(packed),
    );
    Some(record)
}

fn decode_packed_meeting_distribution(
    input: &[u8],
    count: usize,
    layout: u8,
    output: &mut Vec<u8>,
    coding: u8,
    regime: Option<crate::meeting_regime::Regime>,
) -> Option<()> {
    let (&[a, b, c, d], data) = input.split_first_chunk::<4>()?;
    let size = usize::from(u16::from_le_bytes([a, b]));
    let packed_size = usize::from(u16::from_le_bytes([c, d]));
    if size > DISTRIBUTION_METADATA_LIMIT || packed_size >= size {
        return None;
    }
    let (packed, entropy) = data.split_at_checked(packed_size)?;
    if (72..=87).contains(&coding) && ((*packed.first()? >= 64) != (coding == 87)) {
        return None;
    }
    let expanded;
    let (entropy, coding) = if matches!(coding, 83..=89 | 91..=100) {
        let (length, rest) = entropy.split_first_chunk::<2>()?;
        let mut len = usize::from(u16::from_le_bytes(*length));
        let joint = regime.as_ref().is_some_and(|r| r.joint);
        let mode = if joint {
            let m = len >> 12;
            len &= 4095;
            if m > 8 {
                return None;
            }
            m as u8
        } else {
            0
        };
        let (weights, tail) = rest.split_at_checked(len)?;
        let mut header = if joint {
            crate::meeting_weights::unpack_mode(weights, mode)?
        } else if coding >= 86 {
            crate::meeting_weights::unpack_extended(weights)?
        } else {
            crate::meeting_weights::unpack(weights)?
        };
        let prefix = 673 + crate::meeting_calibration::gated_size(*header.get(617)?)?;
        if weights.len() + 2 >= header.len()
            || !crate::meeting_calibration::has_internal(header.get(341..prefix)?)
        {
            return None;
        }
        header.extend_from_slice(tail);
        expanded = header;
        (
            expanded.as_slice(),
            if coding >= 88 {
                coding
            } else if coding >= 84 {
                coding.min(85)
            } else {
                82
            },
        )
    } else {
        (entropy, coding)
    };
    let plain = if coding >= 72 {
        if layout != MEETING_MIXTURE {
            return None;
        }
        meeting_metadata::unpack(packed, size, count)?
    } else {
        residual_dictionary::decompress(packed, size)?
    };
    let (parameters, trailing) = distribution_parameters(&plain, count, layout)?;
    if !trailing.is_empty() {
        return None;
    }
    // v117/v118 have no math-profile tag. Preserve every successful native
    // decode. Only these regime records may retry with legacy Burg rounding.
    // Each attempt builds fresh adaptive state and must consume the exact
    // range stream before publishing PCM. Archive digest checks still apply.
    let retry = regime.as_ref().filter(|r| r.subtract).cloned();
    let mut reconstruct = |profile| {
        reconstruct_distributed_meeting(
            &parameters,
            entropy,
            count,
            layout,
            output,
            if coding == 72 { 71 } else { coding },
            profile,
        )
    };
    reconstruct(regime).or_else(|| {
        let mut profile = retry?;
        profile.compensated_burg = true;
        reconstruct(Some(profile))
    })
}

pub(crate) fn recode_feedback(input: &[u8], pcm: &[u8], spec: Option<&[u8]>) -> Option<Vec<u8>> {
    recode_with_alignment(input, pcm, spec, None, None, None)
}
pub(crate) fn recode_aligned(input: &[u8], pcm: &[u8], model: &[u8]) -> Option<Vec<u8>> {
    refined_record(input, pcm, model, None)
}
pub(crate) fn recode_energy(input: &[u8], pcm: &[u8], model: &[u8]) -> Option<Vec<u8>> {
    let (header, rest) = crate::meeting_energy::split(model)?;
    refined_record(input, pcm, rest, Some(header))
}
pub(crate) fn repack_hierarchy(mut record: Vec<u8>, count: usize) -> Option<Vec<u8>> {
    if record.len() < 6 || record[0] != MEETING_EXTENDED {
        return None;
    }
    let end = weights_offset(&record);
    let size = usize::from(u16::from_le_bytes([record[2], record[3]]));
    let plain = meeting_metadata::unpack(record.get(6..end)?, size, count)?;
    let best = meeting_metadata::pack_modes(&plain, count, 64..=255)?;
    if best.len() >= end - 6 {
        return Some(record);
    }
    record[0] = MEETING_HIERARCHY;
    record[4..6].copy_from_slice(&(best.len() as u16).to_le_bytes());
    record.splice(6..end, best);
    Some(record)
}
pub(crate) fn recode_extended(input: &[u8], pcm: &[u8], model: &[u8]) -> Option<Vec<u8>> {
    extended_inner(input, pcm, model, None)
}
pub(crate) fn recode_pairs(input: &[u8], pcm: &[u8], model: &[u8], version: u8) -> Option<Vec<u8>> {
    let (pairs, rest) = crate::meeting_pairs::Pairs::read_version(model, version)?;
    let base = extended_inner(input, pcm, rest, Some(pairs))?;
    let mut record = repack_hierarchy(base, pcm.len() / 2)?;
    let i = weights_offset(&record);
    let start = i + 2 + usize::from(u16::from_le_bytes([record[i], record[i + 1]]));
    record.splice(
        start..start,
        model[..model.len() - rest.len()].iter().copied(),
    );
    record[0] = if version == 100 {
        MEETING_ZERO_MASS
    } else if version == 99 {
        MEETING_DELAY
    } else if version == 98 {
        MEETING_EXPERT
    } else if version == 97 {
        MEETING_FUSION
    } else if version == 96 {
        MEETING_ONLINE
    } else if version == 95 {
        MEETING_COMPONENTS
    } else if version == 94 {
        MEETING_BURG
    } else if version == 93 {
        MEETING_LATENT
    } else if version == 92 {
        MEETING_POLARITY
    } else if version == 91 {
        MEETING_TREES
    } else if version == 89 {
        MEETING_EXPANDED
    } else {
        MEETING_PAIRS
    };
    (record.len() < input.len()).then_some(record)
}
fn extended_inner(
    input: &[u8],
    pcm: &[u8],
    model: &[u8],
    pairs: Option<crate::meeting_pairs::Pairs>,
) -> Option<Vec<u8>> {
    let (energy, rest) = crate::meeting_energy::split(model)?;
    let (aligned, spec) = rest.split_first_chunk::<49>()?;
    let mut record =
        recode_with_alignment(input, pcm, Some(spec), Some(aligned), Some(energy), pairs)?;
    if record.first() != Some(&MEETING_INTERNAL) {
        return None;
    }
    let start = weights_offset(&record);
    if record.get(start..start + spec.len())? != spec {
        return None;
    }
    let packed = crate::meeting_weights::pack_extended(spec, &model[..energy.len() + 49])?;
    if packed.len() + 2 >= spec.len() + energy.len() + 49 {
        return None;
    }
    record[0] = MEETING_EXTENDED;
    record.splice(
        start..start + spec.len(),
        (packed.len() as u16)
            .to_le_bytes()
            .into_iter()
            .chain(packed),
    );
    (record.len() < input.len()).then_some(record)
}
fn refined_record(
    input: &[u8],
    pcm: &[u8],
    model: &[u8],
    energy: Option<&[u8]>,
) -> Option<Vec<u8>> {
    let (weights, spec) = model.split_first_chunk::<49>()?;
    let candidate = recode_with_alignment(input, pcm, Some(spec), Some(weights), energy, None)?;
    let mut packed = pack_weights(candidate, spec)?;
    let i = weights_offset(&packed);
    let start = i + 2 + usize::from(u16::from_le_bytes([packed[i], packed[i + 1]]));
    packed.splice(start..start, weights.iter().copied());
    packed[0] = MEETING_ALIGNED;
    if let Some(header) = energy {
        packed.splice(start..start, header.iter().copied());
        packed[0] = MEETING_ENERGY;
    }
    (packed.len() < input.len()).then_some(packed)
}
fn recode_with_alignment(
    input: &[u8],
    pcm: &[u8],
    spec: Option<&[u8]>,
    aligned: Option<&[u8; 49]>,
    energy: Option<&[u8]>,
    pairs: Option<crate::meeting_pairs::Pairs>,
) -> Option<Vec<u8>> {
    let (&[MEETING_STRUCTURED, MEETING_MIXTURE, a, b, c, d], body) =
        input.split_first_chunk::<6>()?
    else {
        return None;
    };
    let size = usize::from(u16::from_le_bytes([a, b]));
    let packed = usize::from(u16::from_le_bytes([c, d]));
    let n = pcm.len() / 2;
    let plain = meeting_metadata::unpack(body.get(..packed)?, size, n)?;
    let (params, _) = distribution_parameters(&plain, n, MEETING_MIXTURE)?;
    let mut bank = MeetingBank::new(MEETING_MIXTURE)?;
    let mut history = Vec::with_capacity(n);
    let mut gate = crate::meeting_distribution::Gate::new(true);
    let mut context = crate::meeting_distribution::Context::new();
    let mut search = crate::meeting_feedback::Search::new();
    let mut calibration = match spec {
        Some(data) if matches!(data.len(), 535 | 584 | 617 | 650..=905) => {
            Some(crate::meeting_calibration::Calibrator::new(&data[341..])?)
        }
        _ => None,
    };
    if let Some(weights) = aligned {
        calibration.as_mut()?.align(weights)?;
    }
    if let Some(head) = energy {
        calibration.as_mut()?.energy = Some(Box::new(crate::meeting_energy::Energy::new(head)?));
    }
    if let Some(pairs) = pairs {
        calibration.as_mut()?.pairs = Some(Box::new(pairs));
    }
    let mut matches = match spec {
        Some(header) if matches!(header.len(), 341 | 535 | 584 | 617 | 650..=905) => Some((
            crate::meeting_matches::History::new(),
            crate::meeting_stack::Stack::new(&header[1..137])?,
            header,
            crate::range::wide::Encoder::new(),
        )),
        _ => None,
    };
    let mut stack = match spec {
        Some(bytes) if matches!(bytes.len(), 341 | 535 | 584 | 617 | 650..=905) => None,
        Some(bytes) => Some(crate::meeting_stack::Search::new(bytes)?),
        None => None,
    };
    for (at, &pair) in pcm.as_chunks::<2>().0.iter().enumerate() {
        let sample = i16::from_le_bytes(pair);
        let forecast = bank.forecast(&history, params.selectors[at / params.width]);
        let intervals = context.predict(
            &params.model,
            &history,
            forecast,
            params.temperatures.get(at),
        );
        // Capture the prior before the gate learns the current symbol.
        if let Some(mix) = calibration
            .as_mut()
            .and_then(|m| m.pairs.as_mut())
            .and_then(|p| p.mixture.as_mut())
        {
            if let Some(online) = &mut mix.online {
                online.hidden = context.layers;
            }
            mix.parameters = gate.parameters(&intervals, params.temperatures.get(at));
        }
        let [a, b, z, s, o] = gate.feedback_interval(&intervals, forecast, sample);
        if let Some((hist, cal, header, coder)) = &mut matches {
            let scale = context.scale_state();
            cal.select(scale);
            let map = cal.mapping(header[0], z, o);
            let lo = map.cdf(a, s);
            let hi = map.cdf(b, s + 1);
            let total = map.total();
            let shift = crate::meeting_matches::shift(&hist.features, &header[137..], scale);
            let a76 = crate::meeting_matches::cdf(lo, total, s, shift);
            let b76 = crate::meeting_matches::cdf(hi, total, s + 1, shift);
            if let Some(model) = &mut calibration {
                let map = model.predict_bank(
                    forecast,
                    scale,
                    &bank.forecasts,
                    params.selectors[at / params.width],
                    || bank.intermediate(),
                );
                coder.put(map.cdf(a76, s), map.cdf(b76, s + 1), 1 << 30);
                model.observe(sample, forecast, a76, b76);
            } else {
                coder.put(a76, b76, 1 << 30);
            }
            hist.observe(sample, lo, hi, total);
            cal.update(a, b);
        } else if let Some(fit) = &mut stack {
            fit.select(context.scale_state());
            fit.put(a, b, z, s, o)
        } else {
            search.put(a, b, z, s, o)
        }
        context.observe(&history, sample, sample.wrapping_sub(forecast));
        bank.observe(at, sample);
        history.push(sample);
    }
    if let Some((_, _, header, coder)) = matches {
        let mut out = input[..6 + packed].to_vec();
        out[0] = if header.len() > 650 && crate::meeting_calibration::has_internal(&header[341..]) {
            MEETING_INTERNAL
        } else if header.len() > 650 {
            MEETING_GATED
        } else if header.len() == 650 {
            MEETING_LATTICE
        } else if header.len() == 617 {
            MEETING_BANK
        } else if header.len() == 584 {
            MEETING_LAGS
        } else if calibration.is_some() {
            MEETING_CALIBRATED
        } else {
            MEETING_MATCHES
        };
        out.extend_from_slice(header);
        out.extend(coder.finish());
        return (out.len() < input.len()).then_some(out);
    }
    let (mode, entropy) = if let Some(fit) = stack {
        fit.finish()
    } else {
        search.finish()
    };
    let mut out = input[..6 + packed].to_vec();
    out[0] = if spec.is_some_and(|p| p.len() == 136) {
        MEETING_LEVELS
    } else if spec.is_some() {
        MEETING_STACK
    } else {
        MEETING_FEEDBACK
    };
    out.push(mode);
    if let Some(header) = spec {
        out.extend_from_slice(header);
    }
    out.extend(entropy);
    (out.len() < input.len()).then_some(out)
}

pub(crate) fn repack_experts(input: &[u8], count: usize) -> Option<Vec<u8>> {
    let (&[MEETING_EXPERTS, MEETING_MIXTURE, a, b, c, d], body) = input.split_first_chunk::<6>()?
    else {
        return None;
    };
    let size = usize::from(u16::from_le_bytes([a, b]));
    let old = usize::from(u16::from_le_bytes([c, d]));
    if size > DISTRIBUTION_METADATA_LIMIT || old >= size {
        return None;
    }
    let (packed, entropy) = body.split_at_checked(old)?;
    let plain = residual_dictionary::decompress(packed, size)?;
    let data = meeting_metadata::pack(&plain, count)?;
    if data.len() >= old {
        return None;
    }
    let mut out = vec![MEETING_STRUCTURED, MEETING_MIXTURE, a, b];
    out.extend((data.len() as u16).to_le_bytes());
    out.extend(data);
    out.extend(entropy);
    Some(out)
}

pub(crate) fn recode_meeting_switch_entropy(
    input: &[u8],
    pcm: &[u8],
    cascade: bool,
) -> Option<Vec<u8>> {
    let (&[MEETING_SWITCH, width_id, backend], selector_data) = input.split_first_chunk::<3>()?
    else {
        return None;
    };
    if backend > 1 + u8::from(cascade) {
        return None;
    }
    let width = *SWITCH_WIDTHS.get(usize::from(width_id))?;
    let samples: Vec<_> = pcm
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(i16::from_le_bytes)
        .collect();
    let mut remainder = selector_data;
    let selectors = read_selectors(samples.len().div_ceil(width), &mut remainder)?;
    let mut candidate = vec![MEETING_SWITCH, width_id, 2 + u8::from(cascade)];
    candidate.extend_from_slice(&selector_data[..selector_data.len() - remainder.len()]);
    let mut predictors = switch_predictors();
    let mut values = Vec::with_capacity(PACKET);
    let mut hints = Vec::with_capacity(PACKET);
    let settings: &[u8] = if cascade {
        &[8, 12]
    } else {
        &[6, 8, 9, 12, 13, 14]
    };
    let mut cascade = cascade.then(crate::residual_cascade::Cascade::new);
    for start in (0..samples.len()).step_by(PACKET) {
        let end = (start + PACKET).min(samples.len());
        for at in start..end {
            let chosen = selectors[at / width];
            for (index, predictor) in predictors.iter_mut().enumerate() {
                let (forecast, _) =
                    predictor.step(&samples[..at], &[], at, |_| Some(samples[at]))?;
                if index == chosen {
                    let base_error = samples[at].wrapping_sub(forecast);
                    let error = if let Some(filter) = &mut cascade {
                        let estimate = filter.estimate(&samples[..at], forecast);
                        let error = base_error.wrapping_sub(estimate.correction);
                        filter.update(base_error, estimate);
                        error
                    } else {
                        base_error
                    };
                    values.push(fold(i32::from(error)));
                    hints.push(waveform_hint(&samples[..at], &[], at, forecast));
                }
            }
        }
        let limit = input.len().checked_sub(candidate.len() + 4)?;
        let packet = sector_packet(&values, &hints, limit, settings)?;
        candidate.extend_from_slice(&(packet.len() as u32).to_le_bytes());
        candidate.extend(packet);
        values.clear();
        hints.clear();
    }
    (candidate.len() < input.len()).then_some(candidate)
}

fn switch_predictors() -> Vec<Predictor> {
    SWITCH_PROFILES
        .into_iter()
        .map(|id| Predictor::new(PROFILES[id], false))
        .collect()
}

fn restore_switched_sample(
    predictors: &mut [Predictor],
    samples: &mut Vec<i16>,
    chosen: usize,
    filter: &mut Option<crate::residual_cascade::Cascade>,
    next_code: impl FnOnce(&[i16], i16) -> Option<u16>,
) -> Option<()> {
    let at = samples.len();
    let (_, sample) = predictors[chosen].step(samples, &[], at, |p| {
        let code = next_code(samples, p)?;
        let mut error = (code >> 1) as i16 ^ -((code & 1) as i16);
        if let Some(filter) = filter {
            let estimate = filter.estimate(samples, p);
            error = error.wrapping_add(estimate.correction);
            filter.update(error, estimate);
        }
        Some(p.wrapping_add(error))
    })?;
    for (index, predictor) in predictors.iter_mut().enumerate() {
        if index != chosen {
            predictor.step(samples, &[], at, |_| Some(sample))?;
        }
    }
    samples.push(sample);
    Some(())
}

fn decode_meeting_switch(
    mut input: &[u8],
    count: usize,
    width: usize,
    out: &mut Vec<u8>,
    version: u8,
) -> Option<()> {
    let (&setting, rest) = input.split_first()?;
    if (setting == 2 && version < 65) || (setting == 3 && version < 66) {
        return None;
    }
    input = rest;
    let selectors = read_selectors(count.div_ceil(width), &mut input)?;
    let mut predictors = switch_predictors();
    let mut samples = Vec::with_capacity(count);
    let mut filter = (setting == 3).then(crate::residual_cascade::Cascade::new);
    match setting {
        0 | 2 | 3 => {
            let mut decoded = Vec::new();
            for start in (0..count).step_by(PACKET) {
                let (packet, rest) = mix_repack::split(input)?;
                input = rest;
                let size = PACKET.min(count - start);
                if let (2 | 3, Some((&SECTOR_PACKET, body))) = (setting, packet.split_first()) {
                    let mut stream = sector_mixer::StreamDecoder::new(body, size)?;
                    for at in start..start + size {
                        restore_switched_sample(
                            &mut predictors,
                            &mut samples,
                            selectors[at / width],
                            &mut filter,
                            |past, p| {
                                u16::try_from(stream.next(waveform_hint(past, &[], at, p))?).ok()
                            },
                        )?;
                    }
                    if !stream.finished() {
                        return None;
                    }
                } else {
                    mix_repack::decode_mixer(packet, size, 1, 36, &mut decoded)?;
                    for (offset, &code) in decoded.iter().enumerate() {
                        restore_switched_sample(
                            &mut predictors,
                            &mut samples,
                            selectors[(start + offset) / width],
                            &mut filter,
                            |_, _| u16::try_from(code).ok(),
                        )?;
                    }
                }
            }
            if !input.is_empty() {
                return None;
            }
        }
        1 => {
            for (at, code) in meeting_histogram::decode(input, count)?
                .into_iter()
                .enumerate()
            {
                restore_switched_sample(
                    &mut predictors,
                    &mut samples,
                    selectors[at / width],
                    &mut filter,
                    |_, _| Some(code),
                )?;
            }
        }
        _ => return None,
    }
    out.clear();
    out.extend(samples.into_iter().flat_map(i16::to_le_bytes));
    Some(())
}

pub(crate) fn refit_meeting(pcm: &[u8], mut ceiling: usize, activity: bool) -> Option<Vec<u8>> {
    if !(64..=codebook::LIMIT).contains(&pcm.len()) || !pcm.len().is_multiple_of(2) {
        return None;
    }
    let mut samples: Vec<_> = pcm
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(i16::from_le_bytes)
        .collect();
    let mut best = Vec::new();
    for layout in [MEETING_FORWARD, MEETING_REVERSE] {
        if layout == MEETING_REVERSE {
            samples.reverse();
        }
        let profiles = if activity {
            MEETING_REGIME_PROFILE..PROFILES.len()
        } else {
            MEETING_FIRST_PROFILE..MEETING_REGIME_PROFILE
        };
        for id in profiles {
            if let Some(lane) = encode_lane(
                &samples,
                &[],
                PROFILES[id],
                ceiling.checked_sub(2)?,
                PacketMode::Sector,
            ) {
                best.clear();
                best.extend_from_slice(&[layout, id as u8]);
                best.extend(lane);
                ceiling = best.len();
            }
        }
    }
    (!best.is_empty()).then_some(best)
}

pub(crate) fn recode_meeting_direction(input: &[u8], pcm: &[u8]) -> Option<Vec<u8>> {
    let (&[0, id], _) = input.split_first_chunk::<2>()? else {
        return None;
    };
    let profile = *PROFILES.get(usize::from(id))?;
    let samples: Vec<_> = pcm
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(i16::from_le_bytes)
        .collect();
    let frames = samples.len();
    let mut ceiling = input.len();
    let mut best = Vec::new();
    for sections in [1, 2] {
        if frames < 32 * sections {
            continue;
        }
        let mut record = vec![MEETING_SECTIONS, id, sections as u8];
        for section in 0..sections {
            let start = section * frames / sections;
            let end = (section + 1) * frames / sections;
            let budget = ceiling.checked_sub(record.len() + 5)?;
            let mut segment = samples[start..end].to_vec();
            let mut chosen = None;
            for direction in usize::from(sections == 1)..=1 {
                if direction == 1 {
                    segment.reverse();
                }
                let (values, hints) = collect_residuals(&segment, &[], profile, true)?;
                if let Some(lane) = fixed_entropy_packets(&values, &hints, budget, &[0, 1, 6, 8])
                    && chosen
                        .as_ref()
                        .is_none_or(|(_, old): &(u8, Vec<u8>)| lane.len() < old.len())
                {
                    chosen = Some((direction as u8, lane));
                }
            }
            let Some((direction, lane)) = chosen else {
                record.clear();
                break;
            };
            record.push(direction);
            record.extend_from_slice(&(lane.len() as u32).to_le_bytes());
            record.extend(lane);
        }
        if !record.is_empty() && record.len() < ceiling {
            ceiling = record.len();
            best = record;
        }
    }
    (!best.is_empty()).then_some(best)
}

fn tuned_profile(index: usize) -> Option<Profile> {
    let order = *TUNED_ORDERS.get(index / TUNED_RETENTION.len())?;
    let (slow_keep, fast_keep, weighting) = TUNED_RETENTION[index % TUNED_RETENTION.len()];
    Some(Profile {
        order,
        interval: (order + 64).min(224),
        iterations: (8 + order / 8).min(28),
        slow_keep,
        fast_keep,
        weighting,
        ..MEETING_16
    })
}

fn estimated_meeting_bits(values: &[u64]) -> u64 {
    values
        .chunks(128)
        .map(|part| {
            let amplitude = part.iter().sum::<u64>() / part.len() as u64;
            let shift = amplitude.max(1).ilog2();
            [shift.saturating_sub(1), shift]
                .into_iter()
                .map(|k| {
                    part.len() as u64 * u64::from(k + 1) + part.iter().map(|x| x >> k).sum::<u64>()
                })
                .min()
                .unwrap_or_default()
        })
        .sum()
}

pub(crate) fn tune_meeting(pcm: &[u8], mut ceiling: usize) -> Option<Vec<u8>> {
    if !(64..=codebook::LIMIT).contains(&pcm.len()) || !pcm.len().is_multiple_of(2) {
        return None;
    }
    let forward: Vec<_> = pcm
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(i16::from_le_bytes)
        .collect();
    let reverse: Vec<_> = forward.iter().rev().copied().collect();
    let arrangements = [&forward[..], &reverse[..]];
    let mut scores = Vec::new();
    for (direction, &signal) in arrangements.iter().enumerate() {
        let length = signal.len().min(4096);
        let range = signal.len() - length;
        let mut starts = vec![0, range / 2, range];
        starts.dedup();
        for index in 0..TUNED_ORDERS.len() * TUNED_RETENTION.len() {
            let profile = tuned_profile(index)?;
            let mut cost = 0;
            for &start in &starts {
                let section = &signal[start..start + length];
                let (residuals, _) = collect_residuals(section, &[], profile, false)?;
                cost += estimated_meeting_bits(&residuals[residuals.len().min(512) / 2..]);
            }
            scores.push((cost, index, direction));
        }
    }
    scores.sort_unstable();
    let mut best = Vec::new();
    for (_, index, direction) in scores.into_iter().take(4) {
        let profile = tuned_profile(index)?;
        let signal = arrangements[direction];
        if let Some(lane) = encode_lane(
            signal,
            &[],
            profile,
            ceiling.checked_sub(2)?,
            PacketMode::Sector,
        ) {
            best.clear();
            best.extend_from_slice(&[MEETING_TUNED, (index | (direction << 7)) as u8]);
            best.extend(lane);
            ceiling = best.len();
        }
    }
    (!best.is_empty()).then_some(best)
}

fn encode_linked(pcm: &[u8], mut limit: usize) -> Option<Vec<u8>> {
    let (left, right): (Vec<_>, Vec<_>) = pcm
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&[a, b, c, d]| (i16::from_le_bytes([a, b]), i16::from_le_bytes([c, d])))
        .unzip();
    let mut best = Vec::new();
    for id in LINKED_PROFILES {
        if let Some([first, second]) =
            encode_linked_lanes(&left, &right, PROFILES[id], limit.checked_sub(6)?)
        {
            best = vec![LINKED_STEREO, id as u8];
            mix_repack::pair(&mut best, &first, &second);
            limit = best.len();
        }
    }
    (!best.is_empty()).then_some(best)
}

fn encode_linked_lanes(
    left: &[i16],
    right: &[i16],
    profile: Profile,
    mut remaining: usize,
) -> Option<[Vec<u8>; 2]> {
    let mut predictors = [Predictor::linked(profile, 1), Predictor::linked(profile, 0)];
    let mut streams = [Vec::new(), Vec::new()];
    let mut packets = [Vec::new(), Vec::new()];
    for start in (0..left.len()).step_by(PACKET) {
        packets.iter_mut().for_each(Vec::clear);
        for at in start..(start + PACKET).min(left.len()) {
            let a = predictors[0].step(left, right, at, |_| Some(left[at]))?.0;
            let b = predictors[1].step(right, left, at, |_| Some(right[at]))?.0;
            packets[0].push(fold(i32::from(left[at].wrapping_sub(a))));
            packets[1].push(fold(i32::from(right[at].wrapping_sub(b))));
        }
        for (stream, values) in streams.iter_mut().zip(&packets) {
            let ceiling = remaining.checked_sub(4)?;
            let encoded = codebook::pack_residuals(values, ceiling)?;
            if encoded.len() >= ceiling {
                return None;
            }
            remaining = ceiling - encoded.len();
            stream.extend_from_slice(&(encoded.len() as u32).to_le_bytes());
            stream.extend(encoded);
        }
    }
    Some(streams)
}

fn decode_linked(
    input: &[u8],
    frames: usize,
    profile: Profile,
    output: &mut Vec<u8>,
) -> Option<()> {
    let (mut first, mut second) = mix_repack::split(input)?;
    let mut left = Vec::with_capacity(frames);
    let mut right = Vec::with_capacity(frames);
    let mut predictors = [Predictor::linked(profile, 1), Predictor::linked(profile, 0)];
    let mut packets = [Vec::new(), Vec::new()];
    for start in (0..frames).step_by(PACKET) {
        let (a, rest_a) = mix_repack::split(first)?;
        let (b, rest_b) = mix_repack::split(second)?;
        first = rest_a;
        second = rest_b;
        let count = PACKET.min(frames - start);
        mix_repack::decode_mixer(a, count, 1, 40, &mut packets[0])?;
        mix_repack::decode_mixer(b, count, 1, 40, &mut packets[1])?;
        for (&a, &b) in packets[0].iter().zip(&packets[1]) {
            let error = |code| {
                (code <= u64::from(u16::MAX)).then(|| (code >> 1) as i16 ^ -((code & 1) as i16))
            };
            let a = error(a)?;
            let b = error(b)?;
            let (_, sample) =
                predictors[0].step(&left, &right, left.len(), |p| Some(p.wrapping_add(a)))?;
            left.push(sample);
            let (_, sample) =
                predictors[1].step(&right, &left, right.len(), |p| Some(p.wrapping_add(b)))?;
            right.push(sample);
        }
    }
    if !first.is_empty() || !second.is_empty() {
        return None;
    }
    for (a, b) in left.into_iter().zip(right) {
        output.extend_from_slice(&a.to_le_bytes());
        output.extend_from_slice(&b.to_le_bytes());
    }
    Some(())
}

pub(crate) fn repack(input: &[u8], pcm: &[u8], mode: PacketMode) -> Option<Vec<u8>> {
    let &[layout, id] = input.first_chunk::<2>()?;
    if layout == LINKED_STEREO {
        return None;
    }
    let profile = *PROFILES.get(usize::from(id))?;
    let limit = input.len();
    let mut output = vec![layout, id];
    if layout == 0 {
        let samples: Vec<_> = pcm
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(i16::from_le_bytes)
            .collect();
        output.extend(encode_lane(
            &samples,
            &[],
            profile,
            limit.checked_sub(2)?,
            mode,
        )?);
    } else {
        let (a, b): (Vec<_>, Vec<_>) = pcm
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&[a, b, c, d]| {
                let left = i16::from_le_bytes([a, b]);
                let right = i16::from_le_bytes([c, d]);
                if layout == 2 {
                    stereo::split(left, right, 3)
                } else {
                    (left, right)
                }
            })
            .unzip();
        let ceiling = limit.checked_sub(6)?;
        let first = encode_lane(&a, &[], profile, ceiling, mode)?;
        let second = encode_lane(&b, &a, profile, ceiling - first.len(), mode)?;
        mix_repack::pair(&mut output, &first, &second);
    }
    (output.len() < limit).then_some(output)
}

pub(crate) fn repack_difference(input: &[u8], pcm: &[u8]) -> Option<Vec<u8>> {
    let (&[layout, id], bytes) = input.split_first_chunk::<2>()?;
    if !matches!(layout, 1 | LINKED_STEREO) {
        return None;
    }
    let limit = input.len().checked_sub(7)?;
    let (left, difference): (Vec<_>, Vec<_>) = pcm
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&[a, b, c, d]| {
            let left = i16::from_le_bytes([a, b]);
            (left, i16::from_le_bytes([c, d]).wrapping_sub(left))
        })
        .unzip();
    let converted;
    let (first_id, anchor) = if layout == 1 {
        (id, mix_repack::split(bytes)?.0)
    } else {
        converted = encode_lane(&left, &[], PROFILES[13], limit, PacketMode::Sector)?;
        (13, converted.as_slice())
    };
    let mut best = Vec::new();
    let mut ceiling = limit.checked_sub(anchor.len())?;
    for id in DIFFERENCE_PROFILES {
        if let Some(lane) = encode_lane(
            &difference,
            &left,
            PROFILES[id],
            ceiling,
            PacketMode::Sector,
        ) {
            ceiling = lane.len();
            best = vec![DIFFERENCE_STEREO, first_id, id as u8];
            mix_repack::pair(&mut best, anchor, &lane);
        }
    }
    (!best.is_empty()).then_some(best)
}

fn transfer_features(anchor: &[i16], at: usize, radius: usize, row: &mut [i32]) {
    let read = |position: isize| {
        anchor
            .get(position as usize)
            .map_or(0, |&value| i32::from(value))
    };
    let start = at as isize - radius as isize - 1;
    row[0] = i32::from(anchor[at]);
    let mut last = read(start);
    for (i, cell) in row[1..].iter_mut().enumerate() {
        let next = read(start + 1 + i as isize);
        *cell = next - last;
        last = next;
    }
}

fn read_transfer(data: &mut &[u8]) -> Option<(usize, Vec<i64>)> {
    let (&index, rest) = data.split_first()?;
    let radius = *TRANSFER_RADII.get(usize::from(index))?;
    let (table, rest) = rest.split_at_checked((2 * radius + 2) * 4)?;
    *data = rest;
    let coefficients: Vec<_> = table
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(|bytes| i64::from(i32::from_le_bytes(bytes)))
        .collect();
    if coefficients
        .iter()
        .any(|&value| !(-(8 << SHIFT)..=(8 << SHIFT)).contains(&value))
    {
        return None;
    }
    Some((radius, coefficients))
}

fn transfer_value(row: &[i32], weights: &[i64]) -> i16 {
    let value: i64 = row
        .iter()
        .zip(weights)
        .map(|(&a, &b)| i64::from(a) * b)
        .sum();
    ((value + (1 << (SHIFT - 1))) >> SHIFT) as i16
}

fn fit_transfer(anchor: &[i16], target: &[i16], radius: usize) -> Vec<i64> {
    let dimensions = 2 * radius + 2;
    let mut fit = Stats::new(dimensions);
    let mut row = [0; 66];
    let row = &mut row[..dimensions];
    let solver = Profile {
        stride: 4,
        iterations: 0,
        ..ORDER_192
    };
    for _ in 0..3 {
        let mut batch = Stats::new(dimensions);
        for at in (0..anchor.len()).step_by(4) {
            transfer_features(anchor, at, radius, row);
            let error = i64::from(target[at]) - i64::from(transfer_value(row, &fit.weights));
            let weight = reliability(error.abs() + 3, 2).min(4096);
            batch.observe(row, i32::from(target[at]), weight);
        }
        fit.refit(&batch, 0, solver);
    }
    fit.weights
}

pub(crate) fn repack_transfer(input: &[u8], pcm: &[u8]) -> Option<Vec<u8>> {
    let (&[DIFFERENCE_STEREO, first_id, side_id], data) = input.split_first_chunk::<3>()? else {
        return None;
    };
    let (anchor, _) = mix_repack::split(data)?;
    let profile = *PROFILES.get(usize::from(side_id))?;
    let (left, difference): (Vec<_>, Vec<_>) = pcm
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&[a, b, c, d]| {
            let left = i16::from_le_bytes([a, b]);
            (left, i16::from_le_bytes([c, d]).wrapping_sub(left))
        })
        .unzip();
    let mut limit = input.len();
    let mut best = Vec::new();
    for (index, radius) in TRANSFER_RADII.into_iter().enumerate() {
        let weights = fit_transfer(&left, &difference, radius);
        let overhead = 8 + anchor.len() + 4 * weights.len();
        let Some(ceiling) = limit.checked_sub(overhead) else {
            continue;
        };
        let mut row = [0; 66];
        let adjusted: Vec<_> = difference
            .iter()
            .enumerate()
            .map(|(at, &value)| {
                transfer_features(&left, at, radius, &mut row[..weights.len()]);
                value.wrapping_sub(transfer_value(&row[..weights.len()], &weights))
            })
            .collect();
        if let Some(lane) = encode_lane(&adjusted, &left, profile, ceiling, PacketMode::Sector) {
            best = vec![TRANSFER_STEREO, first_id, side_id, index as u8];
            for coefficient in weights {
                best.extend_from_slice(&(coefficient as i32).to_le_bytes());
            }
            mix_repack::pair(&mut best, anchor, &lane);
            limit = best.len();
        }
    }
    (!best.is_empty()).then_some(best)
}

pub(crate) fn recode_very_wide(input: &[u8], pcm: &[u8]) -> Option<Vec<u8>> {
    let (&[1, 14], data) = input.split_first_chunk::<2>()? else {
        return None;
    };
    let (first, second) = mix_repack::split(data)?;
    let (left, right): (Vec<_>, Vec<_>) = pcm
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&[a, b, c, d]| (i16::from_le_bytes([a, b]), i16::from_le_bytes([c, d])))
        .unzip();
    let mut output = vec![WIDE_STEREO, 14, 14];
    let profile = PROFILES[VERY_WIDE_PROFILE];
    let mut chosen = [first.to_vec(), second.to_vec()];
    for (lane, (signal, anchor)) in [(&left[..], &[][..]), (&right[..], &left[..])]
        .into_iter()
        .enumerate()
    {
        let (symbols, hints) = collect_residuals(signal, anchor, profile, true)?;
        let mut budget = chosen[lane].len();
        if let Some(candidate) = fixed_entropy_packets(&symbols, &hints, budget, &[0, 1, 6, 8]) {
            budget = candidate.len();
            chosen[lane] = candidate;
            output[lane + 1] = VERY_WIDE_PROFILE as u8;
        }
        if let Some(candidate) = residual_dictionary::encode(&symbols, budget) {
            chosen[lane] = candidate;
            output[lane + 1] = VERY_WIDE_PROFILE as u8;
        }
    }
    mix_repack::pair(&mut output, &chosen[0], &chosen[1]);
    (output.len() < input.len()).then_some(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switched_meeting_predictors_reconstruct_one_pcm_history() {
        let pcm: Vec<_> = (0..2215)
            .flat_map(|i| ((i % 252) as i16 - 126).to_le_bytes())
            .collect();
        let compressed = encode_meeting_switch(&pcm).unwrap();
        let mut decoded = Vec::new();
        assert!(decode(&compressed, pcm.len(), &mut decoded, 63).is_none());
        assert_eq!(decode(&compressed, pcm.len(), &mut decoded, 64), Some(()));
        assert_eq!(decoded, pcm);
        let mut selectors = Vec::new();
        write_selectors(&[0, 4, 2, 3, 1], &mut selectors);
        assert_eq!(
            read_selectors(5, &mut selectors.as_slice()),
            Some(vec![0, 4, 2, 3, 1])
        );
        selectors[0] |= 7;
        assert!(read_selectors(5, &mut selectors.as_slice()).is_none());
    }

    #[test]
    fn softer_meeting_mixtures_restore_and_reject_invalid_selectors() {
        let pcm: Vec<_> = (0..1759)
            .flat_map(|i| ((i % 417) as i16 - 208 + ((3 * i) % 17) as i16).to_le_bytes())
            .collect();
        let compressed = encode_meeting_mixture(&pcm).unwrap();
        let mut decoded = Vec::new();
        assert!(decode(&compressed, pcm.len(), &mut decoded, 66).is_none());
        assert_eq!(decode(&compressed, pcm.len(), &mut decoded, 67), Some(()));
        assert_eq!(decoded, pcm);
        let mut corrupt = compressed;
        corrupt[3] |= 31;
        assert!(decode(&corrupt, pcm.len(), &mut decoded, 67).is_none());
    }

    #[test]
    fn learned_distribution_restores_base_mixture_and_requires_v68() {
        let pcm: Vec<_> = (0..1109)
            .flat_map(|i| ((i % 113) as i16 - 56).to_le_bytes())
            .collect();
        let mut base = vec![MEETING_MIXTURE, 1, 0];
        write_selector_bits(&[0, 12, 18], 5, &mut base);
        base.resize(pcm.len() + 1024, 0);
        let mut model = vec![0, 1, 1, 0, 0, 0];
        model.resize(model.len() + 78 + 3 + 1, 0);
        let payload = recode_meeting_distribution(&base, &pcm, &model, 68).unwrap();
        let mut restored = Vec::new();
        assert!(decode(&payload, pcm.len(), &mut restored, 67).is_none());
        assert_eq!(decode(&payload, pcm.len(), &mut restored, 68), Some(()));
        assert_eq!(restored, pcm);
        assert!(decode(&payload[..payload.len() - 1], pcm.len(), &mut restored, 68).is_none());
        let packed = pack_meeting_distribution(&payload, pcm.len() / 2).unwrap();
        assert!(packed.len() < payload.len());
        assert!(decode(&packed, pcm.len(), &mut restored, 68).is_none());
        assert_eq!(decode(&packed, pcm.len(), &mut restored, 69), Some(()));
        assert_eq!(restored, pcm);
        let precise = recode_meeting_distribution(&base, &pcm, &model, 70).unwrap();
        assert!(decode(&precise, pcm.len(), &mut restored, 69).is_none());
        assert_eq!(decode(&precise, pcm.len(), &mut restored, 70), Some(()));
        assert_eq!(restored, pcm);
        let gated = recode_meeting_distribution(&base, &pcm, &model, 71).unwrap();
        assert_eq!(gated[0], MEETING_EXPERTS);
        assert!(decode(&gated, pcm.len(), &mut restored, 70).is_none());
        assert_eq!(decode(&gated, pcm.len(), &mut restored, 71), Some(()));
        assert_eq!(restored, pcm);
    }

    #[test]
    fn feedback_repack_requires_v73() {
        let pcm: Vec<_> = (0..4096)
            .flat_map(|i| ((i % 3) as i16 - 1).to_le_bytes())
            .collect();
        let mut base = vec![MEETING_MIXTURE, 1, 0];
        write_selector_bits(&[0; 8], 5, &mut base);
        base.resize(pcm.len() + 1024, 0);
        let mut model = vec![1, 2, 1, 5, 6, 7];
        model.resize(6 + 2 * (95 + 2 + 6) + 1, 0);
        let gate = recode_meeting_distribution(&base, &pcm, &model, 71).unwrap();
        let size = usize::from(u16::from_le_bytes([gate[2], gate[3]]));
        let stored = usize::from(u16::from_le_bytes([gate[4], gate[5]]));
        let plain = residual_dictionary::decompress(&gate[6..6 + stored], size).unwrap();
        let packed = meeting_metadata::pack(&plain, pcm.len() / 2).unwrap();
        let mut v72 = vec![MEETING_STRUCTURED, MEETING_MIXTURE, gate[2], gate[3]];
        v72.extend((packed.len() as u16).to_le_bytes());
        v72.extend(packed);
        v72.extend_from_slice(&gate[6 + stored..]);
        let mut restored = Vec::new();
        assert!(decode(&v72, pcm.len(), &mut restored, 71).is_none());
        decode(&v72, pcm.len(), &mut restored, 72).unwrap();
        assert_eq!(restored, pcm);
        // Pad the source so the test also exercises refinement of small records.
        v72.resize(v72.len() + 512, 0);
        let v73 = recode_feedback(&v72, &pcm, None).unwrap();
        assert!(decode(&v73, pcm.len(), &mut restored, 72).is_none());
        decode(&v73, pcm.len(), &mut restored, 73).unwrap();
        assert_eq!(restored, pcm);
        let v74 = recode_feedback(&v72, &pcm, Some(&[1; 62])).unwrap();
        assert!(decode(&v74, pcm.len(), &mut restored, 73).is_none());
        decode(&v74, pcm.len(), &mut restored, 74).unwrap();
        assert_eq!(restored, pcm);
        let v75 = recode_feedback(&v72, &pcm, Some(&[1; 136])).unwrap();
        assert!(decode(&v75, pcm.len(), &mut restored, 74).is_none());
        decode(&v75, pcm.len(), &mut restored, 75).unwrap();
        assert_eq!(restored, pcm);
        let v76 = recode_feedback(&v72, &pcm, Some(&[1; 341])).unwrap();
        assert!(decode(&v76, pcm.len(), &mut restored, 75).is_none());
        decode(&v76, pcm.len(), &mut restored, 76).unwrap();
        assert_eq!(restored, pcm);
        v72.resize(v72.len() + 512, 0);
        let mut spec = vec![1; 849];
        spec[617] = 63;
        let mut extended = spec.clone();
        extended.extend([1; 56]);
        // The all-ones weights are deliberately untrained. Allow the raw PCM
        // size for this synthetic round trip, then exercise the exact cutoff.
        let mut budget = v72.clone();
        budget.resize(pcm.len(), 0);
        let v82 = recode_feedback(&budget, &pcm, Some(&extended)).unwrap();
        assert!(v82.len() >= v72.len());
        assert!(recode_feedback(&budget[..v82.len() + 1], &pcm, Some(&extended)).is_some());
        assert!(recode_feedback(&budget[..v82.len()], &pcm, Some(&extended)).is_none());
        assert!(decode(&v82, pcm.len(), &mut restored, 81).is_none());
        decode(&v82, pcm.len(), &mut restored, 82).unwrap();
        assert_eq!(restored, pcm);
        let mut v83 = pack_weights(v82, &extended).unwrap();
        assert!(decode(&v83, pcm.len(), &mut restored, 82).is_none());
        decode(&v83, pcm.len(), &mut restored, 83).unwrap();
        assert_eq!(restored, pcm);
        let start = weights_offset(&v83);
        v83[start..start + 2].fill(255);
        assert!(decode(&v83, pcm.len(), &mut restored, 83).is_none());
        let mut model = vec![1; 49];
        model.extend(&extended);
        let v84 = recode_aligned(&budget, &pcm, &model).unwrap();
        assert!(decode(&v84, pcm.len(), &mut restored, 83).is_none());
        decode(&v84, pcm.len(), &mut restored, 84).unwrap();
        assert_eq!(restored, pcm);
        let mut enhanced = vec![0; 119];
        enhanced[0] = 58;
        enhanced.extend(&model);
        let v85 = recode_energy(&budget, &pcm, &enhanced).unwrap();
        assert!(decode(&v85, pcm.len(), &mut restored, 84).is_none());
        decode(&v85, pcm.len(), &mut restored, 85).unwrap();
        assert_eq!(restored, pcm);
        let v86 = recode_extended(&budget, &pcm, &enhanced).unwrap();
        assert!(decode(&v86, pcm.len(), &mut restored, 85).is_none());
        decode(&v86, pcm.len(), &mut restored, 86).unwrap();
        assert_eq!(restored, pcm);
        let v87 = repack_hierarchy(v86, pcm.len() / 2).unwrap();
        decode(&v87, pcm.len(), &mut restored, 87).unwrap();
        assert_eq!(restored, pcm);
        let mut extra = vec![1, 8, 3, 93, 1, 1, 10, 4, 50, 255];
        extra.extend(&enhanced);
        let v88 = recode_pairs(&budget, &pcm, &extra, 88).unwrap();
        assert!(decode(&v88, pcm.len(), &mut restored, 87).is_none());
        decode(&v88, pcm.len(), &mut restored, 88).unwrap();
        assert_eq!(restored, pcm);
        extra[3] = 94;
        assert!(recode_pairs(&budget, &pcm, &extra, 88).is_none());
        extra[3] = 193;
        let v89 = recode_pairs(&budget, &pcm, &extra, 89).unwrap();
        assert!(decode(&v89, pcm.len(), &mut restored, 88).is_none());
        decode(&v89, pcm.len(), &mut restored, 89).unwrap();
        assert_eq!(restored, pcm);
        let mut tree = vec![1, 193, 111, 255, 3, 0];
        tree.extend_from_slice(&extra);
        let v91 = recode_pairs(&budget, &pcm, &tree, 91).unwrap();
        assert!(decode(&v91, pcm.len(), &mut restored, 89).is_none());
        decode(&v91, pcm.len(), &mut restored, 91).unwrap();
        assert_eq!(restored, pcm);
        for mode in 1..=3 {
            let mut pol = vec![mode];
            if mode > 1 {
                pol.extend([1, 6, 239, 127, 1, 8, 35, 255]);
            }
            pol.extend_from_slice(&tree);
            let v92 = recode_pairs(&budget, &pcm, &pol, 92).unwrap();
            assert!(decode(&v92, pcm.len(), &mut restored, 91).is_none());
            decode(&v92, pcm.len(), &mut restored, 92).unwrap();
            assert_eq!(restored, pcm);
            let mut latent = vec![3, 6, 0, 1, 7, 30, 35, 249];
            latent.extend_from_slice(&pol);
            let v93 = recode_pairs(&budget, &pcm, &latent, 93).unwrap();
            assert!(decode(&v93, pcm.len(), &mut restored, 92).is_none());
            decode(&v93, pcm.len(), &mut restored, 93).unwrap();
            assert_eq!(restored, pcm);
            for (base, model) in [(92, &pol), (93, &latent)] {
                let mut burg = vec![base, 2, 7, 0, 18, 126, 250, 1, 8, 71, 5];
                burg.extend_from_slice(model);
                let v94 = recode_pairs(&budget, &pcm, &burg, 94).unwrap();
                assert!(decode(&v94, pcm.len(), &mut restored, 93).is_none());
                decode(&v94, pcm.len(), &mut restored, 94).unwrap();
                assert_eq!(restored, pcm);
                let mut mix = vec![94, 1, 7, 0, 3, 2, 1, 8, 9, 35, 1];
                mix.extend_from_slice(&burg);
                let v95 = recode_pairs(&budget, &pcm, &mix, 95).unwrap();
                assert!(decode(&v95, pcm.len(), &mut restored, 94).is_none());
                decode(&v95, pcm.len(), &mut restored, 95).unwrap();
                assert_eq!(restored, pcm);
                let mut online = vec![2, 6, 0, 21, 14, 90, 1, 5, 15, 21];
                online.extend_from_slice(&mix);
                let mut fusion = vec![2, 6, 16, 23, 45, 99, 1, 5, 35, 66];
                fusion.extend_from_slice(&mix);
                let mut expert = vec![3, 6, 46, 23, 62, 99, 81, 88, 1, 5, 70, 66];
                expert.extend_from_slice(&mix);
                let mut delay = vec![3, 6, 82, 23, 96, 99, 117, 88, 1, 5, 104, 66];
                delay.extend_from_slice(&mix);
                let mut zero = vec![4, 235, 0, 8, 0, 5, 252];
                zero.extend_from_slice(&delay);
                let v100 = recode_pairs(&budget, &pcm, &zero, 100).unwrap();
                let end = weights_offset(&v100);
                let plain = meeting_metadata::unpack(
                    &v100[6..end],
                    usize::from(u16::from_le_bytes([v100[2], v100[3]])),
                    pcm.len() / 2,
                )
                .unwrap();
                let packed = meeting_metadata::pack_modes(&plain, pcm.len() / 2, 24..64).unwrap();
                let mut v101 = v100[..4].to_vec();
                v101.extend((packed.len() as u16).to_le_bytes());
                v101.extend(packed);
                v101.extend(&v100[end..]);
                assert!(decode(&v101, pcm.len(), &mut restored, 100).is_none());
                decode(&v101, pcm.len(), &mut restored, 101).unwrap();
                assert_eq!(restored, pcm);
                assert!(decode(&v100, pcm.len(), &mut restored, 99).is_none());
                decode(&v100, pcm.len(), &mut restored, 100).unwrap();
                assert_eq!(restored, pcm);
                zero[0] = 31;
                assert!(recode_pairs(&budget, &pcm, &zero, 100).is_none());
                let v99 = recode_pairs(&budget, &pcm, &delay, 99).unwrap();
                assert!(decode(&v99, pcm.len(), &mut restored, 98).is_none());
                decode(&v99, pcm.len(), &mut restored, 99).unwrap();
                assert_eq!(restored, pcm);
                delay[2] = 118;
                assert!(recode_pairs(&budget, &pcm, &delay, 99).is_none());
                let v98 = recode_pairs(&budget, &pcm, &expert, 98).unwrap();
                assert!(decode(&v98, pcm.len(), &mut restored, 97).is_none());
                decode(&v98, pcm.len(), &mut restored, 98).unwrap();
                assert_eq!(restored, pcm);
                expert[2] = 82;
                assert!(recode_pairs(&budget, &pcm, &expert, 98).is_none());
                let v97 = recode_pairs(&budget, &pcm, &fusion, 97).unwrap();
                assert!(decode(&v97, pcm.len(), &mut restored, 96).is_none());
                decode(&v97, pcm.len(), &mut restored, 97).unwrap();
                assert_eq!(restored, pcm);
                fusion[2] = 46;
                assert!(recode_pairs(&budget, &pcm, &fusion, 97).is_none());
                let v96 = recode_pairs(&budget, &pcm, &online, 96).unwrap();
                assert!(decode(&v96, pcm.len(), &mut restored, 95).is_none());
                decode(&v96, pcm.len(), &mut restored, 96).unwrap();
                assert_eq!(restored, pcm);
                for (i, bad) in [(0, 17), (1, 31), (2, 16)] {
                    let mut invalid = online.clone();
                    invalid[i] = bad;
                    assert!(recode_pairs(&budget, &pcm, &invalid, 96).is_none());
                }
                for (i, bad) in [(0, 95), (1, 33), (2, 31), (3, 36)] {
                    let mut invalid = mix.clone();
                    invalid[i] = bad;
                    assert!(recode_pairs(&budget, &pcm, &invalid, 95).is_none());
                }
                for (i, bad) in [(0, 94), (1, 33), (2, 31), (3, 128)] {
                    let mut invalid = burg.clone();
                    invalid[i] = bad;
                    assert!(recode_pairs(&budget, &pcm, &invalid, 94).is_none());
                }
            }
            for (i, bad) in [(0, 0), (0, 33), (1, 31), (2, 36)] {
                let mut invalid = latent.clone();
                invalid[i] = bad;
                assert!(recode_pairs(&budget, &pcm, &invalid, 93).is_none());
            }
            if mode > 1 {
                for (i, bad) in [(0, 4), (1, 33), (2, 31), (3, 240)] {
                    let mut invalid = pol.clone();
                    invalid[i] = bad;
                    assert!(recode_pairs(&budget, &pcm, &invalid, 92).is_none());
                }
            }
        }
        for (index, bad) in [(0, 9), (1, 194), (2, 127), (2, 128), (5, 9)] {
            let mut invalid_tree = tree.clone();
            invalid_tree[index] = bad;
            assert!(recode_pairs(&budget, &pcm, &invalid_tree, 91).is_none());
        }
        for end in 0..6 {
            assert!(recode_pairs(&budget, &pcm, &tree[..end], 91).is_none());
        }
        extra[3] = 194;
        assert!(recode_pairs(&budget, &pcm, &extra, 89).is_none());
        enhanced[1] = 31;
        assert!(recode_energy(&budget, &pcm, &enhanced).is_none());
        model[0] = 31;
        assert!(recode_aligned(&budget, &pcm, &model).is_none());
        extended[849] = 31;
        assert!(recode_feedback(&budget, &pcm, Some(&extended)).is_none());
        let v81 = recode_feedback(&v72, &pcm, Some(&spec)).unwrap();
        assert!(decode(&v81, pcm.len(), &mut restored, 80).is_none());
        decode(&v81, pcm.len(), &mut restored, 81).unwrap();
        assert_eq!(restored, pcm);
        spec[617] = 64;
        assert!(recode_feedback(&v72, &pcm, Some(&spec)).is_none());
        let v80 = recode_feedback(&v72, &pcm, Some(&[1; 650])).unwrap();
        assert!(decode(&v80, pcm.len(), &mut restored, 79).is_none());
        decode(&v80, pcm.len(), &mut restored, 80).unwrap();
        assert_eq!(restored, pcm);
        let v79 = recode_feedback(&v72, &pcm, Some(&[1; 617])).unwrap();
        assert!(decode(&v79, pcm.len(), &mut restored, 78).is_none());
        decode(&v79, pcm.len(), &mut restored, 79).unwrap();
        assert_eq!(restored, pcm);
        let v78 = recode_feedback(&v72, &pcm, Some(&[1; 584])).unwrap();
        assert!(decode(&v78, pcm.len(), &mut restored, 77).is_none());
        decode(&v78, pcm.len(), &mut restored, 78).unwrap();
        assert_eq!(restored, pcm);
        restored.clear();
        let v77 = recode_feedback(&v72, &pcm, Some(&[1; 535])).unwrap();
        assert!(decode(&v77, pcm.len(), &mut restored, 76).is_none());
        decode(&v77, pcm.len(), &mut restored, 77).unwrap();
        assert!(decode(&v76[..v76.len() - 1], pcm.len(), &mut Vec::new(), 76).is_none());
        assert_eq!(restored, pcm);
    }

    #[test]
    fn guided_switch_packet_requires_version_65_and_restores_samples() {
        let samples: Vec<_> = (0..2215).map(|i| ((i % 252) as i16) - 126).collect();
        let pcm: Vec<_> = samples
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let (values, hints) =
            collect_residuals(&samples, &[], PROFILES[SWITCH_PROFILES[0]], true).unwrap();
        let mut packet = vec![SECTOR_PACKET];
        sector_mixer::encode_guided(&values, 13, &hints, &mut packet).unwrap();
        let mut payload = vec![MEETING_SWITCH, 0, 2];
        write_selectors(&[0, 0, 0], &mut payload);
        payload.extend_from_slice(&(packet.len() as u32).to_le_bytes());
        payload.extend(packet);
        let mut restored = Vec::new();
        assert!(decode(&payload, pcm.len(), &mut restored, 64).is_none());
        assert_eq!(decode(&payload, pcm.len(), &mut restored, 65), Some(()));
        assert_eq!(restored, pcm);
        payload.pop();
        assert!(decode(&payload, pcm.len(), &mut restored, 65).is_none());
    }

    #[test]
    fn cascade_switch_restores_different_predictors_and_extreme_samples() {
        let samples: Vec<_> = (0..2241)
            .map(|i| ((i * 39_014 + i * i * 11) % 65_536) as i16)
            .collect();
        let pcm: Vec<_> = samples
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let mut source = vec![MEETING_SWITCH, 0, 0];
        write_selectors(&[4, 0, 3], &mut source);
        // Give the encoder enough space to exercise the new layout even on noise.
        source.resize(pcm.len() + 4096, 0);
        let candidate = recode_meeting_switch_entropy(&source, &pcm, true).unwrap();
        let mut restored = Vec::new();
        assert!(decode(&candidate, pcm.len(), &mut restored, 65).is_none());
        assert_eq!(decode(&candidate, pcm.len(), &mut restored, 66), Some(()));
        assert_eq!(restored, pcm);
    }

    #[test]
    fn wrapped_bias_packets_keep_base_prediction_synchronized() {
        let pcm: Vec<_> = (0..435).map(|i| (i * 7911) as i16).collect();
        let (codes, _) = collect_residuals(&pcm, &[], MEETING_16, false).unwrap();
        for mode in 0..3 {
            let mut bias = residual_bias::Bias::new(residual_bias::Mode::from_id(mode).unwrap());
            let values: Vec<_> = pcm
                .iter()
                .zip(&codes)
                .map(|(&x, &code)| {
                    let error = (code >> 1) as i16 ^ -((code & 1) as i16);
                    fold(i32::from(bias.step(x.wrapping_sub(error), error, false)))
                })
                .collect();
            let mut lane = vec![0, 0, 0, 0, BIAS_SELECTOR, mode, 1];
            lane.extend(meeting_histogram::encode(&values, 3).unwrap());
            assert!(decode_lane(&lane, &[], pcm.len(), MEETING_16, 62).is_none());
            assert_eq!(
                decode_lane(&lane, &[], pcm.len(), MEETING_16, 63),
                Some(pcm.clone())
            );
        }
    }

    #[test]
    fn signed_interval_meeting_packets_require_v57() {
        let pcm: Vec<_> = (0..391).map(|i| (i * 7911) as i16).collect();
        let (codes, hints) = collect_residuals(&pcm, &[], MEETING_16, true).unwrap();
        for setting in [9, 10, 11, 12, 13, 14] {
            let mut packet = vec![SECTOR_PACKET];
            sector_mixer::encode_guided(&codes, setting, &hints, &mut packet).unwrap();
            let mut lane = (packet.len() as u32).to_le_bytes().to_vec();
            lane.extend(packet);
            let version = if setting >= 12 { 62 } else { 57 };
            assert!(decode_lane(&lane, &[], pcm.len(), MEETING_16, version - 1).is_none());
            assert_eq!(
                decode_lane(&lane, &[], pcm.len(), MEETING_16, version),
                Some(pcm.clone())
            );
        }
    }

    #[test]
    fn tuned_meeting_profile_decodes_with_stored_direction() {
        let pcm: Vec<_> = (0..437).map(|i| (i * 7911) as i16).collect();
        let expected: Vec<_> = pcm.iter().flat_map(|x| x.to_le_bytes()).collect();
        let reverse: Vec<_> = pcm.iter().rev().copied().collect();
        let lane = encode_lane(
            &reverse,
            &[],
            tuned_profile(3).unwrap(),
            usize::MAX,
            PacketMode::Standard,
        )
        .unwrap();
        let mut record = vec![MEETING_TUNED, 128 | 3];
        record.extend(lane);
        let mut decoded = Vec::new();
        assert!(decode(&record, expected.len(), &mut decoded, 59).is_none());
        assert_eq!(decode(&record, expected.len(), &mut decoded, 60), Some(()));
        assert_eq!(decoded, expected);
        record[1] = 127;
        assert!(decode(&record, expected.len(), &mut decoded, 60).is_none());
    }

    #[test]
    fn meeting_sections_invert_mixed_directions_and_odd_split() {
        let pcm: Vec<_> = (0..439).map(|i| (i * 7911) as i16).collect();
        let mut record = vec![MEETING_SECTIONS, 0, 2];
        for (direction, chunk) in [(0, &pcm[..219]), (1, &pcm[219..])] {
            let mut segment = chunk.to_vec();
            if direction == 1 {
                segment.reverse();
            }
            let lane =
                encode_lane(&segment, &[], PROFILES[0], usize::MAX, PacketMode::Standard).unwrap();
            record.push(direction);
            record.extend_from_slice(&(lane.len() as u32).to_le_bytes());
            record.extend(lane);
        }
        let expected: Vec<_> = pcm.iter().flat_map(|x| x.to_le_bytes()).collect();
        let mut decoded = Vec::new();
        assert!(decode(&record, expected.len(), &mut decoded, 58).is_none());
        assert_eq!(decode(&record, expected.len(), &mut decoded, 59), Some(()));
        assert_eq!(decoded, expected);
        record[3] = 2;
        assert!(decode(&record, expected.len(), &mut decoded, 59).is_none());
    }

    #[test]
    fn meeting_layout_restores_forward_and_reverse_and_requires_v57() {
        let original: Vec<_> = (0..437).map(|i| (i * 7911) as i16).collect();
        let expected: Vec<_> = original.iter().flat_map(|x| x.to_le_bytes()).collect();
        for layout in [MEETING_FORWARD, MEETING_REVERSE] {
            let mut pcm = original.clone();
            if layout == MEETING_REVERSE {
                pcm.reverse();
            }
            let lane = encode_lane(&pcm, &[], MEETING_16, usize::MAX, PacketMode::Sector).unwrap();
            let mut record = vec![layout, MEETING_FIRST_PROFILE as u8];
            record.extend(lane);
            let mut reconstructed = Vec::new();
            assert!(decode(&record, expected.len(), &mut reconstructed, 56).is_none());
            assert_eq!(
                decode(&record, expected.len(), &mut reconstructed, 57),
                Some(())
            );
            assert_eq!(reconstructed, expected);
            assert!(decode(&record, expected.len() - 1, &mut reconstructed, 57).is_none());
        }
    }

    #[test]
    fn activity_refits_remain_synchronized_across_scale_changes() {
        let pcm: Vec<_> = (0..8192)
            .map(|i| {
                if i % 384 < 192 {
                    (i % 7) as i16
                } else {
                    (i * 7911) as i16
                }
            })
            .collect();
        let expected: Vec<_> = pcm.iter().flat_map(|x| x.to_le_bytes()).collect();
        let lane = encode_lane(
            &pcm,
            &[],
            PROFILES[MEETING_REGIME_PROFILE],
            usize::MAX,
            PacketMode::Standard,
        )
        .unwrap();
        let mut record = vec![MEETING_FORWARD, MEETING_REGIME_PROFILE as u8];
        record.extend(lane);
        let mut reconstructed = Vec::new();
        assert!(decode(&record, expected.len(), &mut reconstructed, 57).is_none());
        assert_eq!(
            decode(&record, expected.len(), &mut reconstructed, 58),
            Some(())
        );
        assert_eq!(reconstructed, expected);
    }

    #[test]
    fn waveform_guided_entropy_restores_causal_predictions() {
        let pcm: Vec<_> = (0..137).map(|i| (i * 791) as i16).collect();
        let mut predictor = Predictor::new(PROFILES[0], false);
        let mut expected = Vec::new();
        let mut hints = Vec::new();
        for (i, &value) in pcm.iter().enumerate() {
            let (forecast, _) = predictor.step(&pcm, &[], i, |_| Some(value)).unwrap();
            expected.push(fold(i32::from(value.wrapping_sub(forecast))));
            hints.push(waveform_hint(&pcm, &[], i, forecast));
        }
        let mut payload = vec![SECTOR_PACKET];
        sector_mixer::encode_guided(&expected, 6, &hints, &mut payload).unwrap();
        let mut encoded = (payload.len() as u32).to_le_bytes().to_vec();
        encoded.extend(payload);
        assert_eq!(
            decode_lane(&encoded, &[], pcm.len(), PROFILES[0], 48),
            Some(pcm.clone())
        );
        assert!(decode_lane(&encoded, &[], pcm.len(), PROFILES[0], 47).is_none());
        assert!(
            decode_lane(
                &encoded[..encoded.len() - 1],
                &[],
                pcm.len(),
                PROFILES[0],
                48
            )
            .is_none()
        );
        let mut payload = vec![SECTOR_PACKET];
        sector_mixer::encode_guided(&expected, 8, &hints, &mut payload).unwrap();
        let mut extended = vec![0, 0, 0, 0, 1];
        extended.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        extended.extend(payload);
        assert!(decode_lane(&extended, &[], pcm.len(), PROFILES[0], 50).is_none());
        assert_eq!(
            decode_lane(&extended, &[], pcm.len(), PROFILES[0], 51),
            Some(pcm)
        );
    }

    #[test]
    fn linked_stereo_prediction_is_synchronized_across_channels() {
        let expected: Vec<_> = (0..531)
            .flat_map(|i| {
                let a = ((i * 1249) ^ (i * 117)) as i16;
                let b = a.wrapping_add((i % 7) as i16 - 3);
                [a, b].into_iter().flat_map(i16::to_le_bytes)
            })
            .collect();
        let stored = encode_linked(&expected, expected.len() * 2).unwrap();
        let mut restored = Vec::new();
        let profile = PROFILES[usize::from(stored[1])];
        assert!(decode_linked(&stored[2..], 531, profile, &mut restored).is_some());
        assert_eq!(restored, expected);
        assert!(
            decode_linked(&stored[2..stored.len() - 1], 531, profile, &mut Vec::new()).is_none()
        );
    }

    #[test]
    fn packet_sample_map_round_trips_and_requires_v45() {
        let mut state = 7u32;
        let sparse: Vec<_> = (0..2048)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((state >> 28) as i16 - 8) * 2048
            })
            .collect();
        let ordinary = encode_lane(&sparse, &[], PROFILES[0], 8192, PacketMode::Standard).unwrap();
        let mapped = encode_lane(
            &sparse,
            &[],
            PROFILES[0],
            ordinary.len(),
            PacketMode::Mapped,
        )
        .unwrap();
        assert_eq!(mapped[4], MAPPED_PACKET);
        assert!(mapped.len() < ordinary.len());
        assert_eq!(
            decode_lane(&mapped, &[], sparse.len(), PROFILES[0], 45),
            Some(sparse.clone())
        );
        assert!(decode_lane(&mapped, &[], sparse.len(), PROFILES[0], 44).is_none());
    }

    #[test]
    fn weighted_refits_are_synchronized_on_a_stereo_lane() {
        let signal: Vec<_> = (0..2501).map(|t| ((t * 1417) ^ (t * 71)) as i16).collect();
        let anchor: Vec<_> = signal.iter().map(|&x| x.wrapping_add(13)).collect();
        for profile in PROFILES {
            let stored = encode_lane(
                &signal,
                &anchor,
                profile,
                4 * signal.len(),
                PacketMode::Standard,
            )
            .unwrap();
            assert_eq!(
                decode_lane(&stored, &anchor, signal.len(), profile, 44),
                Some(signal.clone())
            );
            assert!(
                decode_lane(
                    &stored[..stored.len() - 1],
                    &anchor,
                    signal.len(),
                    profile,
                    44
                )
                .is_none()
            );
        }
    }
}
