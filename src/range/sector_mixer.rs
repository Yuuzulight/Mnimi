//! Signed-magnitude arithmetic coding with learned and geometric context models.

use std::sync::OnceLock;

use super::{Counts, Decoder, Encoder, MAX_CODE};

const TOTAL: u32 = 4096;
const SLOTS: usize = 1 << 14;
const EXPERTS: usize = 6;
const RATES: [u32; EXPERTS] = [7, 6, 5, 5, 6, 5];
pub(crate) const SETTINGS: usize = 15;
const GUIDE_PRIOR: [u16; 16] = [1, 2, 4, 8, 16, 32, 64, 90, 64, 32, 16, 8, 4, 2, 1, 3];

struct Tables {
    log_odds: [i32; TOTAL as usize],
    probability: [u16; 4097],
    survival: [u16; 1025],
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let log2 = |value: u32| {
            let exponent = value.ilog2();
            (256 * exponent + ((value << 8) >> exponent) - 256) as i32
        };
        let log_odds = std::array::from_fn(|n| log2((n as u32).max(1)) - log2(TOTAL - n as u32));
        let probability = std::array::from_fn(|n| {
            log_odds
                .partition_point(|&value| value < n as i32 - 2048)
                .clamp(1, TOTAL as usize - 1) as u16
        });
        let mut survival = [0; 1025];
        let mut probability_q20 = TOTAL << 8;
        for value in &mut survival {
            *value = ((probability_q20 >> 8).clamp(1, TOTAL - 1)) as u16;
            probability_q20 = ((u64::from(probability_q20) * 65_026) >> 16) as u32;
        }
        Tables {
            log_odds,
            probability,
            survival,
        }
    })
}

fn width(value: u64) -> usize {
    (64 - value.leading_zeros()) as usize
}

fn slot(key: usize) -> usize {
    ((key as u32).wrapping_mul(0x9e37_79b1) >> (32 - SLOTS.ilog2())) as usize
}

struct Model {
    experts: Vec<[u16; EXPERTS]>,
    weights: [[i32; EXPERTS + 1]; 24],
    calibration: [[i32; 32]; 24],
    scale: [u64; 2],
    prior: [u64; 2],
    signs: usize,
    zeros: usize,
    setting: u8,
    guide: u64,
    waveform: [i32; 3],
    proposals: [usize; 2],
    interval: [usize; 3],
    last_error: i32,
    lattice: [Counts<32>; 9],
    tables: &'static Tables,
}

impl Model {
    fn new(setting: u8) -> Self {
        Self {
            experts: vec![[32768; EXPERTS]; SLOTS],
            weights: [[224, 176, 176, 128, 160, 160, 256]; 24],
            calibration: std::array::from_fn(|_| {
                std::array::from_fn(|i| (i as i32 * 128 + 64) << 6)
            }),
            scale: [16 << 8, 16 << 8],
            prior: [0; 2],
            signs: 0,
            zeros: 0,
            setting,
            guide: 0,
            waveform: [0; 3],
            proposals: [0; 2],
            interval: [0; 3],
            last_error: 0,
            lattice: std::array::from_fn(|_| Counts::new([2; 32])),
            tables: tables(),
        }
    }

    fn forecast(&self, distance: u64) -> u32 {
        let running = (3 * self.scale[0] + self.scale[1]) / 4;
        let blended = if self.guide == 0 {
            running
        } else {
            (running + 3 * self.guide) / 4
        } + 128;
        let ratio = ((distance << 15) / blended.max(1)).min(1024) as usize;
        u32::from(self.tables.survival[ratio])
    }

    fn decision(
        &mut self,
        node: usize,
        stage: usize,
        given: usize,
        prior: u32,
        expected: bool,
        io: &mut impl FnMut(u32, bool) -> Option<bool>,
    ) -> Option<bool> {
        let [quick, long] = self.scale.map(|value| width(value >> 8));
        let [previous, older] = self.prior.map(width);
        let relative = (given as isize - quick as isize).clamp(-5, 5) as usize & 15;
        let trend = (quick as isize - long as isize).clamp(-3, 3) as usize & 7;
        let [trend_error, anchor_error, phase] = self.waveform;
        let signed = |value: i32| {
            2 * width(u64::from(value.unsigned_abs())).min(15) + usize::from(value < 0)
        };
        let mut keys = [
            node,
            node * 37 + quick,
            node * 37 + previous,
            (node >> 2) * 128 + 8 * relative + trend,
            if self.guide == 0 {
                node * 128 + 8 * (previous.saturating_sub(older).min(7)) + self.signs
            } else {
                node * 160 + 4 * width(self.guide >> 8) + self.signs / 2
            },
            node * 32 + 8 * self.zeros.min(3) + (self.prior[0] as usize & 7),
        ];
        if self.setting >= 6 {
            keys[4] = node * 256 + 8 * signed(trend_error) + self.signs;
            keys[5] = node * 256 + 8 * signed(anchor_error) + (phase as usize & 7);
            if self.setting == 7 {
                keys[4] = node * 96 + 8 * (self.proposals[0] + 3 * self.proposals[1]) + self.signs;
                keys[5] = node * 128
                    + 24 * self.proposals[1]
                    + 3 * (phase as usize & 7)
                    + self.proposals[0];
            }
            if self.setting >= 9 {
                keys[0] = 291 * node + self.interval[0];
                keys[3] = 317 * node + self.interval[1] + 19 * relative;
                keys[4] = 311 * node + self.interval[2] + 41 * self.signs;
                keys[5] = 317 * node + self.interval[0] + 19 * (phase as usize & 7);
                if self.setting >= 12 {
                    keys[5] = 641 * node + 19 * width(self.guide >> 8) + self.interval[0];
                }
            }
        }
        let slots = keys.map(slot);
        let mut logits = [0; EXPERTS + 1];
        for (i, (&slot, logit)) in slots.iter().zip(&mut logits).enumerate() {
            let p = usize::from(self.experts[slot][i] >> 4).clamp(1, TOTAL as usize - 1);
            *logit = self.tables.log_odds[p];
        }
        logits[EXPERTS] = self.tables.log_odds[prior as usize];
        let context = 8 * stage + (quick / 2).min(7);
        let weights = &mut self.weights[context];
        let score: i32 = weights.iter().zip(logits).map(|(&w, p)| w * p).sum();
        let base =
            u32::from(self.tables.probability[((score >> 10).clamp(-2048, 2048) + 2048) as usize]);
        let bucket = (base >> 7) as usize;
        let estimate = &mut self.calibration[context][bucket];
        let probability = match self.setting {
            0 => base,
            1 | 3..=14 => (3 * base + (*estimate >> 6) as u32) / 4,
            _ => (base + (*estimate >> 6) as u32) / 2,
        }
        .clamp(1, TOTAL - 1);
        let bit = io(probability, expected)?;
        let target = if bit { TOTAL - 1 } else { 0 } as i32;
        let error = target - probability as i32;
        for (i, &slot) in slots.iter().enumerate() {
            let state = &mut self.experts[slot][i];
            let old = i32::from(*state);
            *state = (old + (((target << 4) - old) >> RATES[i])) as u16;
        }
        for (weight, logit) in weights.iter_mut().zip(logits) {
            *weight = (*weight + error * logit / 131_072).clamp(-512, 2048);
        }
        *estimate += ((target << 6) - *estimate) >> 6;
        Some(bit)
    }

    fn observe(&mut self, magnitude: u64, sign: bool) {
        if self.setting >= 9 {
            self.last_error = (magnitude as i32) * if sign { -1 } else { 1 };
        }
        self.scale[0] = self.scale[0] - (self.scale[0] >> 3) + (magnitude << 5);
        self.scale[1] = self.scale[1] - (self.scale[1] >> 6) + (magnitude << 2);
        self.prior = [magnitude, self.prior[0]];
        self.signs = (2 * self.signs + usize::from(sign)) & 7;
        self.zeros = if magnitude == 0 {
            (self.zeros + 1).min(16)
        } else {
            0
        };
        if self.setting == 8 {
            let phase = self.waveform[2] as usize & 31;
            let delta = if sign {
                0usize.wrapping_sub(magnitude as usize)
            } else {
                magnitude as usize
            };
            let target = phase.wrapping_add(delta) & 31;
            let context = 1 + ((self.waveform[2] as usize >> 5) & 7);
            self.lattice[0].observe(target);
            self.lattice[context].observe(target);
        }
    }

    fn lattice_frequency(&self, residue: usize) -> u32 {
        let context = 1 + ((self.waveform[2] as usize >> 5) & 7);
        let global = &self.lattice[0];
        let local = &self.lattice[context];
        let value = residue & 31;
        u32::from(global.frequencies[value]) * local.total
            + 2 * u32::from(local.frequencies[value]) * global.total
    }

    fn lattice_mass(&self, first: u64, count: u64) -> u32 {
        let phase = self.waveform[2] as usize & 31;
        (first..first + count)
            .map(|magnitude| {
                self.lattice_frequency(phase.wrapping_add(magnitude as usize))
                    + self.lattice_frequency(phase.wrapping_sub(magnitude as usize))
            })
            .sum()
    }

    fn interval_prior(&self, lower: i64, upper: i64, mean: i64, scale: u64) -> u32 {
        let midpoint = (lower + upper) / 2;
        let survive = |distance: u64| {
            let index = ((distance << 14) / (scale + 128)).min(1024) as usize;
            u32::from(self.tables.survival[index])
        };
        if mean <= lower || mean >= upper {
            let fraction = survive((midpoint - lower) as u64);
            let p = (fraction * TOTAL / (TOTAL + fraction)).max(1);
            return if mean <= lower { p } else { TOTAL - p };
        }
        let mass = |lo: i64, hi: i64| {
            if lo >= mean {
                survive((lo - mean) as u64).saturating_sub(survive((hi - mean) as u64))
            } else if hi <= mean {
                survive((mean - hi) as u64).saturating_sub(survive((mean - lo) as u64))
            } else {
                2 * TOTAL - survive((mean - lo) as u64) - survive((hi - mean) as u64)
            }
        };
        let high = mass(midpoint, upper).max(1);
        let low = mass(lower, midpoint).max(1);
        (TOTAL * high / (low + high)).clamp(1, TOTAL - 1)
    }

    fn interval_symbol(
        &mut self,
        expected: u64,
        io: &mut impl FnMut(u32, bool) -> Option<bool>,
    ) -> Option<u64> {
        if expected > u64::from(u16::MAX) {
            return None;
        }
        let wanted = (expected >> 1) as i32 ^ -((expected & 1) as i32);
        let means = [
            1,
            1 + 2 * i64::from(self.waveform[0]),
            1 + 2 * i64::from(self.waveform[1]),
        ];
        let mut lower = -32768i64;
        let mut upper = 32768i64;
        if self.setting >= 10 {
            let factor = if self.setting == 10 { 2 } else { 4 };
            let scale = 3 * self.scale[0] + self.scale[1];
            let scale = if self.setting >= 12 {
                (scale + 4 * self.guide) / 2
            } else {
                scale
            };
            let half = ((factor * scale) >> 10).clamp(2, 16384).next_power_of_two() as i64;
            let outside = i64::from(wanted) < -half || i64::from(wanted) >= half;
            let estimate = self.forecast(half as u64);
            let out = self.decision(720, 0, width(half as u64), estimate, outside, io)?;
            if out {
                let high = self.decision(721, 0, width(half as u64), TOTAL / 2, wanted >= 0, io)?;
                if high {
                    lower = half;
                } else {
                    upper = -half;
                }
            } else {
                lower = -half;
                upper = half;
            }
        }
        let mut prefix = 0;
        while upper - lower > 1 {
            let width = upper - lower;
            let shift = (width as u64).ilog2() as usize;
            self.interval = means.map(|mean| {
                let relative = (8 * (mean - 2 * lower)).div_euclid(width).clamp(-16, 31);
                (relative + 16) as usize
            });
            let fast = self.interval_prior(2 * lower, 2 * upper, 1, self.scale[0]);
            let slow = self.interval_prior(2 * lower, 2 * upper, 1, self.scale[1]);
            let previous = self.interval_prior(
                2 * lower,
                2 * upper,
                1 + 2 * i64::from(self.last_error),
                self.scale[0],
            );
            let prior = if self.setting >= 12 {
                let guided = self.interval_prior(2 * lower, 2 * upper, 1, self.guide);
                (2 * fast + slow + previous + 4 * guided) / 8
            } else {
                (3 * fast + 2 * slow + previous) / 6
            };
            let node = 16 * shift + (prefix & 15);
            let stage = if shift > 8 {
                0
            } else if shift > 3 {
                1
            } else {
                2
            };
            let midpoint = (lower + upper) / 2;
            let bit =
                self.decision(node, stage, shift, prior, i64::from(wanted) >= midpoint, io)?;
            prefix = (prefix << 1) | usize::from(bit);
            if bit {
                lower = midpoint;
            } else {
                upper = midpoint;
            }
        }
        let residual = lower as i32;
        self.observe(u64::from(residual.unsigned_abs()), residual < 0);
        Some(((residual << 1) ^ (residual >> 31)) as u64)
    }

    fn symbol(
        &mut self,
        expected: u64,
        io: &mut impl FnMut(u32, bool) -> Option<bool>,
    ) -> Option<u64> {
        if self.setting >= 9 {
            return self.interval_symbol(expected, io);
        }
        let desired = (expected + 1) >> 1;
        let [trend, anchor, _] = self.waveform;
        let proposals = [trend, anchor];
        let distances = proposals.map(|value| u64::from(value.unsigned_abs()));
        let mut size = 0;
        while size < 36 {
            let distance = if size == 0 { 1 } else { 1 << (size - 1) };
            let probability = self.forecast(distance);
            if self.setting == 7 {
                self.proposals = distances.map(|value| {
                    if size > 0 && value < 1 << (size - 1) {
                        0
                    } else {
                        1 + usize::from(value >= 1 << size)
                    }
                });
            }
            if !self.decision(4 * size, 0, size, probability, size < width(desired), io)? {
                break;
            }
            size += 1;
        }
        if size == 0 {
            self.observe(0, false);
            return Some(0);
        }
        let mut magnitude = 1;
        for depth in (0..size - 1).rev() {
            let survival = self.forecast(1 << depth);
            let mut probability = (survival * TOTAL / (TOTAL + survival)).max(1);
            if self.setting == 8 && depth < 5 {
                let count = 1 << depth;
                let first = magnitude << (depth + 1);
                let low =
                    u64::from(self.lattice_mass(first, count)) * u64::from(TOTAL - probability);
                let high =
                    u64::from(self.lattice_mass(first + count, count)) * u64::from(probability);
                probability = ((u64::from(TOTAL) * high / (low + high)) as u32).clamp(1, TOTAL - 1);
            }
            let node = 256 + 8 * depth + (magnitude as usize & 7);
            if self.setting == 7 {
                self.proposals = distances.map(|value| {
                    if value >> (depth + 1) != magnitude {
                        0
                    } else {
                        1 + usize::from(value & (1 << depth) != 0)
                    }
                });
            }
            let one = self.decision(node, 1, size, probability, desired & (1 << depth) != 0, io)?;
            magnitude = (magnitude << 1) | u64::from(one);
        }
        if self.setting == 7 {
            self.proposals = std::array::from_fn(|i| {
                if distances[i] == magnitude {
                    1 + usize::from(proposals[i] < 0)
                } else {
                    0
                }
            });
        }
        let prior = if self.setting == 8 {
            let phase = self.waveform[2] as usize & 31;
            let positive = self.lattice_frequency(phase.wrapping_add(magnitude as usize));
            let negative = self.lattice_frequency(phase.wrapping_sub(magnitude as usize));
            ((u64::from(TOTAL) * u64::from(negative) / u64::from(positive + negative)) as u32)
                .clamp(1, TOTAL - 1)
        } else {
            TOTAL / 2
        };
        let negative = self.decision(640 + size, 2, size, prior, expected & 1 != 0, io)?;
        self.observe(magnitude, negative);
        let folded = (magnitude << 1) - u64::from(negative);
        (folded <= MAX_CODE).then_some(folded)
    }
}

fn guide_width(setting: u8) -> Option<usize> {
    match setting {
        3 => Some(32),
        4 => Some(64),
        5 => Some(256),
        12 => Some(16),
        13 => Some(64),
        14 => Some(256),
        _ => None,
    }
}

fn guide_key(values: &[u64]) -> u8 {
    let sum: u64 = values.iter().map(|&value| (value + 1) >> 1).sum();
    let mean = (sum << 8) / values.len() as u64 + 1;
    let exponent = mean.ilog2();
    let fraction = ((mean - (1 << exponent)) * 4) >> exponent;
    (4 * u64::from(exponent) + fraction) as u8
}

fn guide_scale(key: u8) -> u64 {
    (u64::from(4 + key % 4) << (key / 4)) / 4
}

fn write_guides(coder: &mut Encoder, keys: &[u8]) {
    let mut table = Counts::new(GUIDE_PRIOR);
    let mut last = 48;
    for &key in keys {
        let delta = i32::from(key) - last;
        if (-7..=7).contains(&delta) {
            table.put(coder, (delta + 7) as usize);
        } else {
            table.put(coder, 15);
            coder.put(u32::from(key), 1, 176);
        }
        last = i32::from(key);
    }
}

fn read_guides(coder: &mut Decoder, count: usize) -> Option<Vec<u8>> {
    let mut table = Counts::new(GUIDE_PRIOR);
    let mut last = 48;
    let mut keys = Vec::with_capacity(count);
    for _ in 0..count {
        let delta = table.get(coder)? as i32;
        last = if delta == 15 {
            coder.uniform(176)? as i32
        } else {
            last + delta - 7
        };
        if !(0..176).contains(&last) {
            return None;
        }
        keys.push(last as u8);
    }
    Some(keys)
}

pub(crate) fn encode_guided(
    values: &[u64],
    setting: u8,
    waveform: &[[i32; 3]],
    out: &mut Vec<u8>,
) -> Option<()> {
    if values.is_empty()
        || usize::from(setting) >= SETTINGS
        || values.iter().any(|&value| value > MAX_CODE)
    {
        return None;
    }
    if setting >= 6 && values.len() != waveform.len() {
        return None;
    }
    out.push(setting);
    let mut coder = Encoder {
        output: out,
        low: 0,
        range: u32::MAX,
        cache: 0,
        pending: 1,
    };
    let window = guide_width(setting);
    let guide: Vec<_> = window.map_or_else(Vec::new, |n| values.chunks(n).map(guide_key).collect());
    write_guides(&mut coder, &guide);
    let mut model = Model::new(setting);
    for (at, &value) in values.iter().enumerate() {
        if let Some(window) = window {
            model.guide = guide_scale(guide[at / window]);
        }
        if setting >= 6 {
            model.waveform = waveform[at];
        }
        model.symbol(value, &mut |one, bit| {
            let zero = TOTAL - one;
            let (start, width) = if bit { (zero, one) } else { (0, zero) };
            coder.put(start, width, TOTAL);
            Some(bit)
        })?;
    }
    for _ in 0..5 {
        coder.flush_byte();
    }
    Some(())
}

pub(crate) struct StreamDecoder<'a> {
    coder: Decoder<'a>,
    model: Model,
    window: Option<usize>,
    guide: Vec<u8>,
    position: usize,
    count: usize,
}

impl<'a> StreamDecoder<'a> {
    pub(crate) fn new(input: &'a [u8], count: usize) -> Option<Self> {
        let (&setting, input) = input.split_first()?;
        if usize::from(setting) >= SETTINGS || input.first() != Some(&0) || count == 0 {
            return None;
        }
        let mut coder = Decoder {
            input: input.get(5..)?,
            code: u32::from_be_bytes(input.get(1..5)?.try_into().ok()?),
            range: u32::MAX,
        };
        let window = guide_width(setting);
        let guide = read_guides(&mut coder, window.map_or(0, |n| count.div_ceil(n)))?;
        Some(Self {
            coder,
            model: Model::new(setting),
            window,
            guide,
            position: 0,
            count,
        })
    }

    pub(crate) fn next(&mut self, waveform: [i32; 3]) -> Option<u64> {
        if self.position >= self.count {
            return None;
        }
        if let Some(window) = self.window {
            self.model.guide = guide_scale(self.guide[self.position / window]);
        }
        if self.model.setting >= 6 {
            self.model.waveform = waveform;
        }
        self.position += 1;
        self.model.symbol(0, &mut |one, _| {
            let zero = TOTAL - one;
            let bit = self.coder.target(TOTAL)? >= zero;
            let (start, width) = if bit { (zero, one) } else { (0, zero) };
            self.coder.advance(start, width)?;
            Some(bit)
        })
    }

    pub(crate) fn finished(&self) -> bool {
        self.position == self.count && self.coder.input.is_empty() && self.coder.code == 0
    }
}
