//! Integer context mixing for unchanged folded residual symbols.

use std::sync::OnceLock;

use super::{Decoder, Encoder, MAX_CODE};

pub(crate) const MODE: u8 = 28;
const TOTAL: i32 = 4096;
const EXPERTS: usize = 5;
const SLOTS: usize = 8192;
const MAX_BITS: usize = 36;
const RATES: [u32; EXPERTS] = [7, 6, 5, 5, 5];

struct Tables {
    stretch: [i16; TOTAL as usize],
    squash: [u16; 4097],
}

fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        fn log2(x: u32) -> i32 {
            let integer = x.ilog2();
            let linear_fraction = ((x << 8) >> integer) - 256;
            (integer * 256 + linear_fraction) as i32
        }
        let stretch = std::array::from_fn(|p| {
            (log2((p as u32).max(1)) - log2(TOTAL as u32 - p as u32)) as i16
        });
        let squash = std::array::from_fn(|x| {
            let log_odds = x as i32 - 2048;
            stretch
                .partition_point(|&value| i32::from(value) < log_odds)
                .clamp(1, TOTAL as usize - 1) as u16
        });
        Tables { stretch, squash }
    })
}

fn width(value: u64) -> usize {
    (u64::BITS - value.leading_zeros()) as usize
}

#[derive(Clone, Copy, Default)]
struct Lane {
    last: u64,
    second: u64,
    scale: i32,
    signs: usize,
}

impl Lane {
    fn update(&mut self, value: u64) {
        self.signs = ((self.signs << 1) | (value as usize & 1)) & 7;
        self.scale += (64 * width(value) as i32 - self.scale) / 8;
        self.second = self.last;
        self.last = value;
    }
}

struct Mixer {
    experts: Vec<[i32; EXPERTS]>,
    weights: [[i32; EXPERTS]; 12],
    tables: &'static Tables,
}

impl Mixer {
    fn new() -> Self {
        Self {
            experts: vec![[TOTAL * 32; EXPERTS]; SLOTS],
            weights: [[192, 320, 256, 128, 128]; 12],
            tables: tables(),
        }
    }

    fn bit(
        &mut self,
        features: [usize; EXPERTS],
        context: usize,
        expected: bool,
        io: &mut impl FnMut(u32, bool) -> Option<bool>,
    ) -> Option<bool> {
        let slots = features.map(|key| key.wrapping_mul(0x9e37_79b1) >> 12 & (SLOTS - 1));
        let predictions: [i32; EXPERTS] = std::array::from_fn(|i| {
            let probability = (self.experts[slots[i]][i] >> 6).clamp(1, TOTAL - 1);
            i32::from(self.tables.stretch[probability as usize])
        });
        let weights = &mut self.weights[context];
        let score: i32 = predictions.iter().zip(&*weights).map(|(p, w)| p * w).sum();
        let log_odds = (score >> 10).clamp(-2048, 2048);
        let probability = u32::from(self.tables.squash[(log_odds + 2048) as usize]);
        let bit = io(probability, expected)?;
        let target = i32::from(bit) * TOTAL;
        let error = target - probability as i32;
        for (i, &slot) in slots.iter().enumerate() {
            let state = &mut self.experts[slot][i];
            *state += ((target << 6) - *state) >> RATES[i];
            weights[i] = (weights[i] + (error * predictions[i] / (1 << 17))).clamp(-512, 2048);
        }
        Some(bit)
    }

    fn symbol(
        &mut self,
        value: u64,
        lane: Lane,
        sibling: Lane,
        has_sibling: bool,
        guide: u8,
        io: &mut impl FnMut(u32, bool) -> Option<bool>,
    ) -> Option<u64> {
        let scale = ((lane.scale + 32) >> 6) as usize;
        let last = width(lane.last);
        let recent = width(lane.second);
        let sibling_class = if has_sibling {
            1 + width(sibling.last)
        } else {
            0
        };
        let mut bit = |stage: usize, depth: usize, shape: usize, expected: bool| {
            let node = 384 * stage + 8 * depth + shape;
            let slope = (last as isize - recent as isize).clamp(-3, 3) + 3;
            self.bit(
                [
                    node,
                    41 * node + scale,
                    41 * node + last,
                    if guide == 0 {
                        41 * node + sibling_class
                    } else {
                        64 * node + usize::from(guide)
                    },
                    if stage == 2 {
                        node * 64 + 8 * lane.signs + sibling.signs
                    } else {
                        node * 32 + 4 * slope as usize + (lane.last as usize & 3)
                    },
                ],
                4 * stage + (scale / 4).min(3),
                expected,
                io,
            )
        };
        let desired = width(value);
        let mut size = 0;
        while size < MAX_BITS && bit(0, size, 0, size < desired)? {
            size += 1;
        }
        if size == 0 {
            return Some(0);
        }
        let mut parsed = 1u64;
        for shift in (0..size - 1).rev() {
            let stage = if shift == 0 { 2 } else { 1 };
            let shape = (parsed as usize) & 7;
            let decision = bit(stage, shift, shape, value & (1 << shift) != 0)?;
            parsed = (parsed << 1) | u64::from(decision);
        }
        Some(parsed)
    }
}

fn symbols(
    values: &mut [u64],
    channels: usize,
    guide: &[u8],
    mut io: impl FnMut(u32, bool) -> Option<bool>,
) -> Option<()> {
    if !(1..=32).contains(&channels) || !values.len().is_multiple_of(channels) {
        return None;
    }
    let mut mixer = Mixer::new();
    let mut lanes = [Lane::default(); 32];
    for (index, value) in values.iter_mut().enumerate() {
        let channel = index % channels;
        let sibling = (channel + channels - 1) % channels;
        *value = mixer.symbol(
            *value,
            lanes[channel],
            lanes[sibling],
            channels > 1,
            guide.get(index).copied().unwrap_or(0),
            &mut io,
        )?;
        lanes[channel].update(*value);
    }
    Some(())
}

fn planes(
    values: &mut [u64],
    channels: usize,
    bits: usize,
    source: &[u64],
    guide: &[u8],
    mut io: impl FnMut(u32, bool) -> Option<bool>,
) -> Option<()> {
    if !(1..=32).contains(&channels) || !values.len().is_multiple_of(channels) || bits > MAX_BITS {
        return None;
    }
    let mut mixer = Mixer::new();
    for shift in (0..bits).rev() {
        let mut previous = 0;
        let mut activity = 0;
        for index in 0..values.len() {
            let prefix = values[index] >> (shift + 1);
            let left = values
                .get(index.wrapping_sub(channels))
                .copied()
                .unwrap_or(0);
            let right = values.get(index + channels).copied().unwrap_or(0);
            let next = right >> (shift + 1);
            let prior = left >> (shift + 1);
            let sibling = previous >> (shift + 1);
            let stage = if shift == 0 {
                2
            } else {
                usize::from(prefix != 0)
            };
            let node = 40 * stage + shift.min(18);
            let relation = |neighbor| {
                if neighbor == 0 {
                    0
                } else if neighbor < prefix {
                    1
                } else if neighbor == prefix {
                    2
                } else {
                    3
                }
            };
            let basin = if prefix == 0 { 0 } else { width(prefix).min(8) };
            let left_bit = ((left >> shift) & 1) as usize;
            let previous_bit = ((previous >> shift) & 1) as usize;
            let bit = mixer.bit(
                [
                    9 * node + basin,
                    32 * node + 8 * relation(prior) + 2 * relation(next) + left_bit,
                    32 * node + 4 * (prefix as usize & 7) + 2 * left_bit + previous_bit,
                    if let Some(&key) = guide.get(index) {
                        128 * node + 2 * usize::from(key) + left_bit
                    } else {
                        16 * node
                            + 4 * relation(sibling)
                            + 2 * previous_bit
                            + usize::from(channels > 1)
                    },
                    32 * node + 4 * (activity >> 4) + (prefix as usize & 3),
                ],
                4 * stage + basin.min(3),
                source
                    .get(index)
                    .is_some_and(|&value| (value >> shift) & 1 != 0),
                &mut io,
            )?;
            values[index] |= u64::from(bit) << shift;
            previous = values[index];
            activity = ((activity * 7) + usize::from(bit) * 63 + 4) / 8;
        }
    }
    Some(())
}

pub(crate) fn encode(
    values: &[u64],
    channels: usize,
    bitplanes: bool,
    output: &mut Vec<u8>,
) -> Option<()> {
    encode_guided(values, channels, bitplanes, &[], output)
}

pub(crate) fn encode_guided(
    values: &[u64],
    channels: usize,
    bitplanes: bool,
    guide: &[u8],
    output: &mut Vec<u8>,
) -> Option<()> {
    if !guide.is_empty() && guide.len() != values.len() {
        return None;
    }
    if values.is_empty() || values.iter().any(|&value| value > MAX_CODE) {
        return None;
    }
    let bits = width(values.iter().copied().max()?);
    output.push(if bitplanes { 1 + bits as u8 } else { 0 });
    let mut coder = Encoder {
        output,
        low: 0,
        range: u32::MAX,
        cache: 0,
        pending: 1,
    };
    let put = |one, bit| {
        let zero = TOTAL as u32 - one;
        let (start, width) = if bit { (zero, one) } else { (0, zero) };
        coder.put(start, width, TOTAL as u32);
        Some(bit)
    };
    if bitplanes {
        planes(
            &mut vec![0; values.len()],
            channels,
            bits,
            values,
            guide,
            put,
        )?;
    } else {
        symbols(&mut values.to_vec(), channels, guide, put)?;
    }
    for _ in 0..5 {
        coder.flush_byte();
    }
    Some(())
}

pub(crate) fn decode(data: &[u8], count: usize, channels: usize, out: &mut Vec<u64>) -> Option<()> {
    decode_guided(data, count, channels, &[], out)
}

pub(crate) fn decode_guided(
    data: &[u8],
    count: usize,
    channels: usize,
    guide: &[u8],
    out: &mut Vec<u64>,
) -> Option<()> {
    if !guide.is_empty() && guide.len() != count {
        return None;
    }
    let (&layout, data) = data.split_first()?;
    if count == 0 || *data.first()? != 0 {
        return None;
    }
    let mut coder = Decoder {
        input: data.get(5..)?,
        code: u32::from_be_bytes(data.get(1..5)?.try_into().ok()?),
        range: u32::MAX,
    };
    out.clear();
    out.resize(count, 0);
    let get = |one, _| {
        let zero = TOTAL as u32 - one;
        let bit = coder.target(TOTAL as u32)? >= zero;
        let (start, width) = if bit { (zero, one) } else { (0, zero) };
        coder.advance(start, width)?;
        Some(bit)
    };
    if layout == 0 {
        symbols(out, channels, guide, get)?;
    } else {
        planes(out, channels, usize::from(layout - 1), &[], guide, get)?;
    }
    coder.input.is_empty().then_some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uses_identical_waveform_context_during_encode_and_decode() {
        let guide: Vec<_> = (0..4096).map(|i| (i % 16 + 1) as u8).collect();
        let values: Vec<_> = guide.iter().map(|&key| (1u64 << key) - 1).collect();
        for bitplanes in [false, true] {
            let mut packed = Vec::new();
            encode_guided(&values, 1, bitplanes, &guide, &mut packed).unwrap();
            let mut restored = Vec::new();
            assert_eq!(
                decode_guided(&packed, values.len(), 1, &guide, &mut restored),
                Some(())
            );
            assert_eq!(restored, values);
        }
    }

    #[test]
    fn context_mixer_restores_folded_values_and_rejects_bad_framing() {
        for (channels, bitplanes) in [(1, false), (2, false), (3, true), (32, true)] {
            let values: Vec<_> = (0..2112)
                .map(|i| match i % 5 {
                    0 => MAX_CODE - i,
                    1 => 1,
                    2 => 0,
                    _ => i * i,
                })
                .collect();
            let mut packed = Vec::new();
            encode(&values, channels, bitplanes, &mut packed).unwrap();
            let mut recovered = Vec::new();
            assert_eq!(
                decode(&packed, values.len(), channels, &mut recovered),
                Some(())
            );
            assert_eq!(recovered, values);
            packed.push(0);
            assert!(decode(&packed, values.len(), channels, &mut recovered).is_none());
            assert!(
                decode(
                    &packed[..packed.len() - 2],
                    values.len(),
                    channels,
                    &mut recovered
                )
                .is_none()
            );
        }
    }
}
