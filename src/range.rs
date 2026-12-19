//! Bytewise range coding for frozen predictor residuals.

pub(crate) mod meeting_histogram;
pub(crate) mod mixer;
pub(crate) mod sector_mixer;
pub(crate) mod wide;

const NORMALIZE: u32 = 1 << 24;
pub(crate) const MAX_CODE: u64 = (1 << 36) - 1;
const QUOTIENT: [u16; 9] = [74, 40, 22, 12, 7, 4, 2, 1, 2];
const FRACTION: [u16; 4] = [36, 31, 26, 22];
const ESCAPE: u64 = 8;
pub(crate) const MODES: u8 = 8;

fn tail_prior() -> [u16; 37] {
    let mut frequencies = [1; 37];
    frequencies[..6].copy_from_slice(&[64, 26, 11, 5, 3, 2]);
    frequencies
}

struct Encoder<'a> {
    output: &'a mut Vec<u8>,
    low: u64,
    range: u32,
    cache: u8,
    pending: usize,
}

impl Encoder<'_> {
    fn flush_byte(&mut self) {
        let low = self.low as u32;
        let carry = (self.low >> 32) as u8;
        if low < 0xff00_0000 || carry != 0 {
            self.output.push(self.cache.wrapping_add(carry));
            self.output.extend(std::iter::repeat_n(
                255u8.wrapping_add(carry),
                self.pending - 1,
            ));
            self.cache = (low >> 24) as u8;
            self.pending = 0;
        }
        self.pending += 1;
        self.low = u64::from(low << 8);
    }

    fn put(&mut self, start: u32, width: u32, total: u32) {
        self.range /= total;
        self.low += u64::from(start) * u64::from(self.range);
        self.range *= width;
        while self.range < NORMALIZE {
            self.range <<= 8;
            self.flush_byte();
        }
    }

    fn raw(&mut self, mut value: u64, mut bits: u32) {
        while bits != 0 {
            let take = bits.min(12);
            let total = 1 << take;
            self.put(value as u32 & (total - 1), 1, total);
            value >>= take;
            bits -= take;
        }
    }
}

struct Decoder<'a> {
    input: &'a [u8],
    code: u32,
    range: u32,
}

impl Decoder<'_> {
    fn target(&mut self, total: u32) -> Option<u32> {
        self.range /= total;
        let target = self.code / self.range;
        (target < total).then_some(target)
    }

    fn advance(&mut self, start: u32, width: u32) -> Option<()> {
        self.code -= self.range * start;
        self.range *= width;
        while self.range < NORMALIZE {
            let (&byte, rest) = self.input.split_first()?;
            self.input = rest;
            self.range <<= 8;
            self.code = (self.code << 8) | u32::from(byte);
        }
        Some(())
    }

    fn uniform(&mut self, total: u32) -> Option<u32> {
        let value = self.target(total)?;
        self.advance(value, 1)?;
        Some(value)
    }

    fn raw(&mut self, bits: u32) -> Option<u64> {
        let mut value = 0;
        for offset in (0..bits).step_by(12) {
            value |= u64::from(self.uniform(1 << (bits - offset).min(12))?) << offset;
        }
        Some(value)
    }
}

struct Counts<const N: usize> {
    frequencies: [u16; N],
    total: u32,
}

impl<const N: usize> Counts<N> {
    fn new(frequencies: [u16; N]) -> Self {
        Self {
            total: frequencies.iter().map(|&f| u32::from(f)).sum(),
            frequencies,
        }
    }

    fn observe(&mut self, symbol: usize) {
        self.frequencies[symbol] += 3;
        self.total += 3;
        if self.total >= 512 {
            *self = Self::new(self.frequencies.map(|f| f.div_ceil(2)));
        }
    }

    fn put(&mut self, coder: &mut Encoder, symbol: usize) {
        let start = self.frequencies[..symbol]
            .iter()
            .map(|&f| u32::from(f))
            .sum();
        coder.put(start, u32::from(self.frequencies[symbol]), self.total);
        self.observe(symbol);
    }

    fn get(&mut self, coder: &mut Decoder) -> Option<usize> {
        let target = coder.target(self.total)?;
        let mut start = 0;
        for (symbol, &frequency) in self.frequencies.iter().enumerate() {
            let width = u32::from(frequency);
            if target < start + width {
                coder.advance(start, width)?;
                self.observe(symbol);
                return Some(symbol);
            }
            start += width;
        }
        None
    }
}

struct Model {
    average: u64,
    slow: u64,
    previous: usize,
    mode: u8,
    quotient: [Counts<9>; 12],
    fraction: [Counts<4>; 12],
    tail: [Counts<37>; 4],
    sign: [Counts<2>; 3],
    previous_sign: usize,
    bias: [i64; 12],
    last: i64,
    variation: u64,
    waveform: bool,
    slow_variation: u64,
}

impl Model {
    fn new(mode: u8, exponent: u8) -> Self {
        let average = 1 << (u32::from(exponent) + 8);
        Self {
            average,
            slow: average,
            previous: 0,
            mode,
            quotient: std::array::from_fn(|_| Counts::new(QUOTIENT)),
            fraction: std::array::from_fn(|_| Counts::new(FRACTION)),
            tail: std::array::from_fn(|_| Counts::new(tail_prior())),
            sign: std::array::from_fn(|_| Counts::new([32, 32])),
            previous_sign: 0,
            bias: [0; 12],
            last: 0,
            variation: average,
            waveform: false,
            slow_variation: average,
        }
    }

    fn divisor(&self) -> u32 {
        ((177 * self.average) >> if self.mode >= 6 { 17 } else { 16 }).clamp(1, 65_536) as u32
    }

    fn context(&self) -> usize {
        if self.mode >= 2 {
            let trend = usize::from(self.average * 4 > self.slow * 5);
            let irregular = usize::from(
                self.mode >= 8
                    && if self.waveform {
                        4 * self.variation > 5 * self.slow_variation
                    } else {
                        self.variation > self.slow
                    },
            );
            self.previous + 3 * trend + 6 * irregular
        } else {
            0
        }
    }

    fn translate(&self, value: u64, inverse: bool) -> u64 {
        if self.mode < 8 {
            return value;
        }
        let bias = self.bias[self.context()] >> 6;
        let delta = if inverse { bias } else { -bias };
        // Rotation over the signed 36-bit domain preserves the entropy coder's limits.
        let centered = (unfold(value) + delta) as u64 & MAX_CODE;
        let signed = (centered as i64 ^ (1 << 35)) - (1 << 35);
        ((signed << 1) ^ (signed >> 63)) as u64
    }

    fn observe_original(&mut self, value: u64, sample: Option<i64>) {
        if self.mode >= 8 {
            let ctx = self.context();
            let signed = unfold(value);
            let cap = (self.average >> 5).max(1) as i64;
            let target = signed.clamp(-cap, cap);
            self.bias[ctx] += target - (self.bias[ctx] >> 6);
            let signal = sample.unwrap_or(signed);
            let variation = signal.abs_diff(self.last) << 8;
            self.variation = self.variation - (self.variation >> 4) + (variation >> 4);
            self.slow_variation =
                self.slow_variation - (self.slow_variation >> 7) + (variation >> 7);
            self.last = signal;
        }
    }

    fn for_stream(mode: u8, initial: u8, history: &[u64]) -> Self {
        if matches!(mode, 16 | 17) {
            let mut model = Self::new(mode - 8, initial);
            model.waveform = true;
            return model;
        }
        if !matches!(mode, 10 | 11) {
            return Self::new(mode, initial);
        }
        let mut model = Self::new(mode - 4, initial);
        for &value in history {
            let divisor = model.divisor();
            let context = model.context();
            let symbol = value.div_ceil(2);
            let quotient = (symbol / u64::from(divisor)).min(ESCAPE) as usize;
            model.quotient[context].observe(quotient);
            if quotient as u64 == ESCAPE {
                let base = divisor.ilog2();
                let shifted = symbol - ESCAPE * u64::from(divisor) + (1 << base);
                model.tail[context / 3].observe((shifted.ilog2() - base) as usize);
            } else if divisor >= 4 {
                let remainder = symbol as u32 - quotient as u32 * divisor;
                model.fraction[quotient.min(2) + 3 * (context / 3)]
                    .observe((4 * remainder / divisor) as usize);
            }
            if symbol != 0 {
                model.sign[model.previous_sign].observe((value & 1) as usize);
            }
            model.observe(value, quotient);
        }
        model
    }

    fn observe(&mut self, value: u64, quotient: usize) {
        let shift = if self.mode & 1 == 0 { 4 } else { 3 };
        let scaled = value << 8;
        self.average =
            self.average - (self.average >> shift) + (scaled.min(4 * self.average + 2048) >> shift);
        self.slow = self.slow - (self.slow >> 7) + (scaled >> 7);
        self.previous = if quotient == 0 {
            0
        } else if quotient <= 2 {
            1
        } else {
            2
        };
        self.previous_sign = if value == 0 {
            0
        } else {
            1 + (value & 1) as usize
        };
    }
}

fn unfold(value: u64) -> i64 {
    ((value >> 1) as i64) ^ -((value & 1) as i64)
}

// Ceilings invert floor(4 * remainder / divisor), including odd divisors.
fn fraction_bounds(bin: u32, divisor: u32) -> (u32, u32) {
    let start = (bin * divisor).div_ceil(4);
    let end = ((bin + 1) * divisor).div_ceil(4);
    (start, end - start)
}

pub(crate) fn seed(values: &[u64], channels: usize) -> u8 {
    let prefix = &values[..values.len().min(64 * channels)];
    (prefix.iter().sum::<u64>() / prefix.len() as u64)
        .checked_ilog2()
        .unwrap_or(0) as u8
}

pub(crate) fn select(
    values: &[u64],
    settings: &[u8],
    mut limit: usize,
    candidate: &mut Vec<u8>,
    best: &mut Vec<u8>,
) -> usize {
    let initial = seed(values, usize::from(settings[0]));
    for mode in 0..MODES {
        candidate.clear();
        candidate.extend_from_slice(settings);
        candidate[3] = mode;
        candidate[4] = initial;
        encode(values, mode, initial, candidate);
        if candidate.len() < limit {
            limit = candidate.len();
            std::mem::swap(candidate, best);
        }
    }
    limit
}

pub(crate) fn select_unpartitioned_repack(
    values: &[u64],
    settings: &[u8],
    mut limit: usize,
    candidate: &mut Vec<u8>,
    best: &mut Vec<u8>,
) -> bool {
    best.clear();
    if values.is_empty() || values.iter().any(|&code| code > MAX_CODE) {
        return false;
    }
    let bounded = values.iter().all(|&code| code <= u64::from(u16::MAX));
    let initial = seed(values, usize::from(settings[0]));
    for mode in [6, 7, 8, 9, 19, 20, 21, 24] {
        if mode >= 19 && !bounded {
            continue;
        }
        candidate.clear();
        candidate.extend_from_slice(settings);
        candidate[3] = mode;
        candidate[4] = initial;
        match mode {
            19 => {
                candidate[4] = 0;
                encode_planes(values, candidate);
            }
            20 | 21 => encode_log(values, mode, initial, candidate),
            24 => {
                candidate[4] = 0;
                encode_calibrated(values, candidate);
            }
            _ => encode_experiment(values, mode, initial, &[], candidate),
        }
        if candidate.len() < limit {
            limit = candidate.len();
            std::mem::swap(candidate, best);
        }
    }
    !best.is_empty()
}

pub(crate) fn select_repack(
    values: &[u64],
    settings: &[u8],
    mut limit: usize,
    candidate: &mut Vec<u8>,
    best: &mut Vec<u8>,
) -> bool {
    if select_unpartitioned_repack(values, settings, limit, candidate, best) {
        limit = best.len();
    }
    let channels = usize::from(settings[0]);
    let frames = values.len() / channels;
    if frames < 256 {
        return !best.is_empty();
    }
    let mut scratch = Vec::new();
    let mut packet = Vec::new();
    let mut extend_packet = |output: &mut Vec<u8>, symbols: &[u64], stride: u8| {
        let header = [stride, 0, 0, 0, 0];
        if !select_unpartitioned_repack(symbols, &header, usize::MAX, &mut scratch, &mut packet) {
            return false;
        }
        output.extend_from_slice(&packet[3..5]);
        output.extend_from_slice(&((packet.len() - 5) as u32).to_le_bytes());
        output.extend_from_slice(&packet[5..]);
        true
    };
    if channels == 2 {
        candidate.clear();
        candidate.extend_from_slice(settings);
        candidate[3..5].copy_from_slice(&[26, 0]);
        let mut lane = Vec::with_capacity(frames);
        let mut lane_candidate = Vec::new();
        let mut lane_best = Vec::new();
        let lane_header = [1, 0, 0, 0, 0];
        let mut complete = true;
        for channel in 0..2 {
            lane.clear();
            lane.extend(values[channel..].iter().step_by(2).copied());
            if !select_repack(
                &lane,
                &lane_header,
                usize::MAX,
                &mut lane_candidate,
                &mut lane_best,
            ) {
                complete = false;
                break;
            }
            candidate.extend_from_slice(&lane_best[3..5]);
            candidate.extend_from_slice(&((lane_best.len() - 5) as u32).to_le_bytes());
            candidate.extend_from_slice(&lane_best[5..]);
        }
        if complete && candidate.len() < limit {
            limit = candidate.len();
            std::mem::swap(candidate, best);
        }
    }
    for count in [2, 3, 4, 6, 8] {
        if frames < count * 256 {
            break;
        }
        candidate.clear();
        candidate.extend_from_slice(settings);
        candidate[3..5].copy_from_slice(&[27, 0]);
        candidate.push(count as u8);
        let mut complete = true;
        for i in 0..count {
            let start = (i * frames / count) * channels;
            let end = ((i + 1) * frames / count) * channels;
            if !extend_packet(candidate, &values[start..end], settings[0])
                || candidate.len() >= limit
            {
                complete = false;
                break;
            }
        }
        if complete {
            limit = candidate.len();
            std::mem::swap(candidate, best);
        }
    }
    !best.is_empty()
}

pub(crate) fn decode_repack_packets(
    mut input: &[u8],
    mode: u8,
    count: usize,
    channels: usize,
    output: &mut Vec<u64>,
) -> Option<()> {
    let frames = count / channels;
    let parts = if mode == 26 {
        if channels != 2 || frames < 256 {
            return None;
        }
        2
    } else {
        let (&parts, rest) = input.split_first()?;
        input = rest;
        if !matches!(parts, 2 | 3 | 4 | 6 | 8) || frames < 256 * usize::from(parts) {
            return None;
        }
        usize::from(parts)
    };
    output.clear();
    if mode == 26 {
        output.resize(count, 0);
    }
    let mut packet = Vec::new();
    for index in 0..parts {
        let (&[coding, seed, a, b, c, d], rest) = input.split_first_chunk::<6>()?;
        let (stream, rest) = rest.split_at_checked(u32::from_le_bytes([a, b, c, d]) as usize)?;
        input = rest;
        let size = if mode == 26 {
            frames
        } else {
            (((index + 1) * frames / parts) - index * frames / parts) * channels
        };
        match coding {
            6..=9 => decode_experiment(stream, coding, seed, size, &[], &mut packet)?,
            19 if seed == 0 => decode_planes(stream, size, &mut packet)?,
            20 | 21 => {
                decode_log(stream, coding, seed, size, &mut packet)?;
                if packet.iter().any(|&code| code > u64::from(u16::MAX)) {
                    return None;
                }
            }
            24 if seed == 0 => decode_calibrated(stream, size, &mut packet)?,
            27 if seed == 0 && mode == 26 => {
                decode_repack_packets(stream, 27, size, 1, &mut packet)?
            }
            _ => return None,
        }
        if mode == 26 {
            for (slot, &value) in output[index..].iter_mut().step_by(2).zip(&packet) {
                *slot = value;
            }
        } else {
            output.extend_from_slice(&packet);
        }
    }
    input.is_empty().then_some(())
}

#[cfg(test)]
#[test]
fn repack_packets_preserve_stereo_lanes_and_local_order() {
    let mut input = Vec::new();
    for block in [
        (0..520u64).map(|i| i % 7).collect::<Vec<_>>(),
        (0..520).map(|i| i % 119).collect(),
    ] {
        let seed = seed(&block, 1);
        let mut encoded = Vec::new();
        encode(&block, 6, seed, &mut encoded);
        input.extend_from_slice(&[6, seed]);
        input.extend_from_slice(&(encoded.len() as u32).to_le_bytes());
        input.extend(encoded);
    }
    let mut decoded = Vec::new();
    assert_eq!(
        decode_repack_packets(&input, 26, 1040, 2, &mut decoded),
        Some(())
    );
    assert!(
        decoded
            .as_chunks::<2>()
            .0
            .iter()
            .enumerate()
            .all(|(i, pair)| *pair == [i as u64 % 7, i as u64 % 119])
    );

    let mut partitions = vec![2];
    partitions.extend_from_slice(&input);
    assert_eq!(
        decode_repack_packets(&partitions, 27, 1040, 1, &mut decoded),
        Some(())
    );
    assert!(
        decoded[..520]
            .iter()
            .enumerate()
            .all(|(i, &value)| value == i as u64 % 7)
    );
    assert!(
        decoded[520..]
            .iter()
            .enumerate()
            .all(|(i, &value)| value == i as u64 % 119)
    );
    assert!(
        decode_repack_packets(
            &partitions[..partitions.len() - 1],
            27,
            1040,
            1,
            &mut decoded
        )
        .is_none()
    );
}

pub(crate) fn encode(values: &[u64], mode: u8, seed: u8, output: &mut Vec<u8>) {
    encode_experiment(values, mode, seed, &[], output);
}

struct LogModel {
    fast: u32,
    slow: u32,
    speed: u32,
    previous_sign: usize,
    length: [Counts<17>; 32],
    prefix: [[Counts<2>; 7]; 5],
    sign: [Counts<2>; 3],
}

impl LogModel {
    fn new(seed: u8, mode: u8) -> Self {
        let initial = 128 << seed.min(15);
        Self {
            fast: initial,
            slow: initial,
            speed: if mode == 20 { 4 } else { 6 },
            previous_sign: 0,
            length: std::array::from_fn(|context| {
                let center = ((context / 4) * 2 + 1) as i32;
                Counts::new(std::array::from_fn(|class| {
                    let distance = (class as i32 - center).unsigned_abs().min(5);
                    (32 >> distance) as u16
                }))
            }),
            prefix: std::array::from_fn(|_| std::array::from_fn(|_| Counts::new([16, 16]))),
            sign: std::array::from_fn(|_| Counts::new([16, 16])),
        }
    }

    fn scale(&self) -> u32 {
        ((self.fast >> 8) + 1).ilog2().min(15)
    }

    fn context(&self) -> usize {
        4 * (self.scale() / 2) as usize
            + 2 * usize::from(4 * self.fast > 5 * self.slow)
            + usize::from(self.previous_sign == 0)
    }

    fn prefix_band(&self, class: usize) -> usize {
        (class as i32 - self.scale() as i32 + 1).clamp(0, 4) as usize
    }

    fn observe(&mut self, magnitude: u32, sign: usize) {
        let value = magnitude << 8;
        self.fast =
            self.fast - (self.fast >> self.speed) + (value.min(5 * self.fast + 1024) >> self.speed);
        self.slow = self.slow - (self.slow >> 7) + (value >> 7);
        self.previous_sign = if magnitude == 0 { 0 } else { sign + 1 };
    }
}

pub(crate) fn encode_log(values: &[u64], mode: u8, seed: u8, output: &mut Vec<u8>) {
    let mut model = LogModel::new(seed, mode);
    let mut coder = Encoder {
        output,
        low: 0,
        range: u32::MAX,
        cache: 0,
        pending: 1,
    };
    for &value in values {
        let magnitude = value.div_ceil(2) as u32;
        let class = (u32::BITS - magnitude.leading_zeros()) as usize;
        let context = model.context();
        model.length[context].put(&mut coder, class);
        let sign = (value & 1) as usize;
        if class != 0 {
            let bits = class - 1;
            let band = model.prefix_band(class);
            let mut node = 0;
            let tail = bits.saturating_sub(3);
            for position in (tail..bits).rev() {
                let bit = ((magnitude >> position) & 1) as usize;
                model.prefix[band][node].put(&mut coder, bit);
                node = 2 * node + 1 + bit;
            }
            coder.raw(u64::from(magnitude), tail as u32);
            model.sign[model.previous_sign].put(&mut coder, sign);
        }
        model.observe(magnitude, sign);
    }
    for _ in 0..5 {
        coder.flush_byte();
    }
}

pub(crate) fn decode_log(
    input: &[u8],
    mode: u8,
    seed: u8,
    count: usize,
    values: &mut Vec<u64>,
) -> Option<()> {
    if seed > 35 || *input.first()? != 0 {
        return None;
    }
    let mut coder = Decoder {
        input: input.get(5..)?,
        code: u32::from_be_bytes(input.get(1..5)?.try_into().ok()?),
        range: u32::MAX,
    };
    let mut model = LogModel::new(seed, mode);
    values.clear();
    for _ in 0..count {
        let context = model.context();
        let class = model.length[context].get(&mut coder)?;
        if class == 0 {
            model.observe(0, 0);
            values.push(0);
            continue;
        }
        let bits = class - 1;
        let tail = bits.saturating_sub(3);
        let band = model.prefix_band(class);
        let mut magnitude = 1 << bits;
        let mut node = 0;
        for position in (tail..bits).rev() {
            let bit = model.prefix[band][node].get(&mut coder)?;
            magnitude |= (bit as u32) << position;
            node = 2 * node + 1 + bit;
        }
        magnitude |= coder.raw(tail as u32)? as u32;
        let sign = model.sign[model.previous_sign].get(&mut coder)?;
        model.observe(magnitude, sign);
        values.push(u64::from(2 * magnitude) - sign as u64);
    }
    Some(())
}

fn plane_context(center: u64, preceding: u64, following: u64, previous_bit: usize) -> usize {
    let relation = |neighbor: u64| {
        if neighbor == 0 {
            0
        } else if neighbor < center {
            1
        } else if neighbor == center {
            2
        } else {
            3
        }
    };
    let class = if center <= 1 {
        center as usize
    } else {
        2 + (center.ilog2().min(3) as usize)
    };
    class * 32 + relation(following) * 8 + relation(preceding) * 2 + previous_bit
}

fn plane_counts() -> [Counts<2>; 192] {
    std::array::from_fn(|context| {
        if context / 32 == 0 {
            Counts::new([30, 3])
        } else {
            Counts::new([12, 12])
        }
    })
}

pub(crate) fn encode_planes(values: &[u64], output: &mut Vec<u8>) -> bool {
    let max = values.iter().copied().max().unwrap_or(0);
    if max > u64::from(u16::MAX) {
        return false;
    }
    let width = u64::BITS - max.leading_zeros();
    output.push(width as u8);
    let mut coder = Encoder {
        output,
        low: 0,
        range: u32::MAX,
        cache: 0,
        pending: 1,
    };
    for bit in (0..width).rev() {
        let mut counts = plane_counts();
        let shift = bit + 1;
        let (mut before, mut previous_bit) = (0, 0);
        for (index, &value) in values.iter().enumerate() {
            let prefix = value >> shift;
            let after = values.get(index + 1).copied().unwrap_or(0) >> shift;
            let context = plane_context(prefix, before, after, previous_bit);
            let symbol = ((value >> bit) & 1) as usize;
            counts[context].put(&mut coder, symbol);
            before = prefix;
            previous_bit = symbol;
        }
    }
    for _ in 0..5 {
        coder.flush_byte();
    }
    true
}

pub(crate) fn decode_planes(input: &[u8], count: usize, output: &mut Vec<u64>) -> Option<()> {
    let (&width, data) = input.split_first()?;
    if width > 16 || *data.first()? != 0 {
        return None;
    }
    let mut coder = Decoder {
        input: data.get(5..)?,
        code: u32::from_be_bytes(data.get(1..5)?.try_into().ok()?),
        range: u32::MAX,
    };
    output.clear();
    output.resize(count, 0);
    for bit in (0..width).rev() {
        let mut counts = plane_counts();
        let shift = bit + 1;
        let (mut before, mut previous_bit) = (0, 0);
        for index in 0..count {
            let prefix = output[index] >> shift;
            let after = output.get(index + 1).copied().unwrap_or(0) >> shift;
            let context = plane_context(prefix, before, after, previous_bit);
            let symbol = counts[context].get(&mut coder)?;
            output[index] |= (symbol as u64) << bit;
            before = prefix;
            previous_bit = symbol;
        }
    }
    Some(())
}

const PROBABILITY: u32 = 4096;

struct Calibration {
    context: [u16; 192],
    activity: [u16; 32],
    secondary: [u16; 128],
    local: u64,
    before: u64,
    last_bit: usize,
}

impl Calibration {
    fn new() -> Self {
        Self {
            context: std::array::from_fn(|i| if i < 32 { 384 } else { 2048 }),
            activity: std::array::from_fn(|i| if i < 16 { 384 } else { 2048 }),
            secondary: std::array::from_fn(|i| ((i % 32) * 128 + 64) as u16),
            local: 0,
            before: 0,
            last_bit: 0,
        }
    }

    fn probability(&self, current: u64, next: u64) -> (u32, [usize; 3]) {
        let context = plane_context(current, self.before, next, self.last_bit);
        let local = ((self.local + 1).ilog2() / 2).min(7) as usize;
        let activity = 16 * usize::from(current != 0) + 2 * local + self.last_bit;
        let base = (3 * u32::from(self.context[context]) + u32::from(self.activity[activity])) >> 2;
        let group = usize::from(current != 0) * 2 + usize::from(self.before + next != 0);
        let secondary = 32 * group + (base >> 7).min(31) as usize;
        let probability = (3 * base + u32::from(self.secondary[secondary])) >> 2;
        (
            probability.clamp(1, PROBABILITY - 1),
            [context, activity, secondary],
        )
    }

    fn update(&mut self, indices: [usize; 3], current: u64, bit: usize) {
        let goal = (bit as i32) * PROBABILITY as i32;
        let tune = |value: &mut u16, shift: u32| {
            let start = i32::from(*value);
            *value = (start + ((goal - start + (1 << (shift - 1))) >> shift))
                .clamp(1, PROBABILITY as i32 - 1) as u16;
        };
        tune(&mut self.context[indices[0]], 5);
        tune(&mut self.activity[indices[1]], 6);
        tune(&mut self.secondary[indices[2]], 6);
        self.local = self.local - (self.local >> 4) + current;
        self.before = current;
        self.last_bit = bit;
    }
}

pub(crate) fn encode_calibrated(values: &[u64], output: &mut Vec<u8>) -> bool {
    let maximum = values.iter().copied().max().unwrap_or(0);
    if maximum > u64::from(u16::MAX) {
        return false;
    }
    let width = u64::BITS - maximum.leading_zeros();
    output.push(width as u8);
    let mut coder = Encoder {
        output,
        low: 0,
        range: u32::MAX,
        cache: 0,
        pending: 1,
    };
    for bit in (0..width).rev() {
        let mut model = Calibration::new();
        let shift = bit + 1;
        for (i, &value) in values.iter().enumerate() {
            let current = value >> shift;
            let next = values.get(i + 1).copied().unwrap_or(0) >> shift;
            let (one, indices) = model.probability(current, next);
            let zero = PROBABILITY - one;
            let symbol = ((value >> bit) & 1) as usize;
            if symbol == 0 {
                coder.put(0, zero, PROBABILITY);
            } else {
                coder.put(zero, one, PROBABILITY);
            }
            model.update(indices, current, symbol);
        }
    }
    for _ in 0..5 {
        coder.flush_byte();
    }
    true
}

pub(crate) fn decode_calibrated(input: &[u8], count: usize, output: &mut Vec<u64>) -> Option<()> {
    let (&width, data) = input.split_first()?;
    if width > 16 || *data.first()? != 0 {
        return None;
    }
    let mut coder = Decoder {
        input: data.get(5..)?,
        code: u32::from_be_bytes(data.get(1..5)?.try_into().ok()?),
        range: u32::MAX,
    };
    output.clear();
    output.resize(count, 0);
    for bit in (0..width).rev() {
        let mut model = Calibration::new();
        let shift = bit + 1;
        for index in 0..count {
            let current = output[index] >> shift;
            let next = output.get(index + 1).copied().unwrap_or(0) >> shift;
            let (one, indices) = model.probability(current, next);
            let zero = PROBABILITY - one;
            let symbol = usize::from(coder.target(PROBABILITY)? >= zero);
            if symbol == 0 {
                coder.advance(0, zero)?;
            } else {
                coder.advance(zero, one)?;
            }
            output[index] |= (symbol as u64) << bit;
            model.update(indices, current, symbol);
        }
    }
    Some(())
}

#[cfg(test)]
#[test]
fn alternate_entropy_models_restore_full_width_and_zero_residuals() {
    let samples = [0, 0, 1, 2, 255, 256, 65_534, 65_535].repeat(17);
    for values in [samples, vec![0; 33]] {
        let mut packed = Vec::new();
        let mut restored = Vec::new();
        assert!(encode_planes(&values, &mut packed));
        assert_eq!(
            decode_planes(&packed, values.len(), &mut restored),
            Some(())
        );
        assert_eq!(restored, values);
        packed[0] = 17;
        assert!(decode_planes(&packed, values.len(), &mut restored).is_none());
        packed.clear();
        assert!(encode_calibrated(&values, &mut packed));
        assert_eq!(
            decode_calibrated(&packed, values.len(), &mut restored),
            Some(())
        );
        assert_eq!(restored, values);
        for mode in [20, 21] {
            packed.clear();
            encode_log(&values, mode, 3, &mut packed);
            assert_eq!(
                decode_log(&packed, mode, 3, values.len(), &mut restored),
                Some(())
            );
            assert_eq!(restored, values);
        }
    }
}

const PARTITION_COUNTS: [usize; 3] = [2, 4, 8];
const MIN_PARTITION: usize = 64;

#[cfg(test)]
#[test]
fn partitioned_residual_models_restore_uneven_lengths_and_reject_bad_framing() {
    let values: Vec<_> = (0..1_029)
        .map(|index| (index % 11) << (4 * (index / 257)))
        .collect();
    let mut encoded = Vec::new();
    assert!(encode_partitions(
        &values,
        &[1, 2, 0, 0, 0],
        usize::MAX,
        &mut Vec::new(),
        &mut encoded,
    ));
    let mut restored = Vec::new();
    assert_eq!(
        decode_partitions(&encoded[5..], values.len(), &mut restored),
        Some(())
    );
    assert_eq!(restored, values);
    encoded[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(decode_partitions(&encoded[5..], values.len(), &mut restored).is_none());
}

pub(crate) fn encode_partitions(
    values: &[u64],
    settings: &[u8],
    mut limit: usize,
    candidate: &mut Vec<u8>,
    best: &mut Vec<u8>,
) -> bool {
    let (mut stream, mut smallest) = (Vec::new(), Vec::new());
    best.clear();
    for partitions in PARTITION_COUNTS {
        if values.len() < partitions * MIN_PARTITION {
            break;
        }
        candidate.clear();
        candidate.extend_from_slice(settings);
        candidate[3] = 18;
        candidate[4] = 0;
        candidate.push(partitions as u8);
        for index in 0..partitions {
            let part =
                &values[index * values.len() / partitions..(index + 1) * values.len() / partitions];
            let initial = seed(part, 1);
            let mut chosen = 0;
            smallest.clear();
            for mode in 4..=9 {
                stream.clear();
                encode_experiment(part, mode, initial, &[], &mut stream);
                if smallest.is_empty() || stream.len() < smallest.len() {
                    chosen = mode;
                    std::mem::swap(&mut stream, &mut smallest);
                }
            }
            candidate.extend_from_slice(&[chosen, initial]);
            candidate.extend_from_slice(&(smallest.len() as u32).to_le_bytes());
            candidate.extend_from_slice(&smallest);
            if candidate.len() >= limit {
                break;
            }
        }
        if candidate.len() < limit {
            limit = candidate.len();
            std::mem::swap(candidate, best);
        }
    }
    !best.is_empty()
}

pub(crate) fn decode_partitions(input: &[u8], count: usize, output: &mut Vec<u64>) -> Option<()> {
    let (&partitions, mut remainder) = input.split_first()?;
    let partitions = usize::from(partitions);
    if !PARTITION_COUNTS.contains(&partitions) || count < partitions * MIN_PARTITION {
        return None;
    }
    let mut values = Vec::new();
    output.clear();
    for index in 0..partitions {
        let (header, rest) = remainder.split_at_checked(6)?;
        let mode = header[0];
        if !(4..=9).contains(&mode) {
            return None;
        }
        let length = u32::from_le_bytes(header[2..6].try_into().ok()?) as usize;
        let (stream, rest) = rest.split_at_checked(length)?;
        let size = (index + 1) * count / partitions - index * count / partitions;
        decode_experiment(stream, mode, header[1], size, &[], &mut values)?;
        output.extend_from_slice(&values);
        remainder = rest;
    }
    remainder.is_empty().then_some(())
}

pub(crate) fn encode_experiment(
    values: &[u64],
    mode: u8,
    seed: u8,
    history: &[u64],
    output: &mut Vec<u8>,
) {
    encode_with_waveform(values, mode, seed, history, std::iter::empty(), output);
}

pub(crate) fn encode_with_waveform(
    values: &[u64],
    mode: u8,
    seed: u8,
    history: &[u64],
    mut waveform: impl Iterator<Item = i64>,
    output: &mut Vec<u8>,
) {
    let mut coder = Encoder {
        output,
        low: 0,
        range: u32::MAX,
        cache: 0,
        pending: 1,
    };
    let mut model = Model::for_stream(mode, seed, history);
    let mode = model.mode;
    for &original in values {
        let value = model.translate(original, false);
        let divisor = model.divisor();
        let context = model.context();
        let symbol = if mode >= 6 { value.div_ceil(2) } else { value };
        let quotient = (symbol / u64::from(divisor)).min(ESCAPE) as usize;
        model.quotient[context].put(&mut coder, quotient);
        if quotient as u64 == ESCAPE {
            let tail = symbol - ESCAPE * u64::from(divisor);
            if mode >= 4 {
                let base = divisor.ilog2();
                let shifted = tail + (1 << base);
                let top = shifted.ilog2();
                model.tail[context / 3].put(&mut coder, (top - base) as usize);
                coder.raw(shifted, top);
            } else {
                let bits = u64::BITS - tail.leading_zeros();
                coder.put(bits, 1, 37);
                coder.raw(tail, bits.saturating_sub(1));
            }
        } else {
            let remainder = symbol as u32 - quotient as u32 * divisor;
            if mode >= 2 && divisor >= 4 {
                let bin = 4 * remainder / divisor;
                model.fraction[quotient.min(2) + 3 * (context / 3)].put(&mut coder, bin as usize);
                let (start, width) = fraction_bounds(bin, divisor);
                coder.put(remainder - start, 1, width);
            } else {
                coder.put(remainder, 1, divisor);
            }
        }
        if mode >= 6 && symbol != 0 {
            model.sign[model.previous_sign].put(&mut coder, (value & 1) as usize);
        }
        model.observe_original(original, waveform.next());
        model.observe(value, quotient);
    }
    for _ in 0..5 {
        coder.flush_byte();
    }
}

pub(crate) fn decode(
    input: &[u8],
    mode: u8,
    seed: u8,
    count: usize,
    values: &mut Vec<u64>,
) -> Option<()> {
    if mode >= MODES {
        return None;
    }
    decode_experiment(input, mode, seed, count, &[], values)
}

pub(crate) fn decode_experiment(
    input: &[u8],
    mode: u8,
    seed: u8,
    count: usize,
    history: &[u64],
    values: &mut Vec<u64>,
) -> Option<()> {
    values.clear();
    decode_with_waveform(input, mode, seed, count, history, |original| {
        values.push(original);
        Some(None)
    })
}

pub(crate) fn decode_with_waveform(
    input: &[u8],
    mode: u8,
    seed: u8,
    count: usize,
    history: &[u64],
    mut restore: impl FnMut(u64) -> Option<Option<i64>>,
) -> Option<()> {
    if !(mode <= 11 || matches!(mode, 16 | 17)) || seed > 35 || *input.first()? != 0 {
        return None;
    }
    let mut coder = Decoder {
        input: input.get(5..)?,
        code: u32::from_be_bytes(input.get(1..5)?.try_into().ok()?),
        range: u32::MAX,
    };
    let mut model = Model::for_stream(mode, seed, history);
    let mode = model.mode;
    for _ in 0..count {
        let divisor = model.divisor();
        let context = model.context();
        let quotient = model.quotient[context].get(&mut coder)?;
        let remainder = if quotient as u64 == ESCAPE {
            if mode >= 4 {
                let base = divisor.ilog2();
                let top = base + model.tail[context / 3].get(&mut coder)? as u32;
                if top > 35 {
                    return None;
                }
                (1u64 << top) + coder.raw(top)? - (1u64 << base)
            } else {
                let bits = coder.uniform(37)?;
                if bits == 0 {
                    0
                } else {
                    (1u64 << (bits - 1)) | coder.raw(bits - 1)?
                }
            }
        } else if mode >= 2 && divisor >= 4 {
            let bin = model.fraction[quotient.min(2) + 3 * (context / 3)].get(&mut coder)?;
            let (start, width) = fraction_bounds(bin as u32, divisor);
            u64::from(start + coder.uniform(width)?)
        } else {
            u64::from(coder.uniform(divisor)?)
        };
        let symbol = quotient as u64 * u64::from(divisor) + remainder;
        let value = if mode >= 6 && symbol != 0 {
            2 * symbol - model.sign[model.previous_sign].get(&mut coder)? as u64
        } else {
            symbol
        };
        if value > MAX_CODE {
            return None;
        }
        let original = model.translate(value, true);
        model.observe_original(original, restore(original)?);
        model.observe(value, quotient);
    }
    (coder.input.is_empty() && coder.code == 0).then_some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_modes_round_trip_and_reject_truncation() {
        let data: Vec<u64> = (0..2048)
            .map(|i| match i % 13 {
                0 => MAX_CODE,
                1..=4 => 0,
                _ => (i * 7919) % (1 << (i % 22)),
            })
            .collect();
        for mode in 0..MODES {
            for seed in [0, 8, 35] {
                let mut output = vec![];
                encode(&data, mode, seed, &mut output);
                let mut result = vec![];
                decode(&output, mode, seed, data.len(), &mut result).unwrap();
                assert_eq!(data, result);
                assert!(
                    decode(
                        &output[..output.len() - 1],
                        mode,
                        seed,
                        data.len(),
                        &mut result
                    )
                    .is_none()
                );
            }
        }
    }

    #[test]
    fn contextual_and_warm_started_modes_round_trip() {
        let data: Vec<_> = (0..2048)
            .map(|i| {
                if i % 19 == 0 {
                    MAX_CODE
                } else {
                    (723 * i) % 8191
                }
            })
            .collect();
        let history = &data[21..981];
        let waveform: Vec<i64> = (0..data.len())
            .map(|i| ((i * 133 % 9_091) as i64) - 4_545)
            .collect();
        for mode in [8, 9, 10, 11, 16, 17] {
            let mut encoded = Vec::new();
            let initial = seed(history, 1);
            if mode >= 16 {
                encode_with_waveform(
                    &data,
                    mode,
                    initial,
                    history,
                    waveform.iter().copied(),
                    &mut encoded,
                );
            } else {
                encode_experiment(&data, mode, initial, history, &mut encoded);
            }
            let mut actual = Vec::new();
            decode_with_waveform(&encoded, mode, initial, data.len(), history, |value| {
                let sample = (mode >= 16).then(|| waveform[actual.len()]);
                actual.push(value);
                Some(sample)
            })
            .unwrap();
            assert_eq!(data, actual);
        }
    }
}
