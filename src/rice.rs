use crate::wav::Pcm;

const PREDICTORS: [&[i64]; 5] = [&[], &[1], &[2, -1], &[3, -3, 1], &[4, -6, 4, -1]];
const SETTINGS_BYTES: usize = 4;
const MAX_RICE_K: u32 = 36;

fn prediction(samples: &[i64], index: usize, channels: usize, order: usize) -> i64 {
    PREDICTORS[order]
        .iter()
        .enumerate()
        .map(|(lag, coefficient)| coefficient * samples[index - (lag + 1) * channels])
        .sum()
}

fn read_sample(bytes: &[u8]) -> i64 {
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
}

impl Encoder {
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

struct Bits<'a> {
    bytes: &'a [u8],
    cursor: usize,
}

impl Bits<'_> {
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

#[derive(Default)]
pub(crate) struct Decoder {
    samples: Vec<i64>,
    bytes: Vec<u8>,
}

impl Decoder {
    pub(crate) fn decode(&mut self, payload: &[u8], length: usize) -> Option<&[u8]> {
        let &[channels, width, order, k] = payload.get(..SETTINGS_BYTES)? else {
            return None;
        };
        let (channels, width, order, k) = (
            usize::from(channels),
            usize::from(width),
            usize::from(order),
            u32::from(k),
        );
        if !(1..=32).contains(&channels)
            || !(1..=4).contains(&width)
            || order >= PREDICTORS.len()
            || k > MAX_RICE_K
            || !length.is_multiple_of(channels * width)
        {
            return None;
        }
        let warm_len = order * channels * width;
        if warm_len >= length {
            return None;
        }
        let warm = payload.get(SETTINGS_BYTES..SETTINGS_BYTES + warm_len)?;
        let mut bits = Bits {
            bytes: &payload[SETTINGS_BYTES + warm_len..],
            cursor: 0,
        };
        let bound = 1i64 << (8 * width - 1);
        self.samples.clear();
        self.samples
            .extend(warm.chunks_exact(width).map(read_sample));
        self.bytes.clear();
        self.bytes.extend_from_slice(warm);
        while self.samples.len() < length / width {
            let quotient = bits.unary()?;
            // A fourth difference between signed 32-bit samples fits in 36 signed bits.
            if quotient > ((1u64 << 36) - 1) >> k {
                return None;
            }
            let code = (quotient << k) | bits.take(k)?;
            let sample =
                prediction(&self.samples, self.samples.len(), channels, order) + unfold(code);
            if !(-bound..bound).contains(&sample) {
                return None;
            }
            self.samples.push(sample);
            append_sample(sample, width, &mut self.bytes);
        }
        if bits.cursor.div_ceil(8) != bits.bytes.len()
            || bits.take((bits.cursor.next_multiple_of(8) - bits.cursor) as u32)? != 0
        {
            return None;
        }
        Some(&self.bytes)
    }
}
