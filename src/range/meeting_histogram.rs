//! Static magnitude tables selected by the recent causal residual scale.

use super::{Decoder, Encoder};

const TOTAL: u32 = 32_768;
const CONTEXTS: usize = 32;
const BUCKETS: usize = 57;

struct Table {
    cumulative: [u32; BUCKETS + 1],
    sign: [u32; 2],
}

fn event(magnitude: u32) -> (usize, u32) {
    let extra = magnitude.max(1).ilog2().saturating_sub(2);
    ((4 * extra + (magnitude >> extra)) as usize, extra)
}

fn split(code: u64) -> Option<(u32, bool)> {
    (code <= u64::from(u16::MAX)).then(|| (((code + 1) >> 1) as u32, code & 1 != 0))
}

fn context(scale: i64) -> usize {
    let whole = ((scale + 127) >> 7).max(1) as u32;
    let level = whole.ilog2();
    (2 * level + u32::from(2 * whole >= 3 << level)) as usize
}

fn observe(scale: &mut i64, magnitude: u32, shift: u8) {
    *scale += ((i64::from(magnitude) << 7) - *scale) >> shift;
}

fn sign_prior(counts: [u32; 2]) -> u32 {
    let [positive, negative] = counts;
    (((u64::from(negative) * u64::from(TOTAL)) + u64::from(TOTAL / 2))
        / (u64::from(positive) + u64::from(negative) + 1))
        .clamp(1, u64::from(TOTAL - 1)) as u32
}

fn train(residuals: &[u64], shift: u8) -> Option<[Option<Table>; CONTEXTS]> {
    let mut counts = [[0u32; BUCKETS]; CONTEXTS];
    let mut signs = [[[0u32; 2]; 2]; CONTEXTS];
    let mut scale = 1 << 10;
    let mut previous_sign = 0;
    for &code in residuals {
        let (magnitude, negative) = split(code)?;
        let band = context(scale);
        counts[band][event(magnitude).0] += 1;
        if magnitude != 0 {
            signs[band][previous_sign][usize::from(negative)] += 1;
        }
        observe(&mut scale, magnitude, shift);
        previous_sign = usize::from(negative);
    }
    Some(std::array::from_fn(|index| {
        let counts = counts[index];
        let sum: u32 = counts.iter().sum();
        if sum == 0 {
            return None;
        }
        let live = counts.iter().filter(|&&count| count != 0).count() as u32;
        let mut frequency = counts.map(|count| {
            if count == 0 {
                0
            } else {
                1 + (u64::from(count) * u64::from(TOTAL - live) / u64::from(sum)) as u32
            }
        });
        let largest = counts.iter().enumerate().max_by_key(|(_, count)| *count)?.0;
        frequency[largest] += TOTAL - frequency.iter().sum::<u32>();
        let mut cumulative = [0u32; BUCKETS + 1];
        for (i, count) in frequency.into_iter().enumerate() {
            cumulative[i + 1] = cumulative[i] + count;
        }
        Some(Table {
            cumulative,
            sign: signs[index].map(sign_prior),
        })
    }))
}

pub(crate) fn encode(residuals: &[u64], shift: u8) -> Option<Vec<u8>> {
    if !matches!(shift, 3 | 5) || residuals.is_empty() || residuals.len() > 1_048_576 {
        return None;
    }
    let tables = train(residuals, shift)?;
    let bands = tables.iter().enumerate().fold(0u32, |bits, (i, table)| {
        bits | (u32::from(table.is_some()) << i)
    });
    let mut output = vec![shift];
    output.extend_from_slice(&bands.to_le_bytes());
    for table in tables.iter().flatten() {
        let mut mask = 0u64;
        let mut values = Vec::new();
        for (i, pair) in table.cumulative.windows(2).enumerate() {
            let count = pair[1] - pair[0];
            if count != 0 {
                mask |= 1 << i;
                values.extend_from_slice(&(count as u16).to_le_bytes());
            }
        }
        output.extend_from_slice(&mask.to_le_bytes());
        output.extend(values);
        for sign in table.sign {
            output.extend_from_slice(&(sign as u16).to_le_bytes());
        }
    }
    let mut coder = Encoder {
        output: &mut output,
        low: 0,
        range: u32::MAX,
        cache: 0,
        pending: 1,
    };
    let mut scale = 1 << 10;
    let mut previous_sign = 0;
    for &code in residuals {
        let (magnitude, negative) = split(code)?;
        let table = tables[context(scale)].as_ref()?;
        let (bucket, extra) = event(magnitude);
        let lower = table.cumulative[bucket];
        coder.put(lower, table.cumulative[bucket + 1] - lower, TOTAL);
        coder.raw(u64::from(magnitude), extra);
        if magnitude != 0 {
            let positive = TOTAL - table.sign[previous_sign];
            let (lower, count) = if negative {
                (positive, TOTAL - positive)
            } else {
                (0, positive)
            };
            coder.put(lower, count, TOTAL);
        }
        observe(&mut scale, magnitude, shift);
        previous_sign = usize::from(negative);
    }
    for _ in 0..5 {
        coder.flush_byte();
    }
    Some(output)
}

fn parse_table(input: &mut &[u8]) -> Option<Table> {
    let (&mask, rest) = input.split_first_chunk::<8>()?;
    *input = rest;
    let mask = u64::from_le_bytes(mask);
    if mask == 0 || mask >> BUCKETS != 0 {
        return None;
    }
    let mut cumulative = [0u32; BUCKETS + 1];
    for i in 0..BUCKETS {
        let mut count = 0;
        if mask & (1 << i) != 0 {
            let (&bytes, rest) = input.split_first_chunk::<2>()?;
            *input = rest;
            count = u32::from(u16::from_le_bytes(bytes));
            if count == 0 {
                return None;
            }
        }
        cumulative[i + 1] = cumulative[i] + count;
    }
    let (&[a, b, c, d], rest) = input.split_first_chunk::<4>()?;
    *input = rest;
    let sign = [u16::from_le_bytes([a, b]), u16::from_le_bytes([c, d])].map(u32::from);
    (cumulative[BUCKETS] == TOTAL && sign.iter().all(|value| (1..TOTAL).contains(value)))
        .then_some(Table { cumulative, sign })
}

pub(crate) fn decode(input: &[u8], count: usize) -> Option<Vec<u16>> {
    let (&[shift, a, b, c, d], mut input) = input.split_first_chunk::<5>()?;
    if !matches!(shift, 3 | 5) || !(1..=1_048_576).contains(&count) {
        return None;
    }
    let mask = u32::from_le_bytes([a, b, c, d]);
    let mut tables = [const { None }; CONTEXTS];
    for (i, table) in tables.iter_mut().enumerate() {
        if mask & (1 << i) != 0 {
            *table = Some(parse_table(&mut input)?);
        }
    }
    let (&[0, a, b, c, d], rest) = input.split_first_chunk::<5>()? else {
        return None;
    };
    let mut coder = Decoder {
        input: rest,
        code: u32::from_be_bytes([a, b, c, d]),
        range: u32::MAX,
    };
    let mut scale = 1 << 10;
    let mut previous_sign = 0;
    let mut output = Vec::with_capacity(count);
    for _ in 0..count {
        let table = tables[context(scale)].as_ref()?;
        let target = coder.target(TOTAL)?;
        let bucket = table.cumulative.partition_point(|&value| value <= target) - 1;
        let lower = table.cumulative[bucket];
        coder.advance(lower, table.cumulative[bucket + 1] - lower)?;
        let extra = (bucket.saturating_sub(4) / 4) as u32;
        let magnitude = ((bucket as u32 - 4 * extra) << extra) | coder.raw(extra)? as u32;
        let mut negative = false;
        if magnitude != 0 {
            let positive = TOTAL - table.sign[previous_sign];
            negative = coder.target(TOTAL)? >= positive;
            let (lower, count) = if negative {
                (positive, TOTAL - positive)
            } else {
                (0, positive)
            };
            coder.advance(lower, count)?;
        }
        if magnitude > 32768 || (magnitude == 32768 && !negative) {
            return None;
        }
        output.push((2 * magnitude - u32::from(negative)) as u16);
        observe(&mut scale, magnitude, shift);
        previous_sign = usize::from(negative);
    }
    (coder.input.is_empty() && coder.code == 0).then_some(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histogram_round_trips_scale_changes_and_truncation() {
        let values: Vec<_> = (0..8192)
            .map(|i| {
                if i % 71 == 0 {
                    65535
                } else if i % 233 < 192 {
                    i % 13
                } else {
                    i * 13 % 65535
                }
            })
            .collect();
        let expected: Vec<_> = values.iter().map(|&x| x as u16).collect();
        for shift in [3, 5] {
            let data = encode(&values, shift).unwrap();
            assert_eq!(decode(&data, values.len()), Some(expected.clone()));
            assert!(decode(&data[..data.len() - 1], values.len()).is_none());
            assert!(decode(&data, values.len() + 1).is_none());
        }
    }
}
