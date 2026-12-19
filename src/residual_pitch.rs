//! Model periodicity remaining after the first predictor.
use crate::range;

const SHIFT: u32 = 12;
const MAX_LAG: usize = 2048;

fn fold(value: i16) -> u64 {
    let value = i32::from(value);
    ((value << 1) ^ (value >> 31)) as u64
}

fn unfold(value: u64) -> i16 {
    (value >> 1) as i16 ^ -((value & 1) as i16)
}

fn prediction(value: i16, coefficient: i16) -> i16 {
    ((i32::from(value) * i32::from(coefficient) + (1 << (SHIFT - 1))) >> SHIFT) as i16
}

pub(crate) fn encode(values: &[u64], channels: usize, output: &mut Vec<u8>) -> bool {
    if values.len() < 512 || values.iter().any(|&code| code > u64::from(u16::MAX)) {
        return false;
    }
    let values: Vec<_> = values.iter().copied().map(unfold).collect();
    let maximum = MAX_LAG.min(values.len() / 3);
    let minimum = 35 * channels;
    if minimum > maximum {
        return false;
    }
    let samples = values[maximum..].iter().step_by((values.len() / 384) | 1);
    let energy = samples
        .clone()
        .map(|&value| f64::from(value).powi(2))
        .sum::<f64>();
    let mut ranked = [(0.018, 0, 0); 2];
    for lag in (minimum..=maximum).step_by(channels) {
        let previous = &values[maximum - lag..];
        let (mut cross, mut past_energy) = (0.0, 0.0);
        for (&here, &previous) in samples
            .clone()
            .zip(previous.iter().step_by((values.len() / 384) | 1))
        {
            let past = f64::from(previous);
            cross += f64::from(here) * past;
            past_energy += past * past;
        }
        let score = cross * cross / (1.0 + energy * past_energy);
        if score > ranked[1].0 && past_energy > 0.0 {
            let coefficient = (cross / past_energy * 4096.0)
                .round()
                .clamp(-6144.0, 6144.0) as i16;
            let index = usize::from(score <= ranked[0].0);
            if index == 0 {
                ranked[1] = ranked[0];
            }
            ranked[index] = (score, lag, coefficient);
        }
    }
    let mut best = Vec::new();
    let mut candidate = Vec::new();
    let mut residuals = Vec::new();
    for (_, lag, coefficient) in ranked {
        if lag < channels || coefficient == 0 {
            continue;
        }
        residuals.clear();
        for (index, &value) in values.iter().enumerate() {
            let past = if index >= lag { values[index - lag] } else { 0 };
            residuals.push(fold(value.wrapping_sub(prediction(past, coefficient))));
        }
        let seed = range::seed(&residuals, channels);
        for mode in [7, 20, 22] {
            candidate.clear();
            candidate.extend_from_slice(&(lag as u16).to_le_bytes());
            candidate.extend_from_slice(&coefficient.to_le_bytes());
            candidate.extend_from_slice(&[mode, seed]);
            match mode {
                22 => {
                    range::encode_planes(&residuals, &mut candidate);
                }
                20 => range::encode_log(&residuals, mode, seed, &mut candidate),
                _ => range::encode_experiment(&residuals, mode, seed, &[], &mut candidate),
            }
            if best.is_empty() || candidate.len() < best.len() {
                std::mem::swap(&mut candidate, &mut best);
            }
        }
    }
    if best.is_empty() {
        return false;
    }
    output.extend_from_slice(&best);
    true
}

pub(crate) fn decode(
    input: &[u8],
    count: usize,
    channels: usize,
    output: &mut Vec<u64>,
) -> Option<()> {
    let (header, stream) = input.split_at_checked(6)?;
    let lag = u16::from_le_bytes(header[..2].try_into().ok()?) as usize;
    let coefficient = i16::from_le_bytes(header[2..4].try_into().ok()?);
    if !(channels..=MAX_LAG.min(count / 3)).contains(&lag)
        || !lag.is_multiple_of(channels)
        || coefficient.unsigned_abs() > 6144
    {
        return None;
    }
    let seed = header[5];
    match header[4] {
        7 => range::decode_experiment(stream, 7, seed, count, &[], output)?,
        20 => range::decode_log(stream, 20, seed, count, output)?,
        22 => range::decode_planes(stream, count, output)?,
        _ => return None,
    }
    for index in 0..count {
        let code = output[index];
        if code > u64::from(u16::MAX) {
            return None;
        }
        let past = if index >= lag {
            unfold(output[index - lag])
        } else {
            0
        };
        output[index] = fold(unfold(code).wrapping_add(prediction(past, coefficient)));
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn periodic_ringing_round_trips_and_invalid_lag_fails() {
        let values: Vec<_> = (0..3122)
            .map(|i| fold((i % 117 * 23 - 1200) as i16))
            .collect();
        let mut packed = Vec::new();
        assert!(encode(&values, 1, &mut packed));
        let mut output = Vec::new();
        assert_eq!(decode(&packed, values.len(), 1, &mut output), Some(()));
        assert_eq!(output, values);
        packed[..2].fill(0);
        assert!(decode(&packed, values.len(), 1, &mut output).is_none());
    }
}
