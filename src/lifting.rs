//! Reversible Haar and 5/3 lifting of interleaved prediction residuals.

use crate::range;

fn fold(value: i64) -> u64 {
    ((value << 1) ^ (value >> 63)) as u64
}
fn unfold(value: u64) -> i64 {
    ((value >> 1) as i64) ^ -((value & 1) as i64)
}

fn adjustment(
    details: &[u64],
    frame: usize,
    channel: usize,
    channels: usize,
    five_three: bool,
) -> i64 {
    let count = details.len() / channels;
    if count == 0 {
        return 0;
    }
    let at = |index: usize| unfold(details[index.min(count - 1) * channels + channel]);
    if five_three {
        (at(frame.saturating_sub(1)) + at(frame) + 2) >> 2
    } else if frame < count {
        at(frame) >> 1
    } else {
        0
    }
}

pub(crate) fn encode(
    values: &[u64],
    channels: usize,
    mode: u8,
    output: &mut Vec<u8>,
    scratch: &mut Vec<u64>,
) -> Option<()> {
    let frames = values.len() / channels;
    if frames < 2 {
        return None;
    }
    let low_frames = frames.div_ceil(2);
    let split = low_frames * channels;
    let five_three = mode >= 14;
    let mode = 6 + (mode & 1);
    scratch.resize(values.len(), 0);
    let (low, high) = scratch.split_at_mut(split);
    let at = |frame, channel| unfold(values[frame * channels + channel]);
    for frame in 0..frames / 2 {
        for channel in 0..channels {
            let even = at(2 * frame, channel);
            let prediction = if five_three {
                (even + at((2 * frame + 2).min(2 * (low_frames - 1)), channel)) >> 1
            } else {
                even
            };
            high[frame * channels + channel] = fold(at(2 * frame + 1, channel) - prediction);
        }
    }
    for frame in 0..low_frames {
        for channel in 0..channels {
            low[frame * channels + channel] = fold(
                at(2 * frame, channel) + adjustment(high, frame, channel, channels, five_three),
            );
        }
    }
    if scratch.iter().any(|&v| v > range::MAX_CODE) {
        return None;
    }
    let (low, high) = scratch.split_at(split);
    let low_seed = range::seed(low, channels);
    let high_seed = range::seed(high, channels);
    let start = output.len();
    output.extend_from_slice(&[low_seed, high_seed, 0, 0, 0, 0]);
    range::encode(low, mode, low_seed, output);
    let low_size = (output.len() - start - 6) as u32;
    output[start + 2..start + 6].copy_from_slice(&low_size.to_le_bytes());
    range::encode(high, mode, high_seed, output);
    Some(())
}

pub(crate) fn decode(
    input: &[u8],
    channels: usize,
    count: usize,
    mode: u8,
    output: &mut Vec<u64>,
) -> Option<()> {
    let frames = count / channels;
    if frames < 2 {
        return None;
    }
    let five_three = mode >= 14;
    let mode = 6 + (mode & 1);
    let low_frames = frames.div_ceil(2);
    let low_size = u32::from_le_bytes(input.get(2..6)?.try_into().ok()?) as usize;
    let (low_stream, high_stream) = input.get(6..)?.split_at_checked(low_size)?;
    let (mut low, mut high) = (Vec::new(), Vec::new());
    range::decode(low_stream, mode, input[0], low_frames * channels, &mut low)?;
    range::decode(
        high_stream,
        mode,
        input[1],
        frames / 2 * channels,
        &mut high,
    )?;
    join(&low, &high, channels, count, five_three, output)
}

fn join(
    low: &[u64],
    high: &[u64],
    channels: usize,
    count: usize,
    five_three: bool,
    output: &mut Vec<u64>,
) -> Option<()> {
    let frames = count / channels;
    let low_frames = frames.div_ceil(2);
    output.resize(count, 0);
    for frame in 0..low_frames {
        for channel in 0..channels {
            let value = unfold(low[frame * channels + channel])
                - adjustment(high, frame, channel, channels, five_three);
            output[2 * frame * channels + channel] = fold(value);
        }
    }
    for frame in 0..frames / 2 {
        for channel in 0..channels {
            let even = unfold(output[2 * frame * channels + channel]);
            let next = unfold(output[2 * (frame + 1).min(low_frames - 1) * channels + channel]);
            let prediction = if five_three { (even + next) >> 1 } else { even };
            output[(2 * frame + 1) * channels + channel] =
                fold(prediction + unfold(high[frame * channels + channel]));
        }
    }
    output.iter().all(|&v| v <= range::MAX_CODE).then_some(())
}

pub(crate) fn repack(
    input: &[u8],
    channels: usize,
    count: usize,
    mode: u8,
    output: &mut Vec<u8>,
) -> Option<()> {
    let frames = count / channels;
    let first_size = u32::from_le_bytes(input.get(2..6)?.try_into().ok()?) as usize;
    let (first, second) = input.get(6..)?.split_at_checked(first_size)?;
    let rmode = 6 + (mode & 1);
    let mut result = [Vec::new(), Vec::new()];
    let mut headers = [0; 4];
    let settings = [channels as u8, 0, 0, 0, 0];
    let mut candidate = Vec::new();
    let mut values = Vec::new();
    for (i, (stream, count)) in [(first, frames.div_ceil(2)), (second, frames / 2)]
        .into_iter()
        .enumerate()
    {
        let seed = input[i];
        range::decode(stream, rmode, seed, count * channels, &mut values)?;
        if range::select_unpartitioned_repack(
            &values,
            &settings,
            stream.len() + 5,
            &mut candidate,
            &mut result[i],
        ) {
            headers[2 * i..2 * i + 2].copy_from_slice(&result[i][3..5]);
            result[i].drain(..5);
        } else {
            headers[2 * i..2 * i + 2].copy_from_slice(&[rmode, seed]);
            result[i].extend_from_slice(stream);
        }
    }
    let [first, second] = result;
    if 9 + first.len() + second.len() >= input.len() {
        return None;
    }
    output.push(u8::from(mode >= 14));
    output.extend_from_slice(&headers);
    output.extend_from_slice(&(first.len() as u32).to_le_bytes());
    output.extend(first);
    output.extend(second);
    Some(())
}

pub(crate) fn decode_repacked(
    input: &[u8],
    channels: usize,
    count: usize,
    output: &mut Vec<u64>,
) -> Option<()> {
    let (&[lift, mode1, seed1, mode2, seed2, a, b, c, d], data) = input.split_first_chunk::<9>()?;
    let frames = count / channels;
    if lift > 1 || frames < 2 {
        return None;
    }
    let (first, second) = data.split_at_checked(u32::from_le_bytes([a, b, c, d]) as usize)?;
    let (mut low, mut high) = (Vec::new(), Vec::new());
    for (bytes, mode, seed, count, values) in [
        (first, mode1, seed1, frames.div_ceil(2) * channels, &mut low),
        (second, mode2, seed2, frames / 2 * channels, &mut high),
    ] {
        match mode {
            6..=9 => range::decode_experiment(bytes, mode, seed, count, &[], values)?,
            19 if seed == 0 => range::decode_planes(bytes, count, values)?,
            20 | 21 => {
                range::decode_log(bytes, mode, seed, count, values)?;
                if values.iter().any(|&code| code > u64::from(u16::MAX)) {
                    return None;
                }
            }
            24 if seed == 0 => range::decode_calibrated(bytes, count, values)?,
            _ => return None,
        }
    }
    join(&low, &high, channels, count, lift == 1, output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_lifts_restore_odd_multichannel_residuals() {
        let values: Vec<_> = (0..47 * 3).map(|i| fold((81 * i % 301) - 151)).collect();
        for mode in 12..16 {
            let mut encoded = Vec::new();
            encode(&values, 3, mode, &mut encoded, &mut Vec::new()).unwrap();
            let mut restored = Vec::new();
            decode(&encoded, 3, values.len(), mode, &mut restored).unwrap();
            assert_eq!(restored, values);
            assert!(
                decode(
                    &encoded[..encoded.len() - 1],
                    3,
                    values.len(),
                    mode,
                    &mut restored
                )
                .is_none()
            );
        }
    }
}
