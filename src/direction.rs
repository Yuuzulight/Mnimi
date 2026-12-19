//! Select the direction of prediction by complete coded size.
use crate::regression;

const RAW: u8 = 0;
const FORWARD: u8 = 1;
const REVERSE: u8 = 2;

fn reverse(bytes: &[u8], stride: usize, output: &mut Vec<u8>) {
    output.clear();
    for frame in bytes.chunks_exact(stride).rev() {
        output.extend_from_slice(frame);
    }
}

pub(crate) fn encode(pcm: &[u8], channels: usize, mut limit: usize, best: &mut Vec<u8>) -> bool {
    best.clear();
    let stride = 2 * channels;
    if !(1..=2).contains(&channels) || !pcm.len().is_multiple_of(stride) {
        return false;
    }
    let frames = pcm.len() / stride;
    let (mut reversed, mut candidate, mut forward, mut backward) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for pieces in [1, 2] {
        if frames < pieces * 128 {
            break;
        }
        candidate.clear();
        candidate.extend_from_slice(&[channels as u8, pieces as u8]);
        for index in 0..pieces {
            let start = index * frames / pieces * stride;
            let end = (index + 1) * frames / pieces * stride;
            let piece = &pcm[start..end];
            reverse(piece, stride, &mut reversed);
            let budget = limit.saturating_sub(candidate.len() + 5).min(piece.len());
            let has_forward =
                pieces > 1 && regression::encode(piece, channels, budget, &mut forward);
            let ceiling = if has_forward { forward.len() } else { budget };
            let (mode, payload) = if regression::encode(&reversed, channels, ceiling, &mut backward)
            {
                (REVERSE, backward.as_slice())
            } else if has_forward {
                (FORWARD, forward.as_slice())
            } else {
                (RAW, piece)
            };
            candidate.push(mode);
            candidate.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            candidate.extend_from_slice(payload);
            if candidate.len() >= limit {
                break;
            }
        }
        if candidate.len() < limit {
            limit = candidate.len();
            std::mem::swap(&mut candidate, best);
        }
    }
    !best.is_empty()
}

pub(crate) fn decode(input: &[u8], length: usize, output: &mut Vec<u8>, version: u8) -> Option<()> {
    let (&[channels, pieces], mut input) = input.split_first_chunk::<2>()?;
    let (channels, pieces) = (usize::from(channels), usize::from(pieces));
    if !(1..=2).contains(&channels) || !(1..=2).contains(&pieces) {
        return None;
    }
    let stride = 2 * channels;
    let frames = length / stride;
    if !length.is_multiple_of(stride) || frames < pieces * 128 {
        return None;
    }
    output.clear();
    let mut scratch = Vec::new();
    for index in 0..pieces {
        let (&[mode, a, b, c, d], rest) = input.split_first_chunk::<5>()?;
        let packed = u32::from_le_bytes([a, b, c, d]) as usize;
        let (piece, rest) = rest.split_at_checked(packed)?;
        input = rest;
        let size = ((index + 1) * frames / pieces - index * frames / pieces) * stride;
        match mode {
            RAW if packed == size => output.extend_from_slice(piece),
            FORWARD | REVERSE if packed < size => {
                let layout = *piece.first()?;
                if (channels == 1) != (layout == 0) {
                    return None;
                }
                regression::decode(piece, size, &mut scratch, version)?;
                if mode == FORWARD {
                    output.extend_from_slice(&scratch);
                } else {
                    for frame in scratch.chunks_exact(stride).rev() {
                        output.extend_from_slice(frame);
                    }
                }
            }
            _ => return None,
        }
    }
    input.is_empty().then_some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reverse_prediction_preserves_non_even_stereo_frame_counts() {
        let pcm: Vec<_> = (0..129)
            .flat_map(|i| {
                let left = (i * 243 - 16000) as i16;
                [left, left / 2].into_iter().flat_map(i16::to_le_bytes)
            })
            .collect();
        let mut record = Vec::new();
        let mut restored = Vec::new();
        assert!(encode(&pcm, 2, usize::MAX, &mut record));
        assert_eq!(decode(&record, pcm.len(), &mut restored, 0), Some(()));
        assert_eq!(restored, pcm);
        record[3..7].fill(255);
        assert!(decode(&record, pcm.len(), &mut restored, 0).is_none());
    }
}
