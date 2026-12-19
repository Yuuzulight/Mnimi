//! Independently predicted channels with reversible 16-bit stereo transforms.
use crate::rice::{Decoder, Encoder};

const PREDICTORS: [u8; 4] = [45, 54, 56, 61];
const HEADER: usize = 5;

fn sample(bytes: [u8; 2]) -> i16 {
    i16::from_le_bytes(bytes)
}

pub(crate) fn split(left: i16, right: i16, transform: u8) -> (i16, i16) {
    let side = right.wrapping_sub(left);
    match transform {
        1 => (left, side),
        2 => (right, side),
        3 => (left.wrapping_add(side >> 1), side),
        _ => (left, right),
    }
}

pub(crate) fn join(first: i16, second: i16, transform: u8) -> (i16, i16) {
    match transform {
        1 => (first, first.wrapping_add(second)),
        2 => (first.wrapping_sub(second), first),
        3 => {
            let left = first.wrapping_sub(second >> 1);
            (left, left.wrapping_add(second))
        }
        _ => (first, second),
    }
}

#[derive(Default)]
pub(crate) struct Search {
    channels: [Vec<u8>; 2],
    streams: [Vec<u8>; 2],
    scratch: Vec<u8>,
    encoder: Encoder,
}

impl Search {
    pub(crate) fn encode(&mut self, pcm: &[u8], mut limit: usize, best: &mut Vec<u8>) -> bool {
        let (frames, remainder) = pcm.as_chunks::<4>();
        best.clear();
        if !remainder.is_empty() || frames.len() < 64 {
            return false;
        }
        for transform in 0..=3 {
            let [first, second] = &mut self.channels;
            first.clear();
            second.clear();
            for &[a, b, c, d] in frames {
                let (x, y) = split(sample([a, b]), sample([c, d]), transform);
                first.extend_from_slice(&x.to_le_bytes());
                second.extend_from_slice(&y.to_le_bytes());
            }
            let mut budget = limit.saturating_sub(HEADER);
            for (channel, stream) in self.channels.iter().zip(self.streams.iter_mut()) {
                stream.clear();
                for predictor in PREDICTORS {
                    let ceiling = if stream.is_empty() {
                        budget
                    } else {
                        stream.len()
                    };
                    if self.encoder.encode_range_edge(
                        channel,
                        [1, 2],
                        predictor,
                        6,
                        ceiling,
                        &mut self.scratch,
                    ) {
                        std::mem::swap(&mut self.scratch, stream);
                    }
                }
                if stream.is_empty() {
                    break;
                }
                budget -= stream.len();
            }
            let [first, second] = &self.streams;
            if first.is_empty() || second.is_empty() || HEADER + first.len() + second.len() >= limit
            {
                continue;
            }
            best.clear();
            best.push(transform);
            best.extend_from_slice(&(first.len() as u32).to_le_bytes());
            best.extend_from_slice(first);
            best.extend_from_slice(second);
            limit = best.len();
        }
        !best.is_empty()
    }
}

#[derive(Default)]
pub(crate) struct StereoDecoder {
    first: Decoder,
    second: Decoder,
    output: Vec<u8>,
}

impl StereoDecoder {
    pub(crate) fn decode(&mut self, payload: &[u8], length: usize, version: u8) -> Option<&[u8]> {
        let transform = *payload.first()?;
        if transform > 3 || !length.is_multiple_of(4) || length < 4 * 64 {
            return None;
        }
        let first_length = u32::from_le_bytes(payload.get(1..HEADER)?.try_into().ok()?) as usize;
        let (first, second) = payload.get(HEADER..)?.split_at_checked(first_length)?;
        for stream in [first, second] {
            let mode = *stream.get(3)?;
            let supported = mode < crate::range::MODES
                || (version >= 18 && matches!(mode, 19 | 23))
                || (version >= 19 && mode == 24)
                || (version >= 20 && matches!(mode, 20 | 21 | 27))
                || (version >= 23 && mode == crate::range::mixer::MODE);
            if stream.get(..2)? != [1, 2] || !supported {
                return None;
            }
        }
        self.first.entropy_version = version;
        self.second.entropy_version = version;
        let first = self.first.decode_range(first, length / 2, false)?;
        let second = self.second.decode_range(second, length / 2, false)?;
        self.output.clear();
        for (&x, &y) in first
            .as_chunks::<2>()
            .0
            .iter()
            .zip(second.as_chunks::<2>().0)
        {
            let (left, right) = join(sample(x), sample(y), transform);
            self.output.extend_from_slice(&left.to_le_bytes());
            self.output.extend_from_slice(&right.to_le_bytes());
        }
        Some(&self.output)
    }

    pub(crate) fn entropy_candidate(&self, payload: &[u8], result: &mut Vec<u8>) -> Option<()> {
        self.recode_entropy(payload, result, Decoder::entropy_candidate)
    }

    pub(crate) fn calibrated_candidate(&self, payload: &[u8], result: &mut Vec<u8>) -> Option<()> {
        self.recode_entropy(payload, result, Decoder::calibrated_candidate)
    }

    pub(crate) fn repack_candidate(&self, payload: &[u8], result: &mut Vec<u8>) -> Option<()> {
        self.recode_entropy(payload, result, Decoder::repack_candidate)
    }

    pub(crate) fn mixed_candidate(&self, payload: &[u8], result: &mut Vec<u8>) -> Option<()> {
        self.recode_entropy(payload, result, Decoder::mixed_candidate)
    }

    pub(crate) fn corrected_candidate(&self, payload: &[u8], result: &mut Vec<u8>) -> Option<()> {
        self.recode_entropy(payload, result, Decoder::corrected_candidate)
    }

    fn recode_entropy(
        &self,
        payload: &[u8],
        result: &mut Vec<u8>,
        recode: fn(&Decoder, &[u8], bool, &mut Vec<u8>) -> bool,
    ) -> Option<()> {
        let size = u32::from_le_bytes(payload.get(1..HEADER)?.try_into().ok()?) as usize;
        let (first, second) = payload.get(HEADER..)?.split_at_checked(size)?;
        let (mut first_candidate, mut second_candidate) = (Vec::new(), Vec::new());
        let first_changed = recode(&self.first, first, false, &mut first_candidate);
        let second_changed = recode(&self.second, second, false, &mut second_candidate);
        if !first_changed && !second_changed {
            return None;
        }
        let first = if first_changed {
            &first_candidate
        } else {
            first
        };
        let second = if second_changed {
            &second_candidate
        } else {
            second
        };
        result.clear();
        result.push(payload[0]);
        result.extend_from_slice(&(first.len() as u32).to_le_bytes());
        result.extend_from_slice(first);
        result.extend_from_slice(second);
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stereo_candidates_preserve_wrapping_and_validate_framing() {
        for transform in 0..=3 {
            for left in [i16::MIN, -1, 0, 1, i16::MAX] {
                for right in [i16::MIN, -1, 0, 1, i16::MAX] {
                    let (x, y) = split(left, right, transform);
                    assert_eq!(join(x, y, transform), (left, right));
                }
            }
        }
        let pcm: Vec<u8> = (0i16..1025)
            .flat_map(|i| {
                let left = i.wrapping_mul(31991);
                [left, left.wrapping_add(i % 3 - 1)].map(i16::to_le_bytes)
            })
            .flatten()
            .collect();
        let mut encoded = Vec::new();
        assert!(Search::default().encode(&pcm, pcm.len(), &mut encoded));
        assert_ne!(encoded[0], 0);
        assert_eq!(
            StereoDecoder::default().decode(&encoded, pcm.len(), 17),
            Some(pcm.as_slice())
        );
        encoded[1..5].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(
            StereoDecoder::default()
                .decode(&encoded, pcm.len(), 17)
                .is_none()
        );
    }
}
