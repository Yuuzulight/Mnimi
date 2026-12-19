//! Exact byte-cost search over ordinary Rice partitions whose boundaries can move.

const MAX_K: usize = 36;
const TRANSITION_BITS: u64 = 8;

pub(crate) fn atom_size(_: usize) -> usize {
    8
}

pub(crate) fn run_parameter(atoms: usize, groups: usize) -> u8 {
    (atoms / groups).ilog2().saturating_sub(1) as u8
}

pub(crate) struct Plan {
    pub groups: Vec<(usize, u8)>,
    pub bits: usize,
}

pub(crate) fn plan(residuals: &[u64], channels: usize) -> Plan {
    let frames = residuals.len() / channels;
    let stride = atom_size(frames) * channels;
    let atoms = residuals.len().div_ceil(stride);
    let mut transitions = vec![0u64; atoms];
    let mut best_ids = vec![0; atoms];
    let mut costs = [TRANSITION_BITS; MAX_K + 1];
    let k_max = residuals
        .iter()
        .copied()
        .max()
        .unwrap()
        .checked_ilog2()
        .unwrap_or(0) as usize;
    let costs = &mut costs[..=k_max.min(MAX_K)];
    let mut best = 0;
    for (i, chunk) in residuals.chunks(stride).enumerate() {
        let switch = costs[best] + TRANSITION_BITS;
        for (k, cost) in costs.iter_mut().enumerate() {
            if switch < *cost {
                *cost = switch;
                transitions[i] |= 1 << k;
            }
            *cost += chunk.iter().map(|&sample| sample >> k).sum::<u64>()
                + (k as u64 + 1) * chunk.len() as u64;
        }
        best = (0..costs.len()).min_by_key(|&k| costs[k]).unwrap();
        best_ids[i] = best;
    }
    let mut bits = costs[best];
    let mut end = atoms;
    let mut groups = Vec::new();
    for i in (1..atoms).rev() {
        if transitions[i] & (1 << best) != 0 {
            groups.push((end - i, best as u8));
            best = best_ids[i - 1];
            end = i;
            bits -= TRANSITION_BITS;
        }
    }
    groups.push((end, best as u8));
    bits -= TRANSITION_BITS;
    groups.reverse();
    Plan {
        groups,
        bits: bits as usize,
    }
}

#[cfg(test)]
mod tests {
    use super::plan;
    use crate::{
        rice::{Coding, Decoder, Encoder},
        wav::Pcm,
    };

    #[test]
    fn partitions_find_change_off_the_equal_grid() {
        let residuals: Vec<_> = (0..128).map(|i| if i < 48 { 0 } else { 127 }).collect();
        let selected = plan(&residuals, 1);
        assert_eq!(selected.groups, [(6, 0), (10, 6)]);
        assert_eq!(selected.bits, 48 + 8 * 80);
    }

    #[test]
    fn both_packed_record_types_restore_and_reject_invalid_headers() {
        let pcm = Pcm {
            channels: 1,
            width: 2,
            sample_rate: 16_000,
        };
        let original: Vec<u8> = (0..129)
            .flat_map(|i| {
                let sample = if (41..87).contains(&i) {
                    1017_i16 - i * 13
                } else {
                    0
                };
                sample.to_le_bytes()
            })
            .collect();
        let lpc = [1, 2, 1, 0, 0, 0, 0, 0, 0];
        let adaptive = [1, 2, 0, 0, 0, 0];
        for (linear, adaptive, coding) in [
            (Some(lpc.as_slice()), None, Coding::LinearPacked),
            (None, Some(adaptive.as_slice()), Coding::AdaptivePacked),
        ] {
            let mut encoder = Encoder::default();
            let (_, payload) = encoder
                .encode_variable(&original, pcm, linear, adaptive, original.len())
                .unwrap();
            assert_eq!(
                Decoder::default()
                    .decode(payload, original.len(), coding)
                    .unwrap(),
                original
            );
            for (offset, bad) in [(0, 0), (1, 0), (2, 255), (3, 0), (3, 255)] {
                let mut corrupt = payload.to_vec();
                corrupt[offset] = bad;
                assert!(
                    Decoder::default()
                        .decode(&corrupt, original.len(), coding)
                        .is_none()
                );
            }
            assert!(
                Decoder::default()
                    .decode(&payload[..payload.len() - 1], original.len(), coding)
                    .is_none()
            );
        }
    }
}
