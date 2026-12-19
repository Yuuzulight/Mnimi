//! Reversible rank mapping over the sample values used by a PCM stream.
use crate::range;

pub(crate) struct SampleMap {
    first: i16,
    levels: Vec<i16>,
    ranks: Vec<u32>,
}

impl SampleMap {
    fn from_levels(levels: Vec<i16>, first: i16, last: i16) -> Self {
        let mut ranks = Vec::with_capacity(extent(first, last));
        let mut index = 0;
        for sample in i32::from(first)..=i32::from(last) {
            while index < levels.len() && i32::from(levels[index]) < sample {
                index += 1;
            }
            ranks.push(index as u32);
        }
        Self {
            first,
            levels,
            ranks,
        }
    }

    pub(crate) fn prepare(
        samples: &[i16],
        first: i16,
        last: i16,
        out: &mut Vec<u8>,
    ) -> Option<Self> {
        let span = extent(first, last);
        let mut bitmap = vec![0u8; span.div_ceil(8)];
        for &sample in samples {
            let index = (i32::from(sample) - i32::from(first)) as usize;
            bitmap[index / 8] |= 1 << (index % 8);
        }
        let levels = bitmap_levels(&bitmap, first, span);
        if levels.len() < 2 || levels.len() == span {
            return None;
        }
        let count = (levels.len() - 1) as u16;
        let gaps: Vec<_> = levels
            .windows(2)
            .map(|pair| (i32::from(pair[1]) - i32::from(pair[0]) - 1) as u64)
            .collect();
        let (mut candidate, mut packed) = (Vec::new(), Vec::new());
        let compressed = range::select_unpartitioned_repack(
            &gaps,
            &[1, 0, 0, 0, 0],
            bitmap.len(),
            &mut candidate,
            &mut packed,
        );
        out.clear();
        out.push(u8::from(compressed));
        out.extend_from_slice(&count.to_le_bytes());
        if compressed {
            out.extend_from_slice(&packed[3..5]);
            out.extend_from_slice(&((packed.len() - 5) as u32).to_le_bytes());
            out.extend_from_slice(&packed[5..]);
        } else {
            out.extend_from_slice(&bitmap);
        }
        Some(Self::from_levels(levels, first, last))
    }

    pub(crate) fn read(input: &mut &[u8], first: i16, last: i16) -> Option<Self> {
        let (&[kind, a, b], rest) = input.split_first_chunk::<3>()?;
        *input = rest;
        let count = usize::from(u16::from_le_bytes([a, b])) + 1;
        let span = extent(first, last);
        if !(2..span).contains(&count) {
            return None;
        }
        let levels = match kind {
            0 => {
                let (bitmap, rest) = input.split_at_checked(span.div_ceil(8))?;
                *input = rest;
                if !span.is_multiple_of(8) && bitmap.last()?.checked_shr((span % 8) as u32)? != 0 {
                    return None;
                }
                bitmap_levels(bitmap, first, span)
            }
            1 => {
                let mut gaps = Vec::new();
                read_entropy(input, count - 1, &mut gaps, 0)?;
                let mut values = Vec::with_capacity(count);
                let mut sample = i32::from(first);
                values.push(first);
                for gap in gaps {
                    sample = sample.checked_add(i32::try_from(gap).ok()?.checked_add(1)?)?;
                    if sample > i32::from(last) {
                        return None;
                    }
                    values.push(sample as i16);
                }
                values
            }
            _ => return None,
        };
        if levels.len() != count || levels.first() != Some(&first) || levels.last() != Some(&last) {
            return None;
        }
        Some(Self::from_levels(levels, first, last))
    }

    fn rank(&self, sample: i16) -> Option<i32> {
        self.ranks
            .get((i32::from(sample) - i32::from(self.first)) as usize)
            .map(|&index| index as i32)
    }

    pub(crate) fn clamp_prediction(&self, prediction: i64) -> i16 {
        prediction.clamp(
            i64::from(self.first),
            i64::from(*self.levels.last().unwrap()),
        ) as i16
    }

    pub(crate) fn difference(&self, sample: i16, prediction: i16) -> i32 {
        self.rank(sample).unwrap() - self.rank(prediction).unwrap()
    }

    pub(crate) fn restore(&self, prediction: i16, residual: i32) -> Option<i16> {
        let index = self.rank(prediction)?.checked_add(residual)?;
        self.levels.get(usize::try_from(index).ok()?).copied()
    }

    fn reference_rank(&self, prediction: i16, mode: u8) -> (i32, bool) {
        let ceiling = self.rank(prediction).unwrap();
        let above = self.levels[ceiling as usize];
        let occupied = above == prediction;
        if mode == 2 && !occupied && ceiling > 0 {
            let below = self.levels[ceiling as usize - 1];
            if i32::from(prediction) - i32::from(below) <= i32::from(above) - i32::from(prediction)
            {
                return (ceiling - 1, false);
            }
        }
        (ceiling, mode == 3 && !occupied)
    }

    pub(crate) fn mapped_difference(&self, sample: i16, prediction: i16, mode: u8) -> i32 {
        let (reference, skip_zero) = self.reference_rank(prediction, mode);
        let delta = self.rank(sample).unwrap() - reference;
        delta + i32::from(skip_zero && delta >= 0)
    }

    pub(crate) fn restore_mapped(&self, prediction: i16, residual: i32, mode: u8) -> Option<i16> {
        let (reference, skip_zero) = self.reference_rank(prediction, mode);
        if skip_zero && residual == 0 {
            return None;
        }
        let delta = residual - i32::from(skip_zero && residual > 0);
        let index = reference.checked_add(delta)?;
        self.levels.get(usize::try_from(index).ok()?).copied()
    }
}

fn extent(first: i16, last: i16) -> usize {
    (i32::from(last) - i32::from(first) + 1) as usize
}

fn bitmap_levels(bitmap: &[u8], first: i16, span: usize) -> Vec<i16> {
    (0..span)
        .filter(|&index| bitmap[index / 8] & (1 << (index % 8)) != 0)
        .map(|index| (i32::from(first) + index as i32) as i16)
        .collect()
}

pub(crate) fn read_entropy(
    input: &mut &[u8],
    count: usize,
    out: &mut Vec<u64>,
    version: u8,
) -> Option<()> {
    let (&[mode, seed, a, b, c, d], rest) = input.split_first_chunk::<6>()?;
    let (stream, rest) = rest.split_at_checked(u32::from_le_bytes([a, b, c, d]) as usize)?;
    *input = rest;
    match mode {
        6..=9 => range::decode_experiment(stream, mode, seed, count, &[], out),
        19 if seed == 0 => range::decode_planes(stream, count, out),
        20 | 21 => {
            range::decode_log(stream, mode, seed, count, out)?;
            out.iter()
                .all(|&code| code <= u64::from(u16::MAX))
                .then_some(())
        }
        24 if seed == 0 => range::decode_calibrated(stream, count, out),
        27 if seed == 0 => range::decode_repack_packets(stream, 27, count, 1, out),
        range::mixer::MODE if version >= 23 && seed == 0 => {
            crate::mix_repack::decode_mixer(stream, count, 1, version, out)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_ranks_preserve_signed_extremes_and_reject_out_of_range_values() {
        let samples = [i16::MIN, -41, 0, 12, 27, 256, i16::MAX];
        let mut packed = Vec::new();
        let map = SampleMap::prepare(&samples, i16::MIN, i16::MAX, &mut packed).unwrap();
        assert!(packed.len() < 8192);
        let decoded = SampleMap::read(&mut packed.as_slice(), i16::MIN, i16::MAX).unwrap();
        for sample in samples {
            for prediction in [i16::MIN, -43, 22, 257, i16::MAX] {
                assert_eq!(
                    decoded.restore(prediction, map.difference(sample, prediction)),
                    Some(sample)
                );
                for mode in 1..=3 {
                    assert_eq!(
                        decoded.restore_mapped(
                            prediction,
                            map.mapped_difference(sample, prediction, mode),
                            mode
                        ),
                        Some(sample)
                    );
                }
            }
        }
        assert!(decoded.restore(0, i32::MAX).is_none());
        packed[1..3].fill(0);
        assert!(SampleMap::read(&mut packed.as_slice(), i16::MIN, i16::MAX).is_none());
    }
}
