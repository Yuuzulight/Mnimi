//! Structured coding for v71 model metadata. Audio stream stays byte-identical.
use super::{DISTRIBUTION_METADATA_LIMIT, MIXTURE_WIDTHS};
use crate::range::wide;

#[path = "meeting_hierarchy.rs"]
mod hierarchy;

enum Stream<'a> {
    Write(wide::Encoder),
    Read(wide::Decoder<'a>),
}

impl Stream<'_> {
    fn bit(&mut self, counts: &mut [u32; 2], value: usize) -> Option<usize> {
        let split = counts[0];
        let total = split + counts[1];
        let bit = match self {
            Self::Write(_) => value,
            Self::Read(coder) => usize::from(coder.target(total)? >= split),
        };
        let (lo, hi) = if bit == 0 { (0, split) } else { (split, total) };
        match self {
            Self::Write(coder) => coder.put(lo, hi, total),
            Self::Read(coder) => coder.advance(lo, hi)?,
        }
        counts[bit] += 2;
        Some(bit)
    }
}

// Predictor choices are packed LSB first. Code them as individual symbols.
// Reuse the same traversal for reading and writing, including padding bits.
fn transform(stream: &mut Stream, plain: &mut [u8], count: usize, flags: u8) -> Option<()> {
    if flags == 16 || plain.len() > DISTRIBUTION_METADATA_LIMIT {
        return None;
    }
    let (&mut id, rest) = plain.split_first_mut()?;
    let n = count.div_ceil(*MIXTURE_WIDTHS.get(usize::from(id))?);
    let (selectors, model) = rest.split_at_mut_checked((n * 5).div_ceil(8))?;
    if flags >= 17 {
        return hierarchy::transform(stream, selectors, n, model, flags);
    }
    let mut trees = vec![[[1u32; 2]; 32]; 32];
    let mut prior = 0;
    for i in 0..n {
        let tree = &mut trees[if flags & 1 != 0 { prior } else { 0 }];
        let mut node = 1;
        prior = 0;
        for j in 0..5 {
            let k = 5 * i + if flags & 2 != 0 { j } else { 4 - j };
            let b = &mut selectors[k / 8];
            let bit = stream.bit(&mut tree[node], usize::from((*b >> (k % 8)) & 1))?;
            *b = (*b & !(1 << (k % 8))) | ((bit as u8) << (k % 8));
            node = 2 * node + bit;
            prior |= bit << (k % 5);
        }
    }
    if !(n * 5).is_multiple_of(8) && selectors.last()? >> (n * 5 % 8) != 0 {
        return None;
    }
    // Rich model header, dense signed weights, then optional temperature map.
    let (header, weights) = model.split_at_mut_checked(6)?;
    if header[0] != 1 {
        return None;
    }
    let width = usize::from(header[1]);
    let first = 95 * width;
    let middle = first + width * width;
    let end = middle + width * (3 * usize::from(header[2]) + 3);
    if end >= weights.len() {
        return None;
    }
    let mut nodes = [[1u32; 2]; 256];
    for (i, byte) in weights.iter_mut().enumerate() {
        if i == end || (flags & 4 != 0 && (i == first || i == middle)) {
            nodes = [[1; 2]; 256];
        }
        let fold = flags & 8 != 0 && i < end;
        let value = if fold {
            (*byte << 1) ^ ((*byte as i8 >> 7) as u8)
        } else {
            *byte
        };
        let mut node = 1;
        for j in (0..8).rev() {
            let bit = stream.bit(&mut nodes[node], usize::from((value >> j) & 1))?;
            node = 2 * node + bit;
        }
        let v = node as u8;
        *byte = if fold {
            (v >> 1) ^ 0u8.wrapping_sub(v & 1)
        } else {
            v
        };
    }
    Some(())
}

fn header_start(id: u8, count: usize) -> Option<usize> {
    Some(1 + (count.div_ceil(*MIXTURE_WIDTHS.get(usize::from(id))?) * 5).div_ceil(8))
}

pub(super) fn pack(plain: &[u8], count: usize) -> Option<Vec<u8>> {
    pack_modes(plain, count, 0..16)
}
pub(super) fn pack_modes(
    plain: &[u8],
    count: usize,
    modes: impl Iterator<Item = u8>,
) -> Option<Vec<u8>> {
    let id = *plain.first()?;
    let start = header_start(id, count)?;
    let mut best = None;
    for flags in modes {
        let mut data = vec![flags, id];
        data.extend_from_slice(plain.get(start..start + 6)?);
        let mut stream = Stream::Write(wide::Encoder::new());
        transform(&mut stream, &mut plain.to_vec(), count, flags)?;
        let Stream::Write(coder) = stream else {
            unreachable!()
        };
        data.extend(coder.finish());
        if best.as_ref().is_none_or(|v: &Vec<u8>| data.len() < v.len()) {
            best = Some(data);
        }
    }
    (unpack(best.as_ref()?, plain.len(), count)? == plain).then_some(best?)
}

pub(super) fn unpack(data: &[u8], size: usize, count: usize) -> Option<Vec<u8>> {
    let (&[flags, id], data) = data.split_first_chunk::<2>()?;
    let (header, body) = data.split_at_checked(6)?;
    if size > DISTRIBUTION_METADATA_LIMIT {
        return None;
    }
    let start = header_start(id, count)?;
    let mut plain = vec![0; size];
    plain.get_mut(start..start + 6)?.copy_from_slice(header);
    plain[0] = id;
    let mut stream = Stream::Read(wide::Decoder::new(body)?);
    transform(&mut stream, &mut plain, count, flags)?;
    let Stream::Read(coder) = stream else {
        unreachable!()
    };
    coder.finished().then_some(plain)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_metadata_modes_preserve_signed_weights_and_partial_selectors() {
        let count = 1025;
        // Three five-bit selectors at stride 512, then a rich two-unit model.
        let mut plain = vec![1, 0x41, 0x08, 1, 2, 1, 5, 6, 7];
        plain.extend((0..206).map(|i| (i * 67) as u8));
        plain.extend([4, 3]);
        for flags in (0..16).chain(17..=255) {
            let mut data = vec![flags, 1];
            data.extend_from_slice(&plain[3..9]);
            let mut stream = Stream::Write(wide::Encoder::new());
            transform(&mut stream, &mut plain.clone(), count, flags).unwrap();
            let Stream::Write(coder) = stream else {
                unreachable!()
            };
            data.extend(coder.finish());
            assert_eq!(unpack(&data, plain.len(), count).unwrap(), plain);
            assert!(unpack(&data[..data.len() - 1], plain.len(), count).is_none());
            data[0] = 16;
            assert!(unpack(&data, plain.len(), count).is_none());
        }
        plain[2] |= 128;
        assert!(pack(&plain, count).is_none());
    }
}
