//! Static byte rANS for the sparse coefficient rows preceding the v115 stream.
use super::invalid;
use std::io;
const LOWER: u32 = 1 << 23;

fn unpack_rows(input: &[u8]) -> Option<(Vec<u8>, usize)> {
    let tag = u16::from_le_bytes(input.get(..2)?.try_into().ok()?);
    let n = usize::from(tag & 16383);
    let mode = usize::from(tag >> 14);
    let bias = [16, 4, 12, 32][mode];
    let mut cdf = [0u32; 257];
    let mut total = 0;
    for (i, cell) in cdf[1..].iter_mut().enumerate() {
        total += (if i < 128 || mode == 0 { 65536 } else { 32768 })
            / (bias + (i as u8 as i8).unsigned_abs() as u32);
        *cell = total;
    }
    for (i, v) in cdf.iter_mut().enumerate() {
        *v = i as u32 + (*v as u64 * 3840 / total as u64) as u32;
    }
    let mut state = u32::from_le_bytes(input.get(2..6)?.try_into().ok()?);
    if n == 0 || !(LOWER..LOWER * 256).contains(&state) {
        return None;
    }
    let mut pos = 6;
    let mut bytes = Vec::with_capacity(n);
    for _ in 0..n {
        let slot = state & 4095;
        let i = cdf.partition_point(|&x| x <= slot) - 1;
        bytes.push(i as u8);
        state = (state >> 12) * (cdf[i + 1] - cdf[i]) + (slot - cdf[i]);
        while state < LOWER {
            state = state * 256 + u32::from(*input.get(pos)?);
            pos += 1;
        }
    }
    (state == LOWER).then_some((bytes, pos))
}

pub(super) fn expand(body: &mut Vec<u8>) -> io::Result<()> {
    let err = || invalid("invalid sparse coefficient packet");
    let word = |i: usize| {
        body.get(i..i + 2)
            .map(|x| usize::from(u16::from_le_bytes([x[0], x[1]])))
    };
    let m = 7 + word(5).ok_or_else(err)?;
    let start = m + 2 + (word(m).ok_or_else(err)? & 4095);
    let (rows, size) = unpack_rows(body.get(start..).ok_or_else(err)?).ok_or_else(err)?;
    if body.len() - start - size <= 32 {
        return Err(err());
    }
    body.splice(start..start + size, rows);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_invalid_packets() {
        for len in 0..64 {
            assert!(expand(&mut vec![0; len]).is_err());
            assert!(expand(&mut vec![255; len]).is_err());
        }
        assert!(unpack_rows(&[1, 0, 0, 0, 128, 0]).is_none());
        assert!(unpack_rows(&[1, 0, 255, 255, 255, 255]).is_none());
    }
}
