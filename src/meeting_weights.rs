//! Independent lossless packing of v82 correction weights.
use crate::range::wide;

enum Stream<'a> {
    Write(wide::Encoder),
    Read(wide::Decoder<'a>),
}

impl Stream<'_> {
    fn uniform(&mut self, x: u32, total: u32) -> Option<u32> {
        match self {
            Self::Write(coder) => {
                if x >= total {
                    return None;
                }
                coder.put(x, x + 1, total);
                Some(x)
            }
            Self::Read(coder) => {
                let t = coder.target(total)?;
                coder.advance(t, t + 1)?;
                Some(t)
            }
        }
    }

    fn scales(&mut self, bytes: &mut [u8], mode: u8) -> Option<()> {
        const K: usize = 16;
        const UNIT: u32 = 1 << 16;
        let mut tables = [[0u32; 257]; K];
        for (k, tab) in tables.iter_mut().enumerate() {
            let scale = [1u64, 2, 4, 8, 12, 20, 32, 64][k % 8];
            let mut mass = [0u64; 129];
            mass[0] = 1 << 28;
            for t in 1..129 {
                mass[t] = if k < 8 {
                    mass[t - 1] * scale / (scale + 1)
                } else {
                    mass[t - 1] * scale * scale / (scale * scale + t as u64)
                };
            }
            let sum = mass[0] + 2 * mass[1..128].iter().sum::<u64>() + mass[128];
            let mut acc = 0;
            for j in 0..256usize {
                acc += mass[j.abs_diff(128)];
                tab[j + 1] = j as u32 + 1 + (acc * 65280 / sum) as u32;
            }
        }
        let mut w = [65536u64; K];
        for x in bytes {
            let total = w.iter().sum::<u64>();
            let cdf = |v: usize| {
                (w.iter()
                    .zip(&tables)
                    .map(|(&a, t)| a * u64::from(t[v]))
                    .sum::<u64>()
                    / total) as u32
            };
            let value = match self {
                Self::Write(_) => usize::from(*x ^ 128),
                Self::Read(coder) => {
                    let target = coder.target(UNIT)?;
                    let (mut a, mut b) = (0, 256);
                    while b - a > 1 {
                        let m = (a + b) / 2;
                        if cdf(m) <= target { a = m } else { b = m }
                    }
                    a
                }
            };
            let (lo, hi) = (cdf(value), cdf(value + 1));
            match self {
                Self::Write(coder) => coder.put(lo, hi, UNIT),
                Self::Read(coder) => coder.advance(lo, hi)?,
            }
            *x = value as u8 ^ 128;
            for (v, t) in w.iter_mut().zip(&tables) {
                *v *= u64::from(t[value + 1] - t[value]);
            }
            let den = w.iter().sum::<u64>();
            let reset = 1u64 << [9, 12, 14, 16][usize::from((mode - 1) % 4)];
            for v in &mut w {
                *v = reset + (*v * (1 << 20)) / den;
            }
        }
        Some(())
    }

    fn group(&mut self, data: &mut [u8], width: usize, mode: u8) -> Option<()> {
        if mode != 0 && width == 1 && (mode <= 4 || data.len() >= 120) {
            return self.scales(data, mode);
        }
        let bits = width * 8;
        let mut counts = [1u32; 17];
        let mut total = bits as u32 + 1;
        for b in data.chunks_exact_mut(width) {
            let x = if width == 1 {
                i32::from(b[0] as i8)
            } else {
                i32::from(i16::from_le_bytes([b[0], b[1]]))
            };
            let z = 1 + ((x << 1) ^ (x >> 31)) as u32;
            let mut start = 0;
            let k = match self {
                Self::Write(coder) => {
                    let k = z.ilog2() as usize;
                    start = counts[..k].iter().sum();
                    coder.put(start, start + counts[k], total);
                    k
                }
                Self::Read(coder) => {
                    let t = coder.target(total)?;
                    let mut k = 0;
                    while t >= start + counts[k] {
                        start += counts[k];
                        k += 1;
                    }
                    coder.advance(start, start + counts[k])?;
                    k
                }
            };
            counts[k] += 2;
            total += 2;
            let suffix = self.uniform(z.wrapping_sub(1 << k), 1 << k)?;
            let code = (1 << k) + suffix - 1;
            if code >= 1 << bits {
                return None;
            }
            let value = ((code >> 1) as i32) ^ -((code & 1) as i32);
            b.copy_from_slice(&value.to_le_bytes()[..width]);
        }
        Some(())
    }

    fn transform(&mut self, b: &mut Vec<u8>, mode: u8) -> Option<()> {
        b[0] = self.uniform(b[0].into(), 16)? as u8;
        b[617] = self.uniform(b[617].into(), 64)? as u8;
        let rows = 1 + b[617].count_ones() as usize;
        let end = 618 + rows * 33;
        if matches!(self, Self::Read(_)) {
            b.resize(end + 56, 0);
        }
        if b.len() != end + 56 {
            return None;
        }
        for i in (1..13).chain(137..149) {
            b[i] = self.uniform(b[i].into(), 256)? as u8;
        }
        for i in (341..349)
            .chain([535, 584, 600])
            .chain((618..=end).step_by(33))
        {
            b[i] = self.uniform(b[i].into(), 32)? as u8;
        }
        for (a, c, w) in [
            (13, 137, 1),
            (149, 341, 2),
            (349, 353, 2),
            (353, 535, 1),
            (536, 584, 1),
            (585, 600, 1),
            (601, 617, 1),
            (end + 1, end + 56, 1),
        ] {
            self.group(&mut b[a..c], w, mode)?;
        }
        let mut values = Vec::with_capacity(32 * rows);
        for row in b[618..end].as_chunks::<33>().0 {
            values.extend_from_slice(&row[1..]);
        }
        self.group(&mut values, 1, mode)?;
        for (row, src) in b[618..end]
            .as_chunks_mut::<33>()
            .0
            .iter_mut()
            .zip(values.as_chunks::<32>().0)
        {
            row[1..].copy_from_slice(src);
        }
        Some(())
    }
    // Keep the v83 correction prefix intact. A single extra group models
    // the three signed vectors after transmitting their binary exponents.
    fn extra(&mut self, b: &mut Vec<u8>, mode: u8) -> Option<()> {
        let sizes = [58usize, 88, 118];
        let idx = if matches!(self, Self::Read(_)) {
            0
        } else {
            sizes
                .iter()
                .position(|&n| n == usize::from(*b.first().unwrap_or(&0)))? as u32
        };
        let n = sizes[self.uniform(idx, 3)? as usize];
        let len = 52 + 2 * n;
        if matches!(self, Self::Read(_)) {
            b.resize(len, 0);
            b[0] = n as u8;
        }
        if b.len() != len {
            return None;
        }
        let mut values = Vec::with_capacity(2 * n + 48);
        let parts = [(1, n), (2 + n, n), (3 + 2 * n, 48)];
        for (i, count) in parts {
            b[i] = self.uniform(u32::from(b[i]), 31)? as u8;
            values.extend_from_slice(&b[i + 1..i + 1 + count]);
        }
        self.group(&mut values, 1, mode)?;
        let mut offset = 0;
        for (i, count) in parts {
            b[i + 1..i + 1 + count].copy_from_slice(&values[offset..offset + count]);
            offset += count;
        }
        Some(())
    }
}

pub(crate) fn pack_extended(data: &[u8], extra: &[u8]) -> Option<Vec<u8>> {
    pack_mode(data, extra, 0)
}
pub(crate) fn pack_mode(data: &[u8], extra: &[u8], mode: u8) -> Option<Vec<u8>> {
    if !(707..=905).contains(&data.len()) || extra.len() > 288 {
        return None;
    }
    let mut stream = Stream::Write(wide::Encoder::new());
    stream.transform(&mut data.to_vec(), mode)?;
    stream.extra(&mut extra.to_vec(), mode)?;
    let Stream::Write(coder) = stream else {
        return None;
    };
    Some(coder.finish())
}

pub(crate) fn unpack_extended(data: &[u8]) -> Option<Vec<u8>> {
    unpack_mode(data, 0)
}
pub(crate) fn unpack_mode(data: &[u8], mode: u8) -> Option<Vec<u8>> {
    let mut b = vec![0; 618];
    let mut stream = Stream::Read(wide::Decoder::new(data)?);
    stream.transform(&mut b, mode)?;
    let mut extra = vec![];
    stream.extra(&mut extra, mode)?;
    let Stream::Read(coder) = stream else {
        return None;
    };
    b.extend(extra);
    coder.finished().then_some(b)
}

pub(crate) fn pack(data: &[u8]) -> Option<Vec<u8>> {
    if !(707..=905).contains(&data.len()) {
        return None;
    }
    let mut stream = Stream::Write(wide::Encoder::new());
    stream.transform(&mut data.to_vec(), 0)?;
    let Stream::Write(coder) = stream else {
        return None;
    };
    Some(coder.finish())
}

pub(crate) fn unpack(data: &[u8]) -> Option<Vec<u8>> {
    let mut b = vec![0; 618];
    let mut stream = Stream::Read(wide::Decoder::new(data)?);
    stream.transform(&mut b, 0)?;
    let Stream::Read(coder) = stream else {
        return None;
    };
    coder.finished().then_some(b)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn correction_lengths_and_extremes() {
        for mask in 0u8..64 {
            let end = 651 + 33 * mask.count_ones() as usize;
            let mut b = vec![0; end + 56];
            for (i, x) in b.iter_mut().enumerate() {
                *x = (i * 91) as u8;
            }
            b[0] = 8;
            b[617] = mask;
            for i in (341..349)
                .chain([535, 584, 600])
                .chain((618..=end).step_by(33))
            {
                b[i] = 30;
            }
            b[13] = 128;
            b[149..151].copy_from_slice(&i16::MIN.to_le_bytes());
            let mut payload = pack(&b).unwrap();
            assert_eq!(unpack(&payload).unwrap(), b);
            for n in [58, 88, 118] {
                let mut extra = vec![128; 52 + 2 * n];
                extra[0] = n as u8;
                for i in [1, 2 + n, 3 + 2 * n] {
                    extra[i] = 30;
                }
                let mut packed = pack_extended(&b, &extra).unwrap();
                let mut expected = b.clone();
                expected.extend(&extra);
                if mask == 0 || mask == 63 {
                    for mode in 1..=8 {
                        let trial = pack_mode(&b, &extra, mode).unwrap();
                        assert_eq!(unpack_mode(&trial, mode).unwrap(), expected);
                        assert!(unpack_mode(&trial[..trial.len() - 1], mode).is_none());
                    }
                }
                assert_eq!(unpack_extended(&packed).unwrap(), expected);
                packed.pop();
                assert!(unpack_extended(&packed).is_none());
                extra.pop();
                assert!(pack_extended(&b, &extra).is_none());
            }
            payload.pop();
            assert!(unpack(&payload).is_none());
            b[617] = 64;
            assert!(pack(&b).is_none());
        }
    }
}
