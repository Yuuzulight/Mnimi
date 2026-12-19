//! Hierarchical probabilities for selector sequences and signed network weights.
use super::Stream;
const UNIT: u32 = 1 << 16;

impl Stream<'_> {
    fn bounded(&mut self, x: u32, lo: u32, total: u32) -> Option<u32> {
        let value = match self {
            Self::Write(_) => x,
            Self::Read(coder) => u32::from(coder.target(total)? >= lo),
        };
        let (a, b) = if value == 0 { (0, lo) } else { (lo, total) };
        match self {
            Self::Write(coder) => coder.put(a, b, total),
            Self::Read(coder) => coder.advance(a, b)?,
        }
        Some(value)
    }
}
fn adapt(pair: [u32; 2], p: u32, mass: u32) -> u32 {
    ((pair[0] * UNIT + mass * p) / (pair[0] + pair[1] + mass)).clamp(1, UNIT - 1)
}
pub(super) fn transform(
    stream: &mut Stream,
    selectors: &mut [u8],
    n: usize,
    model: &mut [u8],
    flags: u8,
) -> Option<()> {
    let selector_flags = if flags < 24 {
        4
    } else if flags < 64 {
        flags & !1
    } else {
        flags
    };
    let mut global = [[0u32; 2]; 32];
    let mut prev = [[[0u32; 2]; 32]; 32];
    let mut recent = [[0u32; 2]; 32];
    let mut last = 0;
    for i in 0..n {
        let mut node = 1;
        let mut symbol = 0;
        for j in 0..5 {
            let pos = if selector_flags & 1 == 0 { 4 - j } else { j };
            let k = i * 5 + pos;
            let byte = &mut selectors[k / 8];
            let mut p = adapt(global[node], UNIT / 2, 1);
            p = adapt(
                prev[last][node],
                p,
                if selector_flags & 2 == 0 { 32 } else { 256 },
            );
            if selector_flags & 4 != 0 {
                p = adapt(recent[node], p, 64);
            }
            let bit = stream.bounded(u32::from(*byte >> (k % 8) & 1), p, UNIT)? as usize;
            *byte = (*byte & !(1 << (k % 8))) | ((bit as u8) << (k % 8));
            symbol |= bit << pos;
            global[node][bit] += 1;
            prev[last][node][bit] += 1;
            recent[node][bit] += 1;
            if recent[node].iter().sum::<u32>() >= 32 {
                recent[node] = recent[node].map(|x| x / 2);
            }
            node = node * 2 + bit;
        }
        last = symbol;
    }
    if !(5 * n).is_multiple_of(8) && selectors.last()? >> (5 * n % 8) != 0 {
        return None;
    }
    let (header, mut weights) = model.split_at_mut_checked(6)?;
    if header[0] != 1 {
        return None;
    }
    let width = usize::from(header[1]);
    let table = distributions();
    for (cols, rows) in [
        (95, width),
        (width, width),
        (width, 3 + 3 * usize::from(header[2])),
    ] {
        let (layer, rest) = weights.split_at_mut_checked(cols * rows)?;
        weights = rest;
        let mode = if flags < 64 {
            [128, 224][usize::from(flags & 1)]
        } else {
            flags
        };
        if cols == 95 && flags < 24 {
            joint(stream, layer, rows, cols, flags, &table)?;
        } else if cols == 95 && flags < 64 {
            columns(stream, layer, rows, cols, flags / 8 - 3, &table)?;
        } else {
            bayes(stream, layer, rows, cols, mode, &table, 0)?;
        }
    }
    if weights.is_empty() {
        return None;
    }
    let mut tail = [[1; 2]; 256];
    for x in weights {
        let mut node = 1;
        for j in (0..8).rev() {
            node = node * 2 + stream.bit(&mut tail[node], usize::from(*x >> j & 1))?;
        }
        *x = node as u8;
    }
    Some(())
}

const K: usize = 12;
type Tables = [[u32; 257]; K];
// Truncated discrete normal distributions. The integer recurrence avoids
// platform-dependent evaluation of exp for the range coder.
fn distributions() -> Box<Tables> {
    let mut tabs = Box::new([[0; 257]; K]);
    for (tab, s) in tabs
        .iter_mut()
        .zip([1u64, 2, 3, 4, 6, 8, 11, 15, 21, 30, 45, 70])
    {
        let mut mag = [0u64; 129];
        mag[0] = 1 << 30;
        let base = 2 * s * s;
        let mut ratio = (base << 30) / (base + 1);
        let step = (ratio * ratio) >> 30;
        for i in 1..129 {
            mag[i] = (mag[i - 1] * ratio) >> 30;
            ratio = (ratio * step) >> 30;
        }
        let mass = mag[0] + 2 * mag[1..128].iter().sum::<u64>() + mag[128];
        let mut acc = 0;
        for j in 0usize..256 {
            acc += mag[j.abs_diff(128usize)];
            tab[j + 1] = (j + 1) as u32 + ((acc * u64::from(UNIT - 256)) / mass) as u32;
        }
    }
    tabs
}
fn posterior(prior: &mut [u32; K], table: &Tables, j: usize) {
    let freq: [u64; K] =
        std::array::from_fn(|k| u64::from(prior[k]) * u64::from(table[k][j + 1] - table[k][j]));
    let total = freq.iter().sum::<u64>();
    for (w, f) in prior.iter_mut().zip(freq) {
        *w = 1 + (f * 65536 / total) as u32;
    }
}
fn bayes(
    stream: &mut Stream,
    layer: &mut [u8],
    rows: usize,
    cols: usize,
    flags: u8,
    tabs: &Tables,
    prior_mode: u8,
) -> Option<()> {
    let mut horizontal = vec![[1u32; K]; rows];
    let mut vertical = vec![[1u32; K]; cols];
    let mut overall = [1u32; K];
    for k in 0..layer.len() {
        let (i, j) = if flags & 16 == 0 {
            (k / cols, k % cols)
        } else {
            (k % rows, k / rows)
        };
        // Propagate a smoothed scale distribution to the adjacent column.
        if i == 0 && j > 0 && prior_mode != 0 {
            let prior = vertical[j - 1];
            let (base, decay) = match prior_mode {
                1 => (512, 2),
                2 => (64, 2),
                _ => unreachable!(),
            };
            for (t, p) in vertical[j].iter_mut().enumerate() {
                *p = base
                    + prior
                        .iter()
                        .enumerate()
                        .map(|(k, &v)| v >> ((k.abs_diff(t) * decay).min(31)))
                        .sum::<u32>();
            }
        }
        let mut w = [0u64; K];
        for t in 0..K {
            let a = u64::from(horizontal[i][t]);
            let b = u64::from(vertical[j][t]);
            let g = u64::from(overall[t]);
            w[t] = match flags >> 6 {
                1 => {
                    if flags & 8 == 0 {
                        b
                    } else {
                        a * b.isqrt()
                    }
                }
                2 => {
                    if flags & 8 == 0 {
                        a.isqrt() * b
                    } else {
                        (a * b).isqrt()
                    }
                }
                _ => {
                    if flags & 8 == 0 {
                        b.isqrt()
                    } else {
                        a.isqrt()
                    }
                }
            };
            if flags & 32 != 0 {
                w[t] *= if flags >> 6 == 1 {
                    g.isqrt()
                } else {
                    g.isqrt().isqrt()
                };
            }
        }
        let norm = w.iter().sum::<u64>();
        let cdf = |u: usize| -> u32 {
            (w.iter()
                .zip(tabs)
                .map(|(v, d)| v * u64::from(d[u]))
                .sum::<u64>()
                / norm) as u32
        };
        let x = &mut layer[i * cols + j];
        let value = match stream {
            Stream::Write(_) => usize::from(*x ^ 128),
            Stream::Read(coder) => {
                let target = coder.target(UNIT)?;
                let (mut l, mut r) = (0, 256);
                while r - l > 1 {
                    let m = (l + r) / 2;
                    if cdf(m) <= target {
                        l = m;
                    } else {
                        r = m;
                    }
                }
                l
            }
        };
        let (lo, hi) = (cdf(value), cdf(value + 1));
        match stream {
            Stream::Write(coder) => coder.put(lo, hi, UNIT),
            Stream::Read(coder) => coder.advance(lo, hi)?,
        }
        *x = value as u8 ^ 128;
        posterior(&mut horizontal[i], tabs, value);
        posterior(&mut vertical[j], tabs, value);
        posterior(&mut overall, tabs, value);
    }
    Some(())
}

// Predict each first-layer column from the previous column in the same
// row. The two-bit selector is coded once for all rows of a column.
fn columns(
    stream: &mut Stream,
    layer: &mut [u8],
    rows: usize,
    cols: usize,
    mode: u8,
    tabs: &Tables,
) -> Option<()> {
    let writing = matches!(stream, Stream::Write(_));
    let slopes = [0i32, 1, 2, -1];
    let mut choices = vec![0; cols];
    let mut counts = [[1; 2]; 4];
    for j in 1..cols {
        let best = if writing {
            (0..4).min_by_key(|&k| {
                let cost = layer
                    .chunks_exact(cols)
                    .map(|row| {
                        let v =
                            i32::from(row[j] as i8) - slopes[k] * i32::from(row[j - 1] as i8) / 2;
                        v * v
                    })
                    .sum::<i32>();
                i64::from(cost) * (if k == 0 { 100 } else { 104 })
            })?
        } else {
            0
        };
        let hi = stream.bit(&mut counts[1], best >> 1)?;
        let lo = stream.bit(&mut counts[2 + hi], best & 1)?;
        choices[j] = slopes[2 * hi + lo];
    }
    if writing {
        for row in layer.chunks_exact_mut(cols) {
            for j in (1..cols).rev() {
                let predicted = choices[j] * i32::from(row[j - 1] as i8) / 2;
                row[j] = row[j].wrapping_sub(predicted as u8);
            }
        }
    }
    bayes(
        stream,
        layer,
        rows,
        cols,
        if mode < 2 { 80 } else { 144 },
        tabs,
        [0, 1, 0, 1, 2][usize::from(mode)],
    )?;
    if !writing {
        for row in layer.chunks_exact_mut(cols) {
            for j in 1..cols {
                let predicted = choices[j] * i32::from(row[j - 1] as i8) / 2;
                row[j] = row[j].wrapping_add(predicted as u8);
            }
        }
    }
    Some(())
}

// Marginalize linear predictions and scales rather than sending column slopes.
fn joint(
    stream: &mut Stream,
    layer: &mut [u8],
    rows: usize,
    cols: usize,
    flags: u8,
    tabs: &Tables,
) -> Option<()> {
    const MASS: u64 = 1 << 24;
    let mut prior = [1u64; K];
    let mut horizontal = vec![[1u32; K]; rows];
    for j in 0..cols {
        let mut weights = [[0u64; K]; 8];
        let strategy = (flags - 16) / 2;
        let models = if j == 0 {
            1
        } else if strategy == 0 || j == 1 {
            4
        } else {
            8
        };
        let mix = match strategy {
            1 => [12u64, 5, 3, 3, 2, 2, 1, 1],
            2 => [24, 8, 5, 3, 4, 3, 2, 1],
            _ => [16, 6, 3, 3, 3, 3, 2, 2],
        };
        for (t, w) in weights.iter_mut().take(models).enumerate() {
            for k in 0..K {
                w[k] = prior[k] * mix[t];
            }
        }
        for (i, h) in horizontal.iter_mut().enumerate() {
            let at = i * cols + j;
            let a = if j > 0 {
                i32::from(layer[at - 1] as i8)
            } else {
                0
            };
            let b = if j > 1 {
                i32::from(layer[at - 2] as i8)
            } else {
                0
            };
            let means = if strategy == 2 {
                [0, a / 2, a, -a / 2, a / 4, 3 * a / 4, -a / 4, -a]
            } else if strategy == 3 {
                [0, a / 2, a, -a / 2, (a + b) / 4, (a - b) / 2, b / 2, -b / 2]
            } else {
                [
                    0,
                    a / 2,
                    a,
                    -a / 2,
                    b / 2,
                    -b / 2,
                    (a + b) / 2,
                    (3 * a - b) / 2,
                ]
            };
            let mut pred = weights;
            if strategy != 0 {
                for w in pred.iter_mut().take(models) {
                    for k in 0..K {
                        w[k] *= u64::from(h[k].isqrt() + if strategy == 1 { 32 } else { 8 });
                    }
                }
            }
            let total = pred.iter().flatten().sum::<u64>();
            // Rotate each component's byte alphabet around its predicted mean.
            let edge = |t: usize, k: usize, x: usize| {
                let start = (-means[t]).rem_euclid(256) as usize;
                let end = start + x;
                if end > 256 {
                    UNIT - tabs[k][start] + tabs[k][end - 256]
                } else {
                    tabs[k][end] - tabs[k][start]
                }
            };
            let cdf = |x: usize| {
                let mut sum = 0u64;
                for (t, w) in pred.iter().take(models).enumerate() {
                    for (k, &v) in w.iter().enumerate() {
                        sum += v * u64::from(edge(t, k, x));
                    }
                }
                (sum / total) as u32
            };
            let x = match stream {
                Stream::Write(_) => usize::from(layer[at] ^ 128),
                Stream::Read(coder) => {
                    let goal = coder.target(UNIT)?;
                    let (mut lo, mut hi) = (0, 256);
                    while hi - lo > 1 {
                        let mid = (lo + hi) / 2;
                        if cdf(mid) <= goal {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    lo
                }
            };
            let (l, r) = (cdf(x), cdf(x + 1));
            match stream {
                Stream::Write(coder) => coder.put(l, r, UNIT),
                Stream::Read(coder) => coder.advance(l, r)?,
            }
            layer[at] = x as u8 ^ 128;
            let mut den = 0;
            for (t, w) in weights.iter_mut().take(models).enumerate() {
                for (k, v) in w.iter_mut().enumerate() {
                    *v *= u64::from(edge(t, k, x + 1) - edge(t, k, x));
                    den += *v;
                }
            }
            for w in weights.iter_mut().take(models) {
                for v in w {
                    *v = 1 + ((*v as u128 * MASS as u128) / den as u128) as u64;
                }
            }
            let best = weights
                .iter()
                .enumerate()
                .max_by_key(|(_, w)| w.iter().sum::<u64>())?
                .0;
            posterior(h, tabs, (x as i32 - means[best]).rem_euclid(256) as usize);
        }
        let last: [u64; K] = std::array::from_fn(|k| weights.iter().map(|w| w[k]).sum());
        for (k, v) in prior.iter_mut().enumerate() {
            *v = 16384
                + last
                    .iter()
                    .enumerate()
                    .map(|(t, w)| w >> (2 * k.abs_diff(t)))
                    .sum::<u64>();
        }
    }
    Some(())
}
