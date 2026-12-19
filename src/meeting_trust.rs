//! Per-delay regressions of past error scores on waveform matches.
use super::{Map, Q, T, quantile};
const MASK: usize = 2047;
#[derive(Default, Clone)]
struct Lag {
    cross: f64,
    previous: f64,
    stats: [[f64; 2]; 3],
}
struct Track {
    source: usize,
    alpha: f64,
    start: usize,
    mode: u8,
    energy: Vec<f64>,
    lags: Vec<Lag>,
    active: [[u8; 3]; 3],
}
impl Track {
    fn new(index: usize, mode: u8, groups: usize) -> Self {
        let (source, span, width, max) = if mode == 1 {
            (
                index / 2,
                [64., 256.][index % 2],
                54,
                [96, 384, 1024][groups - 1],
            )
        } else {
            (
                index / 3,
                [8., 32., 128.][index % 3],
                24,
                [48, 384][groups - 1],
            )
        };
        Self {
            source,
            alpha: 1. / span,
            start: index * width,
            mode,
            energy: vec![0.; MASK + 1],
            lags: vec![Lag::default(); max],
            active: [[0; 3]; 3],
        }
    }
    fn step(&mut self, t: usize, h: &[[f64; 3]], out: &mut [f64]) {
        if t == 0 {
            return;
        }
        let last = h[(t - 1) & MASK];
        let y = last[self.source];
        let prev = self.energy[(t - 1) & MASK];
        self.energy[t & MASK] = prev + self.alpha * (y * y - prev);
        let a = self.energy[t & MASK] + 0.01;
        let rates: &[f64] = match self.mode {
            0 => &[0.96875, 0.998046875],
            1 => &[0.9375, 0.984375, 0.9990234375],
            _ => &[0.96875, 0.99609375],
        };
        let width = if self.mode == 1 { 54 } else { 24 };
        let values = &mut out[self.start..self.start + width];
        // A lag has independent state, so omitted groups cannot affect a selected one.
        let edges = if self.mode == 1 {
            [96, 384, 1024]
        } else {
            [48, 384, 384]
        };
        let mut start = 0;
        for (group, &end) in edges.iter().enumerate() {
            let stop = end.min(t - 1).min(self.lags.len());
            if start >= stop {
                break;
            }
            let active = self.active[group];
            if active == [0; 3] {
                start = stop;
                continue;
            }
            for (offset, lag) in self.lags[start..stop].iter_mut().enumerate() {
                let j = t - 1 - start - offset;
                lag.cross += self.alpha * (y * h[(j - 1) & MASK][self.source] - lag.cross);
                let c = lag.cross / (a * (self.energy[j & MASK] + 0.01)).sqrt();
                let z = c * c;
                let direct = self.mode == 2;
                let signal = h[j & MASK][2] * if direct { 1. } else { c };
                for (r, &rate) in rates.iter().enumerate() {
                    let mask = active[r];
                    if mask == 0 {
                        continue;
                    }
                    // Apply the preceding sample's update only after its score is known.
                    let [p, v] = &mut lag.stats[r];
                    *p = *p * rate + lag.previous * last[2];
                    *v = *v * rate + lag.previous * lag.previous;
                    let coeff = *p / (*v + 0.5);
                    let i = 6 * (group * rates.len() + r);
                    if mask & 1 != 0 {
                        values[i] += signal * coeff * if direct { z * z * z } else { 1. };
                    }
                    if mask & 2 != 0 {
                        values[i + 1] += signal * coeff * z;
                    }
                    if mask & 4 != 0 {
                        values[i + 2] += signal * coeff.max(0.) * z;
                    }
                    if mask & 8 != 0 {
                        values[i + 3] += signal * (-coeff).max(0.) * z;
                    }
                    if mask & 16 != 0 {
                        values[i + 4] +=
                            signal * *p / (*v + 0.5).sqrt() * if direct { z } else { 1. };
                    }
                    if mask & 32 != 0 {
                        values[i + 5] += z * coeff * coeff;
                    }
                }
                lag.previous = signal;
            }
            start = stop;
        }
        for v in values {
            *v = f64::from(v.asinh() as f32);
        }
    }
}
pub(crate) struct Trust {
    rows: [Vec<(usize, f64)>; 2],
    tracks: Vec<Track>,
    history: Vec<[f64; 3]>,
    t: usize,
    last: f64,
    pred: f64,
    pub(crate) warp: Map,
}
impl Trust {
    pub(crate) fn read(mut data: &[u8]) -> Option<(Self, &[u8])> {
        let mut rows: [Vec<_>; 2] = Default::default();
        let mode = data.first()? >> 6;
        let width = *[216, 216, 216].get(usize::from(mode))?;
        for (r, row) in rows.iter_mut().enumerate() {
            let (&[count, shift], tail) = data.split_first_chunk::<2>()?;
            let count = if r == 0 { count & 63 } else { count };
            if count > 32 || shift > 30 {
                return None;
            }
            let (terms, tail) = tail.split_at_checked(2 * usize::from(count))?;
            for &[i, w] in terms.as_chunks::<2>().0 {
                if usize::from(i) >= width {
                    return None;
                }
                row.push((
                    usize::from(i),
                    f64::from(w as i8) / f64::from(1u32 << shift),
                ));
            }
            data = tail;
        }
        let width = if mode == 1 { 54 } else { 24 };
        let step = if mode == 1 { 18 } else { 12 };
        let tracks = (0..216 / width)
            .filter_map(|index| {
                let groups = rows
                    .iter()
                    .flatten()
                    .filter(|(i, _)| i / width == index)
                    .map(|(i, _)| i % width / step + 1)
                    .max()?;
                let mut track = Track::new(index, mode, groups);
                for &(i, _) in rows.iter().flatten().filter(|(i, _)| i / width == index) {
                    track.active[i % width / step][i % step / 6] |= 1 << (i % 6);
                }
                Some(track)
            })
            .collect();
        Some((
            Self {
                rows,
                tracks,
                history: vec![[0.; 3]; MASK + 1],
                t: 0,
                last: 0.,
                pred: 0.,
                warp: Map(0, Q, false, None),
            },
            data,
        ))
    }
    pub(crate) fn predict(&mut self, pred: i16) {
        self.pred = f64::from(pred);
        let mut z = [0.; 216];
        for track in &mut self.tracks {
            track.step(self.t, &self.history, &mut z);
        }
        let sum = |r: usize| self.rows[r].iter().map(|&(i, w)| w * z[i]).sum::<f64>();
        self.warp = Map(
            (sum(0).clamp(-0.6, 0.6) * Q as f64) as i64,
            ((-sum(1).clamp(-0.4, 0.4)).exp() * Q as f64) as i64,
            false,
            None,
        );
    }
    pub(crate) fn observe(&mut self, x: i16, lo: u32, hi: u32) {
        let phi = |v| {
            if v == 0 || v == T {
                return 0.;
            }
            let z = quantile(v) as f64 / Q as f64;
            (-0.5 * z * z).exp() * 0.3989422804014327
        };
        let d = ((phi(lo) - phi(hi)) * f64::from(T) / f64::from(hi - lo)).clamp(-5., 5.);
        let x = f64::from(x);
        self.history[self.t & MASK] = [x - self.last, x - self.pred, d];
        self.t += 1;
        self.last = x;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn limits() {
        for bad in [
            &[192, 0, 0, 0][..],
            &[33, 0],
            &[1, 0, 216, 1, 0, 0],
            &[0, 0, 64, 0],
        ] {
            assert!(Trust::read(bad).is_none());
        }
    }
    #[test]
    fn python_reference_after_wrap() {
        for (mode, expected) in [
            (
                0,
                [
                    -3.1946564, -4.181767, 5.697855, -4.3062634, 5.7900033, -2.8604188, -3.0880694,
                    5.8234076,
                ],
            ),
            (
                1,
                [
                    -3.770497, -4.114233, 6.245127, -3.4908385, 4.3978457, -4.93049, -3.8101003,
                    6.4826846,
                ],
            ),
            (
                2,
                [
                    -2.6370003, -4.2324, 5.109151, -4.3307056, 5.155098, -2.8832726, -2.4367218,
                    5.489156,
                ],
            ),
        ] {
            let indices = [0, 19, 47, 61, 119, 145, 174, 215];
            let mut bytes = vec![8 + mode * 64, 0];
            for i in indices {
                bytes.extend([i, 1]);
            }
            bytes.extend([0, 0, 9]);
            let (mut state, tail) = Trust::read(&bytes).unwrap();
            assert_eq!(tail, &[9]);
            let mut prev = 0.;
            let mut z = [0.; 216];
            for t in 0..2113 {
                z.fill(0.);
                for track in &mut state.tracks {
                    track.step(t, &state.history, &mut z);
                }
                let i = t as f64;
                let x = i * (i * 0.312).sin();
                state.history[t & MASK] = [x - prev, x - (i * 0.07).cos(), (i * 0.33).sin()];
                prev = x;
            }
            for (idx, target) in indices.into_iter().zip(expected) {
                let got = z[usize::from(idx)];
                assert!(
                    (target - got).abs() < 1e-5,
                    "mode {mode} index {idx}: {got} vs {target}"
                );
            }
        }
    }
}
