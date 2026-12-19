//! Long-range waveform matches, derived from previous decoded samples only.
use crate::meeting_stack::{normal, quantile};
const T: u32 = 1 << 30;
const LIMIT: usize = 1024;
const START: usize = 32;
const WINDOWS: [usize; 3] = [24, 96, 256];
const N: usize = LIMIT + 256;
pub(crate) const WIDTH: usize = 24;

struct Window {
    lag: usize,
    dot: Vec<f64>,
    power: Vec<f64>,
}
impl Window {
    fn new(lag: usize) -> Self {
        Self {
            lag,
            dot: vec![0.; LIMIT],
            power: vec![1.; LIMIT + 1],
        }
    }
    fn step(&mut self, h: &[f64], ranks: &[f64], seen: usize) -> [f64; 4] {
        let n = self.lag;
        self.power.copy_within(..LIMIT, 1);
        self.power[0] += h[0] * h[0] - h[n] * h[n];
        for j in START..LIMIT {
            self.dot[j] += h[0] * h[j] - h[n] * h[n + j];
        }
        if seen < N {
            return [0.; 4];
        }
        let mut top = 0.;
        let mut best = 0.;
        let mut sums = [0.; 4];
        let inv = 1. / self.power[0];
        for j in START..LIMIT {
            let d = self.dot[j];
            if d <= 0. {
                continue;
            }
            let c = d * d * inv / self.power[j];
            let value = ranks[j - 1];
            if c > top {
                top = c;
                best = value;
            }
            if c > 0.0625 {
                let k = c * c;
                let a = k * k;
                let b = a * a * a * a;
                sums[0] += value * a;
                sums[1] += a;
                sums[2] += value * b;
                sums[3] += b;
            }
        }
        [
            best,
            best * top * top,
            sums[0] / (sums[1] + 0.0001),
            sums[2] / (sums[3] + 0.000001),
        ]
    }
}
pub(crate) struct History {
    signal: [Vec<f64>; 2],
    ranks: Vec<f64>,
    windows: [Window; 6],
    seen: usize,
    pub features: [i16; WIDTH],
}
impl History {
    pub(crate) fn new() -> Self {
        Self {
            signal: std::array::from_fn(|_| vec![0.; N * 2]),
            ranks: vec![0.; N * 2],
            windows: std::array::from_fn(|i| Window::new(WINDOWS[i % 3])),
            seen: 0,
            features: [0; WIDTH],
        }
    }
    pub(crate) fn observe(&mut self, sample: i16, lo: u32, hi: u32, total: u32) {
        let q = ((u64::from(lo) + u64::from(hi)) * (1 << 29) / u64::from(total)) as u32;
        let val = (quantile(q) as f64 / 16777216.).clamp(-4., 4.);
        self.seen += 1;
        let i = N - self.seen % N - 1;
        self.ranks[i] = val;
        self.ranks[i + N] = val;
        let x = f64::from(sample);
        let delta = x - self.signal[0][i + 1];
        for (s, v) in self.signal.iter_mut().zip([x, delta]) {
            s[i] = v;
            s[i + N] = v;
        }
        for (j, w) in self.windows.iter_mut().enumerate() {
            let out = w.step(&self.signal[j / 3][i..], &self.ranks[i..], self.seen);
            for (k, a) in out.into_iter().enumerate() {
                self.features[j * 4 + k] = (a * 4096.).round() as i16;
            }
        }
    }
}

pub(crate) fn shift(features: &[i16; WIDTH], weights: &[u8], level: u32) -> i64 {
    let group = weights[..12]
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|p| u32::from_le_bytes(**p) < level)
        .count();
    let row = &weights[12 + group * WIDTH * 2..];
    let sum: i64 = features
        .iter()
        .zip(row.as_chunks::<2>().0)
        .map(|(&x, &w)| i64::from(x) * i64::from(i16::from_le_bytes(w)))
        .sum();
    sum.clamp(-(2 << 24), 2 << 24)
}

pub(crate) fn cdf(v: u32, total: u32, symbol: u32, shift: i64) -> u32 {
    if v == 0 {
        return 0;
    }
    if v == total {
        return T;
    }
    let z = quantile(((u64::from(v) << 30) / u64::from(total)) as u32);
    symbol + ((u64::from(normal(z - shift)) * u64::from(T - 65536)) >> 30) as u32
}
