//! Signed alignment of decoded differences and their interval scores.
use crate::meeting_stack::{normal, quantile};

const T: u32 = 1 << 30;
const Q: i64 = 1 << 24;
const LIMIT: usize = 320;
const STEP: usize = 4;
pub(crate) const WIDTH: usize = 48;

pub(crate) struct History {
    signal: [Vec<f64>; 2],
    scores: Vec<f64>,
    windows: Vec<Window>,
    last: f64,
    cache: [[f64; WIDTH]; STEP],
}

#[derive(Default)]
struct Window {
    sums: Vec<[f64; 2]>,
}

impl Window {
    fn predict(
        &mut self,
        y: &[f64],
        scores: &[f64],
        span: usize,
        cache: &mut [[f64; WIDTH]; STEP],
        at: usize,
    ) {
        let i = y.len();
        if i < span + LIMIT {
            return;
        }
        let first = self.sums.is_empty();
        if first {
            self.sums.resize(LIMIT, [0.; 2]);
        }
        let start = i - if first { span } else { STEP };
        let mut best = 0f64;
        let mut which = 0;
        let mut total = 0.;
        let mut mean = [0.; STEP];
        for (t, entry) in self.sums.iter_mut().enumerate().skip(STEP + 2) {
            let [mut a, mut b] = *entry;
            for j in start..i {
                a += y[j] * y[j - t];
                b += y[j - t] * y[j - t];
                if !first {
                    a -= y[j - span] * y[j - span - t];
                    b -= y[j - span - t] * y[j - span - t];
                }
            }
            *entry = [a, b];
            let r = a / b.max(1.).sqrt();
            if r.abs() > best.abs() {
                best = r;
                which = t;
            }
            let r2 = r * r;
            let r4 = r2 * r2;
            let w = r4 * r4 * r;
            total += w.abs();
            for k in 0..STEP {
                mean[k] += w * scores[i + k - t];
            }
        }
        if which == 0 {
            return;
        }
        let r = best / (1. + y[i - span..].iter().map(|x| x * x).sum::<f64>()).sqrt();
        for k in 0..STEP {
            let j = i + k - which;
            let v = scores[j] * r;
            let m = mean[k] / (total + 1e-12);
            cache[k][at..at + 8].copy_from_slice(&[
                v,
                v * r * r,
                m,
                r * r * m,
                scores[j - 1] * r,
                scores[j + 1] * r,
                r * r.abs() * m,
                r * m,
            ]);
        }
    }
}

impl History {
    pub(crate) fn new() -> Self {
        Self {
            signal: Default::default(),
            scores: Vec::new(),
            windows: (0..6).map(|_| Window::default()).collect(),
            last: 0.,
            cache: [[0.; WIDTH]; STEP],
        }
    }
    pub(crate) fn features(&mut self) -> &[f64; WIDTH] {
        let k = self.scores.len() % STEP;
        if k == 0 {
            self.cache.fill([0.; WIDTH]);
            for (j, w) in self.windows.iter_mut().enumerate() {
                w.predict(
                    &self.signal[j / 3],
                    &self.scores,
                    [24, 96, 320][j % 3],
                    &mut self.cache,
                    8 * j,
                );
            }
        }
        &self.cache[k]
    }
    pub(crate) fn observe(&mut self, x: i16, lo: u32, hi: u32) {
        let diff = f64::from(x) - self.last;
        self.last = f64::from(x);
        let prev = self.signal[1].last().copied().unwrap_or(0.);
        self.signal[0].push(diff - prev);
        self.signal[1].push(diff);
        let phi = |v| {
            if v == 0 || v == T {
                0.
            } else {
                let z = quantile(v) as f64 / Q as f64;
                (-0.5 * z * z).exp() * 0.3989422804014327
            }
        };
        self.scores
            .push(((phi(lo) - phi(hi)) * f64::from(T) / f64::from(hi - lo)).clamp(-5., 5.));
    }
    pub(crate) fn shift(&mut self, weights: &[u8; WIDTH + 1]) -> i64 {
        let mu = self
            .features()
            .iter()
            .zip(&weights[1..])
            .map(|(x, w)| x * f64::from(*w as i8))
            .sum::<f64>()
            / f64::from(1u32 << weights[0]);
        (mu.clamp(-0.75, 0.75) * Q as f64) as i64
    }
}
pub(crate) fn cdf(value: u32, symbol: u32, shift: i64) -> u32 {
    if value == 0 || value == T {
        return value;
    }
    symbol + ((u64::from(normal(quantile(value) - shift)) * u64::from(T - 65536)) >> 30) as u32
}
