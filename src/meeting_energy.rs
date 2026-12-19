//! Causal energy features for normal-score location and scale.
use crate::meeting_stack::{normal, quantile};
const T: u32 = 1 << 30;
const Q: i64 = 1 << 24;

#[derive(Clone, Copy)]
pub(crate) struct Map(i64, i64);
impl Map {
    pub(crate) fn cdf(self, v: u32, symbol: u32) -> u32 {
        if v == 0 || v == T {
            return v;
        }
        let z = ((quantile(v) - self.0) * self.1) >> 24;
        symbol + ((u64::from(normal(z)) * u64::from(T - 65536)) >> 30) as u32
    }
}
#[derive(Default)]
struct Bands {
    mean: [f64; 7],
    power: [f64; 6],
}
impl Bands {
    fn observe(&mut self, x: f64) {
        for (i, p) in self.power.iter_mut().enumerate() {
            let b = self.mean[i] - self.mean[i + 1];
            *p += (b * b - *p) / 128.;
        }
        for (i, m) in self.mean.iter_mut().enumerate() {
            *m += (x - *m) / f64::from(1u32 << i);
        }
    }
}
pub(crate) struct Energy {
    weights: [Vec<f64>; 2],
    last: [f64; 6],
    power: [[f64; 3]; 6],
    variance: f64,
    third: f64,
    bands: [Bands; 2],
}
pub(crate) fn split(data: &[u8]) -> Option<(&[u8], &[u8])> {
    let n = usize::from(*data.first()?);
    if !matches!(n, 58 | 88 | 118) {
        return None;
    }
    data.split_at_checked(1 + 2 * (n + 1))
}
impl Energy {
    pub(crate) fn new(data: &[u8]) -> Option<Self> {
        let (head, tail) = split(data)?;
        if !tail.is_empty() {
            return None;
        }
        let mut weights = [Vec::new(), Vec::new()];
        for (w, row) in weights
            .iter_mut()
            .zip(head[1..].chunks_exact(usize::from(head[0]) + 1))
        {
            if row[0] > 30 {
                return None;
            }
            *w = row[1..]
                .iter()
                .map(|x| f64::from(*x as i8) / f64::from(1u32 << row[0]))
                .collect();
        }
        Some(Self {
            weights,
            last: [0.; 6],
            power: [[0.; 3]; 6],
            variance: 0.,
            third: 0.,
            bands: Default::default(),
        })
    }
    pub(crate) fn predict(&self, scale: u32) -> Map {
        let s = (f64::from(scale) / 256.).max(1.);
        let mut f = [0.; 118];
        f[..4].copy_from_slice(&[1., s.ln(), self.last[5], self.variance]);
        let mut i = 4;
        for (y, p) in self.last.iter().zip(self.power) {
            let e = (0.25 + p[1]).sqrt();
            let v = (y / e).asinh().clamp(-3., 3.);
            for t in [
                (e / s).ln().clamp(-4., 4.),
                ((0.25 + p[0]).sqrt() / e).ln(),
                ((0.25 + p[2]).sqrt() / e).ln(),
            ] {
                f[i..i + 3].copy_from_slice(&[t, t * t, v * t]);
                i += 3;
            }
        }
        for (b, level) in self.bands.iter().zip([s, 1.]) {
            if i >= self.weights[0].len() {
                break;
            }
            for j in 0..6 {
                let rms = (0.01 + b.power[j]).sqrt();
                let z = ((b.mean[j] - b.mean[j + 1]) / rms).clamp(-4., 4.);
                let a = (rms / level).ln();
                f[i..i + 5].copy_from_slice(&[z, a, z * a, z * z, a * a]);
                i += 5;
            }
        }
        let dot = |w: &Vec<f64>| {
            w.iter()
                .zip(f)
                .map(|(a, b)| a * b.clamp(-6., 6.))
                .sum::<f64>()
        };
        Map(
            (dot(&self.weights[0]).clamp(-0.6, 0.6) * Q as f64) as i64,
            ((-dot(&self.weights[1]).clamp(-0.35, 0.35)).exp() * Q as f64) as i64,
        )
    }
    pub(crate) fn observe(&mut self, x: i16, pred: i16, lo: u32, hi: u32) {
        let phi = |v| {
            let z = quantile(v) as f64 / Q as f64;
            let p = if v == 0 || v == T {
                0.
            } else {
                (-0.5 * z * z).exp() * 0.3989422804014327
            };
            (p, z * p)
        };
        let (a, b) = phi(lo);
        let (c, d) = phi(hi);
        let factor = f64::from(T) / f64::from(hi - lo);
        let score = ((a - c) * factor).clamp(-5., 5.);
        self.variance = (b - d) * factor;
        let x = f64::from(x);
        let first = x - self.last[0];
        let second = first - self.last[1];
        let third = second - self.last[2];
        self.last = [
            x,
            first,
            second,
            third - self.third,
            x - f64::from(pred),
            score,
        ];
        self.third = third;
        for (y, row) in self.last.iter().zip(&mut self.power) {
            for (m, n) in row.iter_mut().zip([8., 64., 512.]) {
                *m += (y * y - *m) / n;
            }
        }
        self.bands[0].observe(x);
        self.bands[1].observe(score);
    }
}
