//! Multi-timescale calibration of the v71 cumulative distribution.
use crate::range::wide;
const T: u32 = 1 << 30;
const TABLE: [u32; 769] = include!("meeting_normal_table.rs");
const Q: i64 = 1 << 24;
const STEP: i64 = Q / 128;

pub(crate) fn quantile(c: u32) -> i64 {
    if c > T / 2 {
        return -quantile(T - c);
    }
    let j = TABLE.partition_point(|&x| x < c);
    if j == 0 {
        return -6 * Q;
    }
    let left = TABLE[j - 1];
    (j as i64 - 769) * STEP + i64::from(c - left) * STEP / i64::from(TABLE[j] - left)
}
pub(crate) fn normal(z: i64) -> u32 {
    if z > 0 {
        return T - normal(-z);
    }
    if z <= -6 * Q {
        return 0;
    }
    let d = z + 6 * Q;
    let j = (d / STEP) as usize;
    if j == 768 {
        return T / 2;
    }
    TABLE[j] + ((d % STEP) * i64::from(TABLE[j + 1] - TABLE[j]) / STEP) as u32
}

// Fixed lane order is part of the format. Never reassociate across lanes.
struct Adaptive {
    weights: Vec<f32>,
    past: Vec<f32>,
    at: usize,
    mu: f32,
    next: f32,
}
impl Adaptive {
    fn new(n: usize, rate: f32) -> Self {
        Self {
            weights: vec![0.; n],
            past: vec![0.; n * 2],
            at: 0,
            mu: rate / n as f32,
            next: 0.,
        }
    }
    fn push(&mut self, x: f32) {
        let n = self.weights.len();
        let step = (x - self.next) * self.mu;
        let prev = &self.past[self.at..self.at + n];
        for (w, &v) in self.weights.iter_mut().zip(prev) {
            *w += v * step;
        }
        self.at = if self.at == 0 { n - 1 } else { self.at - 1 };
        self.past[self.at] = x;
        self.past[self.at + n] = x;
        let mut sum = [0f32; 8];
        let p = &self.past[self.at..self.at + n];
        for (a, b) in self
            .weights
            .as_chunks::<8>()
            .0
            .iter()
            .zip(p.as_chunks::<8>().0)
        {
            for k in 0..8 {
                sum[k] += a[k] * b[k];
            }
        }
        if n < 8 {
            for k in 0..n {
                sum[k] = p[k] * self.weights[k];
            }
        }
        self.next = sum.into_iter().sum::<f32>().clamp(-2., 2.);
    }
}

struct Levels {
    cuts: [u32; 3],
    fits: [[f32; 31]; 4],
}
pub(crate) struct Stack {
    weights: [f32; 31],
    levels: Option<Box<Levels>>,
    bank: Vec<Adaptive>,
    variance: Vec<Adaptive>,
    mean: i64,
    inverse: i64,
}
impl Stack {
    pub(crate) fn new(header: &[u8]) -> Option<Self> {
        let (weights, levels) = match header.len() {
            62 => (
                std::array::from_fn(|i| {
                    f32::from(i16::from_le_bytes([header[2 * i], header[2 * i + 1]])) / 512.
                }),
                None,
            ),
            136 => {
                let cuts = std::array::from_fn(|i| {
                    u32::from_le_bytes(header[i * 4..i * 4 + 4].try_into().unwrap())
                });
                if !cuts.is_sorted() {
                    return None;
                }
                let fits = std::array::from_fn(|j| {
                    std::array::from_fn(|i| f32::from(header[12 + j * 31 + i] as i8) / 32.)
                });
                (fits[0], Some(Box::new(Levels { cuts, fits })))
            }
            _ => return None,
        };
        let bank = [1, 4, 16, 64, 256, 1024, 4096, 8192]
            .into_iter()
            .flat_map(|n| {
                [0.16, 0.012, 0.001]
                    .into_iter()
                    .map(move |rate| Adaptive::new(n, rate))
            })
            .collect();
        let variance = [1, 4, 16, 64, 256, 1024, 4096]
            .into_iter()
            .map(|n| Adaptive::new(n, 0.004))
            .collect();
        Some(Self {
            weights,
            levels,
            bank,
            variance,
            mean: 0,
            inverse: Q,
        })
    }
    pub(crate) fn select(&mut self, scale: u32) {
        if let Some(levels) = &self.levels {
            self.weights = levels.fits[levels.cuts.partition_point(|&v| v < scale)];
            let mean = self
                .bank
                .iter()
                .zip(self.weights)
                .fold(0f32, |s, (a, w)| s + a.next * w);
            let variance = self
                .variance
                .iter()
                .zip(&self.weights[24..])
                .fold(1f32, |s, (a, w)| s + a.next * w);
            self.mean = (mean.clamp(-3., 3.) * Q as f32) as i64;
            self.inverse = (Q as f32 / variance.clamp(0.35, 3.).sqrt()) as i64;
        }
    }
    pub(crate) fn update(&mut self, lo: u32, hi: u32) {
        let x = (quantile((lo + hi) / 2) as f32 / Q as f32).clamp(-4., 4.);
        let error = x - self.mean as f32 / Q as f32;
        let energy = (error * error - 1.).clamp(-1., 6.);
        let mut mean = 0.;
        for (a, w) in self.bank.iter_mut().zip(self.weights) {
            a.push(x);
            mean += a.next * w;
        }
        let mut variance = 1.;
        for (a, w) in self.variance.iter_mut().zip(&self.weights[24..]) {
            a.push(energy);
            variance += a.next * w;
        }
        self.mean = (mean.clamp(-3., 3.) * Q as f32) as i64;
        self.inverse = (Q as f32 / variance.clamp(0.35, 3.).sqrt()) as i64;
    }
    fn cdf(&self, c: u32, symbol: u32) -> u32 {
        if c == 0 || c == T {
            return c;
        }
        let z = ((quantile(c) - self.mean) * self.inverse) >> 24;
        symbol + ((u64::from(normal(z)) * u64::from(T - 65536)) >> 30) as u32
    }
    pub(crate) fn mapping(&self, boost: u8, zero: u32, origin: u32) -> Mapping<'_> {
        Mapping {
            stack: self,
            extra: ((u64::from(zero) * u64::from(boost)) / 4).min(u64::from(T)) as u32,
            origin,
        }
    }
}
pub(crate) struct Mapping<'a> {
    stack: &'a Stack,
    extra: u32,
    origin: u32,
}
impl Mapping<'_> {
    pub(crate) fn total(&self) -> u32 {
        T + self.extra
    }
    pub(crate) fn cdf(&self, v: u32, symbol: u32) -> u32 {
        self.stack.cdf(v, symbol) + if symbol > self.origin { self.extra } else { 0 }
    }
}

pub(crate) struct Search {
    stack: Stack,
    coders: Vec<wide::Encoder>,
}
impl Search {
    pub(crate) fn new(spec: &[u8]) -> Option<Self> {
        Some(Self {
            stack: Stack::new(spec)?,
            coders: (0..=8).map(|_| wide::Encoder::new()).collect(),
        })
    }
    pub(crate) fn select(&mut self, scale: u32) {
        self.stack.select(scale);
    }
    pub(crate) fn put(&mut self, lo: u32, hi: u32, zero: u32, symbol: u32, origin: u32) {
        let a = self.stack.cdf(lo, symbol);
        let b = self.stack.cdf(hi, symbol + 1);
        for (i, coder) in self.coders.iter_mut().enumerate() {
            let map = self.stack.mapping(i as u8, zero, origin);
            coder.put(
                a + if symbol > origin { map.extra } else { 0 },
                b + if symbol >= origin { map.extra } else { 0 },
                map.total(),
            );
        }
        self.stack.update(lo, hi);
    }
    pub(crate) fn finish(self) -> (u8, Vec<u8>) {
        self.coders
            .into_iter()
            .enumerate()
            .map(|(i, c)| (i as u8, c.finish()))
            .min_by_key(|(_, data)| data.len())
            .unwrap()
    }
}
