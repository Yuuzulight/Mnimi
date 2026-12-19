//! Calibrate location and variance from causal waveform and probability histories.
use crate::meeting_stack::{normal, quantile};

const T: u32 = 1 << 30;
const Q: i64 = 1 << 24;
const RING: usize = 4097;
const WIDTH: usize = 92;
pub(crate) const SIZE: usize = 194;

struct Alignment {
    history: crate::meeting_alignment::History,
    weights: [u8; 49],
    base: Option<Correction>,
}
pub(crate) struct Calibrator {
    pub(crate) pairs: Option<Box<crate::meeting_pairs::Pairs>>,
    before_pairs: Option<Correction>,
    pub(crate) energy: Option<Box<crate::meeting_energy::Energy>>,
    before_energy: Option<Correction>,
    alignment: Option<Box<Alignment>>,
    internal: Option<Internal>,
    lattice: Option<Lattice>,
    bank: Option<Box<Bank>>,
    previous_map: Option<Correction>,
    lag: Option<Box<Lag>>,
    weights: [[f64; 2]; WIDTH],
    pos: usize,
    sums: Vec<[f64; 8]>,
    last: f64,
    step: f64,
    diff: f64,
}

#[derive(Clone, Copy)]
pub(crate) struct Correction {
    pair_map: Option<crate::meeting_pairs::Map>,
    energy: Option<crate::meeting_energy::Map>,
    aligned: Option<i64>,
    lattice_map: Option<BankMap>,
    bank_map: Option<BankMap>,
    mean: i64,
    inverse: i64,
    offset: i64,
}
impl Correction {
    pub(crate) fn cdf(self, value: u32, symbol: u32) -> u32 {
        if value == 0 || value == T {
            return value;
        }
        let z = ((quantile(value) - self.mean) * self.inverse) >> 24;
        let base =
            symbol + ((u64::from(normal(z - self.offset)) * u64::from(T - 65536)) >> 30) as u32;
        let value = self.bank_map.map_or(base, |m| m.cdf(base, symbol));
        let v = self.lattice_map.map_or(value, |m| m.cdf(value, symbol));
        let v = self
            .aligned
            .map_or(v, |shift| crate::meeting_alignment::cdf(v, symbol, shift));
        let v = self.energy.map_or(v, |m| m.cdf(v, symbol));
        self.pair_map.map_or(v, |m| m.cdf(v, symbol))
    }
}

fn sign(x: f64) -> f64 {
    if x == 0. { 0. } else { x.signum() }
}

impl Calibrator {
    pub(crate) fn new(spec: &[u8]) -> Option<Self> {
        let (spec, internal) = if has_internal(spec) {
            let (base, extra) = spec.split_at(spec.len() - 56);
            (base, Some(Internal::new(extra)?))
        } else {
            (spec, None)
        };
        if !matches!(spec.len(), 194 | 243 | 276 | 309..=508) || spec[..8].iter().any(|&s| s > 30) {
            return None;
        }
        let mut weights = [[0.; 2]; WIDTH];
        for (i, w) in weights.iter_mut().enumerate() {
            let g = match i {
                0..=5 => 0,
                6..=35 => 1,
                36..=71 => 2,
                _ => 3,
            };
            for (j, v) in w.iter_mut().enumerate() {
                *v = if i == 0 {
                    f64::from(i16::from_le_bytes([spec[8 + 2 * j], spec[9 + 2 * j]])) / 4096.
                } else {
                    f64::from(spec[10 + 2 * i + j] as i8) / f64::from(1u32 << spec[2 * g + j])
                };
            }
        }
        Some(Self {
            internal,
            lattice: if spec.len() >= 309 {
                Some(Lattice::new(&spec[276..])?)
            } else {
                None
            },
            bank: if spec.len() >= 276 {
                Some(Box::new(Bank::new(&spec[243..276])?))
            } else {
                None
            },
            energy: None,
            before_energy: None,
            pairs: None,
            before_pairs: None,
            alignment: None,
            previous_map: None,
            lag: if spec.len() >= 243 {
                Some(Box::new(Lag::new(&spec[SIZE..243])?))
            } else {
                None
            },
            weights,
            pos: 0,
            sums: vec![[0.; 8]; RING],
            last: 0.,
            step: 0.,
            diff: 0.,
        })
    }
    fn average(&self, channel: usize, n: usize) -> f64 {
        (self.sums[self.pos][channel] - self.sums[(self.pos + RING - n) % RING][channel]) / n as f64
    }
    pub(crate) fn predict(&mut self, forecast: i16, scale: u32) -> Correction {
        let pred = f64::from(forecast);
        let s = (f64::from(scale) / 256.).max(1.);
        let mut f = [0.; WIDTH];
        f[..6].copy_from_slice(&[
            1.,
            s.log2() / 5.,
            sign(pred),
            sign(self.last),
            f64::from(pred == 0.),
            f64::from(self.last == 0.),
        ]);
        let mut at = 6;
        for v in [
            pred,
            self.last,
            pred - self.last,
            self.step,
            pred - self.last - self.step,
        ] {
            for den in [s, 1.] {
                let t = v / den;
                let z = t.asinh().clamp(-4., 4.);
                f[at..at + 3].copy_from_slice(&[z, z.abs(), (-t.abs()).exp()]);
                at += 3;
            }
        }
        for j in 0..6 {
            for n in [4, 16, 64, 256, 1024, 4096] {
                f[at] = ((self.average(j, n) + 0.125) / if j == 5 { 1. } else { s }).log2();
                at += 1;
            }
        }
        for j in [6, 7] {
            for n in [1, 2, 4, 8, 16, 32, 64, 128, 256, 1024] {
                f[at] = self.average(j, n);
                at += 1;
            }
        }
        let (mut mean, mut variance) = (0., 1.);
        for (x, w) in f.into_iter().zip(&self.weights) {
            mean += x * w[0];
            variance += x * w[1];
        }
        let mut correction = Correction {
            energy: None,
            pair_map: None,
            aligned: None,
            lattice_map: None,
            bank_map: None,
            offset: 0,
            mean: (mean.clamp(-0.7, 0.7) * Q as f64) as i64,
            inverse: (Q as f64 / variance.clamp(0.6, 2.).sqrt()) as i64,
        };
        if let Some(lag) = &mut self.lag {
            lag.base = correction;
            correction.offset = lag.offset;
        }
        correction
    }
    pub(crate) fn align(&mut self, weights: &[u8; 49]) -> Option<()> {
        if weights[0] > 30 {
            return None;
        }
        self.alignment = Some(Box::new(Alignment {
            history: crate::meeting_alignment::History::new(),
            weights: *weights,
            base: None,
        }));
        Some(())
    }
    pub(crate) fn predict_bank(
        &mut self,
        forecast: i16,
        scale: u32,
        alternatives: &[i16],
        id: usize,
        details: impl FnOnce() -> [[i32; 4]; 11],
    ) -> Correction {
        let mut map = self.predict(forecast, scale);
        let details = self.internal.as_ref().map(|_| details());
        if let Some(bank) = &mut self.bank {
            self.previous_map = Some(map);
            map.bank_map = Some(bank.predict(forecast, scale, alternatives, id));
        }
        if let Some(lat) = &mut self.lattice {
            let base = lat.predict(forecast, scale);
            map.lattice_map = Some(if let Some(head) = &self.internal {
                head.adjust(base, forecast, scale, details.as_ref().unwrap())
            } else {
                base
            });
        }
        if let Some(state) = &mut self.alignment {
            state.base = Some(map);
            map.aligned = Some(state.history.shift(&state.weights));
        }
        if let Some(model) = &self.energy {
            self.before_energy = Some(map);
            map.energy = Some(model.predict(scale));
        }
        if let Some(model) = &mut self.pairs {
            self.before_pairs = Some(map);
            map.pair_map =
                Some(model.predict(forecast, scale, alternatives, details.as_ref().unwrap()));
        }
        map
    }
    pub(crate) fn observe(&mut self, sample: i16, forecast: i16, lo: u32, hi: u32) {
        if let Some(lat) = &mut self.lattice {
            lat.observe(sample);
            if let Some(state) = &mut self.pairs
                && let Some(map) = self.before_pairs.take()
            {
                let s = (i32::from(sample.wrapping_sub(forecast)) + 32768) as u32;
                state.observe(sample, forecast, map.cdf(lo, s), map.cdf(hi, s + 1));
            }
            if let Some(state) = &mut self.energy
                && let Some(map) = self.before_energy.take()
            {
                let s = (i32::from(sample.wrapping_sub(forecast)) + 32768) as u32;
                state.observe(sample, forecast, map.cdf(lo, s), map.cdf(hi, s + 1));
            }
            if let Some(state) = &mut self.alignment
                && let Some(map) = state.base.take()
            {
                let s = (i32::from(sample.wrapping_sub(forecast)) + 32768) as u32;
                state
                    .history
                    .observe(sample, map.cdf(lo, s), map.cdf(hi, s + 1));
            }
        }
        let phi = |v| {
            let x = quantile(v) as f64 / Q as f64;
            let p = if v == 0 || v == T {
                0.
            } else {
                (-0.5 * x * x).exp() * 0.3989422804014327
            };
            (p, x * p)
        };
        let (a, b) = phi(lo);
        let (c, d) = phi(hi);
        let inv = f64::from(T) / f64::from(hi - lo);
        let m = ((a - c) * inv).clamp(-5., 5.);
        let v = ((b - d) * inv).clamp(-1., 12.);
        let x = f64::from(sample);
        let step = x - self.last;
        let diff = step - self.step;
        if let Some(lag) = &mut self.lag {
            let symbol = (i32::from(sample.wrapping_sub(forecast)) + 32768) as u32;
            if let (Some(bank), Some(m)) = (&mut self.bank, self.previous_map) {
                bank.observe(m.cdf(lo, symbol), m.cdf(hi, symbol + 1));
            }
            let l = lag.base.cdf(lo, symbol);
            let h = lag.base.cdf(hi, symbol + 1);
            let score = ((phi(l).0 - phi(h).0) * f64::from(T) / f64::from(h - l)).clamp(-5., 5.);
            lag.update(
                [diff, score, step, diff - 2. * self.diff + lag.previous],
                score,
            );
            lag.previous = self.diff;
        }
        let mut next = self.sums[self.pos];
        for (u, t) in next.iter_mut().zip([
            x.abs(),
            step.abs(),
            diff.abs(),
            (diff - self.diff).abs(),
            f64::from(sample.wrapping_sub(forecast)).abs(),
            m.abs(),
            m,
            v,
        ]) {
            *u += t;
        }
        self.pos = (self.pos + 1) % RING;
        self.sums[self.pos] = next;
        self.last = x;
        self.step = step;
        self.diff = diff;
    }
}

// Estimate lag correlations over three time scales. Consume the current
// score only after coding, then predict the next sample from the new state.
struct Lag {
    base: Correction,
    offset: i64,
    previous: f64,
    count: usize,
    weights: [f64; 48],
    levels: [[f64; 64]; 4],
    sums: [f64; 4],
    history: [[f64; 512]; 4],
    correlations: Vec<[f64; 512]>,
}
impl Lag {
    fn new(spec: &[u8]) -> Option<Self> {
        if spec[0] > 30 {
            return None;
        }
        Some(Self {
            base: Correction {
                energy: None,
                pair_map: None,
                aligned: None,
                lattice_map: None,
                bank_map: None,
                mean: 0,
                inverse: Q,
                offset: 0,
            },
            offset: 0,
            previous: 0.,
            count: 0,
            weights: std::array::from_fn(|i| {
                f64::from(spec[i + 1] as i8) / f64::from(1u32 << spec[0])
            }),
            levels: [[0.; 64]; 4],
            sums: [0.; 4],
            history: [[0.; 512]; 4],
            correlations: vec![[0.; 512]; 12],
        })
    }
    fn update(&mut self, values: [f64; 4], score: f64) {
        let mut shift = 0.;
        for (j, mut t) in values.into_iter().enumerate() {
            if j != 1 {
                let old = &mut self.levels[j][self.count % 64];
                self.sums[j] += t.abs() - *old;
                *old = t.abs();
                t = (t / (0.5 + self.sums[j] / 64.)).clamp(-4., 4.);
            }
            let h = &mut self.history[j];
            if self.count >= 512 {
                for (i, span) in [128., 1024., 8192.].into_iter().enumerate() {
                    let w = &mut self.correlations[j * 3 + i];
                    for (c, x) in w.iter_mut().zip(h.iter()) {
                        *c += (score * x - *c) / span;
                    }
                }
            }
            h.copy_within(..511, 1);
            h[0] = t;
            if self.count >= 511 {
                for i in 0..3 {
                    let w = &self.correlations[j * 3 + i];
                    let mut start = 0;
                    let mut sum = 0.;
                    for (k, end) in [8, 32, 128, 512].into_iter().enumerate() {
                        let mut lanes = [0.; 8];
                        for n in (start..end).step_by(8) {
                            for l in 0..8 {
                                lanes[l] += w[n + l] * h[n + l];
                            }
                        }
                        sum += lanes.iter().sum::<f64>();
                        shift += self.weights[j * 12 + i * 4 + k] * sum;
                        start = end;
                    }
                }
            }
        }
        self.count += 1;
        self.offset = (shift.clamp(-0.4, 0.4) * Q as f64) as i64;
    }
}

// Four discounted ridge regressions on the eleven individual forecasts.
// The last learner resets on a selector change. Only decoded scores enter rhs.
#[derive(Default)]
struct Ridge {
    cov: [[f64; 11]; 11],
    rhs: [f64; 11],
    w: [f64; 11],
}
impl Ridge {
    fn solve(&mut self) {
        let mut a = self.cov;
        let mut b = self.rhs;
        for (i, row) in a.iter_mut().enumerate() {
            row[i] += 4.;
        }
        for i in 0..11 {
            let pivot = a[i];
            for j in i + 1..11 {
                let f = a[j][i] / pivot[i];
                for (x, y) in a[j].iter_mut().zip(pivot).skip(i + 1) {
                    *x -= f * y;
                }
                b[j] -= f * b[i];
            }
        }
        for i in (0..11).rev() {
            let mut t = b[i];
            for (c, w) in a[i].iter().zip(&self.w).skip(i + 1) {
                t -= c * w;
            }
            self.w[i] = t / a[i][i];
        }
    }
}
#[derive(Clone, Copy)]
pub(crate) struct BankMap(i64, i64);
impl BankMap {
    pub(crate) fn cdf(self, value: u32, symbol: u32) -> u32 {
        if value == 0 || value == T {
            return value;
        }
        let z = ((quantile(value) - self.0) * self.1) >> 24;
        symbol + ((u64::from(normal(z)) * u64::from(T - 65536)) >> 30) as u32
    }
}
pub(crate) struct Bank {
    states: [Ridge; 4],
    features: [f64; 15],
    weights: [f64; 31],
    count: usize,
    last: usize,
}
impl Bank {
    pub(crate) fn new(spec: &[u8]) -> Option<Self> {
        if spec.len() != 33 || spec[0] > 30 || spec[16] > 30 {
            return None;
        }
        let weights = std::array::from_fn(|i| {
            let j = if i < 15 { 0 } else { 16 };
            f64::from(spec[i + 1 + usize::from(i >= 15)] as i8) / f64::from(1u32 << spec[j])
        });
        Some(Self {
            states: Default::default(),
            features: [0.; 15],
            weights,
            count: 0,
            last: 0,
        })
    }
    pub(crate) fn predict(
        &mut self,
        pred: i16,
        scale: u32,
        alternatives: &[i16],
        id: usize,
    ) -> BankMap {
        let s = (f64::from(scale) / 256.).max(1.);
        for (x, &p) in self.features[..11].iter_mut().zip(alternatives) {
            *x = (f64::from(p.wrapping_sub(pred)) / s).asinh().clamp(-3., 3.);
        }
        if self.count.is_multiple_of(32) {
            if id != self.last {
                self.states[3] = Ridge::default();
            }
            for r in &mut self.states {
                r.solve();
            }
        }
        self.last = id;
        for (i, r) in self.states.iter().enumerate() {
            self.features[11 + i] =
                r.w.iter()
                    .zip(self.features.iter())
                    .map(|(w, x)| w * x)
                    .sum::<f64>()
                    .clamp(-1., 1.);
        }
        let mut mu = 0.;
        let mut var = self.weights[26];
        for (i, &x) in self.features.iter().enumerate() {
            mu += self.weights[i] * x;
            var += self.weights[15 + i + usize::from(i >= 11)] * x.abs();
        }
        BankMap(
            (mu.clamp(-1., 1.) * Q as f64) as i64,
            (Q as f64 / (1. + var.clamp(-0.6, 3.)).sqrt()) as i64,
        )
    }
    pub(crate) fn observe(&mut self, l: u32, h: u32) {
        let phi = |v| {
            if v == 0 || v == T {
                0.
            } else {
                let x = quantile(v) as f64 / Q as f64;
                (-0.5 * x * x).exp() * 0.3989422804014327
            }
        };
        let d = ((phi(l) - phi(h)) * f64::from(T) / f64::from(h - l)).clamp(-5., 5.);
        for (r, n) in self.states.iter_mut().zip([128., 1024., 8192., 1024.]) {
            for j in 0..11 {
                let x = self.features[j];
                r.rhs[j] += d * x - r.rhs[j] / n;
                for (v, y) in r.cov[j].iter_mut().zip(&self.features) {
                    *v += x * y - *v / n;
                }
            }
        }
        self.count += 1;
    }
}

// Symmetric forward/backward lattice predictors. Each reflection coefficient
// is read before the current sample enters either energy accumulator.
struct Reflection {
    past: [f64; 64],
    energy: [f64; 64],
    cross: [f64; 64],
    gain: [f64; 64],
}
impl Reflection {
    fn new() -> Self {
        Self {
            past: [0.; 64],
            energy: [128.; 64],
            cross: [0.; 64],
            gain: [0.; 64],
        }
    }
    fn predict(&mut self) -> [f64; 4] {
        let mut p = 0.;
        let mut out = [0.; 4];
        for i in 0..64 {
            self.gain[i] = 2. * self.cross[i] / self.energy[i];
            p += self.gain[i] * self.past[i];
            match i {
                7 => out[0] = p,
                15 => out[1] = p,
                31 => out[2] = p,
                63 => out[3] = p,
                _ => {}
            }
        }
        out
    }
    fn observe(&mut self, sample: f64, decay: f64, rate: f64) {
        let mut f = sample;
        let mut b = sample;
        for i in 0..64 {
            let old = self.past[i];
            self.past[i] = b.clamp(-16777216., 16777216.);
            b = old - self.gain[i] * f;
            self.energy[i] = self.energy[i] * decay + rate * (f * f + old * old) + 0.02;
            self.cross[i] = self.cross[i] * decay + rate * f * old;
            f -= self.gain[i] * old;
        }
    }
}

// One shared history of absolute forecast errors and waveform changes.
// At prediction time only previously decoded samples contribute.
struct Activity {
    ring: [[f64; 2]; 512],
    pos: usize,
    sums: [[f64; 2]; 4],
    last: f64,
    pred: f64,
}
impl Activity {
    fn observe(&mut self, x: f64) {
        let values = [(x - self.pred).abs(), (x - self.last).abs()];
        for (sum, n) in self.sums.iter_mut().zip([4, 16, 128, 512]) {
            let old = self.ring[(self.pos + 512 - n) % 512];
            for j in 0..2 {
                sum[j] += values[j] - old[j];
            }
        }
        self.ring[self.pos] = values;
        self.last = x;
        self.pos = (self.pos + 1) % 512;
    }
    fn gate(&self, i: usize, j: usize) -> f64 {
        let a = self.sums[i][j] / [4., 16., 128.][i] + 0.5;
        let b = self.sums[3][j] / 512. + 0.5;
        (a * a - b * b) / (a * a + b * b)
    }
}
pub(crate) fn gated_size(mask: u8) -> Option<usize> {
    (mask < 64).then(|| 34 + 33 * mask.count_ones() as usize)
}
pub(crate) struct Lattice {
    stages: Vec<Reflection>,
    weights: Vec<(usize, [f64; 32])>,
    rate: f64,
    activity: Option<Box<Activity>>,
}
impl Lattice {
    pub(crate) fn new(spec: &[u8]) -> Option<Self> {
        let (mask, rows, activity) = if spec.len() == 33 {
            (0, spec, None)
        } else {
            let (&mask, rows) = spec.split_first()?;
            if spec.len() != gated_size(mask)? {
                return None;
            }
            (
                mask,
                rows,
                Some(Box::new(Activity {
                    ring: [[0.; 2]; 512],
                    pos: 0,
                    sums: [[0.; 2]; 4],
                    last: 0.,
                    pred: 0.,
                })),
            )
        };
        let mut weights = Vec::new();
        for (j, row) in (0..7)
            .filter(|&j| j == 0 || mask & (1 << (j - 1)) != 0)
            .zip(rows.as_chunks::<33>().0)
        {
            if row[0] > 30 {
                return None;
            }
            weights.push((
                j,
                std::array::from_fn(|i| f64::from(row[i + 1] as i8) / f64::from(1u32 << row[0])),
            ));
        }
        Some(Self {
            stages: (0..8).map(|_| Reflection::new()).collect(),
            weights,
            activity,
            rate: 1.,
        })
    }
    pub(crate) fn predict(&mut self, pred: i16, scale: u32) -> BankMap {
        let s = (f64::from(scale) / 256.).max(1.);
        self.rate = 1. / (s * s);
        let mut z = [0.; 32];
        for (stage, chunk) in self.stages.iter_mut().zip(z.as_chunks_mut::<4>().0) {
            for (p, v) in stage.predict().into_iter().zip(chunk) {
                *v = ((p - f64::from(pred)) / s).asinh().clamp(-3., 3.);
            }
        }
        let mut gates = [1.; 7];
        if let Some(a) = &mut self.activity {
            a.pred = f64::from(pred);
            let mean = z.iter().sum::<f64>() / 32.;
            let spread = (z.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / 32.).sqrt();
            gates = [
                1.,
                a.gate(1, 0),
                a.gate(1, 1),
                a.gate(2, 0),
                a.gate(0, 0),
                spread.min(2.),
                s.log2() / 4.,
            ];
        }
        let mut offset = 0.;
        for (i, w) in &self.weights {
            let mut term = 0.;
            for (k, x) in w.iter().zip(z) {
                term += k * x;
            }
            offset += term * gates[*i];
        }
        BankMap((offset.clamp(-0.8, 0.8) * Q as f64) as i64, Q)
    }
    pub(crate) fn observe(&mut self, sample: i16) {
        if let Some(a) = &mut self.activity {
            a.observe(f64::from(sample));
        }
        for (i, stage) in self.stages.iter_mut().enumerate() {
            let span = [32., 128., 512., 2048.][i % 4];
            stage.observe(
                f64::from(sample),
                1. - 1. / span,
                if i < 4 { 1. } else { self.rate },
            );
        }
    }
}

// v81 increases the header in 33-byte rows. The 56-byte v82 suffix
// therefore has a distinct length for every legal subset.
pub(crate) fn has_internal(spec: &[u8]) -> bool {
    spec.get(276)
        .and_then(|&mask| gated_size(mask))
        .is_some_and(|n| spec.len() == 276 + n + 56)
}
pub(crate) struct Internal([f64; 55]);
impl Internal {
    pub(crate) fn new(spec: &[u8]) -> Option<Self> {
        if spec.len() != 56 || spec[0] > 30 {
            return None;
        }
        Some(Self(std::array::from_fn(|i| {
            f64::from(spec[i + 1] as i8) / f64::from(1u32 << spec[0])
        })))
    }
    pub(crate) fn adjust(
        &self,
        base: BankMap,
        forecast: i16,
        scale: u32,
        values: &[[i32; 4]; 11],
    ) -> BankMap {
        let s = (f64::from(scale) / 256.).max(1.);
        let mut shift = 0.;
        for (i, &[sum, slow, fast, blended]) in values.iter().enumerate() {
            let rounded = f64::from(((sum + 128) >> 8).clamp(-32768, 32767));
            shift += self.0[i] * (f64::from(sum) / 256. - rounded).clamp(-0.5, 0.5) / s;
            for (j, v) in [blended, slow, fast].into_iter().enumerate() {
                shift += self.0[(j + 1) * 11 + i]
                    * ((f64::from(v) / 256. - rounded) / s).asinh().clamp(-3., 3.);
            }
            shift += self.0[44 + i] * ((rounded - f64::from(forecast)) / s).asinh().clamp(-3., 3.);
        }
        BankMap(base.0 + (shift.clamp(-0.8, 0.8) * Q as f64) as i64, base.1)
    }
}
