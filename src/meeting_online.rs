//! Online location and log-scale regression on prior network activations.
use super::Map;

struct Filters {
    means: Vec<f64>,
    centered: Vec<f64>,
    weights: [Vec<f64>; 8],
    last: [f64; 8],
    energy: f64,
}
impl Filters {
    fn new(n: usize) -> Self {
        Self {
            means: vec![0.; n],
            centered: vec![0.; n],
            weights: std::array::from_fn(|_| vec![0.; n]),
            last: [0.; 8],
            energy: 1.,
        }
    }
    fn predict(&mut self, inputs: &[f32]) {
        self.energy = 1.;
        for ((c, avg), &x) in self.centered.iter_mut().zip(&mut self.means).zip(inputs) {
            *c = f64::from(x) - *avg;
            *avg += *c / 256.;
            self.energy += *c * *c;
        }
        for (y, w) in self.last.iter_mut().zip(&self.weights) {
            *y = w.iter().zip(&self.centered).map(|(a, b)| a * b).sum();
        }
    }
    fn observe(&mut self, target: [f64; 2]) {
        for (i, w) in self.weights.iter_mut().enumerate() {
            let step = 0.5 / f64::from(1u32 << (2 * (i / 2)));
            let gain = step * (target[i % 2] - self.last[i]).clamp(-4., 4.) / self.energy;
            let keep = 1. - step / 512.;
            for (weight, input) in w.iter_mut().zip(&self.centered) {
                *weight = keep * *weight + gain * input;
            }
        }
    }
}
type CrossRow = Vec<(usize, usize, f64)>;
pub(crate) struct Online {
    cross: Option<[CrossRow; 2]>,
    pub(crate) warp: Option<Map>,
    cov: Vec<Covariance>,
    groups: [Filters; 2],
    delays: Option<Box<[Delay; 2]>>,
    inner: Option<Box<Internal>>,
    rows: [Vec<(usize, f64)>; 2],
    pub(crate) hidden: [f32; 128],
    pub(super) zero: Option<[u8; 7]>,
    pub(super) prior: Map,
}
impl Online {
    pub(super) fn read(mut data: &[u8], version: u8) -> Option<(Self, &[u8])> {
        let mut rows: [Vec<(usize, f64)>; 2] = Default::default();
        for row in &mut rows {
            let (&[count, shift], rest) = data.split_first_chunk::<2>()?;
            if count > (if version >= 97 { 32 } else { 16 }) || shift > 30 {
                return None;
            }
            let (terms, rest) = rest.split_at_checked(2 * usize::from(count))?;
            for &[i, k] in terms.as_chunks::<2>().0 {
                if i >= match version {
                    99 => 118,
                    98 => 82,
                    97 => 46,
                    _ => 16,
                } {
                    return None;
                }
                row.push((
                    usize::from(i),
                    f64::from(k as i8) / f64::from(1u32 << shift),
                ));
            }
            data = rest;
        }
        let cov = Self::filters(&rows, None);
        Some((
            Self {
                cross: None,
                warp: None,
                groups: [Filters::new(35), Filters::new(128)],
                delays: (version == 99).then(|| Box::new([Delay::new(), Delay::new()])),
                inner: (version >= 98).then(|| Box::new(Internal::new())),
                rows,
                cov,
                hidden: [0.; 128],
                zero: None,
                prior: Map(0, super::Q, false, None),
            },
            data,
        ))
    }
    fn filters(rows: &[Vec<(usize, f64)>; 2], cross: Option<&[CrossRow; 2]>) -> Vec<Covariance> {
        let mut needed = [false; 118];
        for &(i, _) in rows.iter().flatten() {
            needed[i] = true;
        }
        if let Some(terms) = cross {
            for &(i, j, _) in terms.iter().flatten() {
                for k in [i, j] {
                    if (36..118).contains(&k) {
                        needed[k - 36] = true;
                    }
                }
            }
        }
        let mut cov = vec![];
        let mut offset = 16;
        for rates in [&[1e-7, 1e-5][..], &[1e-9, 1e-6, 1e-4][..]] {
            for group in [1, 0] {
                for &q in rates {
                    if needed[offset..offset + 3].contains(&true) {
                        cov.push(Covariance::new(group, offset, q));
                    }
                    offset += 3;
                }
            }
        }
        for group in 2..10 {
            for q in [1e-8, 1e-6, 1e-4] {
                if needed[offset..offset + 3].contains(&true) {
                    cov.push(Covariance::new(group, offset, q));
                }
                offset += 3;
            }
        }
        cov
    }
    pub(crate) fn interactions<'a>(&mut self, mut data: &'a [u8]) -> Option<&'a [u8]> {
        let mut rows: [CrossRow; 2] = Default::default();
        for row in &mut rows {
            let (&[count, shift], rest) = data.split_first_chunk::<2>()?;
            if count > 32 || shift > 30 {
                return None;
            }
            let (terms, tail) = rest.split_at_checked(3 * usize::from(count))?;
            for &[i, j, k] in terms.as_chunks::<3>().0 {
                if i.max(j) >= 246 {
                    return None;
                }
                row.push((
                    i as usize,
                    j as usize,
                    f64::from(k as i8) / f64::from(1u32 << shift),
                ));
            }
            data = tail;
        }
        self.cov = Self::filters(&self.rows, Some(&rows));
        self.cross = Some(rows);
        Some(data)
    }
    pub(super) fn predict(
        &mut self,
        z: &[f32],
        alt: &[i16],
        details: &[[i32; 4]; 11],
        s: f64,
    ) -> [f64; 2] {
        self.groups[0].predict(z);
        let hidden = self.hidden.map(|v| (v / 256.).asinh());
        self.groups[1].predict(&hidden);
        if let Some(inner) = &mut self.inner {
            inner.predict(alt, details, s as f32);
        }
        if let Some(delays) = &mut self.delays {
            delays[0].advance(z);
            delays[1].advance(&hidden);
        }
        let mut predictions = [0.; 118];
        for (chunk, g) in predictions.chunks_mut(8).zip(&self.groups) {
            chunk.copy_from_slice(&g.last);
        }
        for c in &mut self.cov {
            if c.group < 2 {
                c.predict(&self.groups[c.group].centered);
            } else if c.group >= 6 {
                if let Some(delays) = &self.delays {
                    c.predict(&delays[(c.group - 6) / 2].centered[c.group % 2]);
                }
            } else if let Some(inner) = &self.inner {
                c.predict(&inner.centered[c.group - 2]);
            }
            predictions[c.offset..c.offset + 3].copy_from_slice(&c.last);
        }
        if let Some(cross) = &self.cross {
            let value = |i: usize| {
                f64::from(match i {
                    0 => 1.,
                    1..=35 => z[i - 1],
                    36..=117 => (predictions[i - 36] as f32 * 16.).asinh(),
                    _ => hidden[i - 118],
                })
            };
            let sum = |k: usize| {
                cross[k]
                    .iter()
                    .map(|&(i, j, w)| value(i) * value(j) * w)
                    .sum::<f64>()
            };
            let q = super::Q as f64;
            self.warp = Some(Map(
                (sum(0).clamp(-0.65, 0.65) * q) as i64,
                ((-sum(1).clamp(-0.4, 0.4)).exp() * q) as i64,
                false,
                None,
            ));
        }
        std::array::from_fn(|k| self.rows[k].iter().map(|&(i, w)| predictions[i] * w).sum())
    }
    pub(super) fn observe(&mut self, target: [f64; 2]) {
        for c in &mut self.cov {
            c.observe(target);
        }
        for g in &mut self.groups {
            g.observe(target);
        }
    }
}

// Each active coordinate starts with an independent variance of 0.01.
// Defer allocating a coordinate until it first becomes nonzero.
struct Covariance {
    group: usize,
    offset: usize,
    drift: f64,
    active: Vec<usize>,
    seen: [bool; 128],
    matrix: Vec<[f64; 128]>,
    weights: [[f64; 128]; 2],
    gain: [f64; 128],
    last: [f64; 3],
    den: f64,
    age: usize,
}
impl Covariance {
    fn new(group: usize, offset: usize, drift: f64) -> Self {
        Self {
            group,
            offset,
            drift,
            active: vec![],
            seen: [false; 128],
            matrix: vec![],
            weights: [[0.; 128]; 2],
            gain: [0.; 128],
            last: [0.; 3],
            den: 1.,
            age: 0,
        }
    }
    fn predict(&mut self, input: &[f64]) {
        for (i, &x) in input.iter().enumerate() {
            if x != 0. && !self.seen[i] {
                self.seen[i] = true;
                let mut row = [0.; 128];
                row[self.active.len()] = 0.01 + self.age as f64 * self.drift;
                self.matrix.push(row);
                self.active.push(i);
            }
        }
        self.age += 1;
        let n = self.active.len();
        let mut v = [0.; 128];
        for (x, &idx) in v.iter_mut().zip(&self.active) {
            *x = input[idx];
        }
        let v = &v[..n];
        self.den = 1.;
        for (i, row) in self.matrix.iter_mut().enumerate() {
            row[i] += self.drift;
            let g: f64 = row.iter().zip(v).map(|(a, b)| a * b).sum();
            self.gain[i] = g;
            self.den += v[i] * g;
        }
        for (y, w) in self.last.iter_mut().zip(&self.weights) {
            *y = w.iter().zip(v).map(|(a, b)| a * b).sum();
        }
        self.last[2] = self.den.ln();
        let gains = &self.gain[..n];
        for (row, &g) in self.matrix.iter_mut().zip(gains) {
            let step = g / self.den;
            for (a, b) in row.iter_mut().zip(gains) {
                *a -= step * b;
            }
        }
    }
    fn observe(&mut self, target: [f64; 2]) {
        for ((w, y), &pred) in self.weights.iter_mut().zip(target).zip(&self.last) {
            let delta = (y - pred).clamp(-4., 4.) / self.den;
            for (a, b) in w.iter_mut().zip(&self.gain[..self.active.len()]) {
                *a += delta * b;
            }
        }
    }
}

struct Internal {
    centered: [[f64; 44]; 4],
    means: [[f64; 44]; 4],
    previous: Option<[f32; 44]>,
}
impl Internal {
    fn new() -> Self {
        Self {
            centered: [[0.; 44]; 4],
            means: [[0.; 44]; 4],
            previous: None,
        }
    }
    fn predict(&mut self, alt: &[i16], details: &[[i32; 4]; 11], scale: f32) {
        let mut current = [0.; 44];
        for (i, value) in current.iter_mut().enumerate() {
            let k = i % 11;
            let x = ((details[k][i / 11] as f32 / 256. - f32::from(alt[k])) / scale).asinh();
            *value = x;
            let diff = self.previous.as_ref().map_or(0., |a| x - a[i]);
            for (j, v) in [x, x.sinh().clamp(-8., 8.), x.abs(), diff]
                .into_iter()
                .enumerate()
            {
                let gap = f64::from(v) - self.means[j][i];
                self.centered[j][i] = gap;
                self.means[j][i] += gap / 256.;
            }
        }
        self.previous = Some(current);
    }
}

// Both taps use the first input for unavailable history.
struct Delay {
    history: [[f32; 128]; 4],
    means: [[f64; 128]; 2],
    centered: [[f64; 128]; 2],
    at: usize,
}
impl Delay {
    fn new() -> Self {
        Self {
            history: [[0.; 128]; 4],
            means: [[0.; 128]; 2],
            centered: [[0.; 128]; 2],
            at: 0,
        }
    }
    fn advance(&mut self, x: &[f32]) {
        if self.at == 0 {
            for row in &mut self.history {
                row[..x.len()].copy_from_slice(x);
            }
        }
        for (j, lag) in [1, 4].into_iter().enumerate() {
            let old = &self.history[(self.at + 4 - lag) % 4];
            for (i, &v) in x.iter().enumerate() {
                let diff = f64::from(v - old[i]) - self.means[j][i];
                self.centered[j][i] = diff;
                self.means[j][i] += diff / 256.;
            }
        }
        self.history[self.at % 4][..x.len()].copy_from_slice(x);
        self.at += 1;
    }
}

#[cfg(test)]
mod interaction_tests {
    use super::*;
    #[test]
    fn interaction_rows_reject_bad_lengths_indices_and_shifts() {
        let (mut online, _) = Online::read(&[0; 4], 99).unwrap();
        let valid = [1, 5, 245, 117, 3, 1, 4, 0, 1, 12];
        for end in 0..valid.len() {
            assert!(online.interactions(&valid[..end]).is_none());
        }
        for (index, value) in [
            (0, 33),
            (1, 31),
            (2, 246),
            (3, 255),
            (5, 33),
            (6, 31),
            (7, 246),
            (8, 255),
        ] {
            let mut invalid = valid;
            invalid[index] = value;
            assert!(online.interactions(&invalid).is_none());
        }
        assert!(online.interactions(&valid).unwrap().is_empty());
        assert_eq!(online.cov.len(), 1);
        assert_eq!(online.cov[0].offset, 79);
        online.hidden[127] = 2.;
        online.predict(&[1.; 35], &[0; 11], &[[0; 4]; 11], 1.);
        let warp = online.warp.unwrap();
        assert_eq!(warp.residual(0, 0), 0);
        assert_eq!(warp.residual(1 << 30, 65536), 1 << 30);
    }
}
