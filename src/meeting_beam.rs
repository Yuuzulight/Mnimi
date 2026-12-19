//! Six competing start times per autoregressive filter, updated after decoding.
use super::{Map, Q, T, quantile};
#[derive(Clone)]
struct Filter {
    w: [f64; 20],
    cov: [[f64; 20]; 20],
    gain: [f64; 20],
    age: u32,
    prob: f64,
    pred: f64,
    den: f64,
}
impl Filter {
    fn new() -> Self {
        let mut cov = [[0.; 20]; 20];
        for (i, row) in cov.iter_mut().enumerate() {
            row[i] = 0.2;
        }
        Self {
            w: [0.; 20],
            cov,
            gain: [0.; 20],
            age: 0,
            prob: 0.,
            pred: 0.,
            den: 1.,
        }
    }
}
struct Track {
    index: usize,
    source: usize,
    order: usize,
    reset: f64,
    lag: [f64; 20],
    filters: Vec<Filter>,
}
impl Track {
    fn new(index: usize) -> Self {
        let id = if index < 6 { index } else { (index - 6) / 2 };
        let reset = if index < 6 {
            0.
        } else if index.is_multiple_of(2) {
            0.0001
        } else {
            0.01
        };
        Self {
            index,
            source: id / 2,
            order: [8, 20][id % 2],
            reset,
            lag: [0.; 20],
            filters: vec![Filter::new(); 6],
        }
    }
    fn normalize(&mut self) {
        let total = self.filters.iter().map(|f| f.prob).sum::<f64>();
        for f in &mut self.filters {
            f.prob /= total;
        }
    }
    fn predict(&mut self, at: usize, p: f64, s: f64) -> [f64; 8] {
        let k = self.order;
        if at.is_multiple_of(16) {
            let (mut worst, mut best) = (0, 0);
            for i in 1..6 {
                if self.filters[i].prob < self.filters[worst].prob {
                    worst = i
                }
                if self.filters[i].prob > self.filters[best].prob {
                    best = i
                }
            }
            let mut f = if self.reset == 0. || at == 0 {
                Filter::new()
            } else {
                let mut f = self.filters[best].clone();
                for (j, row) in f.cov.iter_mut().take(k).enumerate() {
                    row[j] += self.reset;
                }
                f
            };
            f.prob = 0.08;
            f.age = 0;
            self.filters[worst] = f;
            self.normalize();
        }
        let (mut avg, mut sq, mut var, mut young, mut time, mut entropy, mut best, mut top) =
            (0., 0., 0., 0., 0., 0., 0., -1.);
        for f in &mut self.filters {
            if f.prob < 1e-24 {
                f.prob = 0.;
                continue;
            }
            f.pred = 0.;
            f.den = s * s;
            for j in 0..k {
                f.pred += f.w[j] * self.lag[j];
                f.cov[j][j] += if k == 8 { 1e-6 } else { 1e-8 };
                f.gain[j] = f.cov[j][..k]
                    .iter()
                    .zip(&self.lag)
                    .map(|(v, h)| v * h)
                    .sum();
                f.den += f.gain[j] * self.lag[j];
            }
            let delta = (f.pred - p) / s;
            avg += f.prob * delta;
            sq += f.prob * delta * delta;
            var += f.prob * (f.den / (s * s)).ln();
            time += f.prob * f64::from(1 + f.age).ln();
            entropy -= f.prob * f.prob.ln();
            if f.age < 128 {
                young += f.prob;
            }
            if f.prob > top {
                top = f.prob;
                best = delta;
            }
        }
        [
            avg.asinh(),
            best.asinh(),
            (sq - avg * avg).max(0.).ln_1p(),
            var,
            young,
            time,
            entropy,
            avg.asinh() * young,
        ]
    }
    fn observe(&mut self, y: f64) {
        let k = self.order;
        for f in &mut self.filters {
            if f.prob == 0. {
                continue;
            }
            let err = y - f.pred;
            f.prob *= (-(3. * (err * err / f.den / 5.).ln_1p()).min(40.)).exp() / f.den.sqrt();
            f.age += 1;
            for j in 0..k {
                let g = f.gain[j] / f.den;
                f.w[j] += g * err;
                for (c, v) in f.cov[j][..k].iter_mut().zip(&f.gain) {
                    *c -= g * v;
                }
            }
        }
        self.normalize();
        self.lag.copy_within(0..k - 1, 1);
        self.lag[0] = y;
    }
}
pub(crate) struct Beam {
    rows: [Vec<(usize, f64)>; 2],
    tracks: Vec<Track>,
    at: usize,
    last: f64,
    pub(crate) warp: Map,
}
impl Beam {
    pub(crate) fn read(mut data: &[u8]) -> Option<(Self, &[u8])> {
        let mut rows: [Vec<_>; 2] = Default::default();
        let mut used = [false; 18];
        for row in &mut rows {
            let (&[count, shift], tail) = data.split_first_chunk::<2>()?;
            if count > 32 || shift > 30 {
                return None;
            }
            let (terms, tail) = tail.split_at_checked(2 * usize::from(count))?;
            for &[i, w] in terms.as_chunks::<2>().0 {
                let i = usize::from(i);
                *used.get_mut(i / 8)? = true;
                row.push((i, f64::from(w as i8) / f64::from(1u32 << shift)));
            }
            data = tail;
        }
        let tracks = (0..18).filter(|&i| used[i]).map(Track::new).collect();
        Some((
            Self {
                rows,
                tracks,
                at: 0,
                last: 0.,
                warp: Map(0, Q, false, None),
            },
            data,
        ))
    }
    pub(crate) fn predict(&mut self, forecast: i16, scale: u32) {
        let s = (f64::from(scale) / 256.).max(1.);
        let p = f64::from(forecast);
        let mut z = [0.; 144];
        for t in &mut self.tracks {
            let i = t.index * 8;
            let (p, s) = [(p, s), (p - self.last, s), (0., 1.)][t.source];
            z[i..i + 8].copy_from_slice(&t.predict(self.at, p, s));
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
        for t in &mut self.tracks {
            t.observe([x, x - self.last, d][t.source]);
        }
        self.last = x;
        self.at += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validates_beam_rows() {
        for data in [
            &[1, 0, 144, 1, 0, 0][..],
            &[33, 0],
            &[1, 31, 0, 0, 0, 0],
            &[0, 0, 1, 0, 1],
        ] {
            assert!(Beam::read(data).is_none());
        }
        let (b, tail) = Beam::read(&[2, 4, 143, 1, 136, 3, 0, 0, 7]).unwrap();
        assert_eq!(tail, &[7]);
        assert_eq!(b.tracks.len(), 1);
    }
    #[test]
    fn stable_across_restarts() {
        let mut data = vec![18, 10];
        for i in 0..18 {
            data.extend([8 * i, 1]);
        }
        data.extend([0, 0]);
        let (mut b, _) = Beam::read(&data).unwrap();
        assert_eq!(b.tracks.len(), 18);
        for i in 0..512 {
            let x = if i % 2 == 0 { i16::MIN } else { i16::MAX };
            b.predict(x, 256);
            let before = b.warp.0;
            b.observe(x, 0, T / 2);
            assert_eq!(b.warp.0, before);
            for t in &b.tracks {
                assert!((t.filters.iter().map(|f| f.prob).sum::<f64>() - 1.).abs() < 1e-10);
                assert!(t.filters.iter().all(|f| f.den.is_finite() && f.den > 0.));
            }
        }
    }
}
