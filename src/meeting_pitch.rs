//! Time-varying delay probabilities learned from completed samples only.
use super::{Map, Q, T, quantile};
const K: usize = 297;
const MASK: usize = 511;
type History = [[f64; 6]; 512];

struct Tracker {
    start: usize,
    y: usize,
    e: usize,
    step: usize,
    rho: f64,
    diffusion: f64,
    share: f64,
    prob: [f64; K],
    cache: [[f64; 14]; 8],
}
impl Tracker {
    fn new(id: usize) -> Self {
        let (start, y, e, step, rho, diffusion, share) = if id < 6 {
            let (r, s) = [(0.15, 0.005), (0.45, 0.08)][id % 2];
            (10 * id, id / 2, id / 2, 8, r, s, 0.)
        } else {
            let (y, e) = [(0, 1), (0, 2), (1, 2)][(id - 6) / 3];
            let (r, s, w) = [(0.3, 0.01, 0.5), (0.7, 0.04, 0.5), (0.65, 0.15, 0.8)][id % 3];
            (60 + 14 * (id - 6), y, e, 4, r, s, w)
        };
        Self {
            start,
            y,
            e,
            step,
            rho,
            diffusion,
            share,
            prob: [1. / K as f64; K],
            cache: [[0.; 14]; 8],
        }
    }
    fn update(&mut self, h: &History, at: usize) {
        let mut post = [0.; K];
        let mut sum = 0.;
        let w = self.share;
        for (j, p) in post.iter_mut().enumerate() {
            let lag = 24 + j;
            let (mut a, mut b) = (0., 0.);
            for i in at - self.step..at {
                let x = &h[i & MASK];
                let z = &h[(i - lag) & MASK];
                let y = z[self.y];
                let e = z[self.e];
                a += (1. - w) * x[self.y] * y + w * x[self.e] * e;
                b += (1. - w) * y * y + w * e * e;
            }
            *p = self.prob[j] * (self.rho * (a - 0.5 * self.rho * b)).clamp(-10., 6.).exp();
            sum += *p;
        }
        let mut concentration = 0.;
        self.cache.fill([0.; 14]);
        let drift = self.diffusion;
        for j in 0..K {
            let v = (1. - 2. * drift) * post[j]
                + drift * (post[j.saturating_sub(1)] + post[(j + 1).min(K - 1)]);
            let p = 0.995 * v / sum + 0.005 / K as f64;
            self.prob[j] = p;
            concentration += p * p;
            for (t, o) in self.cache[..self.step].iter_mut().enumerate() {
                let i = at + t - 24 - j;
                let z = &h[i & MASK];
                let prev = &h[(i - 1) & MASK];
                let next = &h[(i + 1) & MASK];
                o[0] += p * z[3];
                o[1] += p * (next[3] - prev[3]);
                o[2] += p * (next[3] + prev[3]);
                o[3] += p * z[4];
                o[4] += p * z[self.y];
                o[5] += p * z[self.y].abs();
                o[6] += p * (next[self.y] - prev[self.y]);
                if self.step == 4 {
                    o[10] += p * z[self.e];
                    o[11] += p * z[self.e].abs();
                    o[12] += p * (next[self.e] - prev[self.e]);
                    o[13] += p * (h[(i + 2) & MASK][3] + h[(i - 2) & MASK][3]);
                }
            }
        }
        for o in &mut self.cache[..self.step] {
            o[7] = concentration.sqrt();
            o[8] = o[0] / o[7];
            o[9] = o[3] / o[7];
        }
    }
}

pub(crate) struct Pitch {
    rows: [Vec<(usize, f64)>; 2],
    trackers: Vec<Tracker>,
    history: History,
    energy: [f64; 3],
    at: usize,
    pub(crate) warp: Map,
}
impl Pitch {
    pub(crate) fn read(mut data: &[u8]) -> Option<(Self, &[u8])> {
        let mut rows: [Vec<_>; 2] = Default::default();
        let mut needed = [false; 15];
        for row in &mut rows {
            let (&[count, shift], tail) = data.split_first_chunk::<2>()?;
            if count > 32 || shift > 30 {
                return None;
            }
            let (terms, tail) = tail.split_at_checked(2 * usize::from(count))?;
            for &[idx, w] in terms.as_chunks::<2>().0 {
                let i = usize::from(idx);
                let id = if i < 60 { i / 10 } else { 6 + (i - 60) / 14 };
                *needed.get_mut(id)? = true;
                row.push((i, f64::from(w as i8) / f64::from(1u32 << shift)));
            }
            data = tail;
        }
        let trackers = (0..15).filter(|&i| needed[i]).map(Tracker::new).collect();
        Some((
            Self {
                rows,
                trackers,
                history: [[0.; 6]; 512],
                energy: [0.; 3],
                at: 0,
                warp: Map(0, Q, false, None),
            },
            data,
        ))
    }
    pub(crate) fn predict(&mut self) {
        let mut z = [0.; 186];
        for t in &mut self.trackers {
            if self.at < 321 + t.step {
                continue;
            }
            let phase = (self.at - 321) % t.step;
            if phase == 0 {
                t.update(&self.history, self.at)
            }
            let width = if t.step == 4 { 14 } else { 10 };
            z[t.start..t.start + width].copy_from_slice(&t.cache[phase][..width]);
        }
        let sum = |r: usize| self.rows[r].iter().map(|&(i, w)| w * z[i]).sum::<f64>();
        self.warp = Map(
            (sum(0).clamp(-0.6, 0.6) * Q as f64) as i64,
            ((-sum(1).clamp(-0.4, 0.4)).exp() * Q as f64) as i64,
            false,
            None,
        );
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
        let inv = f64::from(T) / f64::from(hi - lo);
        let score = ((a - c) * inv).clamp(-5., 5.);
        let x = f64::from(x);
        let last = self.history[self.at.wrapping_sub(1) & MASK][5];
        let mut row = [
            x - last,
            x - f64::from(pred),
            score,
            score,
            (b - d) * inv,
            x,
        ];
        for (e, y) in self.energy.iter_mut().zip(&mut row) {
            *e += (*y * *y - *e) / 64.;
            *y = (*y / (0.01 + *e).sqrt()).clamp(-3., 3.);
        }
        self.history[self.at & MASK] = row;
        self.at += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pitch_rejects_unavailable_features_and_invalid_headers() {
        for data in [
            &[1, 4, 186, 1, 0, 0][..],
            &[0, 0, 1, 4, 0],
            &[33, 2],
            &[0, 31, 0, 0],
        ] {
            assert!(Pitch::read(data).is_none());
        }
        let (state, tail) = Pitch::read(&[1, 4, 185, 1, 0, 0, 45]).unwrap();
        assert_eq!(state.trackers.len(), 1);
        assert_eq!(tail, &[45]);
    }
    #[test]
    fn pitch_preserves_mass_and_uses_only_completed_samples() {
        let (mut p, _) = Pitch::read(&[3, 6, 0, 3, 60, 1, 185, 255, 1, 8, 3, 1]).unwrap();
        let mut changed = false;
        for i in 0..1100 {
            p.predict();
            if i < 325 {
                assert_eq!(p.warp.0, 0);
            }
            changed |= p.warp.0 != 0;
            for t in &p.trackers {
                assert!((t.prob.iter().sum::<f64>() - 1.).abs() < 1e-10);
            }
            let prior = p.warp.0;
            p.observe(if i % 2 == 0 { i16::MIN } else { i16::MAX }, 0, T / 2, T);
            assert_eq!(prior, p.warp.0);
        }
        assert!(changed);
    }
}
