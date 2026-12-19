//! Causal fractional-delay tracking and minimum-phase score filters.
use super::{Map, Q, T, quantile};
use std::f64::consts::TAU;

type C = [f64; 2];
fn mul([a, b]: C, [c, d]: C) -> C {
    [a * c - b * d, a * d + b * c]
}
fn fft(x: &mut [C], inverse: bool) {
    let n = x.len();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - n.trailing_zeros());
        if i < j {
            x.swap(i, j);
        }
    }
    for p in 1..=n.trailing_zeros() {
        let m = 1 << p;
        let theta = if inverse { TAU } else { -TAU } / m as f64;
        let step = [theta.cos(), theta.sin()];
        for chunk in x.chunks_exact_mut(m) {
            let mut w = [1., 0.];
            let (a, b) = chunk.split_at_mut(m / 2);
            for (a, b) in a.iter_mut().zip(b) {
                let [u, v] = mul(w, *b);
                *b = [a[0] - u, a[1] - v];
                *a = [a[0] + u, a[1] + v];
                w = mul(w, step);
            }
        }
    }
    if inverse {
        for a in x {
            for y in a {
                *y /= n as f64;
            }
        }
    }
}
struct Spectrum {
    index: usize,
    power: Vec<f64>,
    taps: Vec<f64>,
}
impl Spectrum {
    fn new(index: usize) -> Self {
        let n = [256, 1024, 4096, 16384, 65536, 131072][index / 6];
        Self {
            index,
            power: vec![0.; n],
            taps: vec![0.; n / 2],
        }
    }
    fn update(&mut self, d: &[f64]) {
        let n = self.power.len();
        let mut x = vec![[0.; 2]; n];
        let k = d.len().min(n);
        for (j, &v) in d[d.len() - k..].iter().enumerate() {
            let i = n - k + j;
            x[i][0] = v * 0.5 * (1. - (TAU * i as f64 / (n - 1) as f64).cos());
        }
        fft(&mut x, false);
        let alpha = 1. / [1., 8., 64.][self.index % 6 / 2];
        for (p, [a, b]) in self.power.iter_mut().zip(&x) {
            *p += alpha * (a * a + b * b - *p);
        }
        let eps = 1e-8 + 0.005 * self.power[..=n / 2].iter().sum::<f64>() / (n / 2 + 1) as f64;
        for (v, p) in x.iter_mut().zip(&self.power) {
            *v = [(p + eps).ln(), 0.];
        }
        fft(&mut x, true);
        let sign = if self.index.is_multiple_of(2) {
            -1.
        } else {
            1.
        };
        x[0] = [0.; 2];
        x[n / 2..].fill([0.; 2]);
        for (i, v) in x[..n / 2].iter_mut().enumerate() {
            *v = [v[0] * sign * (1. - i as f64 / (n / 2 - 1) as f64), 0.];
        }
        fft(&mut x, false);
        for v in &mut x {
            let [a, b] = *v;
            *v = [a.exp() * b.cos(), a.exp() * b.sin()];
        }
        fft(&mut x, true);
        for (t, v) in self
            .taps
            .iter_mut()
            .rev()
            .zip(x.iter().skip(1).take(n / 2 - 1))
        {
            *t = v[0];
        }
    }
    fn predict(&mut self, d: &[f64], out: &mut [f64]) {
        if d.len().is_multiple_of(self.power.len() / 4) {
            self.update(d);
        }
        let k = d.len().min(self.taps.len());
        let mut sum = [0.; 8];
        let x = &d[d.len() - k..];
        let w = &self.taps[self.taps.len() - k..];
        for (a, b) in x.as_chunks::<8>().0.iter().zip(w.as_chunks::<8>().0) {
            for j in 0..8 {
                sum[j] += a[j] * b[j];
            }
        }
        let v = sum.iter().sum::<f64>() + (k / 8 * 8..k).map(|j| x[j] * w[j]).sum::<f64>();
        let i = 80 + self.index / 6 * 18 + self.index % 6;
        out[i] = v.asinh();
        out[i + 6] = (4. * v).tanh();
        out[i + 12] = v;
    }
}
struct Track {
    index: usize,
    state: [f64; 512],
}
impl Track {
    fn predict(&mut self, x: &[[f64; 4]], out: &mut [f64]) {
        let (a, b) = if self.index < 4 { (0, 1) } else { (2, 0) };
        let (step, penalty) = if self.index & 2 == 0 {
            (0.95, 0.2)
        } else {
            (0.99, 0.75)
        };
        let sign = if self.index & 1 == 0 { 1. } else { -1. };
        let mut next = [0.; 512];
        let mut best = -1.;
        let mut top = 0;
        for (j, item) in next.iter_mut().enumerate() {
            let z = 514 - j;
            let e =
                (x[546][a] - sign * x[z][a]).powi(2) + 0.5 * (x[546][b] - sign * x[z][b]).powi(2);
            let prev = self.state[j]
                .max(self.state[j.saturating_sub(1)].max(self.state[(j + 1).min(511)]) - penalty);
            *item = (prev * step + 1. - 2. * e / (1. + e)).max(0.);
            if *item > best {
                best = *item;
                top = j;
            }
        }
        self.state = next;
        let (mut tot, mut sq, mut y, mut u, mut g, mut other) = (0., 0., 0., 0., 0., 0.);
        for (j, s) in self.state.iter().enumerate() {
            let w = (1. - 0.125 * (best - s)).max(0.).powi(8);
            let t = 516 - j;
            tot += w;
            sq += w * w;
            y += w * sign * x[t][2];
            u += w * x[t][3];
            g += w * sign * (x[t + 2][2] - x[t - 2][2]);
            other += w * sign * x[t][a];
        }
        let i = self.index * 10;
        out[i..i + 10].copy_from_slice(&[
            y / tot,
            y / sq.sqrt(),
            u / tot,
            u / sq.sqrt(),
            g / tot,
            other / tot,
            sign * x[516 - top][2],
            best.ln_1p(),
            sq.sqrt() / tot,
            y / tot * best.ln_1p(),
        ]);
    }
}
pub(crate) struct Hybrid {
    rows: [Vec<(usize, f64)>; 2],
    spectra: Vec<Spectrum>,
    tracks: Vec<Track>,
    d: Vec<f64>,
    history: [[f64; 4]; 548],
    last: f64,
    energy: [f64; 2],
    forecast: f64,
    pub(crate) warp: Map,
}
impl Hybrid {
    pub(crate) fn read(mut data: &[u8]) -> Option<(Self, &[u8])> {
        let mut rows: [Vec<_>; 2] = Default::default();
        let mut used = [false; 44];
        for row in &mut rows {
            let (&[count, shift], tail) = data.split_first_chunk::<2>()?;
            if count > 32 || shift > 30 {
                return None;
            }
            let (terms, tail) = tail.split_at_checked(2 * usize::from(count))?;
            for &[i, w] in terms.as_chunks::<2>().0 {
                let i = usize::from(i);
                let key = if i < 80 {
                    i / 10
                } else {
                    8 + (i - 80) / 18 * 6 + (i - 80) % 6
                };
                *used.get_mut(key)? = true;
                row.push((i, f64::from(w as i8) / f64::from(1u32 << shift)));
            }
            data = tail;
        }
        let spectra = (0..36)
            .filter(|&i| used[8 + i])
            .map(Spectrum::new)
            .collect();
        let tracks = (0..8)
            .filter(|&i| used[i])
            .map(|index| Track {
                index,
                state: [0.; 512],
            })
            .collect();
        Some((
            Self {
                rows,
                spectra,
                tracks,
                d: Vec::new(),
                history: [[0.; 4]; 548],
                last: 0.,
                energy: [0.; 2],
                forecast: 0.,
                warp: Map(0, Q, false, None),
            },
            data,
        ))
    }
    pub(crate) fn predict(&mut self, forecast: i16) {
        self.forecast = f64::from(forecast);
        let mut z = [0.; 188];
        if self.d.len() >= 280 {
            for track in &mut self.tracks {
                track.predict(&self.history, &mut z);
            }
        }
        for s in &mut self.spectra {
            s.predict(&self.d, &mut z);
        }
        let sum = |r: usize| {
            self.rows[r]
                .iter()
                .map(|&(i, w)| w * f64::from(z[i] as f32))
                .sum::<f64>()
        };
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
                return (0., 0.);
            }
            let z = quantile(v) as f64 / Q as f64;
            let p = (-0.5 * z * z).exp() * 0.3989422804014327;
            (p, z * p)
        };
        let (a, b) = phi(lo);
        let (c, e) = phi(hi);
        let scale = f64::from(T) / f64::from(hi - lo);
        let d = ((a - c) * scale).clamp(-5., 5.);
        self.d.push(d);
        let x = f64::from(x);
        let mut row = [x - self.last, x - self.forecast, d, (b - e) * scale];
        self.last = x;
        for (v, p) in row.iter_mut().zip(&mut self.energy) {
            *p = (*p * 63. + *v * *v) / 64.;
            *v = (*v / (0.01 + *p).sqrt()).clamp(-3., 3.);
        }
        let h = &mut self.history;
        h.copy_within(2.., 0);
        h[546] = row;
        h[543] =
            std::array::from_fn(|j| (9. * (h[542][j] + h[544][j]) - h[540][j] - h[546][j]) / 16.);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hybrid_rows_are_bounded() {
        for bad in [
            &[1, 0, 188, 1, 0, 0][..],
            &[33, 0],
            &[0, 31],
            &[0, 0, 1, 0, 3],
        ] {
            assert!(Hybrid::read(bad).is_none());
        }
        let (h, tail) = Hybrid::read(&[2, 7, 187, 2, 0, 1, 1, 9, 175, 1, 11]).unwrap();
        assert_eq!(tail, &[11]);
        assert_eq!(h.spectra.len(), 1);
        assert_eq!(h.tracks.len(), 1);
    }
    #[test]
    fn transform_inverts_and_filter_excludes_current_sample() {
        let mut x: Vec<_> = (0..256).map(|j| [(j as f64).sin(), 0.]).collect();
        let orig = x.clone();
        fft(&mut x, false);
        fft(&mut x, true);
        for (a, b) in x.iter().zip(orig) {
            assert!((a[0] - b[0]).abs() < 1e-12);
        }
        let mut s = Spectrum::new(0);
        let mut z = [0.; 188];
        let mut d = vec![0.; 256];
        d[255] = 1.;
        s.predict(&d, &mut z);
        assert_eq!(z[92], s.taps[127]);
        assert_eq!(s.taps[0], 0.);
    }
    #[test]
    fn half_sample_history_tracks_linear_ramp() {
        let (mut h, _) = Hybrid::read(&[1, 8, 9, 1, 0, 0]).unwrap();
        for i in 0..300 {
            h.predict(0);
            h.observe(i, T / 4, T / 2);
        }
        for j in [0usize, 1, 2, 3] {
            let v = |i: usize| h.history[i][j];
            assert_eq!(v(543), (9. * (v(542) + v(544)) - v(540) - v(546)) / 16.);
        }
        h.predict(0);
        assert!(h.warp.1 > 0);
    }
}
