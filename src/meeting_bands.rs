//! Recursive cross spectra between past waveform changes and probability scores.
use super::{Map, Q, T, quantile};
type C = [f64; 2];
fn advance([a, b]: C, x: f64, [c, d]: C) -> C {
    [(a + x) * c - b * d, (a + x) * d + b * c]
}
struct Bin {
    rot: C,
    wave: C,
    score: C,
    // waveform power, score power and complex cross power
    stats: [[f64; 4]; 2],
}
struct Bank {
    index: usize,
    bins: Vec<Bin>,
}
impl Bank {
    fn new(index: usize) -> Self {
        let n = [8, 32, 128][index % 3];
        let mag = (-1.5 / n as f64).exp();
        let bins = (0..n)
            .map(|i| {
                let phase = std::f64::consts::PI * (i as f64 + 0.5) / n as f64;
                Bin {
                    rot: [mag * phase.cos(), mag * phase.sin()],
                    wave: [0.; 2],
                    score: [0.; 2],
                    stats: [[1., 1., 0., 0.]; 2],
                }
            })
            .collect();
        Self { index, bins }
    }
    fn step(&mut self, out: &mut [f64]) {
        let n = self.bins.len() as f64;
        out.fill(0.);
        for bin in &mut self.bins {
            let [a, b] = bin.wave;
            let [u, v] = bin.score;
            for (j, stats) in bin.stats.iter_mut().enumerate() {
                let [power, energy, c, s] = *stats;
                let p = power + 0.01 * n;
                let e = energy + 0.01 * n;
                let re = (a * c - b * s) / p;
                let im = (a * s + b * c) / p;
                let coherence = (c * c + s * s) / (p * e);
                for (r, w) in [1., coherence, (n / p).min(4.)].into_iter().enumerate() {
                    let k = 12 * j + 4 * r;
                    out[k] += re * w;
                    out[k + 1] += im * w;
                    out[k + 2] += (u - re) * w;
                    out[k + 3] += (v - im) * w;
                }
                let alpha = 1. / ([4., 64.][j] * n);
                for (p, val) in stats.iter_mut().zip([
                    a * a + b * b,
                    u * u + v * v,
                    a * u + b * v,
                    a * v - b * u,
                ]) {
                    *p += alpha * (val - *p);
                }
            }
        }
        for x in out {
            *x = f64::from((*x / n).asinh() as f32);
        }
    }
}
pub(crate) struct Bands {
    rows: [Vec<(usize, f64)>; 2],
    banks: Vec<Bank>,
    last: f64,
    pred: f64,
    pub(crate) warp: Map,
}
impl Bands {
    pub(crate) fn read(mut data: &[u8]) -> Option<(Self, &[u8])> {
        let mut rows: [Vec<_>; 2] = Default::default();
        for row in &mut rows {
            let (&[count, shift], tail) = data.split_first_chunk::<2>()?;
            if count > 32 || shift > 30 {
                return None;
            }
            let (terms, tail) = tail.split_at_checked(2 * usize::from(count))?;
            for &[i, w] in terms.as_chunks::<2>().0 {
                if i >= 144 {
                    return None;
                }
                row.push((
                    usize::from(i),
                    f64::from(w as i8) / f64::from(1u32 << shift),
                ));
            }
            data = tail;
        }
        let banks = (0..6)
            .filter(|k| rows.iter().flatten().any(|(i, _)| i / 24 == *k))
            .map(Bank::new)
            .collect();
        Some((
            Self {
                rows,
                banks,
                last: 0.,
                pred: 0.,
                warp: Map(0, Q, false, None),
            },
            data,
        ))
    }
    pub(crate) fn predict(&mut self, pred: i16) {
        self.pred = f64::from(pred);
        let mut z = [0.; 144];
        for bank in &mut self.banks {
            let i = bank.index * 24;
            bank.step(&mut z[i..i + 24]);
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
        for bank in &mut self.banks {
            let y = x - if bank.index < 3 { self.last } else { self.pred };
            for bin in &mut bank.bins {
                bin.wave = advance(bin.wave, y, bin.rot);
                bin.score = advance(bin.score, d, bin.rot);
            }
        }
        self.last = x;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_bad_rows_and_selects_only_active_banks() {
        for bad in [
            &[33, 0][..],
            &[0, 31],
            &[1, 8, 144, 0, 0, 0],
            &[0, 0, 1, 0, 1],
        ] {
            assert!(Bands::read(bad).is_none());
        }
        let (m, tail) = Bands::read(&[1, 7, 143, 1, 2, 10, 120, 2, 0, 3, 99]).unwrap();
        assert_eq!(tail, &[99]);
        assert_eq!(m.banks.len(), 2);
        assert_eq!(m.banks[1].bins.len(), 128);
    }
    #[test]
    fn matches_python_transfer_on_quadratic_input() {
        let mut bank = Bank::new(0);
        let mut out = [0.; 24];
        for i in 0..16 {
            bank.step(&mut out);
            for bin in &mut bank.bins {
                bin.wave = advance(bin.wave, f64::from(i * i), bin.rot);
                bin.score = advance(bin.score, f64::from(i).sin(), bin.rot);
            }
        }
        for (k, expected) in [
            (0, -0.00822122),
            (1, -0.11569248),
            (6, 0.01031643),
            (9, -0.00012332),
            (12, -0.00935804),
            (17, -0.00045803),
            (22, -0.04453794),
        ] {
            assert!((out[k] - expected).abs() < 1e-7);
        }
    }
}
