//! Online normalized least-mean-square filters on complex band states.
use super::{Map, Q, T, quantile};
struct Bin {
    rotation: [f64; 2],
    wave: [f64; 2],
    power: f64,
    feature: [f64; 2],
    weight: [f64; 2],
}
struct Filter {
    index: usize,
    source: usize,
    kind: usize,
    rate: f64,
    target: usize,
    bins: Vec<Bin>,
    pred: f64,
    eta: f64,
}
impl Filter {
    fn new(i: usize) -> Self {
        let (source, n, kind, rate, target) = if i < 144 {
            (
                i / 36,
                [4, 16, 64][i / 12 % 3],
                i / 4 % 3,
                [0.02, 0.3][i / 2 % 2],
                i % 2,
            )
        } else {
            let j = i - 144;
            (
                j / 30,
                [32, 64, 128, 256, 512][j / 6 % 5],
                j / 3 % 2,
                [0.06, 0.35, 1.0][j % 3],
                0,
            )
        };
        let mag = (-1.5 / n as f64).exp();
        let bins = (0..n)
            .map(|k| {
                let phase = std::f64::consts::PI * (k as f64 + 0.5) / n as f64;
                Bin {
                    rotation: [mag * phase.cos(), mag * phase.sin()],
                    wave: [0.; 2],
                    power: 1.,
                    feature: [0.; 2],
                    weight: [0.; 2],
                }
            })
            .collect();
        Self {
            index: i,
            source,
            kind,
            rate,
            target,
            bins,
            pred: 0.,
            eta: 0.,
        }
    }
    fn predict(&mut self) -> f64 {
        let mut den = 1.;
        self.pred = 0.;
        let n = self.bins.len() as f64;
        for bin in &mut self.bins {
            let [a, b] = bin.wave;
            let level = a * a + b * b;
            let p = bin.power;
            let [u, v] = if self.kind == 2 {
                let inv = 1. / (level + p + 0.01);
                [(level - p) * inv, 2. * a * b * inv]
            } else {
                let factor = 1. / ((if self.kind == 0 { p } else { level }) + 0.01).sqrt();
                [a * factor, b * factor]
            };
            bin.feature = [u, v];
            bin.power += (level - p) / (16. * n);
            den += u * u + v * v;
            self.pred += u * bin.weight[0] + v * bin.weight[1];
        }
        self.eta = self.rate / den;
        f64::from(self.pred as f32)
    }
    fn observe(&mut self, inputs: [f64; 4]) {
        let delta = self.eta * (inputs[self.target + 2] - self.pred);
        for bin in &mut self.bins {
            let [a, b] = bin.wave;
            let [c, s] = bin.rotation;
            let v = a + inputs[self.source];
            bin.wave = [v * c - b * s, v * s + b * c];
            bin.weight[0] += delta * bin.feature[0];
            bin.weight[1] += delta * bin.feature[1];
        }
    }
}
pub(crate) struct Rotate {
    rows: [Vec<(usize, f64)>; 2],
    filters: Vec<Filter>,
    last: f64,
    pred: f64,
    pub(crate) warp: Map,
}
impl Rotate {
    pub(crate) fn read(mut data: &[u8]) -> Option<(Self, &[u8])> {
        let mut rows: [Vec<_>; 2] = Default::default();
        for row in &mut rows {
            let (&[count, shift], tail) = data.split_first_chunk::<2>()?;
            if count > 32 || shift > 30 {
                return None;
            }
            let (terms, tail) = tail.split_at_checked(2 * usize::from(count))?;
            for &[i, w] in terms.as_chunks::<2>().0 {
                if i >= 204 {
                    return None;
                }
                row.push((
                    usize::from(i),
                    f64::from(w as i8) / f64::from(1u32 << shift),
                ));
            }
            data = tail;
        }
        let filters = (0..204)
            .filter(|k| rows.iter().flatten().any(|(i, _)| i == k))
            .map(Filter::new)
            .collect();
        Some((
            Self {
                rows,
                filters,
                last: 0.,
                pred: 0.,
                warp: Map(0, Q, false, None),
            },
            data,
        ))
    }
    pub(crate) fn predict(&mut self, pred: i16) {
        self.pred = f64::from(pred);
        let mut z = [0.; 204];
        for f in &mut self.filters {
            z[f.index] = f.predict();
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
        let x = f64::from(x);
        for f in &mut self.filters {
            f.observe([x - self.last, x - self.pred, d, 0.5 * (b - e) * scale]);
        }
        self.last = x;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validates_rows_and_shared_features() {
        for bad in [
            &[33, 0][..],
            &[0, 31],
            &[1, 4, 204, 2, 0, 0],
            &[0, 0, 1, 0, 3],
        ] {
            assert!(Rotate::read(bad).is_none());
        }
        let (m, tail) = Rotate::read(&[1, 4, 203, 1, 1, 6, 203, 255, 7]).unwrap();
        assert_eq!(tail, &[7]);
        assert_eq!(m.filters.len(), 1);
    }
    #[test]
    fn synthetic_python_reference() {
        for (i, target) in [
            (0, 0.0240656),
            (5, -0.00402333),
            (62, 0.34497693),
            (96, 0.00333731),
            (143, -0.08193428),
            (144, 0.06199579),
            (203, 0.827218),
        ] {
            let mut f = Filter::new(i);
            let mut p = 0.;
            for j in 0..67 {
                let t = f64::from(j);
                p = f.predict();
                f.observe([
                    if j == 0 { 0. } else { 2. * t - 1. },
                    t * t - t.cos(),
                    t.sin(),
                    0.5 * (2. * t).cos(),
                ]);
            }
            assert!((p - target).abs() < 1e-6, "feature {i} got {p}");
        }
    }
}
