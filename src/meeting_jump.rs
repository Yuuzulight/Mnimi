//! Shrink forecast changes using causal RMS statistics.
use super::{Map, Q};
#[derive(Default)]
struct History {
    energy: [f64; 4],
}
pub(crate) struct Jump {
    rows: [Vec<(usize, f64)>; 2],
    history: [History; 4],
    last: f64,
    diff: f64,
    pred: f64,
    pub(crate) warp: Map,
}
impl Jump {
    pub(crate) fn read(mut data: &[u8]) -> Option<(Self, &[u8])> {
        let mut rows: [Vec<_>; 2] = Default::default();
        for row in &mut rows {
            let (&[count, shift], tail) = data.split_first_chunk::<2>()?;
            if count > 32 || shift > 30 {
                return None;
            }
            let (terms, tail) = tail.split_at_checked(2 * usize::from(count))?;
            for &[i, w] in terms.as_chunks::<2>().0 {
                if i >= 128 {
                    return None;
                }
                row.push((
                    usize::from(i),
                    f64::from(w as i8) / f64::from(1u32 << shift),
                ));
            }
            data = tail;
        }
        Some((
            Self {
                rows,
                history: Default::default(),
                last: 0.,
                diff: 0.,
                pred: 0.,
                warp: Map(0, Q, false, None),
            },
            data,
        ))
    }
    pub(crate) fn predict(&mut self, forecast: i16, scale: u32) {
        self.pred = f64::from(forecast);
        let s = (f64::from(scale) / 256.).max(1.);
        let jump = self.pred - self.last;
        let sum = |row: usize| {
            self.rows[row]
                .iter()
                .map(|&(i, w)| {
                    let [a, b, r, c] = self.history[i / 32].energy.map(f64::sqrt);
                    let (delta, den) =
                        [(jump, a), (jump - self.diff, c), (self.pred, r), (jump, b)][i / 8 % 4];
                    let v = delta / (1. + den);
                    let h = v.tanh();
                    let z = match i % 8 {
                        0 => v.clamp(-6., 6.),
                        1 => h,
                        2 => h.abs(),
                        3 => h.powi(3),
                        4 => h * ((s + 1.) / (1. + b)).ln().tanh(),
                        5 => h / (1. + b),
                        6 => h * b / (1. + a + b),
                        _ => h * a / (1. + a + r),
                    };
                    w * f64::from(z as f32)
                })
                .sum::<f64>()
        };
        self.warp = Map(
            (sum(0).clamp(-0.6, 0.6) * Q as f64) as i64,
            ((-sum(1).clamp(-0.4, 0.4)).exp() * Q as f64) as i64,
            false,
            None,
        );
    }
    pub(crate) fn observe(&mut self, x: i16) {
        let x = f64::from(x);
        let d = x - self.last;
        for (h, k) in self.history.iter_mut().zip([8., 32., 128., 1024.]) {
            for (e, v) in h
                .energy
                .iter_mut()
                .zip([d, x - self.pred, x, d - self.diff])
            {
                *e = (1. - 1. / k) * *e + v * v / k;
            }
        }
        self.last = x;
        self.diff = d;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checks_limits_and_consumes_only_two_rows() {
        for data in [
            &[33, 0][..],
            &[0, 31],
            &[1, 4, 128, 3, 0, 0],
            &[0, 0, 1, 0, 4],
        ] {
            assert!(Jump::read(data).is_none());
        }
        let (_, tail) = Jump::read(&[1, 4, 127, 255, 0, 0, 7]).unwrap();
        assert_eq!(tail, &[7]);
    }

    #[test]
    fn jump_rms_uses_preceding_samples() {
        let (mut j, _) = Jump::read(&[1, 5, 0, 1, 0, 0]).unwrap();
        j.predict(4, 256);
        assert_eq!(j.warp.0, Q / 8);
        j.observe(8);
        assert_eq!(j.history[0].energy, [8., 2., 8., 8.]);
        assert_eq!(j.history[3].energy, [0.0625, 0.015625, 0.0625, 0.0625]);
        j.predict(8, 256);
        assert_eq!(j.warp.0, 0);
        j.observe(8);
        assert_eq!(j.history[0].energy, [7., 1.75, 15., 15.]);
    }
}
