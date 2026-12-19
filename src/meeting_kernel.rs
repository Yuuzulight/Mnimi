//! Polynomial similarity of exponentially weighted histories. The coefficient
//! rows select the source, decay, lag range and power of the similarity.
use super::{Map, Q, T, quantile};
const MASK: usize = 2047;
struct Track {
    index: usize,
    alpha: f64,
    edges: [usize; 3],
    energy: Vec<f64>,
    cross: Vec<f64>,
}
impl Track {
    fn new(index: usize, groups: usize, long: bool) -> Self {
        let (spans, edges) = if long {
            ([16., 64., 256.], [384, 768, 1536])
        } else {
            ([4., 16., 64.], [8, 64, 384])
        };
        Self {
            index,
            alpha: 1. / spans[index % 3],
            edges,
            energy: vec![0.; MASK + 1],
            cross: vec![0.; edges[groups - 1]],
        }
    }
    fn step(&mut self, t: usize, h: &[[f64; 4]], out: &mut [f64]) {
        if t == 0 {
            return;
        }
        let source = self.index / 3;
        let y = h[(t - 1) & MASK][source];
        let prev = self.energy[(t - 1) & MASK];
        self.energy[t & MASK] = prev + self.alpha * (y * y - prev);
        let a = self.energy[t & MASK] + 0.01;
        let mut sums = [[0.; 8]; 3];
        for (offset, cross) in self.cross.iter_mut().take(t - 1).enumerate() {
            let lag = offset + 1;
            let j = t - lag;
            *cross += self.alpha * (y * h[(j - 1) & MASK][source] - *cross);
            let b = self.energy[j & MASK] + 0.01;
            let c = *cross / (a * b).sqrt();
            let l = 2. * *cross / (a + b);
            let x = c * c;
            let z = l * l;
            let [_, _, d, u] = h[j & MASK];
            let s = &mut sums[usize::from(lag > self.edges[0]) + usize::from(lag > self.edges[1])];
            s[0] += c * d;
            s[1] += c * x * d;
            s[2] += c * x * x * x * d;
            s[3] += l * z * d;
            s[4] += l * z * z * z * d;
            s[5] += x * u;
            s[6] += x * x * x * u;
            s[7] += z * u;
        }
        for (v, s) in out.iter_mut().zip(sums.iter().flatten()) {
            *v = f64::from(s.asinh() as f32);
        }
    }
}
pub(crate) struct Kernel {
    rows: [Vec<(usize, f64)>; 2],
    tracks: Vec<Track>,
    history: Vec<[f64; 4]>,
    t: usize,
    last: f64,
    pred: f64,
    pub(crate) warp: Map,
}
impl Kernel {
    pub(crate) fn read(mut data: &[u8]) -> Option<(Self, &[u8])> {
        let mut rows: [Vec<_>; 2] = Default::default();
        let long = data.first()? & 128 != 0;
        for (r, row) in rows.iter_mut().enumerate() {
            let (&[count, shift], tail) = data.split_first_chunk::<2>()?;
            let count = if r == 0 { count & 127 } else { count };
            if count > 32 || shift > 30 {
                return None;
            }
            let (terms, tail) = tail.split_at_checked(2 * usize::from(count))?;
            for &[i, w] in terms.as_chunks::<2>().0 {
                if usize::from(i) >= if long { 144 } else { 216 } {
                    return None;
                }
                row.push((
                    usize::from(i),
                    f64::from(w as i8) / f64::from(1u32 << shift),
                ));
            }
            data = tail;
        }
        let tracks = (0..9)
            .filter_map(|index| {
                let groups = rows
                    .iter()
                    .flatten()
                    .filter(|(i, _)| i / 24 == index)
                    .map(|(i, _)| i % 24 / 8 + 1)
                    .max()?;
                Some(Track::new(index, groups, long))
            })
            .collect();
        Some((
            Self {
                rows,
                tracks,
                history: vec![[0.; 4]; MASK + 1],
                t: 0,
                last: 0.,
                pred: 0.,
                warp: Map(0, Q, false, None),
            },
            data,
        ))
    }
    pub(crate) fn predict(&mut self, pred: i16) {
        self.pred = f64::from(pred);
        let mut z = [0.; 216];
        for track in &mut self.tracks {
            let i = 24 * track.index;
            track.step(self.t, &self.history, &mut z[i..i + 24]);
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
        self.history[self.t & MASK] = [x - self.last, x - self.pred, d, (b - e) * scale];
        self.t += 1;
        self.last = x;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn kernel_limits() {
        for data in [
            &[33, 0][..],
            &[0, 31],
            &[1, 0, 216, 1, 0, 0],
            &[129, 3, 144, 0, 0, 0],
            &[0, 0, 128, 0],
        ] {
            assert!(Kernel::read(data).is_none());
        }
        let (m, tail) = Kernel::read(&[129, 2, 143, 1, 0, 0, 9]).unwrap();
        assert_eq!(tail, &[9]);
        assert_eq!(m.tracks[0].cross.len(), 1536);
    }
    #[test]
    fn python_reference_after_ring_wrap() {
        for (long, target) in [
            (
                false,
                [
                    -2.0422442,
                    -1.6006795,
                    0.44339833,
                    -1.9379386,
                    -0.86242884,
                    -0.11631852,
                    1.3741572,
                    0.31419978,
                    1.5130954,
                ],
            ),
            (
                true,
                [
                    -2.3770158, -1.8268837, -1.9105284, -1.5770078, -1.4388288, -2.4984884,
                    1.3515888, 1.3654435, 2.3465698,
                ],
            ),
        ] {
            let mut track = Track::new(if long { 1 } else { 2 }, 3, long);
            let mut h = vec![[0.; 4]; MASK + 1];
            let mut out = [0.; 24];
            for t in 0..2113 {
                track.step(t, &h, &mut out);
                let i = t as f64;
                h[t & MASK] = [
                    (i * 0.07).cos() + (i * 0.27).sin(),
                    0.,
                    (i * 0.33).sin(),
                    (i * 0.48).cos(),
                ];
            }
            for (k, v) in [0, 1, 6, 8, 11, 14, 16, 19, 23].into_iter().zip(target) {
                assert!((out[k] - v).abs() < 1e-6, "{k} got {}", out[k]);
            }
        }
    }
}
