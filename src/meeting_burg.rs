//! Rolling Burg fits using only the preceding reconstructed waveform.
const WINDOWS: [(usize, usize); 4] = [(64, 8), (160, 16), (400, 32), (1024, 64)];
const ORDERS: [usize; 4] = [4, 8, 16, 32];
struct Window {
    id: usize,
    ring: Vec<f64>,
    f: Vec<f64>,
    b: Vec<f64>,
    coeff: [[f64; 33]; 4],
    err: [f64; 4],
    max_order: usize,
    count: usize,
    previous: f64,
}
impl Window {
    fn new(id: usize, max_order: usize) -> Self {
        let n = WINDOWS[id % 4].0;
        Self {
            id,
            ring: vec![0.; n],
            f: vec![0.; n],
            b: vec![0.; n],
            coeff: [[0.; 33]; 4],
            err: [1.; 4],
            max_order,
            count: 0,
            previous: 0.,
        }
    }
    fn observe(&mut self, x: f64) {
        let v = if self.id >= 8 && x != 0. {
            x + 0.5 * x.signum()
        } else {
            x
        };
        let y = if self.id & 4 != 0 {
            v - self.previous
        } else {
            v
        };
        let n = self.ring.len();
        self.ring[self.count % n] = y;
        self.previous = v;
        self.count += 1;
    }
    fn refit(&mut self) {
        let n = self.ring.len();
        let offset = self.count % n;
        self.f[..n - offset].copy_from_slice(&self.ring[offset..]);
        self.f[n - offset..].copy_from_slice(&self.ring[..offset]);
        self.b.copy_from_slice(&self.f);
        let mut a = [0.; 33];
        a[0] = 1.;
        let mut col = 0;
        for j in 1..=self.max_order {
            let mut num = 0.;
            let mut den = 0.;
            for (&f, &b) in self.f[j..].iter().zip(&self.b[j - 1..]) {
                num += f * b;
                den += f * f + b * b;
            }
            let r = -2. * num / (den + n as f64 * 0.2);
            let old = a;
            for k in 1..=j {
                a[k] += r * old[j - k];
            }
            if j == ORDERS[col] {
                self.err[col] = ((1. - r * r) * den / (2. * (n - j) as f64) + 0.25).sqrt();
                self.coeff[col] = a;
                col += 1;
            }
            if j < self.max_order {
                for k in (j..n).rev() {
                    let f = self.f[k];
                    self.f[k] += r * self.b[k - 1];
                    self.b[k] = self.b[k - 1] + r * f;
                }
            }
        }
    }
    fn predict(&mut self, p: f64, s: f64, z: &mut [f64; 128]) {
        let (n, step) = WINDOWS[self.id % 4];
        if self.count < n {
            return;
        }
        if (self.count - n).is_multiple_of(step) {
            self.refit();
        }
        let reference = if self.id & 4 != 0 {
            p - self.previous
        } else {
            p
        };
        for (j, order) in ORDERS.into_iter().enumerate() {
            if order > self.max_order {
                break;
            }
            let mut pred = 0.;
            for k in 1..=order {
                pred -= self.coeff[j][k] * self.ring[(self.count - k) % n];
            }
            z[self.id * 8 + 2 * j] = (pred - reference) / s;
            z[self.id * 8 + 2 * j + 1] = (self.err[j] / s).ln();
        }
    }
}
pub(super) struct Bank {
    pub(super) compensated: bool,
    windows: Vec<Window>,
    rows: [Vec<(usize, f64)>; 2],
}
impl Bank {
    pub(super) fn read(mut data: &[u8]) -> Option<(Self, &[u8])> {
        let mut rows: [Vec<(usize, f64)>; 2] = Default::default();
        let mut needed = [0usize; 16];
        for row in &mut rows {
            let (&[count, shift], rest) = data.split_first_chunk::<2>()?;
            if count > 32 || shift > 30 {
                return None;
            }
            let (raw, rest) = rest.split_at_checked(2 * usize::from(count))?;
            for &[idx, w] in raw.as_chunks::<2>().0 {
                let i = usize::from(idx);
                if i >= 128 {
                    return None;
                }
                needed[i / 8] = needed[i / 8].max(ORDERS[i % 8 / 2]);
                row.push((i, f64::from(w as i8) / f64::from(1u32 << shift)));
            }
            data = rest;
        }
        let windows = needed
            .into_iter()
            .enumerate()
            .filter(|&(_, n)| n > 0)
            .map(|(i, n)| Window::new(i, n))
            .collect();
        Some((
            Self {
                windows,
                rows,
                compensated: false,
            },
            data,
        ))
    }
    pub(super) fn predict(&mut self, p: f64, s: f64) -> [f64; 2] {
        let mut z = [0.; 128];
        for window in &mut self.windows {
            window.predict(p, s, &mut z);
        }
        std::array::from_fn(|k| {
            self.rows[k]
                .iter()
                .map(|&(j, w)| {
                    let x = (z[j] as f32).clamp(-16., 16.);
                    let feature = if self.compensated {
                        compensated_asinh(x)
                    } else {
                        x.asinh()
                    };
                    w * f64::from(feature)
                })
                .sum()
        })
    }
    pub(super) fn observe(&mut self, x: f64) {
        for window in &mut self.windows {
            window.observe(x);
        }
    }
}

// Legacy Windows streams round the asinh identity in binary32, including
// a correction for the low bits lost in 1 + increment. Keep the additions
// in this order. One ulp can change the integer interval of a later symbol.
fn compensated_asinh(x: f32) -> f32 {
    let square = x * x;
    let increment = x.abs() + square / (1.0 + (1.0 + square).sqrt());
    let sum = 1.0 + increment;
    let correction = (increment - (sum - 1.0)) / sum;
    ((f64::from(sum).ln() as f32) + correction).copysign(x)
}

#[test]
fn legacy_burg_rounding_at_sample_119() {
    let input = f32::from_bits(0xbe09_e447);
    assert_eq!(compensated_asinh(input).to_bits(), 0xbe09_7a73);
    assert_eq!(compensated_asinh(-input).to_bits(), 0x3e09_7a73);
}
