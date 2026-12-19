//! Online filters on the midpoint of each decoded v71 probability interval.
use crate::range::wide;

const T: u32 = 1 << 30;
const BOOST: [u32; 6] = [0, 1, 2, 4, 6, 8];
const MODES: usize = 24;

struct Filter {
    w: Vec<i32>,
    x: Vec<i32>,
    at: usize,
    shift: u32,
}
impl Filter {
    fn new(n: usize, shift: u32) -> Self {
        Self {
            w: vec![0; n],
            x: vec![0; 2 * n],
            at: 0,
            shift,
        }
    }
    fn predict(&self) -> i32 {
        let past = &self.x[self.at..self.at + self.w.len()];
        let sum: i64 = self
            .w
            .iter()
            .zip(past)
            .map(|(&a, &b)| i64::from(a) * i64::from(b))
            .sum();
        (sum >> 24).clamp(-16384, 16384) as i32
    }
    fn update(&mut self, value: i32, predicted: i32) {
        let n = self.w.len();
        let error = value - predicted / 3;
        for (w, &x) in self.w.iter_mut().zip(&self.x[self.at..self.at + n]) {
            *w = (*w + ((x * error + (1 << (self.shift - 1))) >> self.shift))
                .clamp(-8388608, 8388608);
        }
        self.at = if self.at == 0 { n - 1 } else { self.at - 1 };
        self.x[self.at] = value;
        self.x[self.at + n] = value;
    }
}

pub(crate) struct Feedback {
    fast: Filter,
    slow: Filter,
    pub mode: usize,
}
impl Feedback {
    pub(crate) fn new(mode: usize) -> Option<Self> {
        (mode < MODES).then(|| Self {
            fast: Filter::new(8, 14),
            slow: Filter::new(1536, 22),
            mode,
        })
    }
    pub(crate) fn predictions(&self) -> [i32; 2] {
        [self.fast.predict(), self.slow.predict()]
    }
    pub(crate) fn update(&mut self, lo: u32, hi: u32, p: [i32; 2]) {
        let x = ((lo + hi) >> 15) as i32 - 32768;
        self.fast.update(x, p[0]);
        self.slow.update(x, p[1]);
    }
}

pub(crate) struct Map {
    tilt: i128,
    extra: u32,
}
impl Map {
    pub(crate) fn new(mode: usize, p: [i32; 2], zero: u32) -> Self {
        let tilt = match mode / 6 {
            0 => 0,
            1 => p[0],
            2 => p[1],
            _ => p[0] + p[1],
        };
        let extra = ((u64::from(zero) * u64::from(BOOST[mode % 6])) / 4).min(u64::from(T)) as u32;
        Self {
            tilt: i128::from(tilt.clamp(-16384, 16384)),
            extra,
        }
    }
    pub(crate) fn total(&self) -> u32 {
        2 * T + self.extra
    }
    pub(crate) fn cdf(&self, v: u32, above_zero: bool) -> u32 {
        let correction = (i128::from(v) * i128::from(T - v) * self.tilt) >> 44;
        (i128::from(2 * v) - correction) as u32 + if above_zero { self.extra } else { 0 }
    }
}

pub(crate) struct Search {
    state: Feedback,
    coders: Vec<wide::Encoder>,
}
impl Search {
    pub(crate) fn new() -> Self {
        Self {
            state: Feedback::new(0).unwrap(),
            coders: (0..MODES).map(|_| wide::Encoder::new()).collect(),
        }
    }
    pub(crate) fn put(&mut self, lo: u32, hi: u32, zero: u32, symbol: u32, origin: u32) {
        let p = self.state.predictions();
        for (mode, coder) in self.coders.iter_mut().enumerate() {
            let map = Map::new(mode, p, zero);
            coder.put(
                map.cdf(lo, symbol > origin),
                map.cdf(hi, symbol >= origin),
                map.total(),
            );
        }
        self.state.update(lo, hi, p);
    }
    pub(crate) fn finish(self) -> (u8, Vec<u8>) {
        self.coders
            .into_iter()
            .enumerate()
            .map(|(i, c)| (i as u8, c.finish()))
            .min_by_key(|(_, data)| data.len())
            .unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feedback_intervals_never_collapse_at_extremes() {
        for mode in 0..MODES {
            for x in [-16384, 0, 16384] {
                let m = Map::new(mode, [x, x], T);
                assert_eq!(m.cdf(0, false), 0);
                assert_eq!(m.cdf(T, true), m.total());
                for c in [0, 1, 32768, T / 2, T - 2, T - 1] {
                    assert!(m.cdf(c + 1, false) > m.cdf(c, false));
                    assert!(m.cdf(c + 1, true) > m.cdf(c, true));
                }
            }
        }
        assert!(Feedback::new(MODES).is_none());
    }
}
