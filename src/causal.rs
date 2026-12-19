//! Oscillation-resistant causal Golomb scale estimates for integer residuals.

pub(crate) const MODES: usize = 10;
pub(crate) const MAX_CODE: u64 = (1 << 36) - 1;
const ESCAPE: u64 = 8;
const RESOLUTION: u32 = 8;

pub(crate) struct Plan {
    pub(crate) mode: u8,
    pub(crate) initial: u8,
    pub(crate) size: usize,
}

impl Plan {
    pub(crate) fn select(
        values: &[u64],
        channels: usize,
        header: usize,
        mut limit: usize,
    ) -> Option<Self> {
        let start = values.len().min(64 * channels);
        let initial = (values[..start].iter().sum::<u64>() / start as u64)
            .checked_ilog2()
            .unwrap_or(0) as u8;
        let mut best = None;
        for mode in 0..MODES {
            let mut model = Model::new(mode, initial);
            let mut bits = 0;
            for &value in values {
                bits += code(value, model.divisor()).bit_len();
                model.observe(value);
            }
            let size = header + bits.div_ceil(8) as usize;
            if size < limit {
                limit = size;
                best = Some(Self {
                    mode: mode as u8,
                    initial,
                    size,
                });
            }
        }
        best
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Model {
    average: u64,
    shift: u32,
    rice: bool,
}

impl Model {
    pub(crate) fn new(mode: usize, initial: u8) -> Self {
        Self {
            average: 1 << (u32::from(initial) + RESOLUTION),
            shift: [4, 5, 6, 4, 5, 6, 2, 3, 2, 3][mode],
            rice: (3..6).contains(&mode) || mode >= 8,
        }
    }

    pub(crate) fn divisor(self) -> u64 {
        let estimate = ((self.average * 177) >> (RESOLUTION + 8)).max(1);
        if self.rice {
            let exponent = (estimate + estimate / 2).ilog2().min(36);
            1 << exponent
        } else {
            estimate
        }
    }

    pub(crate) fn observe(&mut self, value: u64) {
        let scaled = (value << RESOLUTION).min(self.average * 4 + (8 << RESOLUTION));
        self.average = self.average - (self.average >> self.shift) + (scaled >> self.shift);
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Code {
    pub(crate) quotient: u64,
    pub(crate) value: u64,
    pub(crate) bits: u32,
}

pub(crate) fn code(value: u64, divisor: u64) -> Code {
    let quotient = value / divisor;
    if quotient < ESCAPE {
        let base = divisor.ilog2();
        let cutoff = (2 << base) - divisor;
        let remainder = value - quotient * divisor;
        let (raw, bits) = if remainder < cutoff {
            (remainder, base)
        } else {
            let extended = remainder + cutoff;
            ((extended >> 1) | ((extended & 1) << base), base + 1)
        };
        Code {
            quotient,
            value: raw,
            bits,
        }
    } else {
        let scale = divisor.ilog2();
        let tail = value - ESCAPE * divisor + (1 << scale);
        let top = tail.ilog2();
        Code {
            quotient: ESCAPE + u64::from(top - scale),
            value: tail - (1 << top),
            bits: top,
        }
    }
}

impl Code {
    pub(crate) fn bit_len(self) -> u64 {
        self.quotient + u64::from(self.bits) + 1
    }
}
