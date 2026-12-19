//! Decoder-synchronized estimates of local signed residual bias.

#[derive(Clone, Copy)]
pub(crate) struct Mode {
    rate: u8,
    variant: usize,
}

impl Mode {
    pub(crate) fn from_id(id: u8) -> Option<Self> {
        let (rate, variant) = *[(6, 0), (6, 2), (4, 3)].get(usize::from(id))?;
        Some(Self { rate, variant })
    }
}

pub(crate) struct Bias {
    mode: Mode,
    tables: [Vec<i64>; 3],
    samples: [i64; 3],
    errors: [i64; 2],
    mix: [i64; 3],
    scale: i64,
    slow_scale: i64,
}

impl Bias {
    pub(crate) fn new(mode: Mode) -> Self {
        Self {
            mode,
            tables: std::array::from_fn(|_| vec![0; 4096]),
            samples: [0; 3],
            errors: [0; 2],
            mix: [16 << 8; 3],
            scale: 16 << 8,
            slow_scale: 16 << 8,
        }
    }

    pub(crate) fn step(&mut self, forecast: i16, value: i16, decoding: bool) -> i16 {
        let amplitude = ((self.scale + 128) >> 8).max(1);
        let level = i64::from(amplitude.ilog2());
        let p = i64::from(forecast);
        let [x1, x2, x3] = self.samples;
        let [e1, e2] = self.errors;
        let bin = |value: i64| (2 * value).div_euclid(amplitude).clamp(-7, 7) + 7;
        let indices = [
            (16 * level + bin(2 * x1 - x2 - p)) * 31 + bin(x1 - 2 * x2 + x3),
            (16 * level + bin(e1)) * 31 + bin(e2),
            (32 * level + 2 * bin(p - x1) + i64::from(self.scale > self.slow_scale)) * 31 + bin(p),
        ]
        .map(|index| index as usize & 4095);
        let estimates: [i64; 3] =
            std::array::from_fn(|i| (self.tables[i][indices[i]] * amplitude + 2048) >> 12);
        let delta = if self.mode.variant == estimates.len() {
            let denominator = self.mix.iter().sum::<i64>() + 768;
            let numerator: i64 = estimates
                .into_iter()
                .zip(self.mix)
                .map(|(estimate, error)| estimate * (denominator - error))
                .sum();
            numerator.div_euclid(2 * denominator + 768)
        } else {
            estimates[self.mode.variant]
        } as i16;
        let error = if decoding {
            value.wrapping_add(delta)
        } else {
            value
        };
        let scaled = (4096 * i64::from(error))
            .div_euclid(amplitude)
            .clamp(-3 * 4096, 3 * 4096);
        for i in 0..3 {
            let entry = &mut self.tables[i][indices[i]];
            *entry += (scaled - *entry) >> self.mode.rate;
            let drift = (i64::from(error) - estimates[i]).abs() << 8;
            self.mix[i] += (drift - self.mix[i]) >> 8;
        }
        self.samples = [i64::from(forecast.wrapping_add(error)), x1, x2];
        self.errors = [i64::from(error), e1];
        let absolute = i64::from(error).abs() << 8;
        self.scale += (absolute - self.scale) >> 3;
        self.slow_scale += (absolute - self.slow_scale) >> 8;
        if decoding {
            error
        } else {
            error.wrapping_sub(delta)
        }
    }
}
