//! Causal normalized adaptive correction for a switched forecast.

const ORDER: usize = 12;
const FEATURES: usize = ORDER + 5;
const UNIT: i64 = 1 << 15;

pub(crate) struct Cascade {
    weights: [i64; FEATURES],
    errors: [i16; ORDER],
    position: usize,
    scale: i64,
}

pub(crate) struct Estimate {
    features: [i64; FEATURES],
    scale: i64,
    pub(crate) correction: i16,
}

impl Cascade {
    pub(crate) fn new() -> Self {
        Self {
            weights: [0; FEATURES],
            errors: [0; ORDER],
            position: 0,
            scale: 16 << 8,
        }
    }

    pub(crate) fn estimate(&self, past: &[i16], forecast: i16) -> Estimate {
        let sample = |lag| {
            past.len()
                .checked_sub(lag)
                .map_or(0, |at| i64::from(past[at]))
        };
        let (p1, p2, p3) = (sample(1), sample(2), sample(3));
        let forecast = i64::from(forecast);
        let scale = ((self.scale + 128) >> 8).max(1);
        let limit = 4 * scale;
        let mut features = [0; FEATURES];
        for (lag, value) in features[..ORDER].iter_mut().enumerate() {
            *value = i64::from(self.errors[(self.position + lag) % ORDER]);
        }
        features[ORDER..].copy_from_slice(&[
            2 * p1 - p2 - forecast,
            p1 - 2 * p2 + p3,
            forecast - p1,
            p1,
            scale,
        ]);
        let mut dot = 0;
        for (value, weight) in features.iter_mut().zip(self.weights) {
            *value = (*value).clamp(-limit, limit);
            dot += *value * weight;
        }
        let correction = ((dot + UNIT / 2) >> 15)
            .clamp(-limit, limit)
            .clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16;
        Estimate {
            features,
            scale,
            correction,
        }
    }

    pub(crate) fn update(&mut self, base_error: i16, estimate: Estimate) {
        let limit = 4 * estimate.scale;
        let error = (i64::from(base_error) - i64::from(estimate.correction)).clamp(-limit, limit);
        let energy = FEATURES as i64 * estimate.scale * estimate.scale
            + estimate
                .features
                .iter()
                .map(|value| value * value)
                .sum::<i64>();
        for (weight, feature) in self.weights.iter_mut().zip(estimate.features) {
            let product = error * feature * (UNIT >> 4);
            let magnitude = (product.abs() + energy / 2) / energy;
            *weight = (*weight + product.signum() * magnitude).clamp(-UNIT, UNIT);
        }
        self.position = (self.position + ORDER - 1) % ORDER;
        self.errors[self.position] = base_error;
        self.scale += ((i64::from(base_error).abs() << 8) - self.scale) >> 4;
    }
}
