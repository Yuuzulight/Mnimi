//! Estimate linear predictors at encode time and evaluate them using fixed-point integers.

pub(crate) const MAX_ORDER: usize = 16;
const SHIFT: u32 = 12;
const SCALE: i64 = 1 << SHIFT;
const MAX_GAIN: u64 = 8 * SCALE as u64;
const ORDERS: [usize; 6] = [2, 4, 6, 8, 12, MAX_ORDER];

pub(crate) type Coefficients = [i16; MAX_ORDER];

pub(crate) fn valid(coefficients: &[i16]) -> bool {
    coefficients
        .iter()
        .map(|&value| i64::from(value).unsigned_abs())
        .sum::<u64>()
        <= MAX_GAIN
}

pub(crate) fn predict(samples: &[i64], index: usize, channels: usize, coefficients: &[i16]) -> i64 {
    let sum: i64 = coefficients
        .iter()
        .enumerate()
        .map(|(lag, &value)| i64::from(value) * samples[index - (lag + 1) * channels])
        .sum();
    sum >> SHIFT
}

/// Fit one model per candidate order, pooling autocorrelation across channels.
/// Only the encoder uses floating point. It scores the quantized predictor's true residuals.
pub(crate) fn models(
    samples: &[i64],
    channels: usize,
) -> impl Iterator<Item = (usize, Coefficients)> + use<> {
    let mut correlation = [0.0; MAX_ORDER + 1];
    for (lag, value) in correlation.iter_mut().enumerate() {
        let previous = lag * channels;
        *value = samples
            .iter()
            .skip(previous)
            .zip(samples)
            .map(|(&sample, &past)| sample as f64 * past as f64)
            .sum();
    }
    let mut coefficients = [0.0; MAX_ORDER];
    let mut models = [None; MAX_ORDER + 1];
    // A small diagonal load handles nearly singular correlations.
    let mut error = correlation[0] * (1.0 + 1.0e-9);
    if error > 0.0 {
        for order in 1..=MAX_ORDER {
            let unexplained = correlation[order]
                - (0..order - 1)
                    .map(|i| coefficients[i] * correlation[order - 1 - i])
                    .sum::<f64>();
            let reflection = unexplained / error;
            if !reflection.is_finite() || reflection.abs() >= 1.0 {
                break;
            }
            let previous = coefficients;
            for i in 0..order - 1 {
                coefficients[i] = previous[i] - reflection * previous[order - 2 - i];
            }
            coefficients[order - 1] = reflection;
            error *= 1.0 - reflection * reflection;

            if ORDERS.contains(&order) {
                let mut quantized = [0; MAX_ORDER];
                let mut carry = 0.0;
                if coefficients[..order]
                    .iter()
                    .zip(&mut quantized)
                    .all(|(&coefficient, out)| {
                        let ideal = coefficient * SCALE as f64 + carry;
                        let rounded = ideal.round();
                        if !(f64::from(i16::MIN)..=f64::from(i16::MAX)).contains(&rounded) {
                            return false;
                        }
                        *out = rounded as i16;
                        carry = ideal - rounded;
                        true
                    })
                    && valid(&quantized[..order])
                {
                    models[order] = Some((order, quantized));
                }
            }
        }
    }
    models.into_iter().flatten()
}
