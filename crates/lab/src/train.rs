use lume_engine::Evaluator;

use crate::data::{feature_index, feature_sign, Sample, RESULT_BLACK_WIN, RESULT_DRAW, RESULT_WHITE_WIN};
use crate::rng::Rng;

#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub epochs: usize,
    pub learning_rate: f64,
    pub temperature: f64,
    pub seed: u64,
}

impl Default for TrainConfig {
    fn default() -> TrainConfig {
        TrainConfig {
            epochs: 4,
            learning_rate: 1.0,
            temperature: 400.0,
            seed: 1,
        }
    }
}

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Train the linear evaluator by logistic regression on game outcomes (white POV).
/// Target: 1.0 white win, 0.5 draw, 0.0 black win.
pub fn train_linear(samples: &[Sample], initial: &Evaluator, config: &TrainConfig) -> Evaluator {
    let mut weights: Vec<f64> = initial.weights().iter().map(|&w| w as f64).collect();
    let temperature = config.temperature.max(1.0);
    let learning_rate = config.learning_rate.max(0.0);
    let mut order: Vec<usize> = (0..samples.len()).collect();
    let mut rng = Rng::new(config.seed ^ 0x5452_4149_4E31);

    for _ in 0..config.epochs {
        rng.shuffle(&mut order);
        for &sample_index in &order {
            let sample = &samples[sample_index];
            let target = match sample.result {
                RESULT_BLACK_WIN => 0.0,
                RESULT_DRAW => 0.5,
                RESULT_WHITE_WIN => 1.0,
                _ => continue,
            };
            let count = (sample.count as usize).min(sample.features.len());
            let mut score = 0.0;
            for &feature in &sample.features[..count] {
                score += feature_sign(feature) * weights[feature_index(feature)];
            }
            let gradient = learning_rate * (sigmoid(score / temperature) - target);
            for &feature in &sample.features[..count] {
                let index = feature_index(feature);
                let updated = weights[index] - gradient * feature_sign(feature);
                weights[index] = updated.clamp(-10_000.0, 10_000.0);
            }
        }
    }

    let quantized: Vec<i32> = weights.iter().map(|w| w.round() as i32).collect();
    Evaluator::from_weights(&quantized).expect("weight count matches evaluator")
}

#[cfg(test)]
mod tests {
    use super::*;
    use lume_core::{Board, PieceKind};
    use lume_engine::{Evaluator, FEATURES};

    #[test]
    fn trainer_raises_queen_weight_from_synthetic_outcomes() {
        let up_queen = Board::from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1").unwrap();
        let down_queen = Board::from_fen("3qk3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        let samples = vec![
            Sample::from_board(&up_queen, RESULT_WHITE_WIN),
            Sample::from_board(&down_queen, RESULT_BLACK_WIN),
        ];
        let zero = Evaluator::from_weights(&vec![0; FEATURES]).unwrap();
        let config = TrainConfig {
            epochs: 60,
            learning_rate: 2.0,
            temperature: 400.0,
            seed: 7,
        };
        let trained = train_linear(&samples, &zero, &config);
        let queen_d1 = PieceKind::Queen as usize * 64 + 3;
        assert!(
            trained.weights()[queen_d1] > 0,
            "queen weight {}",
            trained.weights()[queen_d1]
        );
        assert!(trained.evaluate(&up_queen) > 0);
    }
}
