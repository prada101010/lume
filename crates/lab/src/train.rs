use lume_core::Board;
use lume_engine::{
    Evaluator, Policy, ACT_MAX, FEATURES, HIDDEN, NNUE_INPUTS, POLICY_SCALE, W1_SCALE, W2_SCALE,
};

use crate::data::{PolicySample, Sample};
use crate::rng::Rng;

/// Step sizes are scaled down from the user-facing learning rate because
/// sparse per-sample SGD touches the shared hidden/output parameters on every
/// position. Unscaled updates quickly saturate the hidden layer after a few
/// thousand samples.
const LINEAR_LR_SCALE: f64 = 0.05;
const HIDDEN_LR_GAIN: f64 = 0.005;
const OUTPUT_LR_GAIN: f64 = 0.001;
const W1_CLAMP: f64 = 0.5;
const B1_CLAMP: f64 = 2.0;
const W2_CLAMP: f64 = 32.0;
const B2_CLAMP: f64 = 64.0;

#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub epochs: usize,
    pub learning_rate: f64,
    pub temperature: f64,
    /// Blend between game outcome (0.0) and dense search score (1.0).
    pub score_weight: f64,
    /// Mini-batch size for gradient accumulation (1 = per-sample SGD).
    pub batch_size: usize,
    pub seed: u64,
}

impl Default for TrainConfig {
    fn default() -> TrainConfig {
        TrainConfig {
            epochs: 4,
            learning_rate: 1.0,
            temperature: 400.0,
            score_weight: 0.5,
            batch_size: 1,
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

struct Prepared {
    linear: Vec<(usize, f64)>,
    hidden: Vec<usize>,
    target: f64,
}

#[allow(clippy::too_many_arguments)]
fn apply_batch(
    pending: usize,
    linear: &mut [f64],
    linear_grad: &mut [f64],
    w1: &mut [f64],
    w1_grad: &mut [f64],
    b1: &mut [f64],
    b1_grad: &mut [f64],
    w2: &mut [f64],
    w2_grad: &mut [f64],
    b2: &mut f64,
    b2_grad: &mut f64,
    touched: &mut [bool],
    touched_list: &mut Vec<usize>,
) {
    let scale = 1.0 / pending as f64;
    for (value, grad) in linear.iter_mut().zip(linear_grad.iter_mut()) {
        *value = (*value - *grad * scale).clamp(-10_000.0, 10_000.0);
        *grad = 0.0;
    }
    for h in 0..HIDDEN {
        b1[h] = (b1[h] - b1_grad[h] * scale).clamp(-B1_CLAMP, B1_CLAMP);
        b1_grad[h] = 0.0;
        w2[h] = (w2[h] - w2_grad[h] * scale).clamp(-W2_CLAMP, W2_CLAMP);
        w2_grad[h] = 0.0;
    }
    *b2 = (*b2 - *b2_grad * scale).clamp(-B2_CLAMP, B2_CLAMP);
    *b2_grad = 0.0;
    for &feature in touched_list.iter() {
        let base = feature * HIDDEN;
        for h in 0..HIDDEN {
            let grad = w1_grad[base + h];
            if grad != 0.0 {
                w1[base + h] = (w1[base + h] - grad * scale).clamp(-W1_CLAMP, W1_CLAMP);
                w1_grad[base + h] = 0.0;
            }
        }
        touched[feature] = false;
    }
    touched_list.clear();
}

/// Train the linear skip and the sparse hidden layer by logistic regression on
/// side-to-move POV game outcomes (1.0 win, 0.5 draw, 0.0 loss) blended with
/// dense search-score targets when available.
pub fn train_nnue(samples: &[Sample], initial: &Evaluator, config: &TrainConfig) -> Evaluator {
    let mut linear: Vec<f64> = initial.weights().iter().map(|&w| w as f64).collect();
    let mut w1: Vec<f64> = initial
        .w1()
        .iter()
        .map(|&w| w as f64 / W1_SCALE as f64)
        .collect();
    let mut b1: Vec<f64> = initial
        .b1()
        .iter()
        .map(|&w| w as f64 / W1_SCALE as f64)
        .collect();
    let mut w2: Vec<f64> = initial
        .w2()
        .iter()
        .map(|&w| w as f64 / W2_SCALE as f64)
        .collect();
    let mut b2 = initial.b2() as f64;

    let temperature = config.temperature.max(1.0);
    let learning_rate = config.learning_rate.max(0.0);
    let score_weight = config.score_weight.clamp(0.0, 1.0);
    let batch_size = config.batch_size.max(1);
    let prepared: Vec<Prepared> = samples
        .iter()
        .map(|sample| {
            let (linear_features, hidden, target) =
                sample.stm_features_with_score_weight(score_weight);
            Prepared {
                linear: linear_features,
                hidden,
                target,
            }
        })
        .collect();

    let mut order: Vec<usize> = (0..prepared.len()).collect();
    let mut rng = Rng::new(config.seed ^ 0x5452_4149_4E32);
    let mut linear_grad = vec![0.0f64; FEATURES];
    let mut b1_grad = [0.0f64; HIDDEN];
    let mut w2_grad = [0.0f64; HIDDEN];
    let mut b2_grad = 0.0f64;
    let mut w1_grad = vec![0.0f64; NNUE_INPUTS * HIDDEN];
    let mut touched = vec![false; NNUE_INPUTS];
    let mut touched_list: Vec<usize> = Vec::new();
    let mut pending = 0usize;

    for _ in 0..config.epochs {
        rng.shuffle(&mut order);
        for &sample_index in &order {
            let sample = &prepared[sample_index];
            let mut linear_score = 0.0;
            for &(index, sign) in &sample.linear {
                linear_score += sign * linear[index];
            }
            let mut acc = [0.0f64; HIDDEN];
            for h in 0..HIDDEN {
                acc[h] = b1[h];
            }
            for &feature in &sample.hidden {
                let base = feature * HIDDEN;
                for h in 0..HIDDEN {
                    acc[h] += w1[base + h];
                }
            }
            let mut act = [0.0f64; HIDDEN];
            let mut hidden_score = 0.0;
            for h in 0..HIDDEN {
                let a = acc[h].clamp(0.0, 1.0);
                act[h] = a;
                hidden_score += a * w2[h];
            }
            let out = linear_score + b2 + hidden_score;
            let prob = sigmoid(out / temperature);
            let g = learning_rate * (prob - sample.target);
            let linear_gain = g * LINEAR_LR_SCALE;

            for &(index, sign) in &sample.linear {
                linear_grad[index] += linear_gain * sign;
            }

            let hidden_gain = g * HIDDEN_LR_GAIN;
            let mut d_acc = [0.0f64; HIDDEN];
            for h in 0..HIDDEN {
                // ReLU derivative, clipped to the quantized activation range.
                d_acc[h] = if acc[h] > 0.0 && acc[h] < 1.0 {
                    hidden_gain * w2[h]
                } else {
                    0.0
                };
                b1_grad[h] += d_acc[h];
            }
            for &feature in &sample.hidden {
                if !touched[feature] {
                    touched[feature] = true;
                    touched_list.push(feature);
                }
                let base = feature * HIDDEN;
                for h in 0..HIDDEN {
                    if d_acc[h] != 0.0 {
                        w1_grad[base + h] += d_acc[h];
                    }
                }
            }
            for h in 0..HIDDEN {
                w2_grad[h] += g * OUTPUT_LR_GAIN * act[h];
            }
            b2_grad += g * OUTPUT_LR_GAIN;
            pending += 1;
            if pending >= batch_size {
                apply_batch(
                    pending,
                    &mut linear,
                    &mut linear_grad,
                    &mut w1,
                    &mut w1_grad,
                    &mut b1,
                    &mut b1_grad,
                    &mut w2,
                    &mut w2_grad,
                    &mut b2,
                    &mut b2_grad,
                    &mut touched,
                    &mut touched_list,
                );
                pending = 0;
            }
        }
        if pending > 0 {
            apply_batch(
                pending,
                &mut linear,
                &mut linear_grad,
                &mut w1,
                &mut w1_grad,
                &mut b1,
                &mut b1_grad,
                &mut w2,
                &mut w2_grad,
                &mut b2,
                &mut b2_grad,
                &mut touched,
                &mut touched_list,
            );
            pending = 0;
        }
    }

    let mut linear_q = [0i32; FEATURES];
    for (slot, value) in linear_q.iter_mut().zip(linear.iter()) {
        *slot = value.round().clamp(-100_000.0, 100_000.0) as i32;
    }
    let mut w1_q = Vec::with_capacity(NNUE_INPUTS * HIDDEN);
    for value in &w1 {
        w1_q.push(
            (value * W1_SCALE as f64)
                .round()
                .clamp(i16::MIN as f64, i16::MAX as f64) as i16,
        );
    }
    let b1_q: Vec<i32> = b1
        .iter()
        .map(|value| (value * W1_SCALE as f64).round() as i32)
        .collect();
    let mut w2_q = Vec::with_capacity(HIDDEN);
    for value in &w2 {
        w2_q.push(
            (value * W2_SCALE as f64)
                .round()
                .clamp(i16::MIN as f64, i16::MAX as f64) as i16,
        );
    }
    let b2_q = b2.round() as i32;
    // Sanity: the quantization range must map onto the inference activation clamp.
    debug_assert_eq!(ACT_MAX, 128);
    Evaluator::from_parts(&linear_q, w1_q, b1_q, w2_q, b2_q)
        .expect("weight dimensions match evaluator")
}

struct PreparedPolicy {
    moves: Vec<[usize; 4]>,
    target: usize,
}

/// Distill teacher best moves into the linear move-ordering policy with
/// softmax cross-entropy over each position's legal moves.
pub fn train_policy(samples: &[PolicySample], initial: &Policy, config: &TrainConfig) -> Policy {
    let mut weights: Vec<f64> = initial
        .weights()
        .iter()
        .map(|&w| w as f64 / POLICY_SCALE as f64)
        .collect();
    let learning_rate = config.learning_rate.max(0.0) * LINEAR_LR_SCALE;
    let mut prepared: Vec<PreparedPolicy> = Vec::new();
    for sample in samples {
        let Ok(board) = Board::from_fen(&sample.fen) else {
            continue;
        };
        let legal = board.legal_moves();
        let Some(target) = legal.iter().position(|&mv| mv == sample.mv) else {
            continue;
        };
        let moves = legal
            .iter()
            .map(|&mv| Policy::feature_indices(&board, mv))
            .collect();
        prepared.push(PreparedPolicy { moves, target });
    }

    let mut order: Vec<usize> = (0..prepared.len()).collect();
    let mut rng = Rng::new(config.seed ^ 0x504F_4C49_4359);
    for _ in 0..config.epochs {
        rng.shuffle(&mut order);
        for &sample_index in &order {
            let sample = &prepared[sample_index];
            let mut scores = Vec::with_capacity(sample.moves.len());
            for features in &sample.moves {
                let mut score = 0.0;
                for &index in features {
                    score += weights[index];
                }
                scores.push(score);
            }
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut sum = 0.0;
            for score in &scores {
                sum += (*score - max).exp();
            }
            for (i, &features) in sample.moves.iter().enumerate() {
                let prob = (scores[i] - max).exp() / sum;
                let target = if i == sample.target { 1.0 } else { 0.0 };
                let step = learning_rate * (prob - target);
                if step.abs() < 1e-12 {
                    continue;
                }
                for &index in &features {
                    weights[index] = (weights[index] - step).clamp(-256.0, 256.0);
                }
            }
        }
    }

    let quantized: Vec<i32> = weights
        .iter()
        .map(|w| {
            (w * POLICY_SCALE as f64)
                .round()
                .clamp(-500_000.0, 500_000.0) as i32
        })
        .collect();
    Policy::from_weights(&quantized).expect("policy weight count matches")
}

#[cfg(test)]
mod tests {
    use super::*;
    use lume_core::{Board, PieceKind};
    use lume_engine::Evaluator;

    #[test]
    fn trainer_raises_queen_weight_from_synthetic_outcomes() {
        let up_queen = Board::from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1").unwrap();
        let down_queen = Board::from_fen("3qk3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        let samples = vec![
            Sample::from_board(&up_queen, crate::data::RESULT_WHITE_WIN),
            Sample::from_board(&down_queen, crate::data::RESULT_BLACK_WIN),
        ];
        let zero = Evaluator::from_weights(&vec![0; FEATURES]).unwrap();
        let config = TrainConfig {
            epochs: 60,
            learning_rate: 2.0,
            temperature: 400.0,
            score_weight: 0.5,
            batch_size: 1,
            seed: 7,
        };
        let trained = train_nnue(&samples, &zero, &config);
        let queen_d1 = PieceKind::Queen as usize * 64 + 3;
        assert!(
            trained.weights()[queen_d1] > 0,
            "queen weight {}",
            trained.weights()[queen_d1]
        );
        assert!(trained.evaluate(&up_queen) > 0);
    }

    #[test]
    fn trainer_updates_hidden_weights() {
        let up_queen = Board::from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1").unwrap();
        let samples = vec![Sample::from_board(
            &up_queen,
            crate::data::RESULT_WHITE_WIN,
        )];
        let start = Evaluator::handcrafted();
        let config = TrainConfig {
            epochs: 80,
            learning_rate: 2.0,
            temperature: 400.0,
            score_weight: 0.5,
            batch_size: 1,
            seed: 3,
        };
        let trained = train_nnue(&samples, &start, &config);
        assert_ne!(trained.w1(), start.w1());
    }

    #[test]
    fn batch_trainer_updates_weights() {
        let up_queen = Board::from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1").unwrap();
        let samples = vec![
            Sample::from_board(&up_queen, crate::data::RESULT_WHITE_WIN),
            Sample::from_board(&up_queen, crate::data::RESULT_WHITE_WIN),
        ];
        let start = Evaluator::handcrafted();
        let config = TrainConfig {
            epochs: 20,
            learning_rate: 2.0,
            temperature: 400.0,
            score_weight: 0.5,
            batch_size: 2,
            seed: 11,
        };
        let trained = train_nnue(&samples, &start, &config);
        assert_ne!(trained.w1(), start.w1());
        assert_ne!(trained.weights(), start.weights());
    }

    #[test]
    fn policy_trainer_learns_teacher_move() {
        let board = Board::startpos();
        let teacher = board.parse_uci_move("e2e4").unwrap();
        let other = board.parse_uci_move("a2a3").unwrap();
        let samples = vec![PolicySample {
            fen: board.to_fen(),
            mv: teacher,
        }];
        let config = TrainConfig {
            epochs: 40,
            learning_rate: 2.0,
            temperature: 400.0,
            score_weight: 0.5,
            batch_size: 1,
            seed: 5,
        };
        let trained = train_policy(&samples, &Policy::zero(), &config);
        assert!(trained.score(&board, teacher) > trained.score(&board, other));
        assert!(trained.weights().iter().any(|&w| w != 0));
    }
}
