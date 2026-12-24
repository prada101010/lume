use lume_core::{Board, Color};
use lume_engine::{Evaluator, SearchLimits, Searcher, FEATURES};

#[test]
fn handcrafted_evaluator_prefers_extra_queen() {
    let evaluator = Evaluator::handcrafted();
    let up_queen = Board::from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1").unwrap();
    let down_queen = Board::from_fen("3qk3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
    assert!(evaluator.evaluate(&up_queen) > 500);
    assert!(evaluator.evaluate(&down_queen) < -500);
    let mut black_turn = up_queen.clone();
    black_turn.turn = Color::Black;
    assert_eq!(
        evaluator.evaluate(&black_turn),
        -evaluator.evaluate(&up_queen)
    );
}

#[test]
fn evaluator_save_load_roundtrip() {
    let mut weights = vec![0i32; FEATURES];
    for (i, weight) in weights.iter_mut().enumerate() {
        *weight = (i as i32) * 3 - 500;
    }
    let evaluator = Evaluator::from_weights(&weights).unwrap();
    let path = std::env::temp_dir().join(format!("lume-weights-{}.bin", std::process::id()));
    evaluator.save(&path).unwrap();
    let loaded = Evaluator::load(&path).unwrap();
    assert_eq!(evaluator, loaded);
    let _ = std::fs::remove_file(&path);
    assert!(Evaluator::from_weights(&vec![0; 10]).is_err());
}

#[test]
fn searcher_uses_loaded_evaluator() {
    let pos = lume_engine::Position::from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1").unwrap();
    let mut searcher = Searcher::new();
    searcher.set_evaluator(Evaluator::from_weights(&vec![0; FEATURES]).unwrap());
    searcher.clear();
    let result = searcher.search_local(&pos, &SearchLimits::from_depth(1), |_| {});
    assert_eq!(result.score, 0);
}
