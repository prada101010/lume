use lume_engine::{Position, SearchLimits, Searcher, MATE, MATE_BOUND};

#[test]
fn search_finds_mate_in_one() {
    let pos = Position::from_fen("6k1/5ppp/8/8/8/8/8/R6K w - - 0 1").unwrap();
    let mut searcher = Searcher::new();
    let result = searcher.search_local(&pos, &SearchLimits::from_depth(2), |_| {});
    assert_eq!(result.best_move.to_uci(), "a1a8");
    assert!(result.score >= MATE_BOUND, "score {}", result.score);
    assert_eq!(result.score, MATE - 1);
}

#[test]
fn search_captures_free_queen() {
    // Black queen on d5 is undefended; white knight on f4 can take it.
    let pos = Position::from_fen("4k3/8/8/3q4/5N2/8/8/4K3 w - - 0 1").unwrap();
    let mut searcher = Searcher::new();
    let result = searcher.search_local(&pos, &SearchLimits::from_depth(3), |_| {});
    assert_eq!(result.best_move.to_uci(), "f4d5");
}

#[test]
fn search_returns_bestmove_under_node_limit() {
    let pos = Position::startpos();
    let mut searcher = Searcher::new();
    let result = searcher.search_local(&pos, &SearchLimits::from_nodes(50_000), |_| {});
    let legal = pos.board.legal_moves();
    assert!(legal.contains(&result.best_move));
    assert!(result.nodes > 0);
}
