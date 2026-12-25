use std::cmp::Reverse;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use lume_core::{Board, Color, Move, PieceKind};

use crate::eval::{Evaluator, PIECE_VALUE};
use crate::policy::Policy;
use crate::position::Position;

pub const MATE: i32 = 30_000;
const INF: i32 = 32_000;
pub const MATE_BOUND: i32 = 29_000;
const MAX_PLY: usize = 128;
const TT_SIZE: usize = 1 << 20;
const TT_MASK: usize = TT_SIZE - 1;
const TT_EXACT: u8 = 1;
const TT_LOWER: u8 = 2;
const TT_UPPER: u8 = 3;
const MAX_EXTENSIONS: u8 = 4;
const SEE_KING_VALUE: i32 = 20_000;

const KNIGHT_OFFSETS: [(i32, i32); 8] = [
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
];
const KING_OFFSETS: [(i32, i32); 8] = [
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
];
const BISHOP_DIRS: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
const ROOK_DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
fn now_ms() -> u64 {
    use std::sync::OnceLock;
    use std::time::Instant;
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

// Browser WASM has no std clock; depth/node-limited searches still work.
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
fn now_ms() -> u64 {
    0
}

#[derive(Clone, Copy, Default)]
struct TTEntry {
    key: u64,
    score: i32,
    mv: u16,
    depth: i16,
    flag: u8,
    age: u8,
}

#[derive(Clone, Debug, Default)]
pub struct SearchLimits {
    pub depth: Option<u8>,
    pub nodes: Option<u64>,
    pub movetime: Option<u64>,
    pub wtime: Option<u64>,
    pub btime: Option<u64>,
    pub winc: Option<u64>,
    pub binc: Option<u64>,
    pub movestogo: Option<u32>,
    pub infinite: bool,
}

impl SearchLimits {
    pub fn from_depth(depth: u8) -> SearchLimits {
        SearchLimits {
            depth: Some(depth),
            ..Default::default()
        }
    }

    pub fn from_movetime(ms: u64) -> SearchLimits {
        SearchLimits {
            movetime: Some(ms),
            ..Default::default()
        }
    }

    pub fn from_nodes(nodes: u64) -> SearchLimits {
        SearchLimits {
            nodes: Some(nodes),
            ..Default::default()
        }
    }

    fn time_budget_ms(&self, side: Color) -> Option<u64> {
        if let Some(ms) = self.movetime {
            let safety = (ms / 20).min(50);
            return Some(ms.saturating_sub(safety).max(1));
        }
        if self.infinite {
            return None;
        }
        let clock = match side {
            Color::White => self.wtime,
            Color::Black => self.btime,
        }?;
        let inc = match side {
            Color::White => self.winc,
            Color::Black => self.binc,
        }
        .unwrap_or(0);
        let mtg = self.movestogo.unwrap_or(30).max(1) as u64;
        let usable = clock.saturating_sub((clock / 20).min(50));
        if usable == 0 {
            return Some(1);
        }
        let budget = usable / mtg + inc * 3 / 4;
        Some(budget.clamp(1, usable))
    }

    fn max_depth(&self) -> i32 {
        match self.depth {
            Some(d) => i32::from(d.clamp(1, 64)),
            None => 64,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SearchInfo {
    pub depth: i32,
    pub score: i32,
    pub nodes: u64,
    pub time_ms: u64,
    pub pv: Vec<Move>,
}

#[derive(Clone, Debug)]
pub struct SearchResult {
    pub best_move: Move,
    pub ponder: Option<Move>,
    pub score: i32,
    pub depth: i32,
    pub nodes: u64,
    pub time_ms: u64,
    pub pv: Vec<Move>,
    /// True if an iteration was aborted by time, node limit, or stop.
    pub aborted: bool,
}

pub struct Searcher {
    tt: Vec<TTEntry>,
    nodes: u64,
    stop: Arc<AtomicBool>,
    deadline_ms: Option<u64>,
    max_nodes: Option<u64>,
    stopped: bool,
    killers: [[Move; 2]; MAX_PLY + 1],
    countermoves: [[Move; 64]; 2],
    history_heuristic: [[[i32; 64]; 64]; 2],
    keys: Vec<u64>,
    age: u8,
    evaluator: Evaluator,
    policy: Policy,
}

impl Default for Searcher {
    fn default() -> Searcher {
        Searcher::new()
    }
}

impl Searcher {
    pub fn new() -> Searcher {
        Searcher {
            tt: vec![TTEntry::default(); TT_SIZE],
            nodes: 0,
            stop: Arc::new(AtomicBool::new(false)),
            deadline_ms: None,
            max_nodes: None,
            stopped: false,
            killers: [[Move::NONE; 2]; MAX_PLY + 1],
            countermoves: [[Move::NONE; 64]; 2],
            history_heuristic: [[[0; 64]; 64]; 2],
            keys: Vec::new(),
            age: 0,
            evaluator: Evaluator::handcrafted(),
            policy: Policy::zero(),
        }
    }

    /// Replace the evaluation weights. TT scores depend on the evaluator, so call
    /// `clear()` before searching if this searcher has already been used.
    pub fn set_evaluator(&mut self, evaluator: Evaluator) {
        self.evaluator = evaluator;
    }

    pub fn evaluator(&self) -> &Evaluator {
        &self.evaluator
    }

    /// Replace the learned move-ordering policy.
    pub fn set_policy(&mut self, policy: Policy) {
        self.policy = policy;
    }

    pub fn policy(&self) -> &Policy {
        &self.policy
    }

    /// Clear the transposition table and heuristic history (`ucinewgame`).
    pub fn clear(&mut self) {
        self.tt.fill(TTEntry::default());
        self.killers = [[Move::NONE; 2]; MAX_PLY + 1];
        self.countermoves = [[Move::NONE; 64]; 2];
        self.history_heuristic = [[[0; 64]; 64]; 2];
        self.age = 0;
    }

    /// Search with a fresh internal stop flag; used by the match runner and tests.
    pub fn search_local<F: FnMut(&SearchInfo)>(
        &mut self,
        pos: &Position,
        limits: &SearchLimits,
        on_info: F,
    ) -> SearchResult {
        let stop = Arc::new(AtomicBool::new(false));
        self.search(pos, limits, stop, on_info)
    }

    /// Find the best move. `stop` may be set from another thread for UCI `stop`.
    pub fn search<F: FnMut(&SearchInfo)>(
        &mut self,
        pos: &Position,
        limits: &SearchLimits,
        stop: Arc<AtomicBool>,
        mut on_info: F,
    ) -> SearchResult {
        let start = now_ms();
        self.nodes = 0;
        self.stopped = false;
        self.stop = stop;
        self.max_nodes = limits.nodes;
        self.deadline_ms = limits
            .time_budget_ms(pos.board.turn)
            .map(|ms| start.saturating_add(ms));
        self.killers = [[Move::NONE; 2]; MAX_PLY + 1];
        self.history_heuristic = [[[0; 64]; 64]; 2];
        self.age = self.age.wrapping_add(1);
        if self.age == 0 {
            self.age = 1;
        }
        self.keys.clear();
        self.keys.extend_from_slice(&pos.history);
        if self.keys.last().copied() != Some(pos.board.hash()) {
            self.keys.push(pos.board.hash());
        }

        let mut board = pos.board.clone();
        let root_moves = board.legal_moves_mut();
        if root_moves.is_empty() {
            let score = if board.in_check(board.turn) { -MATE } else { 0 };
            return SearchResult {
                best_move: Move::NONE,
                ponder: None,
                score,
                depth: 0,
                nodes: 0,
                time_ms: now_ms().saturating_sub(start),
                pv: Vec::new(),
                aborted: false,
            };
        }

        let mut best_move = root_moves[0];
        let mut best_score: i32 = 0;
        let mut best_depth = 0;
        let mut best_pv = vec![best_move];
        let mut aborted = false;
        let mut prev_best = Move::NONE;
        let max_depth = limits.max_depth();

        'iterative: for depth in 1..=max_depth {
            if depth > 1 && self.stop_before_iteration() {
                aborted = true;
                break;
            }
            let mut delta = 50i32;
            let (score, mv) = loop {
                let (alpha, beta) = if depth == 1 || delta >= 1000 {
                    (-INF, INF)
                } else {
                    (
                        best_score.saturating_sub(delta),
                        best_score.saturating_add(delta),
                    )
                };
                let Some((score, mv)) =
                    self.search_root(&mut board, depth, prev_best, alpha, beta)
                else {
                    aborted = true;
                    break 'iterative;
                };
                if mv == Move::NONE {
                    aborted = true;
                    break 'iterative;
                }
                if alpha > -INF && score <= alpha {
                    delta = delta.saturating_mul(2);
                    continue;
                }
                if beta < INF && score >= beta {
                    delta = delta.saturating_mul(2);
                    continue;
                }
                break (score, mv);
            };
            best_score = score;
            best_move = mv;
            best_depth = depth;
            prev_best = mv;
            let pv = self.extract_pv(&board, mv);
            best_pv = pv.clone();
            let info = SearchInfo {
                depth,
                score,
                nodes: self.nodes,
                time_ms: now_ms().saturating_sub(start),
                pv,
            };
            on_info(&info);
            if score.abs() >= MATE_BOUND {
                break;
            }
        }

        SearchResult {
            best_move,
            ponder: best_pv.get(1).copied(),
            score: best_score,
            depth: best_depth,
            nodes: self.nodes,
            time_ms: now_ms().saturating_sub(start),
            pv: best_pv,
            aborted,
        }
    }

    fn stop_before_iteration(&mut self) -> bool {
        if self.stop.load(Ordering::Relaxed) {
            self.stopped = true;
            return true;
        }
        if let Some(max) = self.max_nodes {
            if self.nodes >= max {
                self.stopped = true;
                return true;
            }
        }
        if let Some(dl) = self.deadline_ms {
            if now_ms() >= dl {
                self.stopped = true;
                return true;
            }
        }
        false
    }

    #[inline]
    fn check_stop(&mut self) -> bool {
        if self.stopped {
            return true;
        }
        if let Some(max) = self.max_nodes {
            if self.nodes >= max {
                self.stopped = true;
                return true;
            }
        }
        if self.nodes == 1 || self.nodes & 1023 == 0 {
            if self.stop.load(Ordering::Relaxed) {
                self.stopped = true;
                return true;
            }
            if let Some(dl) = self.deadline_ms {
                if now_ms() >= dl {
                    self.stopped = true;
                    return true;
                }
            }
        }
        false
    }

    fn is_repetition(&self, board: &Board) -> bool {
        let n = self.keys.len();
        if n < 2 {
            return false;
        }
        let key = board.hash();
        let lookback = (board.halfmove as usize).min(n - 1);
        for i in 1..=lookback {
            if self.keys[n - 1 - i] == key {
                return true;
            }
        }
        false
    }

    fn tt_get(&self, key: u64) -> Option<TTEntry> {
        let entry = self.tt[(key as usize) & TT_MASK];
        if entry.flag != 0 && entry.key == key {
            Some(entry)
        } else {
            None
        }
    }

    fn tt_store(&mut self, key: u64, depth: i32, score: i32, flag: u8, best: Move, ply: usize) {
        let index = (key as usize) & TT_MASK;
        let entry = &mut self.tt[index];
        let replace = entry.flag == 0
            || (entry.key == key && entry.depth <= depth as i16)
            || entry.age != self.age
            || entry.depth <= depth as i16;
        if !replace {
            return;
        }
        *entry = TTEntry {
            key,
            score: score_to_tt(score, ply as i32),
            mv: best.to_bits(),
            depth: depth.clamp(0, i16::MAX as i32) as i16,
            flag,
            age: self.age,
        };
    }

    fn search_root(
        &mut self,
        board: &mut Board,
        depth: i32,
        prev_best: Move,
        alpha: i32,
        beta: i32,
    ) -> Option<(i32, Move)> {
        let mut moves = board.legal_moves_mut();
        if moves.is_empty() {
            let score = if board.in_check(board.turn) { -MATE } else { 0 };
            return Some((score, Move::NONE));
        }
        let tt_move = if prev_best != Move::NONE {
            prev_best
        } else {
            self.tt_get(board.hash())
                .map(|e| Move::from_bits(e.mv))
                .unwrap_or(Move::NONE)
        };
        self.order_moves(board, &mut moves, tt_move, 0, Move::NONE);
        let alpha_orig = alpha;
        let mut alpha = alpha;
        let mut best_score = -INF;
        let mut best_move = Move::NONE;
        for (index, mv) in moves.into_iter().enumerate() {
            let undo = board.make_move(mv);
            self.keys.push(board.hash());
            let score = if index == 0 {
                -self.negamax(board, depth - 1, -beta, -alpha, 1, mv, MAX_EXTENSIONS)
            } else {
                let mut s = -self.negamax(
                    board,
                    depth - 1,
                    -alpha - 1,
                    -alpha,
                    1,
                    mv,
                    MAX_EXTENSIONS,
                );
                if s > alpha && s < beta && !self.stopped {
                    s = -self.negamax(board, depth - 1, -beta, -alpha, 1, mv, MAX_EXTENSIONS);
                }
                s
            };
            self.keys.pop();
            board.unmake_move(mv, undo);
            if self.stopped {
                return None;
            }
            if score > best_score {
                best_score = score;
                best_move = mv;
            }
            if score > alpha {
                alpha = score;
            }
            if alpha >= beta {
                break;
            }
        }
        if best_move == Move::NONE {
            return None;
        }
        let flag = if best_score <= alpha_orig {
            TT_UPPER
        } else if best_score >= beta {
            TT_LOWER
        } else {
            TT_EXACT
        };
        self.tt_store(board.hash(), depth, best_score, flag, best_move, 0);
        Some((best_score, best_move))
    }

    #[allow(clippy::too_many_arguments)]
    fn negamax(
        &mut self,
        board: &mut Board,
        depth: i32,
        mut alpha: i32,
        beta: i32,
        ply: usize,
        prev_mv: Move,
        ext_left: u8,
    ) -> i32 {
        if depth <= 0 {
            return self.quiescence(board, alpha, beta, ply);
        }
        self.nodes += 1;
        if self.check_stop() {
            return 0;
        }
        if ply >= MAX_PLY {
            return self.evaluator.evaluate(board);
        }
        if board.halfmove >= 100 || self.is_repetition(board) {
            return 0;
        }

        let in_check = board.in_check(board.turn);
        let mut depth = depth;
        let mut ext_left = ext_left;
        if in_check && ext_left > 0 && depth < 64 {
            depth += 1;
            ext_left -= 1;
        }
        let key = board.hash();
        let mut tt_move = Move::NONE;
        if let Some(entry) = self.tt_get(key) {
            tt_move = Move::from_bits(entry.mv);
            if entry.depth >= depth as i16 {
                let score = score_from_tt(entry.score, ply as i32);
                match entry.flag {
                    TT_EXACT => return score,
                    TT_LOWER => {
                        if score >= beta {
                            return score;
                        }
                        if score > alpha {
                            alpha = score;
                        }
                    }
                    TT_UPPER => {
                        if score <= alpha {
                            return score;
                        }
                    }
                    _ => {}
                }
            }
        }
        let alpha_orig = alpha;

        if prev_mv != Move::NONE
            && !in_check
            && depth >= 3
            && ply > 0
            && has_non_pawn_material(board, board.turn)
        {
            let static_eval = self.evaluator.evaluate(board);
            if static_eval >= beta {
                let undo = board.make_null_move();
                self.keys.push(board.hash());
                let reduction = 2 + depth / 4;
                let score = -self.negamax(
                    board,
                    depth - 1 - reduction,
                    -beta,
                    -beta + 1,
                    ply + 1,
                    Move::NONE,
                    ext_left,
                );
                self.keys.pop();
                board.unmake_null_move(undo);
                if self.stopped {
                    return 0;
                }
                if score >= beta {
                    return beta;
                }
            }
        }

        let mut moves = board.legal_moves_mut();
        if moves.is_empty() {
            return if in_check { -MATE + ply as i32 } else { 0 };
        }
        self.order_moves(board, &mut moves, tt_move, ply, prev_mv);

        let mut best_score = -INF;
        let mut best_move = Move::NONE;
        for (index, mv) in moves.into_iter().enumerate() {
            let quiet = !is_capture_or_promotion(board, mv);
            let undo = board.make_move(mv);
            self.keys.push(board.hash());
            let gives_check = board.in_check(board.turn);
            let child_depth = depth - 1;
            let mut reduction = 0;
            if depth >= 3 && index >= 3 && quiet && !in_check && !gives_check {
                reduction = 1 + if depth >= 6 && index >= 6 { 1 } else { 0 };
                if reduction > child_depth {
                    reduction = child_depth;
                }
            }
            let score = if index == 0 {
                -self.negamax(
                    board,
                    child_depth - reduction,
                    -beta,
                    -alpha,
                    ply + 1,
                    mv,
                    ext_left,
                )
            } else {
                let mut s = -self.negamax(
                    board,
                    child_depth - reduction,
                    -alpha - 1,
                    -alpha,
                    ply + 1,
                    mv,
                    ext_left,
                );
                if s > alpha && reduction > 0 && !self.stopped {
                    s = -self.negamax(
                        board,
                        child_depth,
                        -alpha - 1,
                        -alpha,
                        ply + 1,
                        mv,
                        ext_left,
                    );
                }
                if s > alpha && s < beta && !self.stopped {
                    s = -self.negamax(
                        board,
                        child_depth,
                        -beta,
                        -alpha,
                        ply + 1,
                        mv,
                        ext_left,
                    );
                }
                s
            };
            self.keys.pop();
            board.unmake_move(mv, undo);
            if self.stopped {
                return 0;
            }
            if score > best_score {
                best_score = score;
                best_move = mv;
            }
            if score > alpha {
                alpha = score;
                if alpha >= beta {
                    if quiet {
                        self.record_quiet_cutoff(board, mv, ply, depth, prev_mv);
                    }
                    break;
                }
            }
        }

        if !self.stopped && best_move != Move::NONE {
            let flag = if best_score <= alpha_orig {
                TT_UPPER
            } else if best_score >= beta {
                TT_LOWER
            } else {
                TT_EXACT
            };
            self.tt_store(key, depth, best_score, flag, best_move, ply);
        }
        best_score
    }

    fn quiescence(&mut self, board: &mut Board, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        self.nodes += 1;
        if self.check_stop() {
            return 0;
        }
        if ply >= MAX_PLY {
            return self.evaluator.evaluate(board);
        }
        if board.halfmove >= 100 || self.is_repetition(board) {
            return 0;
        }

        let in_check = board.in_check(board.turn);
        let stand_pat;
        let mut best_score;
        if in_check {
            stand_pat = -INF;
            best_score = -INF;
        } else {
            let eval = self.evaluator.evaluate(board);
            stand_pat = eval;
            if eval >= beta {
                return eval;
            }
            if eval > alpha {
                alpha = eval;
            }
            best_score = eval;
        }

        let mut moves = board.legal_moves_mut();
        if in_check {
            if moves.is_empty() {
                return -MATE + ply as i32;
            }
        } else {
            moves.retain(|&mv| is_capture_or_promotion(board, mv));
            if moves.is_empty() {
                return best_score;
            }
        }
        self.order_moves(board, &mut moves, Move::NONE, ply, Move::NONE);

        for mv in moves {
            if !in_check {
                let gain = captured_value(board, mv) + promotion_gain(mv);
                if stand_pat.saturating_add(gain).saturating_add(200) <= alpha {
                    continue;
                }
                if mv.promotion().is_none() && see(board, mv) < 0 {
                    continue;
                }
            }
            let undo = board.make_move(mv);
            self.keys.push(board.hash());
            let score = -self.quiescence(board, -beta, -alpha, ply + 1);
            self.keys.pop();
            board.unmake_move(mv, undo);
            if self.stopped {
                return 0;
            }
            if score > best_score {
                best_score = score;
            }
            if score > alpha {
                alpha = score;
                if alpha >= beta {
                    break;
                }
            }
        }
        best_score
    }

    fn record_quiet_cutoff(
        &mut self,
        board: &Board,
        mv: Move,
        ply: usize,
        depth: i32,
        prev_mv: Move,
    ) {
        if ply <= MAX_PLY && self.killers[ply][0] != mv {
            self.killers[ply][1] = self.killers[ply][0];
            self.killers[ply][0] = mv;
        }
        let color = board.turn.index();
        let entry = &mut self.history_heuristic[color][mv.from_sq()][mv.to_sq()];
        let bonus = depth.max(1).saturating_mul(depth.max(1));
        *entry = entry.saturating_add(bonus).min(700_000);
        if prev_mv != Move::NONE {
            self.countermoves[color][prev_mv.to_sq()] = mv;
        }
    }

    fn order_moves(
        &self,
        board: &Board,
        moves: &mut [Move],
        tt_move: Move,
        ply: usize,
        prev_mv: Move,
    ) {
        let counter = if prev_mv != Move::NONE {
            self.countermoves[board.turn.index()][prev_mv.to_sq()]
        } else {
            Move::NONE
        };
        moves.sort_by_cached_key(|&mv| Reverse(self.move_score(board, mv, tt_move, ply, counter)));
    }

    fn move_score(
        &self,
        board: &Board,
        mv: Move,
        tt_move: Move,
        ply: usize,
        counter: Move,
    ) -> i32 {
        if tt_move != Move::NONE && mv == tt_move {
            return 10_000_000;
        }
        let promo = mv
            .promotion()
            .map(|kind| PIECE_VALUE[kind as usize])
            .unwrap_or(0);
        let victim = captured_value(board, mv);
        if victim > 0 {
            let attacker = board.squares[mv.from_sq()]
                .map(|piece| piece_see_value(piece.kind))
                .unwrap_or(0);
            let see_score = see(board, mv);
            return 1_000_000i32
                .saturating_add(see_score.saturating_mul(512))
                .saturating_add(victim * 16)
                .saturating_sub(attacker)
                .saturating_add(promo * 8);
        }
        if promo > 0 {
            return 900_000 + promo;
        }
        if ply < MAX_PLY {
            if self.killers[ply][0] == mv {
                return 800_000;
            }
            if self.killers[ply][1] == mv {
                return 790_000;
            }
        }
        if counter != Move::NONE && mv == counter {
            return 780_000;
        }
        let policy_score = self.policy.score(board, mv).saturating_mul(1024);
        if let Some(piece) = board.squares[mv.from_sq()] {
            return self.history_heuristic[piece.color.index()][mv.from_sq()][mv.to_sq()]
                .saturating_add(policy_score);
        }
        policy_score
    }

    fn extract_pv(&self, root: &Board, best_move: Move) -> Vec<Move> {
        let mut pv = Vec::new();
        let mut board = root.clone();
        let mut next = Some(best_move);
        for _ in 0..64 {
            let mv = match next.take() {
                Some(mv) => mv,
                None => match self.tt_get(board.hash()) {
                    Some(entry) if entry.flag != 0 => Move::from_bits(entry.mv),
                    _ => Move::NONE,
                },
            };
            if mv == Move::NONE {
                break;
            }
            let legal = board.legal_moves();
            if !legal.contains(&mv) {
                break;
            }
            pv.push(mv);
            board.make_move(mv);
        }
        if pv.is_empty() {
            pv.push(best_move);
        }
        pv
    }
}

fn is_capture_or_promotion(board: &Board, mv: Move) -> bool {
    if mv.promotion().is_some() || board.squares[mv.to_sq()].is_some() {
        return true;
    }
    if board.ep == Some(mv.to_sq()) {
        if let Some(piece) = board.squares[mv.from_sq()] {
            if piece.kind == PieceKind::Pawn
                && mv.from_sq() % 8 != mv.to_sq() % 8
                && board.squares[mv.to_sq()].is_none()
            {
                return true;
            }
        }
    }
    false
}

fn captured_value(board: &Board, mv: Move) -> i32 {
    if let Some(piece) = board.squares[mv.to_sq()] {
        return PIECE_VALUE[piece.kind as usize];
    }
    if board.ep == Some(mv.to_sq()) && mv.from_sq() % 8 != mv.to_sq() % 8 {
        if let Some(piece) = board.squares[mv.from_sq()] {
            if piece.kind == PieceKind::Pawn {
                return PIECE_VALUE[PieceKind::Pawn as usize];
            }
        }
    }
    0
}

fn promotion_gain(mv: Move) -> i32 {
    mv.promotion()
        .map(|kind| PIECE_VALUE[kind as usize] - PIECE_VALUE[PieceKind::Pawn as usize])
        .unwrap_or(0)
}

fn piece_see_value(kind: PieceKind) -> i32 {
    if kind == PieceKind::King {
        SEE_KING_VALUE
    } else {
        PIECE_VALUE[kind as usize]
    }
}

fn has_non_pawn_material(board: &Board, color: Color) -> bool {
    board.squares.iter().any(|slot| {
        matches!(slot, Some(piece) if piece.color == color
            && !matches!(piece.kind, PieceKind::Pawn | PieceKind::King))
    })
}

fn least_valuable_attacker(
    board: &Board,
    target: usize,
    side: Color,
) -> Option<(usize, PieceKind)> {
    let tf = (target % 8) as i32;
    let tr = (target / 8) as i32;
    let mut best: Option<(usize, PieceKind, i32)> = None;
    let consider = |from: usize, kind: PieceKind, best: &mut Option<(usize, PieceKind, i32)>| {
        let value = piece_see_value(kind);
        if best.map(|(_, _, v)| value < v).unwrap_or(true) {
            *best = Some((from, kind, value));
        }
    };

    let pawn_rank = if side == Color::White { tr - 1 } else { tr + 1 };
    if (0..8).contains(&pawn_rank) {
        for df in [-1, 1] {
            let f = tf + df;
            if (0..8).contains(&f) {
                let from = (pawn_rank as usize) * 8 + f as usize;
                if matches!(
                    board.squares[from],
                    Some(piece) if piece.color == side && piece.kind == PieceKind::Pawn
                ) {
                    consider(from, PieceKind::Pawn, &mut best);
                }
            }
        }
    }

    for (df, dr) in KNIGHT_OFFSETS {
        let f = tf + df;
        let r = tr + dr;
        if (0..8).contains(&f) && (0..8).contains(&r) {
            let from = (r as usize) * 8 + f as usize;
            if matches!(
                board.squares[from],
                Some(piece) if piece.color == side && piece.kind == PieceKind::Knight
            ) {
                consider(from, PieceKind::Knight, &mut best);
            }
        }
    }
    for (df, dr) in KING_OFFSETS {
        let f = tf + df;
        let r = tr + dr;
        if (0..8).contains(&f) && (0..8).contains(&r) {
            let from = (r as usize) * 8 + f as usize;
            if matches!(
                board.squares[from],
                Some(piece) if piece.color == side && piece.kind == PieceKind::King
            ) {
                consider(from, PieceKind::King, &mut best);
            }
        }
    }

    for (df, dr) in BISHOP_DIRS {
        let mut f = tf + df;
        let mut r = tr + dr;
        while (0..8).contains(&f) && (0..8).contains(&r) {
            let from = (r as usize) * 8 + f as usize;
            if let Some(piece) = board.squares[from] {
                if piece.color == side
                    && matches!(piece.kind, PieceKind::Bishop | PieceKind::Queen)
                {
                    consider(from, piece.kind, &mut best);
                }
                break;
            }
            f += df;
            r += dr;
        }
    }
    for (df, dr) in ROOK_DIRS {
        let mut f = tf + df;
        let mut r = tr + dr;
        while (0..8).contains(&f) && (0..8).contains(&r) {
            let from = (r as usize) * 8 + f as usize;
            if let Some(piece) = board.squares[from] {
                if piece.color == side && matches!(piece.kind, PieceKind::Rook | PieceKind::Queen) {
                    consider(from, piece.kind, &mut best);
                }
                break;
            }
            f += df;
            r += dr;
        }
    }
    best.map(|(from, kind, _)| (from, kind))
}

fn see(board: &Board, mv: Move) -> i32 {
    let Some(moving) = board.squares[mv.from_sq()] else {
        return 0;
    };
    let captured = captured_value(board, mv);
    let promo_delta = mv
        .promotion()
        .map(|kind| piece_see_value(kind) - piece_see_value(PieceKind::Pawn))
        .unwrap_or(0);
    let mut clone = board.clone();
    let undo = clone.make_move(mv);
    let recapture = see_recapture(&mut clone, mv.to_sq(), moving.color.opposite());
    clone.unmake_move(mv, undo);
    captured + promo_delta - recapture
}

fn see_recapture(board: &mut Board, target: usize, side: Color) -> i32 {
    let Some(target_piece) = board.squares[target] else {
        return 0;
    };
    let Some((from, kind)) = least_valuable_attacker(board, target, side) else {
        return 0;
    };
    let target_value = piece_see_value(target_piece.kind);
    let promo = if kind == PieceKind::Pawn {
        let rank = target / 8;
        if (side == Color::White && rank == 7) || (side == Color::Black && rank == 0) {
            Some(PieceKind::Queen)
        } else {
            None
        }
    } else {
        None
    };
    let promo_delta = if promo.is_some() {
        piece_see_value(PieceKind::Queen) - piece_see_value(PieceKind::Pawn)
    } else {
        0
    };
    let mv = Move::new(from, target, promo);
    let undo = board.make_move(mv);
    let recapture = see_recapture(board, target, side.opposite());
    board.unmake_move(mv, undo);
    (target_value + promo_delta - recapture).max(0)
}

fn score_to_tt(score: i32, ply: i32) -> i32 {
    if score >= MATE_BOUND {
        score + ply
    } else if score <= -MATE_BOUND {
        score - ply
    } else {
        score
    }
}

fn score_from_tt(score: i32, ply: i32) -> i32 {
    if score >= MATE_BOUND {
        score - ply
    } else if score <= -MATE_BOUND {
        score + ply
    } else {
        score
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uci_move(board: &Board, text: &str) -> Move {
        board.parse_uci_move(text).expect("legal test move")
    }

    #[test]
    fn see_scores_undefended_and_defended_captures() {
        let open = Board::from_fen("4k3/8/8/3p4/8/8/8/3RK3 w - - 0 1").unwrap();
        assert_eq!(see(&open, uci_move(&open, "d1d5")), 100);

        let defended = Board::from_fen("4k3/8/5n2/3p4/8/8/8/3RK3 w - - 0 1").unwrap();
        assert_eq!(see(&defended, uci_move(&defended, "d1d5")), -400);

        let pawn_trade = Board::from_fen("4k3/8/2p5/3p4/4P3/8/8/4K3 w - - 0 1").unwrap();
        assert_eq!(see(&pawn_trade, uci_move(&pawn_trade, "e4d5")), 0);
    }
}
