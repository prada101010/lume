use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::thread;

use lume_core::{Board, Color, Move};
use lume_engine::{
    parse_line, Evaluator, GameStatus, Policy, Position, SearchLimits, Searcher, OPENINGS,
};

use crate::data::{
    read_policy_samples, read_samples, write_policy_samples, write_samples, PolicySample, Sample,
    RESULT_BLACK_WIN, RESULT_DRAW, RESULT_WHITE_WIN,
};
use crate::rng::Rng;
use crate::train::{train_nnue, train_policy, TrainConfig};

const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

#[derive(Clone)]
pub struct SelfPlayConfig {
    pub games: usize,
    pub max_plies: usize,
    pub opening_plies: usize,
    pub limits: SearchLimits,
    pub seed: u64,
    pub threads: usize,
    /// Per-mille chance of a weaker first move (exploration); 0 disables.
    pub explore_permille: usize,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct GameStats {
    pub white_wins: usize,
    pub black_wins: usize,
    pub draws: usize,
}

impl GameStats {
    fn add(&mut self, other: GameStats) {
        self.white_wins += other.white_wins;
        self.black_wins += other.black_wins;
        self.draws += other.draws;
    }
}

pub(crate) fn random_opening(
    rng: &mut Rng,
    min_plies: usize,
    max_plies: usize,
) -> (Vec<Move>, &'static str) {
    let mut moves = Vec::new();
    if min_plies == 0 || max_plies == 0 {
        return (moves, "none");
    }
    let line = &OPENINGS[rng.below(OPENINGS.len())];
    let book = parse_line(line).expect("opening book line is legal");
    let cap = book.len().min(max_plies);
    let low = min_plies.min(cap);
    let take = if cap > low {
        low + rng.below(cap - low + 1)
    } else {
        low
    };
    let mut board = Board::startpos();
    for &mv in book.iter().take(take) {
        board.make_move(mv);
        moves.push(mv);
    }
    let from_book_len = moves.len();
    let target = min_plies.min(max_plies);
    while moves.len() < target {
        let legal = board.legal_moves();
        if legal.is_empty() {
            break;
        }
        let mv = legal[rng.below(legal.len())];
        board.make_move(mv);
        moves.push(mv);
    }
    let name = if moves.len() == from_book_len {
        line.name
    } else {
        "Random"
    };
    (moves, name)
}

fn apply_opening(position: &mut Position, opening: &[Move]) {
    for &mv in opening {
        position.apply(mv);
    }
}

fn result_code(status: GameStatus) -> u8 {
    match status {
        GameStatus::Checkmate {
            winner: Color::White,
        } => RESULT_WHITE_WIN,
        GameStatus::Checkmate {
            winner: Color::Black,
        } => RESULT_BLACK_WIN,
        _ => RESULT_DRAW,
    }
}

fn status_text(status: GameStatus) -> &'static str {
    match status {
        GameStatus::Ongoing => "move limit",
        GameStatus::Checkmate { .. } => "checkmate",
        GameStatus::Stalemate => "stalemate",
        GameStatus::FiftyMove => "fifty-move",
        GameStatus::Threefold => "threefold",
        GameStatus::InsufficientMaterial => "insufficient material",
    }
}

fn result_text(result: u8) -> &'static str {
    match result {
        RESULT_WHITE_WIN => "1-0",
        RESULT_BLACK_WIN => "0-1",
        _ => "1/2-1/2",
    }
}

fn weaker_limits(limits: &SearchLimits) -> SearchLimits {
    let mut weaker = limits.clone();
    if let Some(depth) = weaker.depth {
        weaker.depth = Some(depth.saturating_sub(1).max(1));
    } else if let Some(ms) = weaker.movetime {
        weaker.movetime = Some((ms / 2).max(1));
    } else if let Some(nodes) = weaker.nodes {
        weaker.nodes = Some((nodes / 3).max(1));
    }
    weaker
}

fn play_selfplay_game(
    searcher: &mut Searcher,
    limits: &SearchLimits,
    opening_plies: usize,
    max_plies: usize,
    explore_permille: usize,
    seed: u64,
    game_number: usize,
    total_games: usize,
) -> (Vec<Sample>, Vec<PolicySample>, GameStats) {
    let mut rng = Rng::new(seed);
    let (opening, opening_name) = random_opening(
        &mut rng,
        opening_plies.min(max_plies),
        max_plies,
    );
    let mut position = Position::startpos();
    apply_opening(&mut position, &opening);
    let mut plies = opening.len();
    let mut boards: Vec<(Board, i16)> = Vec::new();
    let mut policy_samples: Vec<PolicySample> = Vec::new();

    while plies < max_plies && position.status() == GameStatus::Ongoing {
        let explore = explore_permille > 0 && rng.below(1000) < explore_permille;
        let result = if explore {
            let weaker = weaker_limits(limits);
            searcher.search_local(&position, &weaker, |_| {})
        } else {
            searcher.search_local(&position, limits, |_| {})
        };
        if result.best_move == Move::NONE {
            break;
        }
        boards.push((
            position.board.clone(),
            result.score.clamp(-30_000, 30_000) as i16,
        ));
        if !explore {
            policy_samples.push(PolicySample {
                fen: position.board.to_fen(),
                mv: result.best_move,
            });
        }
        position.apply(result.best_move);
        plies += 1;
    }

    let status = position.status();
    let result = result_code(status);
    let samples = boards
        .iter()
        .map(|(board, score)| Sample::from_board_with_score(board, result, *score as i32))
        .collect();
    let mut stats = GameStats::default();
    match result {
        RESULT_WHITE_WIN => stats.white_wins = 1,
        RESULT_BLACK_WIN => stats.black_wins = 1,
        _ => stats.draws = 1,
    }
    println!(
        "[evolve] selfplay game {game_number}/{total_games}: {} ({}, {plies} plies, {} samples, opening={opening_name})",
        result_text(result),
        status_text(status),
        boards.len()
    );
    (samples, policy_samples, stats)
}

/// Generate self-play games with the given evaluator and policy, in parallel
/// across worker threads. Each searched position also yields a teacher
/// best-move label for policy distillation.
pub fn generate_selfplay(
    evaluator: &Evaluator,
    policy: &Policy,
    config: &SelfPlayConfig,
) -> (Vec<Sample>, Vec<PolicySample>, GameStats) {
    if config.games == 0 {
        return (Vec::new(), Vec::new(), GameStats::default());
    }
    let workers = config.threads.max(1).min(config.games);
    let mut all_samples = Vec::new();
    let mut all_policy = Vec::new();
    let mut total_stats = GameStats::default();

    thread::scope(|scope| {
        let mut handles = Vec::new();
        for worker in 0..workers {
            let start = worker * config.games / workers;
            let end = (worker + 1) * config.games / workers;
            if start >= end {
                continue;
            }
            let cfg = config.clone();
            let eval = evaluator.clone();
            let pol = policy.clone();
            handles.push(scope.spawn(move || {
                let mut searcher = Searcher::new();
                searcher.set_evaluator(eval);
                searcher.set_policy(pol);
                let mut samples = Vec::new();
                let mut policy_samples = Vec::new();
                let mut stats = GameStats::default();
                for game_index in start..end {
                    let seed = cfg
                        .seed
                        .wrapping_add((game_index as u64).wrapping_mul(GOLDEN));
                    let (mut game_samples, mut game_policy, game_stats) = play_selfplay_game(
                        &mut searcher,
                        &cfg.limits,
                        cfg.opening_plies,
                        cfg.max_plies,
                        cfg.explore_permille,
                        seed,
                        game_index + 1,
                        cfg.games,
                    );
                    samples.append(&mut game_samples);
                    policy_samples.append(&mut game_policy);
                    stats.add(game_stats);
                }
                (samples, policy_samples, stats)
            }));
        }
        for handle in handles {
            let (samples, policy_samples, stats) = handle.join().expect("self-play worker panicked");
            all_samples.extend(samples);
            all_policy.extend(policy_samples);
            total_stats.add(stats);
        }
    });

    (all_samples, all_policy, total_stats)
}

#[derive(Clone)]
pub struct GateConfig {
    pub min_pairs: usize,
    pub max_pairs: usize,
    pub anchor_pairs: usize,
    pub z_accept: f64,
    pub z_anchor: f64,
    pub opening_plies: usize,
    pub max_plies: usize,
    pub limits: SearchLimits,
    pub seed: u64,
}

#[derive(Clone, Debug)]
pub struct GateReport {
    pub passed: bool,
    pub champion_pairs: usize,
    pub champion_score: f64,
    pub champion_z: f64,
    pub champion_passed: bool,
    pub anchor_pairs: usize,
    pub anchor_score: f64,
    pub anchor_z: f64,
    pub anchor_passed: bool,
}

#[derive(Default)]
struct PairedStats {
    n: usize,
    sum: f64,
    sum_sq: f64,
}

impl PairedStats {
    fn push_pair(&mut self, pair_score: f64) {
        let diff = pair_score - 1.0;
        self.n += 1;
        self.sum += diff;
        self.sum_sq += diff * diff;
    }

    fn mean(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.sum / self.n as f64
        }
    }

    fn std_err(&self) -> f64 {
        if self.n < 2 {
            return f64::INFINITY;
        }
        let n = self.n as f64;
        let variance = ((self.sum_sq - self.sum * self.sum / n) / (n - 1.0)).max(0.0);
        (variance / n).sqrt()
    }

    fn z(&self) -> f64 {
        let se = self.std_err();
        if se.is_infinite() {
            return 0.0;
        }
        if se == 0.0 {
            if self.mean() > 0.0 {
                return 999.0;
            }
            if self.mean() < 0.0 {
                return -999.0;
            }
            return 0.0;
        }
        self.mean() / se
    }

    fn score_pct(&self) -> f64 {
        50.0 + 50.0 * self.mean()
    }
}

fn play_match_game(
    candidate_white: bool,
    opening: &[Move],
    limits: &SearchLimits,
    max_plies: usize,
    candidate_searcher: &mut Searcher,
    opponent_searcher: &mut Searcher,
) -> f64 {
    let candidate_color = if candidate_white {
        Color::White
    } else {
        Color::Black
    };
    let mut position = Position::startpos();
    apply_opening(&mut position, opening);
    let mut plies = opening.len();

    while plies < max_plies && position.status() == GameStatus::Ongoing {
        let searcher = if position.board.turn == candidate_color {
            &mut *candidate_searcher
        } else {
            &mut *opponent_searcher
        };
        let result = searcher.search_local(&position, limits, |_| {});
        if result.best_move == Move::NONE {
            break;
        }
        position.apply(result.best_move);
        plies += 1;
    }

    match position.status() {
        GameStatus::Checkmate { winner } if winner == candidate_color => 1.0,
        GameStatus::Checkmate { .. } => 0.0,
        _ => 0.5,
    }
}

fn new_searcher(evaluator: &Evaluator, policy: &Policy) -> Searcher {
    let mut searcher = Searcher::new();
    searcher.set_evaluator(evaluator.clone());
    searcher.set_policy(policy.clone());
    searcher
}

/// Gate: candidate (eval + policy) must beat the champion (sequential paired
/// test) and must not be significantly worse than the fixed anchor.
pub fn run_gate(
    candidate: &Evaluator,
    candidate_policy: &Policy,
    champion: &Evaluator,
    champion_policy: &Policy,
    anchor: &Evaluator,
    anchor_policy: &Policy,
    config: &GateConfig,
) -> GateReport {
    let max_pairs = config.max_pairs.max(1);
    let mut opening_rng = Rng::new(config.seed ^ 0x4F50_454E_494E_4753);
    let openings: Vec<Vec<Move>> = (0..max_pairs)
        .map(|_| {
            random_opening(
                &mut opening_rng,
                config.opening_plies.min(config.max_plies),
                config.max_plies,
            )
            .0
        })
        .collect();

    let mut champion_stats = PairedStats::default();
    let mut champion_passed = false;
    {
        let mut candidate_searcher = new_searcher(candidate, candidate_policy);
        let mut opponent_searcher = new_searcher(champion, champion_policy);
        for opening in &openings {
            let a = play_match_game(
                true,
                opening,
                &config.limits,
                config.max_plies,
                &mut candidate_searcher,
                &mut opponent_searcher,
            );
            let b = play_match_game(
                false,
                opening,
                &config.limits,
                config.max_plies,
                &mut candidate_searcher,
                &mut opponent_searcher,
            );
            champion_stats.push_pair(a + b);
            println!(
                "[evolve] champion gate pair {}/{}: candidate {:.1}/2 score={:.1}% z={:.2}",
                champion_stats.n,
                max_pairs,
                a + b,
                champion_stats.score_pct(),
                champion_stats.z()
            );
            if champion_stats.n >= config.min_pairs.min(max_pairs)
                && champion_stats.mean() > 0.0
                && champion_stats.z() >= config.z_accept
            {
                champion_passed = true;
                break;
            }
        }
    }

    let mut anchor_stats = PairedStats::default();
    let mut anchor_passed = false;
    if champion_passed {
        let anchor_pairs = config.anchor_pairs.max(1).min(max_pairs);
        let mut candidate_searcher = new_searcher(candidate, candidate_policy);
        let mut opponent_searcher = new_searcher(anchor, anchor_policy);
        for opening in openings.iter().take(anchor_pairs) {
            let a = play_match_game(
                true,
                opening,
                &config.limits,
                config.max_plies,
                &mut candidate_searcher,
                &mut opponent_searcher,
            );
            let b = play_match_game(
                false,
                opening,
                &config.limits,
                config.max_plies,
                &mut candidate_searcher,
                &mut opponent_searcher,
            );
            anchor_stats.push_pair(a + b);
            println!(
                "[evolve] anchor gate pair {}/{}: candidate {:.1}/2 score={:.1}% z={:.2}",
                anchor_stats.n,
                anchor_pairs,
                a + b,
                anchor_stats.score_pct(),
                anchor_stats.z()
            );
        }
        // Reject only if the candidate is clearly worse than the anchor.
        anchor_passed = anchor_stats.z() > -config.z_anchor;
    }

    GateReport {
        passed: champion_passed && anchor_passed,
        champion_pairs: champion_stats.n,
        champion_score: champion_stats.score_pct(),
        champion_z: champion_stats.z(),
        champion_passed,
        anchor_pairs: anchor_stats.n,
        anchor_score: anchor_stats.score_pct(),
        anchor_z: anchor_stats.z(),
        anchor_passed,
    }
}

#[derive(Clone)]
pub struct EvolveConfig {
    pub dir: PathBuf,
    pub attempts: usize,
    pub games: usize,
    pub threads: usize,
    pub opening_plies: usize,
    pub max_plies: usize,
    pub limits: SearchLimits,
    pub replay: usize,
    pub explore_permille: usize,
    pub train: TrainConfig,
    pub gate: GateConfig,
    pub init: Option<PathBuf>,
    pub init_policy: Option<PathBuf>,
    pub seed: u64,
}

#[derive(Clone, Debug)]
struct RunState {
    attempt: u64,
    champion_gen: u64,
    champion_file: String,
    policy_file: String,
    anchor_file: String,
    anchor_policy_file: String,
}

fn state_path(dir: &Path) -> PathBuf {
    dir.join("state.txt")
}

fn load_state(dir: &Path) -> Result<Option<RunState>, String> {
    let path = state_path(dir);
    if !path.exists() {
        return Ok(None);
    }
    let text = fs::read_to_string(&path).map_err(|err| format!("read {}: {err}", path.display()))?;
    let mut attempt = None;
    let mut champion_gen = None;
    let mut champion_file = None;
    let mut policy_file = None;
    let mut anchor_file = None;
    let mut anchor_policy_file = Some("policy/gen-0000.bin".to_string());
    for line in text.lines() {
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        match key.trim() {
            "attempt" => attempt = value.trim().parse::<u64>().ok(),
            "champion_gen" => champion_gen = value.trim().parse::<u64>().ok(),
            "champion_file" => champion_file = Some(value.trim().to_string()),
            "policy_file" => policy_file = Some(value.trim().to_string()),
            "anchor_file" => anchor_file = Some(value.trim().to_string()),
            "anchor_policy_file" => anchor_policy_file = Some(value.trim().to_string()),
            _ => {}
        }
    }
    match (attempt, champion_gen, champion_file, policy_file, anchor_file) {
        (
            Some(attempt),
            Some(champion_gen),
            Some(champion_file),
            Some(policy_file),
            Some(anchor_file),
        ) => Ok(Some(RunState {
            attempt,
            champion_gen,
            champion_file,
            policy_file,
            anchor_file,
            anchor_policy_file: anchor_policy_file
                .unwrap_or_else(|| "policy/gen-0000.bin".to_string()),
        })),
        _ => Err(format!("incomplete state file {}", path.display())),
    }
}

fn save_state(dir: &Path, state: &RunState) -> Result<(), String> {
    let content = format!(
        "attempt={}\nchampion_gen={}\nchampion_file={}\npolicy_file={}\nanchor_file={}\nanchor_policy_file={}\n",
        state.attempt,
        state.champion_gen,
        state.champion_file,
        state.policy_file,
        state.anchor_file,
        state.anchor_policy_file
    );
    write_atomic(&state_path(dir), content.as_bytes())
        .map_err(|err| format!("write state: {err}"))
}

fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, bytes)?;
    fs::rename(&tmp, path)
}

fn init_run(config: &EvolveConfig) -> Result<RunState, String> {
    let evaluator = match &config.init {
        Some(path) => Evaluator::load(path)
            .map_err(|err| format!("load init weights {}: {err}", path.display()))?,
        None => Evaluator::handcrafted(),
    };
    let policy = match &config.init_policy {
        Some(path) => Policy::load(path)
            .map_err(|err| format!("load init policy {}: {err}", path.display()))?,
        None => Policy::zero(),
    };
    let gen0 = config.dir.join("weights/gen-0000.bin");
    evaluator
        .save(&gen0)
        .map_err(|err| format!("save initial weights: {err}"))?;
    let policy0 = config.dir.join("policy/gen-0000.bin");
    policy
        .save(&policy0)
        .map_err(|err| format!("save initial policy: {err}"))?;
    let state = RunState {
        attempt: 0,
        champion_gen: 0,
        champion_file: "weights/gen-0000.bin".to_string(),
        policy_file: "policy/gen-0000.bin".to_string(),
        anchor_file: "weights/gen-0000.bin".to_string(),
        anchor_policy_file: "policy/gen-0000.bin".to_string(),
    };
    save_state(&config.dir, &state)?;
    Ok(state)
}

pub fn limits_text(limits: &SearchLimits) -> String {
    if let Some(ms) = limits.movetime {
        return format!("movetime {ms}ms");
    }
    if let Some(nodes) = limits.nodes {
        return format!("nodes {nodes}");
    }
    if let Some(depth) = limits.depth {
        return format!("depth {depth}");
    }
    if limits.infinite {
        return "infinite".to_string();
    }
    "clock".to_string()
}

fn data_file(dir: &Path, attempt: u64) -> PathBuf {
    dir.join(format!("data/attempt-{attempt:04}.bin"))
}

fn policy_data_file(dir: &Path, attempt: u64) -> PathBuf {
    dir.join(format!("data/policy-attempt-{attempt:04}.bin"))
}

fn learn_from_evolve(config: &EvolveConfig) -> Result<(), String> {
    fs::create_dir_all(&config.dir).map_err(|err| format!("create run dir: {err}"))?;
    let mut state = match load_state(&config.dir)? {
        Some(state) => state,
        None => init_run(config)?,
    };
    let gate_cfg = config.gate.clone();
    let threads = if config.threads == 0 {
        thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        config.threads
    }
    .max(1);

    for _ in 0..config.attempts {
        let attempt = state.attempt + 1;
        let attempt_seed = config
            .seed
            .wrapping_add(attempt.wrapping_mul(GOLDEN));
        let champion_path = config.dir.join(&state.champion_file);
        let champion_policy_path = config.dir.join(&state.policy_file);
        let anchor_path = config.dir.join(&state.anchor_file);
        let champion = Evaluator::load(&champion_path)
            .map_err(|err| format!("load champion {}: {err}", champion_path.display()))?;
        let champion_policy = Policy::load(&champion_policy_path).map_err(|err| {
            format!(
                "load champion policy {}: {err}",
                champion_policy_path.display()
            )
        })?;
        let anchor = Evaluator::load(&anchor_path)
            .map_err(|err| format!("load anchor {}: {err}", anchor_path.display()))?;
        let anchor_policy_path = config.dir.join(&state.anchor_policy_file);
        let anchor_policy = Policy::load(&anchor_policy_path).map_err(|err| {
            format!(
                "load anchor policy {}: {err}",
                anchor_policy_path.display()
            )
        })?;

        println!(
            "[evolve] attempt {attempt}: self-play {} games on {threads} threads ({}, opening {} plies)",
            config.games,
            limits_text(&config.limits),
            config.opening_plies
        );
        let selfplay_cfg = SelfPlayConfig {
            games: config.games,
            max_plies: config.max_plies,
            opening_plies: config.opening_plies,
            limits: config.limits.clone(),
            seed: attempt_seed ^ 0x5345_4C46_504C_4159,
            threads,
            explore_permille: config.explore_permille,
        };
        let (new_samples, new_policy_samples, stats) =
            generate_selfplay(&champion, &champion_policy, &selfplay_cfg);
        if new_samples.is_empty() {
            return Err(format!(
                "attempt {attempt} produced no training positions; increase --games, --max-plies, or lower --opening-plies"
            ));
        }
        let new_count = new_samples.len();
        let new_policy_count = new_policy_samples.len();
        let data_path = data_file(&config.dir, attempt);
        write_samples(&data_path, &new_samples)
            .map_err(|err| format!("write data {}: {err}", data_path.display()))?;
        let policy_data_path = policy_data_file(&config.dir, attempt);
        write_policy_samples(&policy_data_path, &new_policy_samples)
            .map_err(|err| format!("write policy data {}: {err}", policy_data_path.display()))?;

        let mut all_samples: Vec<Sample> = Vec::new();
        let mut replay_count = 0usize;
        let mut prev_attempts = Vec::new();
        for offset in 1..=config.replay {
            if let Some(prev) = attempt.checked_sub(offset as u64) {
                let path = data_file(&config.dir, prev);
                if path.exists() {
                    prev_attempts.push(prev);
                }
            }
        }
        prev_attempts.sort_unstable();
        for &prev in &prev_attempts {
            let path = data_file(&config.dir, prev);
            let samples = read_samples(&path)
                .map_err(|err| format!("read replay {}: {err}", path.display()))?;
            replay_count += samples.len();
            all_samples.extend(samples);
        }
        all_samples.extend(new_samples);

        let mut all_policy: Vec<PolicySample> = Vec::new();
        let mut policy_replay_count = 0usize;
        for &prev in &prev_attempts {
            let path = policy_data_file(&config.dir, prev);
            if path.exists() {
                let samples = read_policy_samples(&path)
                    .map_err(|err| format!("read policy replay {}: {err}", path.display()))?;
                policy_replay_count += samples.len();
                all_policy.extend(samples);
            }
        }
        all_policy.extend(new_policy_samples);

        let mut train_cfg = config.train.clone();
        train_cfg.seed = attempt_seed ^ 0x5452_4149_4E49_4E47;
        let candidate = train_nnue(&all_samples, &champion, &train_cfg);
        let mut policy_train_cfg = train_cfg.clone();
        policy_train_cfg.seed = attempt_seed ^ 0x504F_4C49_4359_5452;
        let candidate_policy = train_policy(&all_policy, &champion_policy, &policy_train_cfg);

        let mut gate_cfg_run = gate_cfg.clone();
        gate_cfg_run.seed = attempt_seed ^ 0x4741_5445_5345_4544;
        let report = run_gate(
            &candidate,
            &candidate_policy,
            &champion,
            &champion_policy,
            &anchor,
            &anchor_policy,
            &gate_cfg_run,
        );

        let promoted = report.passed;
        let lines = vec![
            format!("attempt {attempt}"),
            format!(
                "selfplay: games={} samples={} white_wins={} black_wins={} draws={} explore_permille={} ({})",
                config.games,
                new_count,
                stats.white_wins,
                stats.black_wins,
                stats.draws,
                config.explore_permille,
                limits_text(&config.limits)
            ),
            format!(
                "training: samples={} (replay={replay_count}, new={new_count}) epochs={} lr={} temp={} score_weight={} batch={}",
                all_samples.len(),
                train_cfg.epochs,
                train_cfg.learning_rate,
                train_cfg.temperature,
                train_cfg.score_weight,
                train_cfg.batch_size
            ),
            format!(
                "policy: samples={} (replay={policy_replay_count}, new={new_policy_count}) epochs={} lr={}",
                all_policy.len(),
                policy_train_cfg.epochs,
                policy_train_cfg.learning_rate
            ),
            format!(
                "champion gate: pairs={} score={:.1}% z={:.2} threshold={:.2} -> {}",
                report.champion_pairs,
                report.champion_score,
                report.champion_z,
                gate_cfg_run.z_accept,
                if report.champion_passed { "PASS" } else { "FAIL" }
            ),
            format!(
                "anchor gate: pairs={} score={:.1}% z={:.2} threshold=-{:.2} -> {}",
                report.anchor_pairs,
                report.anchor_score,
                report.anchor_z,
                gate_cfg_run.z_anchor,
                if report.anchor_passed { "PASS" } else { "FAIL" }
            ),
            format!(
                "result: {}",
                if promoted {
                    format!("PROMOTED generation {}", state.champion_gen + 1)
                } else {
                    "rejected".to_string()
                }
            ),
        ];

        if promoted {
            let new_gen = state.champion_gen + 1;
            let rel = format!("weights/gen-{new_gen:04}.bin");
            candidate
                .save(&config.dir.join(&rel))
                .map_err(|err| format!("save promoted weights: {err}"))?;
            let policy_rel = format!("policy/gen-{new_gen:04}.bin");
            candidate_policy
                .save(&config.dir.join(&policy_rel))
                .map_err(|err| format!("save promoted policy: {err}"))?;
            state.champion_gen = new_gen;
            state.champion_file = rel;
            state.policy_file = policy_rel;
        }
        state.attempt = attempt;
        save_state(&config.dir, &state)?;

        let log_path = config.dir.join(format!("logs/attempt-{attempt:04}.txt"));
        write_atomic(&log_path, lines.join("\n").as_bytes())
            .map_err(|err| format!("write log: {err}"))?;
        for line in &lines {
            println!("[evolve] {line}");
        }
        let champion_note = if promoted {
            state.champion_file.as_str()
        } else {
            "unchanged"
        };
        println!(
            "[evolve] attempt {attempt} data saved to {}; champion generation {} ({champion_note})",
            data_path.display(),
            state.champion_gen
        );
    }
    Ok(())
}

pub fn run_evolve(config: &EvolveConfig) -> Result<(), String> {
    learn_from_evolve(config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn random_openings_are_legal_and_varied() {
        let mut rng = Rng::new(12345);
        let mut names = HashSet::new();
        for _ in 0..200 {
            let (moves, name) = random_opening(&mut rng, 4, 160);
            assert!((4..=160).contains(&moves.len()));
            names.insert(name);
            let mut board = Board::startpos();
            for mv in moves {
                assert!(board.legal_moves().contains(&mv));
                board.make_move(mv);
            }
        }
        assert!(names.len() >= 10, "expected varied openings, got {names:?}");
    }
}
