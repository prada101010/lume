mod arena;
mod data;
mod evolve;
mod pgn;
mod rng;
mod train;

use std::path::{Path, PathBuf};
use std::process;
use std::time::Instant;

use lume_core::{perft, Board, Color, Move};
use lume_engine::{Evaluator, GameStatus, Policy, Position, SearchLimits, Searcher};

use arena::{run_arena, ArenaConfig};
use data::{write_policy_samples, write_samples};
use evolve::{run_evolve, EvolveConfig, GateConfig};
use pgn::{label_with_search, read_pgn_path};
use rng::Rng;
use train::{train_nnue, train_policy, TrainConfig};

fn flag_value(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|arg| arg == flag)
        .and_then(|index| args.get(index + 1))
        .cloned()
}

fn flag_values(args: &[String], flag: &str) -> Vec<String> {
    let mut values = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == flag {
            if let Some(value) = args.get(i + 1) {
                values.push(value.clone());
                i += 2;
                continue;
            }
        }
        i += 1;
    }
    values
}

fn parse_flag<T: std::str::FromStr>(args: &[String], flag: &str) -> Result<Option<T>, String> {
    match flag_value(args, flag) {
        None => Ok(None),
        Some(text) => text
            .parse::<T>()
            .map(Some)
            .map_err(|_| format!("invalid value for {flag}: {text}")),
    }
}

fn parse_limits(args: &[String], default_depth: u8) -> Result<SearchLimits, String> {
    let depth = parse_flag::<u8>(args, "--depth")?;
    let movetime = parse_flag::<u64>(args, "--movetime")?;
    let nodes = parse_flag::<u64>(args, "--nodes")?;
    Ok(if let Some(ms) = movetime {
        SearchLimits::from_movetime(ms)
    } else if let Some(count) = nodes {
        SearchLimits::from_nodes(count)
    } else {
        SearchLimits::from_depth(depth.unwrap_or(default_depth))
    })
}

fn command_perft(args: &[String]) -> Result<(), String> {
    let depth: u32 = parse_flag(args, "--depth")?.unwrap_or(4);
    let fen = flag_value(args, "--fen");
    let mut board = match fen {
        Some(text) => Board::from_fen(&text)?,
        None => Board::startpos(),
    };
    let start = Instant::now();
    let nodes = perft(&mut board, depth);
    let elapsed = start.elapsed();
    let seconds = elapsed.as_secs_f64();
    let nps = if seconds > 0.0 {
        (nodes as f64 / seconds) as u64
    } else {
        0
    };
    println!(
        "perft depth {depth}: {nodes} nodes in {:.0} ms ({nps} nps)",
        elapsed.as_millis()
    );
    Ok(())
}

struct MatchConfig {
    games: usize,
    limits: SearchLimits,
    opening_plies: usize,
    seed: u64,
    max_plies: usize,
}

fn parse_match_config(args: &[String]) -> Result<MatchConfig, String> {
    let games = parse_flag::<usize>(args, "--games")?.unwrap_or(2);
    if games == 0 {
        return Err("--games must be positive".to_string());
    }
    Ok(MatchConfig {
        games,
        limits: parse_limits(args, 4)?,
        opening_plies: parse_flag::<usize>(args, "--opening-plies")?.unwrap_or(4),
        seed: parse_flag::<u64>(args, "--seed")?.unwrap_or(1),
        max_plies: parse_flag::<usize>(args, "--max-plies")?.unwrap_or(200),
    })
}

fn status_text(status: GameStatus) -> String {
    match status {
        GameStatus::Ongoing => "move limit".to_string(),
        GameStatus::Checkmate { .. } => "checkmate".to_string(),
        GameStatus::Stalemate => "stalemate".to_string(),
        GameStatus::FiftyMove => "fifty-move".to_string(),
        GameStatus::Threefold => "threefold".to_string(),
        GameStatus::InsufficientMaterial => "insufficient material".to_string(),
    }
}

fn command_match(args: &[String]) -> Result<(), String> {
    let config = parse_match_config(args)?;
    let mut searcher = Searcher::new();
    let mut white_wins = 0usize;
    let mut black_wins = 0usize;
    let mut draws = 0usize;

    for game in 0..config.games {
        searcher.clear();
        let mut position = Position::startpos();
        let mut rng = Rng::new(config.seed.wrapping_add((game as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        let mut plies = 0usize;

        while plies < config.max_plies && position.status() == GameStatus::Ongoing {
            let mv: Move = if plies < config.opening_plies {
                let legal = position.board.legal_moves();
                legal[rng.below(legal.len())]
            } else {
                let result = searcher.search_local(&position, &config.limits, |_| {});
                if result.best_move == Move::NONE {
                    break;
                }
                result.best_move
            };
            if !position.board.legal_moves().contains(&mv) {
                return Err(format!("engine produced illegal move {mv} at ply {plies}"));
            }
            position.apply(mv);
            plies += 1;
        }

        let status = position.status();
        match status {
            GameStatus::Checkmate {
                winner: Color::White,
            } => {
                white_wins += 1;
                println!("game {}: 1-0 ({}, {plies} plies)", game + 1, status_text(status));
            }
            GameStatus::Checkmate {
                winner: Color::Black,
            } => {
                black_wins += 1;
                println!("game {}: 0-1 ({}, {plies} plies)", game + 1, status_text(status));
            }
            _ => {
                draws += 1;
                println!("game {}: 1/2-1/2 ({}, {plies} plies)", game + 1, status_text(status));
            }
        }
    }

    let total = config.games.max(1) as f64;
    let score_pct = (white_wins as f64 + draws as f64 * 0.5) * 100.0 / total;
    println!(
        "result: +{white_wins} -{black_wins} ={draws} (white score {:.1}%)",
        score_pct
    );
    Ok(())
}

fn command_arena(args: &[String]) -> Result<(), String> {
    let engine_a = flag_value(args, "--a").ok_or_else(|| "arena requires --a CMD".to_string())?;
    let engine_b = flag_value(args, "--b").ok_or_else(|| "arena requires --b CMD".to_string())?;
    let games = parse_flag::<usize>(args, "--games")?.unwrap_or(4);
    if games == 0 || games % 2 != 0 {
        return Err("--games must be a positive even number (paired colors)".to_string());
    }
    let opening_plies = parse_flag::<usize>(args, "--opening-plies")?.unwrap_or(4);
    let max_plies = parse_flag::<usize>(args, "--max-plies")?.unwrap_or(200);
    if opening_plies > max_plies {
        return Err("--opening-plies cannot exceed --max-plies".to_string());
    }
    let seed = parse_flag::<u64>(args, "--seed")?.unwrap_or(1);
    let limits = parse_limits(args, 4)?;
    let config = ArenaConfig {
        engine_a,
        engine_b,
        a_options: flag_values(args, "--a-option"),
        b_options: flag_values(args, "--b-option"),
        games,
        limits,
        opening_plies,
        max_plies,
        seed,
    };
    run_arena(&config)
}

fn command_evolve(args: &[String]) -> Result<(), String> {
    let dir = PathBuf::from(flag_value(args, "--dir").unwrap_or_else(|| "runs/default".to_string()));
    let attempts = parse_flag::<usize>(args, "--generations")?.unwrap_or(1);
    let games = parse_flag::<usize>(args, "--games")?.unwrap_or(24);
    let threads = parse_flag::<usize>(args, "--threads")?.unwrap_or(0);
    let opening_plies = parse_flag::<usize>(args, "--opening-plies")?.unwrap_or(4);
    let max_plies = parse_flag::<usize>(args, "--max-plies")?.unwrap_or(160);
    let limits = parse_limits(args, 4)?;
    let replay = parse_flag::<usize>(args, "--replay")?.unwrap_or(2);
    let explore = parse_flag::<usize>(args, "--explore")?.unwrap_or(30);
    let epochs = parse_flag::<usize>(args, "--epochs")?.unwrap_or(4);
    let lr = parse_flag::<f64>(args, "--lr")?.unwrap_or(1.0);
    let temp = parse_flag::<f64>(args, "--temp")?.unwrap_or(400.0);
    let score_weight = parse_flag::<f64>(args, "--score-weight")?.unwrap_or(0.5);
    let batch = parse_flag::<usize>(args, "--batch")?.unwrap_or(1);
    let seed = parse_flag::<u64>(args, "--seed")?.unwrap_or(1);
    let min_pairs = parse_flag::<usize>(args, "--min-pairs")?.unwrap_or(4);
    let max_pairs = parse_flag::<usize>(args, "--max-pairs")?.unwrap_or(24);
    let anchor_pairs = parse_flag::<usize>(args, "--anchor-pairs")?.unwrap_or(4);
    let z_accept = parse_flag::<f64>(args, "--z")?.unwrap_or(1.64);
    let z_anchor = parse_flag::<f64>(args, "--anchor-z")?.unwrap_or(1.64);
    let init = flag_value(args, "--init").map(PathBuf::from);
    let init_policy = flag_value(args, "--init-policy").map(PathBuf::from);

    if attempts == 0 {
        return Err("--generations must be positive".to_string());
    }
    if games == 0 {
        return Err("--games must be positive".to_string());
    }
    if opening_plies > max_plies {
        return Err("--opening-plies cannot exceed --max-plies".to_string());
    }
    if min_pairs == 0 || max_pairs < min_pairs {
        return Err("need 1 <= --min-pairs <= --max-pairs".to_string());
    }
    if anchor_pairs == 0 {
        return Err("--anchor-pairs must be positive".to_string());
    }
    if epochs == 0 {
        return Err("--epochs must be positive".to_string());
    }
    if explore > 1000 {
        return Err("--explore is per-mille and cannot exceed 1000".to_string());
    }
    if !(lr > 0.0) || !lr.is_finite() {
        return Err("--lr must be a positive finite number".to_string());
    }
    if !(temp > 0.0) || !temp.is_finite() {
        return Err("--temp must be a positive finite number".to_string());
    }
    if !(0.0..=1.0).contains(&score_weight) || !score_weight.is_finite() {
        return Err("--score-weight must be between 0 and 1".to_string());
    }
    if batch == 0 {
        return Err("--batch must be positive".to_string());
    }
    if z_accept <= 0.0 || z_anchor <= 0.0 {
        return Err("--z and --anchor-z must be positive".to_string());
    }

    let gate = GateConfig {
        min_pairs,
        max_pairs,
        anchor_pairs,
        z_accept,
        z_anchor,
        opening_plies,
        max_plies,
        limits: limits.clone(),
        seed,
    };
    let train = TrainConfig {
        epochs,
        learning_rate: lr,
        temperature: temp,
        score_weight,
        batch_size: batch,
        seed,
    };
    let config = EvolveConfig {
        dir,
        attempts,
        games,
        threads,
        opening_plies,
        max_plies,
        limits,
        replay,
        explore_permille: explore,
        train,
        gate,
        init,
        init_policy,
        seed,
    };
    run_evolve(&config)
}

fn command_train_pgn(args: &[String]) -> Result<(), String> {
    let pgn_path = flag_value(args, "--pgn")
        .ok_or_else(|| "train-pgn requires --pgn FILE_OR_DIR".to_string())?;
    let dir = PathBuf::from(flag_value(args, "--dir").unwrap_or_else(|| "runs/gm".to_string()));
    let epochs = parse_flag::<usize>(args, "--epochs")?.unwrap_or(4);
    let lr = parse_flag::<f64>(args, "--lr")?.unwrap_or(1.0);
    let temp = parse_flag::<f64>(args, "--temp")?.unwrap_or(400.0);
    let score_weight = parse_flag::<f64>(args, "--score-weight")?.unwrap_or(0.5);
    let batch = parse_flag::<usize>(args, "--batch")?.unwrap_or(1);
    let label_depth = parse_flag::<u8>(args, "--label-depth")?.unwrap_or(0);
    let label_movetime = parse_flag::<u64>(args, "--label-movetime")?;
    let max_positions = parse_flag::<usize>(args, "--max-positions")?.unwrap_or(0);
    let threads = parse_flag::<usize>(args, "--threads")?.unwrap_or(0);
    let seed = parse_flag::<u64>(args, "--seed")?.unwrap_or(1);
    if epochs == 0 {
        return Err("--epochs must be positive".to_string());
    }
    if !(lr > 0.0) || !lr.is_finite() {
        return Err("--lr must be a positive finite number".to_string());
    }
    if !(temp > 0.0) || !temp.is_finite() {
        return Err("--temp must be a positive finite number".to_string());
    }
    if !(0.0..=1.0).contains(&score_weight) || !score_weight.is_finite() {
        return Err("--score-weight must be between 0 and 1".to_string());
    }
    if batch == 0 {
        return Err("--batch must be positive".to_string());
    }
    if label_depth > 64 {
        return Err("--label-depth must be at most 64".to_string());
    }
    if label_movetime == Some(0) {
        return Err("--label-movetime must be positive".to_string());
    }
    let label_limits = if let Some(ms) = label_movetime {
        Some(SearchLimits::from_movetime(ms))
    } else if label_depth > 0 {
        Some(SearchLimits::from_depth(label_depth))
    } else {
        None
    };
    let start_eval = match flag_value(args, "--init") {
        Some(path) => Evaluator::load(Path::new(&path))
            .map_err(|err| format!("load init weights {path}: {err}"))?,
        None => Evaluator::embedded(),
    };
    let start_policy = match flag_value(args, "--init-policy") {
        Some(path) => Policy::load(Path::new(&path))
            .map_err(|err| format!("load init policy {path}: {err}"))?,
        None => Policy::embedded(),
    };
    let mut data = read_pgn_path(Path::new(&pgn_path))?;
    let config = TrainConfig {
        epochs,
        learning_rate: lr,
        temperature: temp,
        score_weight,
        batch_size: batch,
        seed,
    };
    println!(
        "[pgn] games={} moves={} skipped={} samples={} policy_samples={}",
        data.games,
        data.moves,
        data.skipped_games,
        data.samples.len(),
        data.policy_samples.len()
    );
    if let Some(limits) = &label_limits {
        let labeled = label_with_search(
            &mut data,
            &start_eval,
            &start_policy,
            limits,
            max_positions,
            threads,
        );
        println!(
            "[pgn] search-labeled {labeled} positions ({}), score_weight={score_weight}",
            if let Some(ms) = limits.movetime {
                format!("movetime {ms}ms")
            } else {
                format!("depth {}", limits.depth.unwrap_or(1))
            }
        );
        if labeled == 0 {
            return Err("search labeling produced no positions".to_string());
        }
    }
    let evaluator = train_nnue(&data.samples, &start_eval, &config);
    let policy = train_policy(&data.policy_samples, &start_policy, &config);
    let weights_path = dir.join("weights/pgn.bin");
    let policy_path = dir.join("policy/pgn.bin");
    evaluator
        .save(&weights_path)
        .map_err(|err| format!("save pgn weights {}: {err}", weights_path.display()))?;
    policy
        .save(&policy_path)
        .map_err(|err| format!("save pgn policy {}: {err}", policy_path.display()))?;
    write_samples(&dir.join("data/pgn.bin"), &data.samples)
        .map_err(|err| format!("save pgn data: {err}"))?;
    write_policy_samples(&dir.join("data/policy-pgn.bin"), &data.policy_samples)
        .map_err(|err| format!("save pgn policy data: {err}"))?;
    println!(
        "[pgn] saved {} and {} (data in {})",
        weights_path.display(),
        policy_path.display(),
        dir.join("data").display()
    );
    Ok(())
}

fn print_usage() {
    println!("Lume lab");
    println!("  lume-lab perft [--depth N] [--fen \"FEN\"]");
    println!("  lume-lab match [--games N] [--depth D | --movetime MS | --nodes N]");
    println!("                  [--opening-plies K] [--seed S] [--max-plies M]");
    println!("  lume-lab arena --a CMD --b CMD [--a-option NAME=VALUE] [--b-option NAME=VALUE]");
    println!("                  [--games N (even)] [--depth D | --movetime MS | --nodes N]");
    println!("                  [--opening-plies K] [--seed S] [--max-plies M]");
    println!("  lume-lab evolve [--dir PATH] [--generations A] [--games G] [--threads T]");
    println!("                  (--threads 0 uses all CPU cores; rerun same --dir to resume)");
    println!("                  [--depth D | --movetime MS | --nodes N] [--opening-plies K]");
    println!("                  [--max-plies M] [--replay R] [--explore PERMILLE]");
    println!("                  [--epochs E] [--lr L] [--temp T] [--score-weight W] [--batch B]");
    println!("                  [--min-pairs P] [--max-pairs P] [--anchor-pairs P]");
    println!("                  [--z Z] [--anchor-z Z] [--seed S]");
    println!("                  [--init WEIGHTS.bin] [--init-policy POLICY.bin]");
    println!("                  rerun with the same --dir to resume from state.txt");
    println!("  lume-lab train-pgn --pgn FILE_OR_DIR --dir PATH [--epochs E] [--lr L]");
    println!("                  [--temp T] [--score-weight W] [--batch B] [--seed S]");
    println!("                  [--label-depth D | --label-movetime MS] [--max-positions N]");
    println!("                  [--threads T] [--init W.bin] [--init-policy P.bin]");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        process::exit(2);
    }
    let result = match args[0].as_str() {
        "perft" => command_perft(&args[1..]),
        "match" => command_match(&args[1..]),
        "arena" => command_arena(&args[1..]),
        "evolve" => command_evolve(&args[1..]),
        "train-pgn" => command_train_pgn(&args[1..]),
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        other => Err(format!("unknown command: {other}")),
    };
    if let Err(err) = result {
        eprintln!("error: {err}");
        process::exit(1);
    }
}
