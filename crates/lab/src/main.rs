use std::process;
use std::time::Instant;

use lume_core::{perft, Board, Color, Move};
use lume_engine::{GameStatus, Position, SearchLimits, Searcher};

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next_u64() % n as u64) as usize
        }
    }
}

fn flag_value(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|arg| arg == flag)
        .and_then(|index| args.get(index + 1))
        .cloned()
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
    let depth = parse_flag::<u8>(args, "--depth")?;
    let movetime = parse_flag::<u64>(args, "--movetime")?;
    let nodes = parse_flag::<u64>(args, "--nodes")?;
    let limits = if let Some(ms) = movetime {
        SearchLimits::from_movetime(ms)
    } else if let Some(count) = nodes {
        SearchLimits::from_nodes(count)
    } else {
        SearchLimits::from_depth(depth.unwrap_or(4))
    };
    Ok(MatchConfig {
        games,
        limits,
        opening_plies: parse_flag::<usize>(args, "--opening-plies")?.unwrap_or(4),
        seed: parse_flag::<u64>(args, "--seed")?.unwrap_or(1),
        max_plies: parse_flag::<usize>(args, "--max-plies")?.unwrap_or(200),
    })
}

enum Outcome {
    WhiteWin,
    BlackWin,
    Draw,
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
        let mut rng = Rng(config.seed.wrapping_add((game as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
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
        let outcome = match status {
            GameStatus::Checkmate {
                winner: Color::White,
            } => {
                white_wins += 1;
                Outcome::WhiteWin
            }
            GameStatus::Checkmate {
                winner: Color::Black,
            } => {
                black_wins += 1;
                Outcome::BlackWin
            }
            _ => {
                draws += 1;
                Outcome::Draw
            }
        };
        let score = match outcome {
            Outcome::WhiteWin => "1-0",
            Outcome::BlackWin => "0-1",
            Outcome::Draw => "1/2-1/2",
        };
        println!(
            "game {}: {score} ({}, {plies} plies)",
            game + 1,
            status_text(status)
        );
    }

    let total = config.games.max(1) as f64;
    let score_pct = (white_wins as f64 + draws as f64 * 0.5) * 100.0 / total;
    println!(
        "result: +{white_wins} -{black_wins} ={draws} (white score {:.1}%)",
        score_pct
    );
    Ok(())
}

fn print_usage() {
    println!("Lume lab");
    println!("  lume-lab perft [--depth N] [--fen \"FEN\"]");
    println!("  lume-lab match [--games N] [--depth D | --movetime MS | --nodes N]");
    println!("                  [--opening-plies K] [--seed S] [--max-plies M]");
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
