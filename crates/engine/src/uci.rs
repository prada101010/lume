use std::io::{self, BufRead, Write};
use std::path::Path;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::mpsc::{self, Receiver, Sender};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::thread;

use lume_core::Move;
use lume_engine::{
    book_move, Evaluator, Policy, Position, SearchInfo, SearchLimits, Searcher, MATE, MATE_BOUND,
};

const ENGINE_NAME: &str = "Lume 0.1.0";
const AUTHOR: &str = "prada101010";

#[cfg(not(target_arch = "wasm32"))]
enum Command {
    SetPosition(Position),
    Clear,
    Go {
        limits: SearchLimits,
        stop: Arc<AtomicBool>,
    },
    SetEvaluator(Evaluator),
    SetPolicy(Policy),
    Quit,
}

fn send_line(line: &str) {
    let stdout = io::stdout();
    let mut out = stdout.lock();
    let _ = writeln!(out, "{line}");
    let _ = out.flush();
}

fn score_text(score: i32) -> String {
    if score >= MATE_BOUND {
        let plies = (MATE - score).max(1);
        format!("mate {}", (plies + 1) / 2)
    } else if score <= -MATE_BOUND {
        let plies = (MATE + score).max(1);
        format!("mate -{}", (plies + 1) / 2)
    } else {
        format!("cp {score}")
    }
}

fn print_info(info: &SearchInfo) {
    let nps = if info.time_ms > 0 {
        info.nodes.saturating_mul(1000) / info.time_ms
    } else {
        info.nodes.saturating_mul(1000)
    };
    let mut line = format!(
        "info depth {} score {} nodes {} time {} nps {}",
        info.depth,
        score_text(info.score),
        info.nodes,
        info.time_ms,
        nps
    );
    if !info.pv.is_empty() {
        line.push_str(" pv");
        for mv in &info.pv {
            line.push(' ');
            line.push_str(&mv.to_uci());
        }
    }
    send_line(&line);
}

fn default_searcher() -> Searcher {
    let mut searcher = Searcher::new();
    searcher.set_evaluator(Evaluator::embedded());
    searcher.set_policy(Policy::embedded());
    searcher
}

#[cfg(not(target_arch = "wasm32"))]
fn worker_loop(rx: Receiver<Command>) {
    let mut searcher = default_searcher();
    let mut position = Position::startpos();
    while let Ok(command) = rx.recv() {
        match command {
            Command::SetPosition(pos) => position = pos,
            Command::Clear => searcher.clear(),
            Command::SetEvaluator(evaluator) => {
                searcher.set_evaluator(evaluator);
                searcher.clear();
            }
            Command::SetPolicy(policy) => {
                searcher.set_policy(policy);
                searcher.clear();
            }
            Command::Go { limits, stop } => {
                let reply = if position.from_startpos {
                    book_move(&position.moves)
                } else {
                    None
                };
                if let Some((mv, name)) = reply {
                    send_line(&format!("info string opening {name}"));
                    send_line(&format!("bestmove {}", mv.to_uci()));
                    continue;
                }
                let result = searcher.search(&position, &limits, stop, |info| print_info(info));
                if result.best_move == Move::NONE {
                    send_line("info string no legal moves");
                    send_line("bestmove 0000");
                } else {
                    send_line(&format!("bestmove {}", result.best_move.to_uci()));
                }
            }
            Command::Quit => break,
        }
    }
}

fn parse_position(tokens: &[&str]) -> Result<Position, String> {
    if tokens.is_empty() {
        return Err("missing position mode".to_string());
    }
    let (mut position, mode_start) = if tokens[0] == "startpos" {
        (Position::startpos(), 1)
    } else if tokens[0] == "fen" {
        let end = tokens.iter().position(|&t| t == "moves").unwrap_or(tokens.len());
        if end < 7 {
            return Err("incomplete FEN".to_string());
        }
        let fen = tokens[1..end].join(" ");
        (Position::from_fen(&fen)?, end)
    } else {
        return Err(format!("unknown position mode: {}", tokens[0]));
    };

    if mode_start < tokens.len() {
        if tokens[mode_start] != "moves" {
            return Err(format!("expected 'moves', got '{}'", tokens[mode_start]));
        }
        for text in &tokens[mode_start + 1..] {
            position.apply_uci(text)?;
        }
    }
    Ok(position)
}

fn parse_go(tokens: &[&str]) -> SearchLimits {
    let mut limits = SearchLimits::default();
    let mut i = 0;
    while i < tokens.len() {
        match tokens[i] {
            "depth" => {
                if let Some(value) = tokens.get(i + 1).and_then(|v| v.parse::<u8>().ok()) {
                    limits.depth = Some(value);
                }
                i += 2;
            }
            "nodes" => {
                if let Some(value) = tokens.get(i + 1).and_then(|v| v.parse::<u64>().ok()) {
                    limits.nodes = Some(value);
                }
                i += 2;
            }
            "movetime" => {
                if let Some(value) = tokens.get(i + 1).and_then(|v| v.parse::<u64>().ok()) {
                    limits.movetime = Some(value);
                }
                i += 2;
            }
            "wtime" => {
                limits.wtime = tokens.get(i + 1).and_then(|v| v.parse::<u64>().ok());
                i += 2;
            }
            "btime" => {
                limits.btime = tokens.get(i + 1).and_then(|v| v.parse::<u64>().ok());
                i += 2;
            }
            "winc" => {
                limits.winc = tokens.get(i + 1).and_then(|v| v.parse::<u64>().ok());
                i += 2;
            }
            "binc" => {
                limits.binc = tokens.get(i + 1).and_then(|v| v.parse::<u64>().ok());
                i += 2;
            }
            "movestogo" => {
                limits.movestogo = tokens.get(i + 1).and_then(|v| v.parse::<u32>().ok());
                i += 2;
            }
            "infinite" | "ponder" => {
                limits.infinite = true;
                i += 1;
            }
            "searchmoves" => break,
            _ => i += 1,
        }
    }
    limits
}

#[cfg(not(target_arch = "wasm32"))]
fn stop_search(current: &mut Option<Arc<AtomicBool>>) {
    if let Some(flag) = current.take() {
        flag.store(true, Ordering::Relaxed);
    }
}

fn load_evaluator(value: &str) -> Result<Evaluator, String> {
    if value.is_empty() || value == "<embedded>" || value.eq_ignore_ascii_case("embedded") {
        Ok(Evaluator::embedded())
    } else if value == "handcrafted" || value == "<internal>" {
        Ok(Evaluator::handcrafted())
    } else {
        Evaluator::load(Path::new(value)).map_err(|err| err.to_string())
    }
}

fn load_policy(value: &str) -> Result<Policy, String> {
    if value.is_empty() || value == "<embedded>" || value.eq_ignore_ascii_case("embedded") {
        Ok(Policy::embedded())
    } else if value == "zero" || value == "<internal>" {
        Ok(Policy::zero())
    } else {
        Policy::load(Path::new(value)).map_err(|err| err.to_string())
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn handle_setoption(
    tokens: &[&str],
    tx: &Sender<Command>,
    current_stop: &mut Option<Arc<AtomicBool>>,
) {
    if tokens.len() < 3
        || !tokens[0].eq_ignore_ascii_case("name")
        || !tokens[2].eq_ignore_ascii_case("value")
    {
        return;
    }
    let option = tokens[1];
    let value = tokens[3..].join(" ");
    if option.eq_ignore_ascii_case("EvalFile") {
        stop_search(current_stop);
        match load_evaluator(&value) {
            Ok(evaluator) => {
                let _ = tx.send(Command::SetEvaluator(evaluator));
                send_line(&format!("info string EvalFile loaded: {value}"));
            }
            Err(err) => send_line(&format!("info string EvalFile error: {err}")),
        }
    } else if option.eq_ignore_ascii_case("PolicyFile") {
        stop_search(current_stop);
        match load_policy(&value) {
            Ok(policy) => {
                let _ = tx.send(Command::SetPolicy(policy));
                send_line(&format!("info string PolicyFile loaded: {value}"));
            }
            Err(err) => send_line(&format!("info string PolicyFile error: {err}")),
        }
    }
}

#[cfg(target_arch = "wasm32")]
fn handle_setoption(tokens: &[&str], searcher: &mut Searcher) {
    if tokens.len() < 3
        || !tokens[0].eq_ignore_ascii_case("name")
        || !tokens[2].eq_ignore_ascii_case("value")
    {
        return;
    }
    let option = tokens[1];
    let value = tokens[3..].join(" ");
    if option.eq_ignore_ascii_case("EvalFile") {
        match load_evaluator(&value) {
            Ok(evaluator) => {
                searcher.set_evaluator(evaluator);
                searcher.clear();
                send_line(&format!("info string EvalFile loaded: {value}"));
            }
            Err(err) => send_line(&format!("info string EvalFile error: {err}")),
        }
    } else if option.eq_ignore_ascii_case("PolicyFile") {
        match load_policy(&value) {
            Ok(policy) => {
                searcher.set_policy(policy);
                searcher.clear();
                send_line(&format!("info string PolicyFile loaded: {value}"));
            }
            Err(err) => send_line(&format!("info string PolicyFile error: {err}")),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    let (tx, rx): (Sender<Command>, Receiver<Command>) = mpsc::channel();
    let worker = thread::spawn(move || worker_loop(rx));
    let mut current_stop: Option<Arc<AtomicBool>> = None;

    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.is_empty() {
            continue;
        }
        match tokens[0] {
            "uci" => {
                send_line(&format!("id name {ENGINE_NAME}"));
                send_line(&format!("id author {AUTHOR}"));
                send_line("option name EvalFile type string default <embedded>");
                send_line("option name PolicyFile type string default <embedded>");
                send_line("uciok");
            }
            "isready" => send_line("readyok"),
            "ucinewgame" => {
                stop_search(&mut current_stop);
                let _ = tx.send(Command::Clear);
            }
            "position" => {
                stop_search(&mut current_stop);
                match parse_position(&tokens[1..]) {
                    Ok(pos) => {
                        let _ = tx.send(Command::SetPosition(pos));
                    }
                    Err(err) => send_line(&format!("info string position error: {err}")),
                }
            }
            "go" => {
                stop_search(&mut current_stop);
                let limits = parse_go(&tokens[1..]);
                let stop = Arc::new(AtomicBool::new(false));
                current_stop = Some(stop.clone());
                let _ = tx.send(Command::Go { limits, stop });
            }
            "setoption" => handle_setoption(&tokens[1..], &tx, &mut current_stop),
            "stop" => stop_search(&mut current_stop),
            "quit" => {
                stop_search(&mut current_stop);
                let _ = tx.send(Command::Quit);
                break;
            }
            _ => {}
        }
    }
    stop_search(&mut current_stop);
    let _ = tx.send(Command::Quit);
    let _ = worker.join();
}

#[cfg(target_arch = "wasm32")]
fn main() {
    let mut searcher = default_searcher();
    let mut position = Position::startpos();
    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.is_empty() {
            continue;
        }
        match tokens[0] {
            "uci" => {
                send_line(&format!("id name {ENGINE_NAME}"));
                send_line(&format!("id author {AUTHOR}"));
                send_line("option name EvalFile type string default <embedded>");
                send_line("option name PolicyFile type string default <embedded>");
                send_line("uciok");
            }
            "isready" => send_line("readyok"),
            "ucinewgame" => searcher.clear(),
            "position" => match parse_position(&tokens[1..]) {
                Ok(pos) => position = pos,
                Err(err) => send_line(&format!("info string position error: {err}")),
            },
            "go" => {
                let limits = parse_go(&tokens[1..]);
                let reply = if position.from_startpos {
                    book_move(&position.moves)
                } else {
                    None
                };
                if let Some((mv, name)) = reply {
                    send_line(&format!("info string opening {name}"));
                    send_line(&format!("bestmove {}", mv.to_uci()));
                    continue;
                }
                let result = searcher.search_local(&position, &limits, print_info);
                if result.best_move == Move::NONE {
                    send_line("info string no legal moves");
                    send_line("bestmove 0000");
                } else {
                    send_line(&format!("bestmove {}", result.best_move.to_uci()));
                }
            }
            "setoption" => handle_setoption(&tokens[1..], &mut searcher),
            "quit" => break,
            _ => {}
        }
    }
}
