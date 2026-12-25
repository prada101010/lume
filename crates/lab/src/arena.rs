use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use lume_core::{Color, Move};
use lume_engine::{GameStatus, Position, SearchLimits};

use crate::evolve::random_opening;
use crate::rng::Rng;

const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

pub struct ArenaConfig {
    pub engine_a: String,
    pub engine_b: String,
    pub a_options: Vec<String>,
    pub b_options: Vec<String>,
    pub games: usize,
    pub limits: SearchLimits,
    pub opening_plies: usize,
    pub max_plies: usize,
    pub seed: u64,
}

struct UciEngine {
    label: String,
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl UciEngine {
    fn spawn(command: &str, options: &[String]) -> Result<UciEngine, String> {
        let parts: Vec<&str> = command.split_whitespace().collect();
        if parts.is_empty() {
            return Err("empty engine command".to_string());
        }
        let mut process = Command::new(parts[0]);
        process
            .args(&parts[1..])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let mut child = process
            .spawn()
            .map_err(|err| format!("spawn '{}': {err}", parts[0]))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "engine stdin unavailable".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "engine stdout unavailable".to_string())?;
        let mut engine = UciEngine {
            label: command.to_string(),
            child,
            stdin,
            stdout: BufReader::new(stdout),
        };
        engine.send("uci")?;
        engine.wait_for("uciok")?;
        for option in options {
            let (name, value) = option
                .split_once('=')
                .ok_or_else(|| format!("option must be NAME=VALUE: {option}"))?;
            engine.send(&format!(
                "setoption name {} value {}",
                name.trim(),
                value.trim()
            ))?;
        }
        engine.send("isready")?;
        engine.wait_for("readyok")?;
        Ok(engine)
    }

    fn send(&mut self, line: &str) -> Result<(), String> {
        writeln!(self.stdin, "{line}")
            .map_err(|err| format!("write to {}: {err}", self.label))?;
        self.stdin
            .flush()
            .map_err(|err| format!("flush {}: {err}", self.label))
    }

    fn read_line(&mut self) -> Result<String, String> {
        let mut line = String::new();
        let n = self
            .stdout
            .read_line(&mut line)
            .map_err(|err| format!("read from {}: {err}", self.label))?;
        if n == 0 {
            return Err(format!("{} closed stdout", self.label));
        }
        Ok(line.trim().to_string())
    }

    fn wait_for(&mut self, token: &str) -> Result<(), String> {
        loop {
            let line = self.read_line()?;
            if line == token {
                return Ok(());
            }
        }
    }

    fn new_game(&mut self) -> Result<(), String> {
        self.send("ucinewgame")?;
        self.send("isready")?;
        self.wait_for("readyok")
    }

    fn best_move(&mut self, position: &Position, limits: &SearchLimits) -> Result<Move, String> {
        let mut command = String::from("position startpos");
        if !position.moves.is_empty() {
            command.push_str(" moves");
            for mv in &position.moves {
                command.push(' ');
                command.push_str(&mv.to_uci());
            }
        }
        self.send(&command)?;
        let go = if let Some(ms) = limits.movetime {
            format!("go movetime {ms}")
        } else if let Some(depth) = limits.depth {
            format!("go depth {depth}")
        } else if let Some(nodes) = limits.nodes {
            format!("go nodes {nodes}")
        } else if limits.infinite {
            "go infinite".to_string()
        } else {
            "go depth 4".to_string()
        };
        self.send(&go)?;
        loop {
            let line = self.read_line()?;
            let mut tokens = line.split_whitespace();
            if tokens.next() != Some("bestmove") {
                continue;
            }
            let text = tokens.next().unwrap_or("");
            if text.is_empty() || text == "0000" || text == "(none)" {
                return Ok(Move::NONE);
            }
            return position
                .board
                .parse_uci_move(text)
                .ok_or_else(|| format!("{} returned illegal move '{text}'", self.label));
        }
    }
}

impl Drop for UciEngine {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Outcome {
    AWin,
    BWin,
    Draw,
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

fn play_game(
    engine_a: &mut UciEngine,
    engine_b: &mut UciEngine,
    a_white: bool,
    opening: &[Move],
    limits: &SearchLimits,
    max_plies: usize,
) -> Result<(Outcome, GameStatus, usize), String> {
    engine_a.new_game()?;
    engine_b.new_game()?;
    let mut position = Position::startpos();
    for &mv in opening {
        position.apply(mv);
    }
    let mut plies = opening.len();
    while plies < max_plies && position.status() == GameStatus::Ongoing {
        let a_turn = (position.board.turn == Color::White) == a_white;
        let mv = if a_turn {
            engine_a.best_move(&position, limits)?
        } else {
            engine_b.best_move(&position, limits)?
        };
        if mv == Move::NONE {
            if position.board.legal_moves().is_empty() {
                break;
            }
            return Err("engine returned no move in an ongoing position".to_string());
        }
        if !position.board.legal_moves().contains(&mv) {
            return Err(format!("illegal move {mv} in arena position"));
        }
        position.apply(mv);
        plies += 1;
    }
    let status = position.status();
    let outcome = match status {
        GameStatus::Checkmate {
            winner: Color::White,
        } => {
            if a_white {
                Outcome::AWin
            } else {
                Outcome::BWin
            }
        }
        GameStatus::Checkmate {
            winner: Color::Black,
        } => {
            if a_white {
                Outcome::BWin
            } else {
                Outcome::AWin
            }
        }
        _ => Outcome::Draw,
    };
    Ok((outcome, status, plies))
}

fn elo_diff(score: f64) -> f64 {
    if score <= 0.0 {
        -999.0
    } else if score >= 1.0 {
        999.0
    } else {
        -400.0 * ((1.0 - score) / score).log10()
    }
}

pub fn run_arena(config: &ArenaConfig) -> Result<(), String> {
    let mut engine_a = UciEngine::spawn(&config.engine_a, &config.a_options)?;
    let mut engine_b = UciEngine::spawn(&config.engine_b, &config.b_options)?;
    let pairs = config.games / 2;
    let mut a_wins = 0usize;
    let mut b_wins = 0usize;
    let mut draws = 0usize;
    let mut game_number = 0usize;

    for pair in 0..pairs {
        let mut rng = Rng::new(
            config
                .seed
                .wrapping_add((pair as u64).wrapping_mul(GOLDEN)),
        );
        let opening_len = config.opening_plies.min(config.max_plies);
        let (opening, opening_name) = random_opening(&mut rng, opening_len, opening_len);
        for a_white in [true, false] {
            game_number += 1;
            let (outcome, status, plies) = play_game(
                &mut engine_a,
                &mut engine_b,
                a_white,
                &opening,
                &config.limits,
                config.max_plies,
            )?;
            let result = match outcome {
                Outcome::AWin => {
                    a_wins += 1;
                    "A win"
                }
                Outcome::BWin => {
                    b_wins += 1;
                    "B win"
                }
                Outcome::Draw => {
                    draws += 1;
                    "draw"
                }
            };
            println!(
                "[arena] game {game_number}/{}: {result} ({}, {plies} plies, A white={a_white}, opening={opening_name})",
                config.games,
                status_text(status)
            );
        }
    }

    let score = (a_wins as f64 + draws as f64 * 0.5) / config.games as f64;
    println!(
        "[arena] A vs B: +{a_wins} -{b_wins} ={draws}, A score {:.1}%, Elo diff {:+.0}",
        score * 100.0,
        elo_diff(score)
    );
    Ok(())
}
