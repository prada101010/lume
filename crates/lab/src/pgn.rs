use std::fs;
use std::path::{Path, PathBuf};

use lume_core::{Board, Move};

use crate::data::{
    PolicySample, Sample, RESULT_BLACK_WIN, RESULT_DRAW, RESULT_WHITE_WIN,
};

#[derive(Default)]
pub struct PgnData {
    pub samples: Vec<Sample>,
    pub policy_samples: Vec<PolicySample>,
    pub games: usize,
    pub skipped_games: usize,
    pub moves: usize,
}

fn result_code(text: &str) -> Option<u8> {
    match text {
        "1-0" => Some(RESULT_WHITE_WIN),
        "0-1" => Some(RESULT_BLACK_WIN),
        "1/2-1/2" => Some(RESULT_DRAW),
        _ => None,
    }
}

fn strip_noise(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut comment_depth = 0usize;
    let mut variation_depth = 0usize;
    let mut line_comment = false;
    for c in input.chars() {
        if line_comment {
            if c == '\n' {
                line_comment = false;
                out.push('\n');
            }
            continue;
        }
        if comment_depth > 0 {
            if c == '}' {
                comment_depth -= 1;
            }
            continue;
        }
        if variation_depth > 0 {
            if c == '(' {
                variation_depth += 1;
            } else if c == ')' {
                variation_depth -= 1;
            }
            continue;
        }
        match c {
            '{' => comment_depth = 1,
            ';' => line_comment = true,
            '(' => variation_depth = 1,
            '}' | ')' => {}
            _ => out.push(c),
        }
    }
    out
}

#[derive(Default)]
struct Tags {
    result: Option<u8>,
    fen: Option<String>,
}

fn parse_tag(line: &str, tags: &mut Tags) {
    let Some(close) = line.find(']') else {
        return;
    };
    let content = &line[1..close];
    let mut parts = content.splitn(2, ' ');
    let key = parts.next().unwrap_or("").trim();
    let value = parts.next().unwrap_or("").trim().trim_matches('"');
    match key {
        "Result" => tags.result = result_code(value),
        "FEN" => tags.fen = Some(value.to_string()),
        _ => {}
    }
}

fn parse_game(tags: &Tags, movetext: &str, data: &mut PgnData) {
    let mut board = match &tags.fen {
        Some(fen) => match Board::from_fen(fen) {
            Ok(board) => board,
            Err(_) => {
                data.skipped_games += 1;
                return;
            }
        },
        None => Board::startpos(),
    };
    let mut pending: Vec<(Board, Move)> = Vec::new();
    let mut result = None;
    for raw in movetext.split_whitespace() {
        let token = raw.trim();
        if token.is_empty() {
            continue;
        }
        if let Some(code) = result_code(token) {
            result = Some(code);
            break;
        }
        if token.starts_with('$') || token.eq_ignore_ascii_case("e.p.") {
            continue;
        }
        if token.chars().all(|c| matches!(c, '=' | '+' | '-' | '!' | '?' | '/')) {
            continue;
        }
        let san = token.trim_start_matches(|c: char| c.is_ascii_digit() || c == '.');
        if san.is_empty() {
            continue;
        }
        let Some(mv) = board.parse_san_move(san) else {
            data.skipped_games += 1;
            return;
        };
        pending.push((board.clone(), mv));
        board.make_move(mv);
    }
    let Some(code) = result.or(tags.result) else {
        data.skipped_games += 1;
        return;
    };
    data.games += 1;
    for (board, mv) in pending {
        data.samples.push(Sample::from_board(&board, code));
        data.policy_samples.push(PolicySample {
            fen: board.to_fen(),
            mv,
        });
        data.moves += 1;
    }
}

pub fn parse_pgn_text(text: &str, data: &mut PgnData) {
    let clean = strip_noise(text);
    let mut tags = Tags::default();
    let mut movetext = String::new();
    for line in clean.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('[') {
            if !movetext.trim().is_empty() {
                parse_game(&tags, &movetext, data);
                tags = Tags::default();
                movetext.clear();
            }
            parse_tag(trimmed, &mut tags);
        } else {
            movetext.push_str(trimmed);
            movetext.push(' ');
        }
    }
    if !movetext.trim().is_empty() {
        parse_game(&tags, &movetext, data);
    }
}

pub fn read_pgn_path(path: &Path) -> Result<PgnData, String> {
    let mut files: Vec<PathBuf> = Vec::new();
    if path.is_dir() {
        let entries = fs::read_dir(path)
            .map_err(|err| format!("read pgn dir {}: {err}", path.display()))?;
        for entry in entries {
            let entry = entry.map_err(|err| format!("read pgn dir entry: {err}"))?;
            let file_path = entry.path();
            if file_path.extension().and_then(|ext| ext.to_str()).map(|ext| ext.eq_ignore_ascii_case("pgn")).unwrap_or(false) {
                files.push(file_path);
            }
        }
        files.sort();
    } else {
        files.push(path.to_path_buf());
    }
    let mut data = PgnData::default();
    for file in files {
        let text = fs::read_to_string(&file)
            .map_err(|err| format!("read pgn {}: {err}", file.display()))?;
        parse_pgn_text(&text, &mut data);
    }
    if data.games == 0 {
        return Err(format!("no valid PGN games found in {}", path.display()));
    }
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_pgn_moves_and_result() {
        let pgn = "[Event \"t\"]\n[Result \"1-0\"]\n\n1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 1-0\n";
        let mut data = PgnData::default();
        parse_pgn_text(pgn, &mut data);
        assert_eq!(data.games, 1);
        assert_eq!(data.moves, 6);
        assert_eq!(data.samples.len(), 6);
        assert_eq!(data.policy_samples.len(), 6);
    }

    #[test]
    fn skips_comments_variations_and_bad_games() {
        let pgn = "[Event \"t\"]\n[Result \"1/2-1/2\"]\n\n1. e4 {best by test} (1. d4 d5) 1... e5 2. Nf3 Nc6 1/2-1/2\n\n\
[Event \"bad\"]\n[Result \"1-0\"]\n\n1. e4 e5 2. Zz9 1-0\n";
        let mut data = PgnData::default();
        parse_pgn_text(pgn, &mut data);
        assert_eq!(data.games, 1);
        assert_eq!(data.skipped_games, 1);
        assert_eq!(data.moves, 4);
        assert_eq!(data.samples.len(), 4);
    }
}
