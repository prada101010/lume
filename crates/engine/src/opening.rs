use lume_core::{Board, Move};

/// Named opening line in UCI move notation.
pub struct OpeningLine {
    pub name: &'static str,
    pub moves: &'static [&'static str],
}

pub const OPENINGS: &[OpeningLine] = &[
    OpeningLine {
        name: "Italian Game",
        moves: &["e2e4", "e7e5", "g1f3", "b8c6", "f1c4"],
    },
    OpeningLine {
        name: "Ruy Lopez",
        moves: &["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"],
    },
    OpeningLine {
        name: "Scotch Game",
        moves: &["e2e4", "e7e5", "g1f3", "b8c6", "d2d4"],
    },
    OpeningLine {
        name: "Petrov Defense",
        moves: &["e2e4", "e7e5", "g1f3", "g8f6"],
    },
    OpeningLine {
        name: "Philidor Defense",
        moves: &["e2e4", "e7e5", "g1f3", "d7d6"],
    },
    OpeningLine {
        name: "Sicilian Najdorf",
        moves: &[
            "e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "a7a6",
        ],
    },
    OpeningLine {
        name: "Sicilian Dragon",
        moves: &[
            "e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "g7g6",
        ],
    },
    OpeningLine {
        name: "Sicilian Classical",
        moves: &[
            "e2e4", "c7c5", "g1f3", "b8c6", "d2d4", "c5d4", "f3d4", "g8f6",
        ],
    },
    OpeningLine {
        name: "French Defense",
        moves: &["e2e4", "e7e6", "d2d4", "d7d5"],
    },
    OpeningLine {
        name: "Caro-Kann Defense",
        moves: &["e2e4", "c7c6", "d2d4", "d7d5"],
    },
    OpeningLine {
        name: "Scandinavian Defense",
        moves: &["e2e4", "d7d5", "e4d5", "d8d5"],
    },
    OpeningLine {
        name: "Pirc Defense",
        moves: &["e2e4", "d7d6", "d2d4", "g8f6", "b1c3", "g7g6"],
    },
    OpeningLine {
        name: "Queen's Gambit Declined",
        moves: &["d2d4", "d7d5", "c2c4", "e7e6"],
    },
    OpeningLine {
        name: "Queen's Gambit Accepted",
        moves: &["d2d4", "d7d5", "c2c4", "d5c4"],
    },
    OpeningLine {
        name: "Slav Defense",
        moves: &["d2d4", "d7d5", "c2c4", "c7c6"],
    },
    OpeningLine {
        name: "King's Indian Defense",
        moves: &["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "f8g7"],
    },
    OpeningLine {
        name: "Nimzo-Indian Defense",
        moves: &["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4"],
    },
    OpeningLine {
        name: "Grunfeld Defense",
        moves: &["d2d4", "g8f6", "c2c4", "g7g6", "b1c3", "d7d5"],
    },
    OpeningLine {
        name: "London System",
        moves: &["d2d4", "d7d5", "g1f3", "g8f6", "c1f4"],
    },
    OpeningLine {
        name: "Catalan Opening",
        moves: &["d2d4", "g8f6", "c2c4", "e7e6", "g1f3", "d7d5", "g2g3"],
    },
    OpeningLine {
        name: "English Opening",
        moves: &["c2c4", "e7e5", "b1c3", "g8f6"],
    },
    OpeningLine {
        name: "Reti Opening",
        moves: &["g1f3", "d7d5", "c2c4", "e7e6"],
    },
    OpeningLine {
        name: "King's Indian Attack",
        moves: &["g1f3", "d7d5", "g2g3", "g8f6"],
    },
    OpeningLine {
        name: "Bird Opening",
        moves: &["f2f4", "d7d5", "g1f3", "g8f6"],
    },
    OpeningLine {
        name: "Mexican Defense",
        moves: &["d2d4", "g8f6", "c2c4", "b8c6"],
    },
    OpeningLine {
        name: "Four Knights Game",
        moves: &["e2e4", "e7e5", "g1f3", "b8c6", "b1c3", "g8f6"],
    },
    OpeningLine {
        name: "Vienna Game",
        moves: &["e2e4", "e7e5", "b1c3", "g8f6"],
    },
    OpeningLine {
        name: "King's Gambit",
        moves: &["e2e4", "e7e5", "f2f4", "e5f4"],
    },
    OpeningLine {
        name: "Alekhine Defense",
        moves: &["e2e4", "g8f6", "e4e5", "f6d5"],
    },
    OpeningLine {
        name: "Modern Defense",
        moves: &["e2e4", "g7g6", "d2d4", "f8g7"],
    },
    OpeningLine {
        name: "Dutch Defense",
        moves: &["d2d4", "f7f5", "c2c4", "g8f6"],
    },
    OpeningLine {
        name: "Benoni Defense",
        moves: &["d2d4", "c7c5", "d4d5", "e7e6"],
    },
    OpeningLine {
        name: "Queen's Indian Defense",
        moves: &["d2d4", "g8f6", "c2c4", "e7e6", "g1f3", "b7b6"],
    },
    OpeningLine {
        name: "Bogo-Indian Defense",
        moves: &["d2d4", "g8f6", "c2c4", "e7e6", "g1f3", "f8b4"],
    },
    OpeningLine {
        name: "Trompowsky Attack",
        moves: &["d2d4", "g8f6", "c1g5", "e7e6"],
    },
    OpeningLine {
        name: "Polish Opening",
        moves: &["b2b4", "e7e5", "c1b2", "b8c6"],
    },
    OpeningLine {
        name: "Nimzo-Larsen Attack",
        moves: &["b2b3", "d7d5", "c1b2", "g8f6"],
    },
    OpeningLine {
        name: "Benko Opening",
        moves: &["g2g3", "d7d5", "f1g2", "g8f6"],
    },
    OpeningLine {
        name: "Hungarian Opening",
        moves: &["g2g3", "d7d5", "f1g2", "c7c6"],
    },
];

/// Parse a named opening line into legal moves.
pub fn parse_line(line: &OpeningLine) -> Option<Vec<Move>> {
    let mut board = Board::startpos();
    let mut moves = Vec::with_capacity(line.moves.len());
    for &text in line.moves {
        let mv = board.parse_uci_move(text)?;
        board.make_move(mv);
        moves.push(mv);
    }
    Some(moves)
}

/// Name of the deepest known opening line matching the played move prefix.
pub fn classify(moves: &[Move]) -> Option<&'static str> {
    let mut best = None;
    let mut best_len = 0usize;
    for line in OPENINGS {
        let Some(parsed) = parse_line(line) else {
            continue;
        };
        if !moves.is_empty() && parsed.starts_with(moves) && moves.len() > best_len {
            best = Some(line.name);
            best_len = moves.len();
        }
    }
    best
}

/// Next book move and opening name if the current move history is a book prefix.
pub fn book_move(moves: &[Move]) -> Option<(Move, &'static str)> {
    for line in OPENINGS {
        let Some(parsed) = parse_line(line) else {
            continue;
        };
        if moves.len() < parsed.len() && parsed.starts_with(moves) {
            return Some((parsed[moves.len()], line.name));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_opening_lines_parse_and_roundtrip() {
        for line in OPENINGS {
            let moves = parse_line(line).expect("opening line must be legal");
            assert_eq!(classify(&moves), Some(line.name));
            assert!(book_move(&moves).is_none());
        }
    }

    #[test]
    fn book_move_follows_known_prefix() {
        let e4 = Board::startpos().parse_uci_move("e2e4").unwrap();
        let (reply, name) = book_move(&[e4]).expect("reply to e4");
        assert_eq!(reply.to_uci(), "e7e5");
        assert_eq!(name, "Italian Game");
    }
}
