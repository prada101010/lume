use lume_core::{Board, Color, Move};

/// Game position with hash history for repetition detection.
#[derive(Clone)]
pub struct Position {
    pub board: Board,
    pub history: Vec<u64>,
    pub moves: Vec<Move>,
    pub from_startpos: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GameStatus {
    Ongoing,
    Checkmate { winner: Color },
    Stalemate,
    FiftyMove,
    Threefold,
    InsufficientMaterial,
}

impl Position {
    pub fn startpos() -> Position {
        let board = Board::startpos();
        let hash = board.hash();
        Position {
            board,
            history: vec![hash],
            moves: Vec::new(),
            from_startpos: true,
        }
    }

    pub fn from_fen(fen: &str) -> Result<Position, String> {
        let board = Board::from_fen(fen)?;
        let hash = board.hash();
        Ok(Position {
            board,
            history: vec![hash],
            moves: Vec::new(),
            from_startpos: false,
        })
    }

    pub fn apply(&mut self, mv: Move) {
        self.board.make_move(mv);
        self.history.push(self.board.hash());
        self.moves.push(mv);
    }

    pub fn apply_uci(&mut self, text: &str) -> Result<Move, String> {
        let mv = self
            .board
            .parse_uci_move(text)
            .ok_or_else(|| format!("langkah tidak legal: {text}"))?;
        self.apply(mv);
        Ok(mv)
    }

    pub fn repetition_count(&self) -> usize {
        let key = *self.history.last().unwrap_or(&0);
        self.history.iter().filter(|&&h| h == key).count()
    }

    /// Game-rule status of the current position (not for search).
    pub fn status(&self) -> GameStatus {
        let legal = self.board.legal_moves();
        if legal.is_empty() {
            return if self.board.in_check(self.board.turn) {
                GameStatus::Checkmate {
                    winner: self.board.turn.opposite(),
                }
            } else {
                GameStatus::Stalemate
            };
        }
        if self.board.halfmove >= 100 {
            return GameStatus::FiftyMove;
        }
        if self.repetition_count() >= 3 {
            return GameStatus::Threefold;
        }
        if self.board.is_insufficient_material() {
            return GameStatus::InsufficientMaterial;
        }
        GameStatus::Ongoing
    }
}
