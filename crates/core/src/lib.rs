//! Complete chess rules for the Lume engine: board, movegen, FEN, make/unmake, perft.

mod board;
mod movegen;
mod types;

pub use board::{Board, Castling, NullUndo, Undo};
pub use types::{Color, Move, Piece, PieceKind};

/// Count legal leaf nodes up to `depth`.
pub fn perft(board: &mut Board, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let moves = board.legal_moves_mut();
    if depth == 1 {
        return moves.len() as u64;
    }
    let mut nodes = 0;
    for mv in moves {
        let undo = board.make_move(mv);
        nodes += perft(board, depth - 1);
        board.unmake_move(mv, undo);
    }
    nodes
}
