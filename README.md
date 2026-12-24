# Lume

Chess engine in pure Rust. The long-term goal is a Stockfish-style engine
(alpha-beta search, transposition table, self-play trained NNUE, UCI) built from
scratch, with evaluation weights that evolve through gated self-play.

## Status: Phase 1

- `crates/core` (`lume-core`): full legal chess rules, FEN, Zobrist hashing,
  make/unmake, repetition/50-move/insufficient-material helpers, perft.
- `crates/engine` (`lume-engine`): alpha-beta search with iterative deepening,
  quiescence, transposition table, killer/history move ordering, time management,
  material + piece-square evaluation, UCI binary `lume`.
- `crates/lab` (`lume-lab`): `perft` and Rust-native `match` runner.

Training/self-play evolution is not implemented yet. All builds and tests run in
GitHub Actions; see `.github/workflows/ci.yml`.

## Build and test

```sh
cargo test --workspace
cargo build --workspace --release
```

## Usage

```sh
# Perft
./target/release/lume-lab perft --depth 5
./target/release/lume-lab perft --depth 4 --fen "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"

# Self-play smoke match
./target/release/lume-lab match --games 2 --depth 3 --opening-plies 4
./target/release/lume-lab match --games 4 --movetime 100 --opening-plies 4

# UCI engine
printf 'uci\nisready\nposition startpos\ngo depth 3\nquit\n' | ./target/release/lume
```

Engine identity over UCI: `id name Lume 0.1.0`.

## Roadmap

1. Phase 1 (current): rules, perft, search, UCI, match runner.
2. Phase 2: trainable linear/PSQT evaluation, self-play data, promotion gate,
   resumable `evolve`.
3. Phase 3: small quantized NNUE trained in Rust, same loop.
4. Phase 4: deeper-search teacher, learned move ordering, optional GPU backend.
