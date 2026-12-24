# Lume

Chess engine in pure Rust. The long-term goal is a Stockfish-style engine
(alpha-beta search, transposition table, self-play trained NNUE, UCI) built from
scratch, with evaluation weights that evolve through gated self-play.

## Status: Phase 2

- `crates/core` (`lume-core`): full legal chess rules, FEN, Zobrist hashing,
  make/unmake, repetition/50-move/insufficient-material helpers, perft.
- `crates/engine` (`lume-engine`): alpha-beta search with iterative deepening,
  quiescence, transposition table, killer/history move ordering, time management,
  trainable linear evaluation (piece x square weights, versioned `.bin` files),
  UCI binary `lume` with `setoption name EvalFile value <weights.bin>`.
- `crates/lab` (`lume-lab`): `perft`, Rust-native `match` runner, and a
  self-play evolution loop:
  1. self-play games with randomized openings (parallel threads),
  2. logistic-regression training on game outcomes with replay buffer,
  3. paired-color gate against the current champion, then an anchor check,
  4. resumable `state.txt`, versioned weights (`weights/gen-NNNN.bin`), logs and
     training data per attempt.

All builds and tests run in GitHub Actions; see `.github/workflows/ci.yml`.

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

# Evolution loop (resumable; rerun the same command to continue from state.txt)
./target/release/lume-lab evolve --dir runs/demo --generations 3 --games 24 \
  --depth 4 --opening-plies 4 --max-plies 160 --threads 4 --seed 1

# UCI engine, with trained weights
printf 'uci\nsetoption name EvalFile value runs/demo/weights/gen-0000.bin\nisready\nposition startpos\ngo depth 3\n' | ./target/release/lume
```

Engine identity over UCI: `id name Lume 0.1.0`. `evolve` only promotes a
candidate to champion after it passes the champion gate and the anchor gate; the
engine never learns online during play.

## Roadmap

1. Phase 1: rules, perft, search, UCI, match runner.
2. Phase 2 (current): trainable linear/PSQT evaluation, self-play data,
   promotion gate, resumable `evolve`.
3. Phase 3: small quantized NNUE trained in Rust, same loop.
4. Phase 4: deeper-search teacher, learned move ordering, optional GPU backend.
