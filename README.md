# Lume

Chess engine in pure Rust. The long-term goal is a Stockfish-style engine
(alpha-beta search, transposition table, self-play trained NNUE, UCI) built from
scratch, with evaluation weights that evolve through gated self-play.

## Status: Phase 3

- `crates/core` (`lume-core`): full legal chess rules, FEN, Zobrist hashing,
  make/unmake, repetition/50-move/insufficient-material helpers, perft.
- `crates/engine` (`lume-engine`): alpha-beta search with iterative deepening,
  quiescence, transposition table, killer/history move ordering, time management,
  small quantized king-relative NNUE (384-weight piece-square skip connection +
  16 hidden units over 49152 sparse `king x piece-slot x square` inputs,
  quantized `i16`/`i32` inference), UCI binary `lume` with
  `setoption name EvalFile value <weights.bin>`.
- `crates/lab` (`lume-lab`): `perft`, Rust-native `match` runner, and a
  self-play evolution loop:
  1. self-play games with randomized openings (parallel threads),
  2. sparse logistic-regression training on side-to-move game outcomes with a
     replay buffer (linear skip + hidden layer, then quantization),
  3. paired-color gate against the current champion, then an anchor check,
  4. resumable `state.txt`, versioned weights (`weights/gen-NNNN.bin`), logs and
     training data per attempt.

The initial generation's linear skip is the handcrafted material + PST seed and
its hidden layer starts near zero, so generation 0 is the Phase 1/2 evaluator and
later generations grow it. All builds and tests run in GitHub Actions; see
`.github/workflows/ci.yml`.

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
2. Phase 2: trainable linear/PSQT evaluation, self-play data, promotion gate,
   resumable `evolve`.
3. Phase 3 (current): small quantized king-relative NNUE trained in Rust, same
   loop (`LUMEW002` weights files, `LUMED002` training data).
4. Phase 4: deeper-search teacher, learned move ordering, optional GPU backend.
