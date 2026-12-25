# Lume

Chess engine in pure Rust. The long-term goal is a Stockfish-style engine
(alpha-beta search, transposition table, self-play trained NNUE, UCI) built from
scratch, with evaluation weights that evolve through gated self-play.

## Status: Phase 4

- `crates/core` (`lume-core`): full legal chess rules, FEN, Zobrist hashing,
  make/unmake, repetition/50-move/insufficient-material helpers, perft.
- `crates/engine` (`lume-engine`): alpha-beta search with iterative deepening,
  aspiration windows, PVS, null-move pruning, LMR, check extensions, SEE move
  ordering, SEE/delta pruning in quiescence, transposition table with depth/age
  replacement, and killer/heuristic/countermove/policy move ordering, time
  management, small quantized king-relative NNUE (384-weight piece-square skip connection +
  16 hidden units over 49152 sparse `king x piece-slot x square` inputs,
  quantized `i16`/`i32` inference), and a learned linear move-ordering policy
  (`LUMEP001`, 780 weights over piece/from/to/capture/promotion features) used in
  quiet-move ordering. UCI binary `lume` uses the tracked trained weights and
  policy by default (`<embedded>`), knows a built-in book of named openings, and
  still supports `setoption name EvalFile value <weights.bin>` and
  `setoption name PolicyFile value <policy.bin>` overrides.
- `crates/lab` (`lume-lab`): `perft`, Rust-native `match` runner, UCI `arena`
  benchmark harness, GM PGN trainer (`train-pgn`), and a self-play evolution loop:
  1. self-play games with named opening-book starts (39 lines, randomized line
     and book depth) plus a small per-mille chance of a weaker exploration move;
     each searched position yields an outcome + search-score sample and a
     teacher best-move policy label,
  2. sparse logistic-regression training for NNUE on blended WDL outcome and
     dense search-score targets (`--score-weight`, unlabeled samples use outcome
     only), mini-batch gradient accumulation (`--batch`), plus softmax
     distillation of teacher moves into the move-ordering policy, both with
     replay buffers,
  3. paired-color gate of the full candidate (NNUE + policy) against the current
     champion, then an anchor check,
  4. resumable `state.txt`, versioned weights (`weights/gen-NNNN.bin`) and
     policy (`policy/gen-NNNN.bin`), logs and training data per attempt.

The initial generation's linear skip is the handcrafted material + PST seed,
its hidden layer starts near zero, and its policy starts at zero, so generation 0
matches the Phase 1-3 engine and later generations grow from it. All builds and
tests run in GitHub Actions; see `.github/workflows/ci.yml`.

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

# UCI arena benchmark: paired colors from the same opening, W/D/L and Elo estimate
./target/release/lume-lab arena --a ./target/release/lume --b /tmp/lume-old \
  --games 4 --depth 4 --opening-plies 4 --seed 1
./target/release/lume-lab arena --a ./target/release/lume --b /path/to/stockfish \
  --b-option "Skill Level=0" --games 4 --movetime 200 --opening-plies 4 --seed 1

# Evolution loop (resumable; rerun the same command to continue from state.txt)
./target/release/lume-lab evolve --dir runs/demo --generations 3 --games 24 \
  --depth 4 --opening-plies 4 --max-plies 160 --threads 0 --explore 30 --seed 1

# Start a fresh run seeded from the repo's trained NNUE + policy
./target/release/lume-lab evolve --dir runs/from-repo --generations 1 --games 100 \
  --init weights/lume.bin --init-policy policy/lume.bin --threads 0

# Same training through GitHub Actions (artifact = runs/train + train.log)
gh workflow run train.yml --repo prada101010/lume \
  -f generations=2 -f games=32 -f depth=4 -f max_plies=160 -f threads=4 -f seed=1

# Train NNUE + policy from GM games (PGN file or directory of .pgn files)
./target/release/lume-lab train-pgn --pgn gm.pgn --dir runs/gm --epochs 4 \
  --lr 1 --temp 400 --score-weight 0.5 --batch 32 --seed 1 \
  --init weights/lume.bin --init-policy policy/lume.bin

# Search-label PGN positions (score + teacher best move) before training
./target/release/lume-lab train-pgn --pgn gm.pgn --dir runs/gm-labeled \
  --label-depth 4 --max-positions 100000 --threads 0 --score-weight 0.5 --batch 32

# Use the PGN result through UCI before embedding it in the repo
printf 'uci\nsetoption name EvalFile value runs/gm/weights/pgn.bin\nsetoption name PolicyFile value runs/gm/policy/pgn.bin\nisready\nposition startpos\ngo depth 4\n' | ./target/release/lume

# UCI engine (uses embedded trained weights and policy by default)
printf 'uci\nisready\nposition startpos\ngo depth 3\n' | ./target/release/lume

# Or override with explicit weight/policy files
printf 'uci\nsetoption name EvalFile value weights/lume.bin\nsetoption name PolicyFile value policy/lume.bin\nisready\nposition startpos\ngo depth 3\n' | ./target/release/lume
```

Engine identity over UCI: `id name Lume 0.1.0`. `evolve` only promotes a
candidate (NNUE + move policy) to champion after it passes the champion gate and
the anchor gate; the engine never learns online during play.

## Roadmap

1. Phase 1: rules, perft, search, UCI, match runner.
2. Phase 2: trainable linear/PSQT evaluation, self-play data, promotion gate,
   resumable `evolve`.
3. Phase 3: small quantized king-relative NNUE trained in Rust, same loop
   (`LUMEW002` weights files, `LUMED002` training data).
4. Phase 4 (current): search-as-teacher policy distillation and learned
   move-ordering policy (`LUMEP001`, `LUMPD001` teacher data), dense search-score
   training targets with configurable outcome/score blend, mini-batch gradient
   accumulation, search labeling for PGN data, exploration moves, and manual
   training workflow (`train.yml`). Optional GPU backend is still out of scope
   (CPU-only training/search for now).
5. Phase 5 (next): larger NNUE (more hidden units / HalfKP-style features with an
   incremental accumulator), streaming training over much larger search-labeled
   self-play datasets, and stronger gated promotion runs.

## Browser extension

`extension/` is a Chrome/Chromium MV3 extension. The popup analyzes a pasted
FEN locally; on `chess.com` the content script reads the visible board, runs
the embedded Lume WASM engine (`lume_search`), and overlays a green best-move
arrow (click the Lume panel to toggle it). The popup Depth setting (1–8) is saved
in extension storage and applies to both the FEN analyzer and the board arrow.
Load `extension/` via “Load unpacked”
in `chrome://extensions` (enable Developer mode). The built `lume.wasm` is
tracked there. To rebuild the WASM:
`cargo build -p lume-wasm --target wasm32-unknown-unknown --release` and copy
`target/wasm32-unknown-unknown/release/lume_wasm.wasm` to `extension/lume.wasm`.
CI also uploads the ready-to-load `lume-web-extension` artifact.

## Putting trained weights in the repo

The current generation 2 champion (trained locally on 10000 self-play games,
promoted by gate with 59.4% score / z=1.69) is tracked as `weights/lume.bin`
and `policy/lume.bin`. The release binaries embed these files at build time,
so `lume` uses them by default, including in the WASM build.

`runs/` is ignored by git; training artifacts live there and are uploaded as the
`lume-run` artifact. To publish another champion generation, copy only its
weight and policy files into the tracked `weights/` and `policy/` directories
(about 1.6 MB total), then commit them:

```sh
gh run download <run-id> --repo prada101010/lume -n lume-run -D /tmp/opencode/lume-run
cat /tmp/opencode/lume-run/runs/train/state.txt   # see champion_file + policy_file
mkdir -p weights policy
cp /tmp/opencode/lume-run/runs/train/weights/gen-000N.bin weights/lume.bin
cp /tmp/opencode/lume-run/runs/train/policy/gen-000N.bin policy/lume.bin
git add weights/lume.bin policy/lume.bin
git commit -m "feat: add trained Lume generation N weights and policy"
git push
```
