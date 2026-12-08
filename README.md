# AudioAfterglow

**AudioAfterglow** is a deterministic, parallel & GPU-accelerated evolutionary audio fuzzing engine written in Rust. Feed one or more source audio tracks in, let the harness mutate musical DSP/structural graphs at massive scale under psychoacoustic ear-safety sanitizers, and map out distinct musical "gravity wells"—outputs radically transformed from the original yet carrying its harmonic, rhythmic, and timbral DNA.

## Core Architecture

Workspace crates are cleanly decoupled so the CLI and any future REST API or GUI share the exact same library engine:

- `afterglow-core`: Seeded order-independent PRNG (`BLAKE3` + `ChaCha8`), N-track native `SourceBank`, multi-voice `Genome` audio DAG + bounded iterative drift schema, declarative `.toml` macro plugins, metrics, and adaptive `TasteProfile`.
- `afterglow-dsp`: Multi-format decoder (`symphonia`), 24-bit WAV export (`hound`), procedural test-audio fixture generator, DNA analyzer (BPM/onsets, 12-bin chroma/scale detection, parallel HPSS harmonic/percussive separation), 7 source-DNA generators, and 11 composable DSP effects.
- `afterglow-gpu`: Cross-platform `wgpu` (Metal / Vulkan / DX12) compute shader executing batched 512-point Cooley-Tukey radix-2 STFT, spectral band energy, chroma, and ear-sanitizer screech analysis in on-chip threadgroup memory.
- `afterglow-eval`: Hard perceptual ear sanitizers (void rejection), musicality & DNA sweet-spot scoring, hybrid CPU+GPU batch evaluator, and a 4D MAP-Elites `GravityArchive`.
- `afterglow-fuzz`: Multi-core Rayon evolutionary engine with invariant locking (`global_locked`, `voice.locked`), musical crossover, recursive basin deepening, and JSON session persistence.
- `afterglow-cli`: Headless, `--json`-capable CLI (`afterglow`) designed to be driven directly by AI agents or scripts.

## Quick Start

Generate a built-in 100% synthetic test fixture (no external audio assets required):

```bash
cargo run --release -- synth-fixture --out /tmp/fixture.wav --duration 14 --seed 42
```

Analyze source DNA:

```bash
cargo run --release -- analyze --input /tmp/fixture.wav
```

Run a parallel MAP-Elites fuzzing campaign (automatically using all CPU cores + Metal/WebGPU compute when available):

```bash
cargo run --release -- fuzz \
  --input /tmp/fixture.wav \
  --session /tmp/afterglow_session \
  --generations 12 \
  --batch-size 128 \
  --curate 6 \
  --render-out /tmp/afterglow_renders
```

Rate a favorite candidate and recursively deepen its gravity well with locked invariants:

```bash
cargo run --release -- rate --session /tmp/afterglow_session --id <CANDIDATE_ID> --score 9 --tags hypnotic,warm
cargo run --release -- breed \
  --input /tmp/fixture.wav \
  --session /tmp/afterglow_session \
  --parents <CANDIDATE_ID> \
  --lock-global \
  --lock-voices 0 \
  --generations 12 \
  --curate 6 \
  --render-out /tmp/afterglow_renders_gen2
```

Deterministically reproduce any discovered recipe as a full-length 24-bit WAV:

```bash
cargo run --release -- render \
  --input /tmp/fixture.wav \
  --genome /tmp/afterglow_session/genomes/<CANDIDATE_ID>.json \
  --out /tmp/final_full.wav \
  --full-track
```

Benchmark CPU vs GPU batched evaluation throughput on your machine:

```bash
cargo run --release -- bench --count 256
```

## Declarative Macro Plugins (`plugins/*.toml`)

Drop `.toml` files into `plugins/` to introduce new multi-voice synthesis archetypes, effect racks, and mutation priors without recompiling.

## Determinism Guarantee

Every candidate derives its PRNG stream via keyed `BLAKE3` domain separation from `(master_seed, generation, candidate_index)`, and archive updates occur in deterministic candidate order. Running the same command with the same seed and inputs reproduces identical genomes and audio regardless of thread scheduling.
