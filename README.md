# AudioAfterglow

**AudioAfterglow** is a deterministic, parallel & GPU-accelerated evolutionary audio fuzzing and **Recursive Invariant Discovery** engine written in Rust. Feed one or more source audio tracks in, let the harness mutate musical DSP/structural graphs at massive scale under psychoacoustic ear-safety sanitizers, and interactively discover, pin, and recurse deeper into musical "gravity wells"—outputs radically transformed from the original yet carrying its harmonic, melodic, rhythmic, and timbral DNA.

## Core Architecture

Workspace crates are cleanly decoupled so the CLI and any future REST API or GUI share the exact same library engine:

- `afterglow-core`: Seeded order-independent PRNG (`BLAKE3` + `ChaCha8`), N-track native `SourceBank`, multi-voice `Genome` with shared `Arrangement` (multi-bank Home/Chorus/Bridge harmony, 8-chapter `SongChapter` narrative timeline, and `SharedGroove` rhythmic skeleton) and studio `VoiceRole`s, declarative `.toml` macro plugins, perceptual metrics, adaptive `TasteProfile`, and first-class Recursive Invariant Discovery domain types (`Invariant`, `AblationReport`, `DiscoveryTree`).
- `afterglow-dsp`: Multi-format decoder (`symphonia`), 24-bit WAV export (`hound`), procedural test-audio fixture generator, DNA analyzer (BPM/onsets, 12-bin chroma/scale detection, parallel HPSS harmonic/percussive separation), 10 zero-click source-DNA generators all locked to a universal 4/4 grid & `SharedGroove` (6-voice polyphonic 4-bar `MelodicMotif` with distinct Verse/Chorus/Bridge themes, Meyer/Huron gap-fill contour, human swing, delayed vibrato, and chorus 3rd harmony doubling; `ChordWeaver` with 3-bank parsimonious SATB voice leading, Low-Interval-Limit spacing, and groove-locked comping; kick-locked walking `BassGroove`; 8-chapter organic tape drum kit inside `BeatSlicer` with 1-bar turnaround fills & breakdown dropouts; de-popped chord-tracking `ModalResonator`, `GranularCloud`, `SpectralStretch`, `SpectralVocoder`, chapter-breathing `DirectVarispeed`, `SubHarmonicPulse`), 11 de-mudded DSP effects, studio role-based frequency carving, 8-chapter song staging (`Intro -> Theme A -> Groove Verse -> Pre-Chorus Lift -> Chorus Peak -> Dreamy Bridge -> Final Chorus -> Outro Resolve`), shared warm studio room glue send, transparent master bus glue compression, elliptical Mid/Side mono-bass (`< 140 Hz`), and a Fletcher-Munson `3.4 kHz` fatigue guard.
- `afterglow-gpu`: Cross-platform `wgpu` (Metal / Vulkan / DX12) compute shader executing batched 512-point Cooley-Tukey radix-2 STFT, spectral band energy, chroma, Plomp-Levelt (1965) critical-band sensory roughness, and ear-sanitizer screech analysis in on-chip threadgroup memory.
- `afterglow-eval`: Hard perceptual ear sanitizers (void rejection), commercial `-4.3 dB/oct` spectral balance + Plomp-Levelt sensory consonance + polyphonic melodic-motion / ensemble-fullness / chorus-lift / anti-pop transient smoothness / thematic-return scoring, perceptual corridor constraints (`corridor:melodic`, `corridor:clean_mix`, `corridor:consonant`, `corridor:theme_return`), hybrid CPU+GPU batch evaluator, and a 4D MAP-Elites `GravityArchive` with acoustic + structural diversity curation.
- `afterglow-fuzz`: Multi-core Rayon evolutionary engine with fine-grained invariant locking (global timing, chords, phrase form, full voice, generator core, signature effect, and perceptual vibe corridors), automated counterfactual ablation ("Why does this track work?") + cross-favorite consensus mining, branching `DiscoveryTree`, and JSON session persistence.
- `afterglow-cli`: Headless, `--json`-capable CLI (`afterglow`) designed to be driven directly by users, AI agents, or future GUI/REST wrappers.

## Quick Start

Generate a built-in 100% synthetic test fixture (no external audio assets required):

```bash
cargo run --release -- synth-fixture --out /tmp/fixture.wav --duration 16 --seed 42
```

Run a broad parallel MAP-Elites fuzzing campaign (Depth 0):

```bash
cargo run --release -- fuzz \
  --input /tmp/fixture.wav \
  --session /tmp/afterglow_session \
  --generations 14 \
  --batch-size 128 \
  --curate 8 \
  --render-out /tmp/afterglow_renders
```

## Recursive Invariant Discovery Workflow

1. **Rate** favorites (`afterglow rate`) to train the adaptive `TasteProfile`:

```bash
cargo run --release -- rate --session /tmp/afterglow_session --id <CANDIDATE_ID> --score 9 --tags melodic,warm
```

2. **Discover** *why* your favorite(s) work via parallel counterfactual ablation & consensus mining (optionally exporting full-rate A/B WAV comparisons with vs. without each discovered invariant):

```bash
cargo run --release -- discover \
  --input /tmp/fixture.wav \
  --session /tmp/afterglow_session \
  --candidates <CANDIDATE_ID> \
  --render-ab /tmp/afterglow_ab
```

3. **Pin** chosen structural locks (`global`, `chords`, `form`, `voice:0`, `gen:1`, `fx:0.1`) and/or perceptual vibe corridors (`corridor:melodic`, `corridor:clean_mix`, `corridor:theme_return`) into a child branch of the Discovery Tree:

```bash
cargo run --release -- pin \
  --session /tmp/afterglow_session \
  --branch melodic_theme \
  --from root \
  --candidates <CANDIDATE_ID> \
  --invariants chords,form,gen:0,corridor:clean_mix,corridor:melodic
```

4. **Recurse** deeper inside that pinned branch (automatically inheriting all ancestor invariants!) and inspect the branching **Discovery Tree**:

```bash
cargo run --release -- recurse \
  --input /tmp/fixture.wav \
  --session /tmp/afterglow_session \
  --branch melodic_theme \
  --generations 14 \
  --curate 6 \
  --render-out /tmp/afterglow_depth1

cargo run --release -- tree --session /tmp/afterglow_session
```

5. Deterministically **render** any discovered recipe as a full-length 24-bit WAV:

```bash
cargo run --release -- render \
  --input /tmp/fixture.wav \
  --genome /tmp/afterglow_session/genomes/<CANDIDATE_ID>.json \
  --out /tmp/final_full.wav \
  --full-track
```

Benchmark CPU vs. Metal/WebGPU batched evaluation throughput:

```bash
cargo run --release -- bench --count 256
```

## Declarative Macro Plugins (`plugins/*.toml`)

Drop `.toml` files into `plugins/` to introduce new multi-voice synthesis archetypes, chord/phrase arrangements, effect racks, and mutation priors without recompiling.

## Determinism Guarantee

Every candidate derives its PRNG stream via keyed `BLAKE3` domain separation from `(master_seed, generation, candidate_index)`, and archive updates occur in deterministic candidate order. Running the same command with the same seed and inputs reproduces identical genomes and audio regardless of thread scheduling.
