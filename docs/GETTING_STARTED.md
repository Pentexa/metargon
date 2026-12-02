# METARGON — Getting Started

This guide gets you from a fresh clone to running the test suites, benchmarks, and Academy commands. All commands are verified against the current repository entry points and run from the **repository root** unless stated otherwise.

## Prerequisites

- **Python 3.11+** — core research code uses the standard library. Lora's optional local neural brain needs PyTorch; see [LOCAL_BRAIN.md](LOCAL_BRAIN.md).
- **Rust toolchain** — for the research kernel (`rust/`, crate `metargon-core`) and the Academy kernel (`rust_academy/`): `cargo +1.88.0` (the CI pins the same toolchain; both crates declare `#![forbid(unsafe_code)]`).
- **Optional** — an `EVREN_API_KEY` (environment variable or git-ignored `.env`, see `.env.example`) for the online EVREN teacher. All EVREN experiments are **offline by construction** and need no key.

Sanity check:

```bash
python --version        # 3.11+
cargo +1.88.0 --version
```

## Run METARGON

Start the local browser app from the repository root:

```bash
python lora.py
```

In the conversation, teach a durable name with `Adın Deniz` or
`Your name is Deniz`, then ask `Adın ne?` or `What is your name?`. Teach a
note with `Öğren: Rust'ta Vec büyüyebilen bir dizidir.` and later ask
`Vec nedir?`, `Rust hakkında sana ne öğretmiştim?`, or `Rust'ta
öğrettiklerimi hatırlat.` Correct a note with
`Düzeltme: Rust'ta Vec ...`. Notes are stored automatically in the user's
application-data directory (or the configured profile directory) and survive a fresh start
of Academy learning. Existing root-level files in `.nest/` are copied there
once; the originals remain in place and won't be silently re-imported after a
later reset. Topic
recall returns saved notes and question-answer lessons directly, without
requiring a language model; other
offline recall still relies on word matching. General skill practice and
stronger semantic recall are future work. See
[METARGON_LORA.md](METARGON_LORA.md) for details.

With PyTorch installed, run `python lora.py` to use and teach the local model.
On first use this creates a 124,800-parameter byte model. Later launches reopen
the saved checkpoint. Use `python lora.py --profile-home PROFILE` to open an
existing task-enabled profile whose checkpoint handles both text and grid actions.
To select a checkpoint by filename, run
`python lora.py --profile-home PROFILE --checkpoint CHECKPOINT.pt`.
Teaching in chat can update that file. Use a working copy of a checkpoint
you want to keep as a baseline.

METARGON prefers the checkpoint that fits available RAM: micro below 4 GiB or when
RAM cannot be measured, standard at 4 GiB or more. If that profile is absent,
it falls back to the other checkpoint. The default data directory is
`%LOCALAPPDATA%/Metargon/nest` on Windows and `$XDG_DATA_HOME/metargon/nest`
(or `~/.local/share/metargon/nest`) on Linux/macOS. `METARGON_NEST_HOME` can
select another directory, and
`METARGON_LOCAL_BRAIN_PATH` can select a checkpoint explicitly. New training
runs use the same automatic profile choice; pass `--profile standard` to
override. Its initial weights need
local `.txt`, `.md`, or `.jsonl` training data. Teach a question and answer with
`Öğret: Rust'ta Vec nedir? Vec, boyutu dinamik büyüyebilen bir dizidir.` or
the explicit `=>` separator; these examples update active scratch-model weights
or queue for the first training run. The launcher serves its local checkpoint.
See [LOCAL_BRAIN.md](LOCAL_BRAIN.md) for details.

## 1. Run the test suites

```bash
# full Python suite (historical + v0.9–v0.12.x) — from the repo root
python -m unittest discover -s python -v

# Academy suite
python -m unittest discover -s academy/tests

# Independent generalization audit suite
python -m unittest discover -s generalization_audit/tests -t . -v

# Memory v0.5 experiment tests
python -m unittest academy.tests.test_memory_v05

# Repository hygiene (merge markers, Markdown links, Python compile)
python scripts/check_repo.py

# Rust research kernel
cd rust
cargo +1.88.0 test
cd ..

# Rust Academy kernel
cd rust_academy
cargo +1.88.0 test
cd ..
```

## 2. Run a benchmark

The quickest full-pipeline example is the **v0.12 harness** (the same script
produces the v0.12 and v0.12.1 policy sets — `metargon12` runs the merged
v0.12.1 defaults with recent-credit off):

```bash
python python/benchmark_v12.py --seeds 4 --episodes 40 --family f \
    --conditions stable,noisy_obs --parallel --workers 6 \
    --json results/v12/summary_repro.json
python python/v12_postprocess.py results/v12/summary_repro.json
```

Note: the environment requires **episodes ≥ 4**; use `--seeds 2 --episodes 4`
for a fast sanity run.

The equivalent v0.11 benchmark (8 seeds × 100 episodes):

```bash
python python/benchmark_v11.py --seeds 8 --episodes 100 --parallel \
    --workers 6 --no-mem --json results/v11/summary.json
python python/v11_postprocess.py            # renders results/v11/benchmark_table_v11.md
```

See [BENCHMARK_GUIDE.md](BENCHMARK_GUIDE.md) for every benchmark (v0.9, v0.10, v0.11, v0.12/v0.12.1 families F/H/R/L, ablations, memory samples, memory experiments, audit families R/L) and its exact command line.

## 3. Academy CLI

The Academy is operated through a single Python module: `python -m academy.cli.main <command>`.

```bash
# compute and persist the immutable task splits
python -m academy.cli.main splits

# measure difficulty bins and build the curriculum schedule
python -m academy.cli.main calibrate

# tiny end-to-end smoke experiment (fast; also run in CI)
python -m academy.cli.main smoke

# train policies on the matched episode stream (all policies by default)
python -m academy.cli.main train

# evaluate trained policies on val/test pools
python -m academy.cli.main eval --kind test
python -m academy.cli.main eval --kind val

# evaluate on the held-out OOD pool
python -m academy.cli.main ood

# list stored checkpoints / verify checkpoint-restore determinism
python -m academy.cli.main checkpoints
python -m academy.cli.main verify-restore
```

Academy runs are deterministic under a fixed hash seed. Pin it for cross-process reproducibility:

```bash
# PowerShell
$env:PYTHONHASHSEED='0'
# bash / POSIX
PYTHONHASHSEED=0
```

## 4. EVREN teacher commands

All EVREN commands are offline by construction (zero API calls) and need no key. The online commands (`evren-smoke`, `evren-pilot`, `evren-train`, `evren-status`) require `EVREN_API_KEY` and are quota-guarded.

```bash
# v0.2 matched-budget adaptive-curriculum comparison (offline)
python -m academy.cli.main evren-curriculum

# quick sanity run (2 conditions, 16 episodes)
python -m academy.cli.main evren-curriculum --quick

# root-cause diagnosis of the v0.1 null result (offline)
python -m academy.cli.main evren-diagnose

# online smoke test — exactly one authorized connection check (needs key)
python -m academy.cli.main evren-smoke

# reproducible 10-task pilot (needs key)
python -m academy.cli.main evren-pilot
```

## 4b. Academy Memory experiments (offline tools)

```bash
# v0.5 three-regime transfer protocol (frozen / adapt / continual)
# 2 train seeds × 160 episodes; writes results/academy_v01/memory_v05/
PYTHONHASHSEED=0 python academy/tools/memory_experiment_v05.py
PYTHONHASHSEED=0 python x/run_chunks_v05.py     # per-variant subprocess runner
python academy/tools/memory_merge_v05.py         # JSONL → summary + paired CIs

# v0.3/v0.4 matched-budget variant comparisons
PYTHONHASHSEED=0 python academy/tools/memory_experiment.py

# pin the hash seed and record it; Academy runs are otherwise not bit-reproducible
```

## 5. Rust kernels

```bash
cd rust
cargo +1.88.0 test                # metargon-core (v0.9/v0.10 Mechanism Lab mirrors)
cargo clippy --locked --all-targets -- -D warnings
cd ..

cd rust_academy
cargo +1.88.0 test                # metargon-academy-kernel
cd ..
```

## 6. What to read next

- [ARCHITECTURE_OVERVIEW.md](ARCHITECTURE_OVERVIEW.md) — how the agent works.
- [RESEARCH_INDEX.md](RESEARCH_INDEX.md) — all versions and findings.
- [BENCHMARK_GUIDE.md](BENCHMARK_GUIDE.md) — full reproduction commands.
- [RESEARCH_PROTOCOL.md](RESEARCH_PROTOCOL.md) — experimental discipline.
