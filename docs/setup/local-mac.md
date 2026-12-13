# Local setup on an Apple Silicon Mac

For small profiling runs and quick checks of speed and memory ideas.
Full benchmark and training runs belong on the cluster (see `fir.md`).

Tested on an M5 Pro, macOS 26, Python 3.11, torch 2.4.1, pyvrp 0.11.3.

## 1. Environment

The environment lives inside the checkout in `.venv/` (already git-ignored).
Any Python 3.11 works; with Miniconda:

```bash
cd Code/COAgents
conda create -y -p ./.venv python=3.11
./.venv/bin/pip install -r requirements-mac-lock.txt   # exact versions that work
# or, for the looser pins:  ./.venv/bin/pip install -r requirements.txt
```

With a plain `python3.11` instead of conda: `python3.11 -m venv .venv`, then the same `pip` line.

Version notes:

- **pyvrp must be 0.11.x.** 0.10 has no depot time windows or list `load_penalties`,
  and 0.12+ is untested.
- **NumPy must be 2.x**, because the code uses `np.bool` (removed in 1.24, back in 2.0).
  Long runs (more than 32 basins, roughly 400+ iterations) also need the basin-pruning
  fix in `historyHH.py` on this branch.

A git worktree can reuse one environment: call `Code/COAgents/.venv/bin/python` from it.

## 2. Devices

Device selection is in `model/inferance.py:resolve_device`. Device id `-1` means CPU;
any other id means CUDA if present, else MPS, else CPU. `COAGENTS_DEVICE=cpu|mps|cuda`
overrides it.

**The GPU is the default.** `RunHH.py` (default `-g 0`) and `profile_run.py`
(default `--device auto`) both use MPS on a Mac. At N = 50 and N = 100 MPS is currently
2 to 3.5 times slower than CPU (table below): the models run once per iteration on one
small batch, so MPS launch overhead dominates. Closing that gap is tracked by the
inference-speed work. Pass `-g -1` or `--device cpu` for CPU runs.

## 3. One run end to end

```bash
# Paper settings (up to 1000 iterations or 2000 s), verbose trace, Mac GPU
./.venv/bin/python RunHH.py -d ./dataset/MVMoE_data_50/ -i instance_0 -t vrptw

# Same on CPU
./.venv/bin/python RunHH.py -d ./dataset/MVMoE_data_50/ -i instance_0 -t vrptw -g -1
```

## 4. Profiling

`scripts/profiling/profile_run.py` runs one instance with a fixed seed and iteration
budget and prints one JSON record starting with `PROFILE`:

- `solve_s`, `s_per_iter`, `iters`, `cost`, `gap`
- `phases`: time, calls and share of solve time for
  `nsa_msa_inference` (node and move agents), `jump_inference` (jump agent),
  `local_search_heuristics`, and the wrappers `predictMove_total`,
  `predictJump_total`, `predictBeam_total` (these include the inference inside them)
- `peak_rss_mb` (process) and `peak_device_mb` (MPS driver or CUDA peak)

```bash
# Small, repeatable baseline: VRPTW N=50, 200 iterations, Mac GPU (default)
./.venv/bin/python -W ignore scripts/profiling/profile_run.py \
    -d dataset/MVMoE_data_50 -i instance_0 -t vrptw \
    --iters 200 --seed 0 --no_bks_stop --quiet \
    --out profiles/baseline.jsonl

# Same on CPU
./.venv/bin/python -W ignore scripts/profiling/profile_run.py \
    -d dataset/MVMoE_data_50 --device cpu --iters 200 --no_bks_stop --quiet

# Function-level breakdown (view with: python -m pstats profiles/run.prof, or snakeviz)
./.venv/bin/python -W ignore scripts/profiling/profile_run.py \
    -d dataset/MVMoE_data_50 --iters 200 --no_bks_stop --quiet \
    --cprofile profiles/run.prof
```

Options: `--iters` (default 50), `--time_limit`, `--seed`, `--threads` (torch CPU threads;
the code sets 1 on import), `-t cvrp` with `dataset/NeuOpt_50`, and `--no_bks_stop`,
which keeps runs from stopping early at a gap of 0.1 % so every run does the same work.
Keep raw `.jsonl` and `.prof` outputs out of git.

To compare a change, run the same command before and after and compare `solve_s`,
`s_per_iter`, the phase shares and the two memory figures. With a fixed seed, CPU runs
take the same search path (same `cost`), so time differences come from the code.
Wall time still varies by about 10 % between identical runs when other work is
running on the machine, so repeat a run two or three times before trusting a small gain.

## 5. Baseline (instance_0, 200 iterations, seed 0)

| Data | Device | Threads | Solve (s) | s/iter | NSA+MSA inference | Jump inference | Heuristics | Peak RSS (MB) | Peak MPS (MB) | Gap |
|---|---|---|---|---|---|---|---|---|---|---|
| VRPTW N=50 | CPU | 1 | 4.7 | 0.024 | 78 % | 9 % | 2 % | 841 | | 2.58 % |
| VRPTW N=50 | CPU | 4 | 4.7 | 0.024 | 76 % | 9 % | 2 % | 1032 | | 2.58 % |
| VRPTW N=50 | MPS | | 16.2 | 0.081 | 81 % | 15 % | 1 % | 3083 | 1226 | 2.58 % |
| VRPTW N=100 | CPU | 1 | 14.4 | 0.072 | 81 % | 7 % | 3 % | 2359 | | 6.99 % |
| VRPTW N=100 | CPU | 4 | 11.3 | 0.056 | 77 % | 8 % | 4 % | 2402 | | 6.99 % |
| VRPTW N=100 | MPS | | 24.3 | 0.121 | 79 % | 14 % | 2 % | 3629 | 1243 | 6.05 % |

What it shows: the node and move agent forward pass takes about 80 % of solve time; the
local-search heuristics take only 2 to 4 %. Peak RSS grows with the number of
iterations, so the search history is worth watching for memory. Time per iteration grows
too: a 1000-iteration CPU run on N=50 took 109 s (0.109 s/iter) against 0.024 s/iter over
the first 200, so profile at the iteration count you care about.

For reference, the stock `RunHH.py` command in section 3 on CPU reached the best-known
cost of instance_0 (gap 0.00 %) in 13.6 s.
