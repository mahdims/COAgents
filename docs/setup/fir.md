# Running COAgents on Fir (Alliance Canada)

Set up and checked on 2026-12-13 against `main` at `4944e3c4`.

## Layout on Fir

| What | Path |
|---|---|
| Code (git checkout of `mahdims/COAgents`, ~900 MB with `dataset/`) | `~/COAgents` |
| Python virtualenv (~1.6 GB) | `~/venvs/coagents` |
| Scratch for large outputs, run logs, build logs | `~/scratch/COAgents` (purged after ~60 days unused) |
| Backed-up project space (copy results worth keeping here) | `/project/def-reiwalt1/$USER` |

Slurm account: `--account=def-reiwalt1`. Slurm routes it to `def-reiwalt1_cpu`
or `def-reiwalt1_gpu` depending on whether the job requests a GPU.

## Environment

- Modules: `StdEnv/2023`, `python/3.11` (Python 3.11.5).
- Packages:

| Package | Version | Source |
|---|---|---|
| torch | 2.4.1 (CUDA 12.2 build) | Alliance wheelhouse |
| numpy | 2.4.2 | Alliance wheelhouse |
| torch_geometric | 2.8.1 | Alliance wheelhouse |
| networkx | 3.6.1 | Alliance wheelhouse |
| pandas | 3.0.5 | Alliance wheelhouse |
| h5py | 3.16.0 | Alliance wheelhouse |
| matplotlib | 3.11.1 | Alliance wheelhouse |
| pyvrp | 0.11.3 | PyPI sdist, built from source |
| vrplib | 1.5.1 | PyPI (pyvrp dependency) |

### Versions

`requirements.txt` pins `pyvrp==0.11.*` and `numpy>=2.0,<3`, the same as the
Mac setup. pyvrp is not in the Alliance wheelhouse, so pip builds it from the
PyPI sdist with the default compiler (a few minutes). NumPy is the wheelhouse
default for Python 3.11 (2.4.2).

## Activate

```bash
cd ~/COAgents
source scripts/fir/env.sh      # module load StdEnv/2023 python/3.11 + activate venv
```

Load modules *before* you activate the venv: loading `python/3.11` after activation puts the
module's Python back on `PATH`, and imports then fail.

## Rebuild from scratch

```bash
cd ~/COAgents && bash scripts/fir/setup_env.sh
```

## Smoke check (passed 2026-12-13)

```bash
source scripts/fir/env.sh
python RunHH.py --help
python -c "import sys; sys.path[:0]=['heuristics','model']; import HyperHeuristic, inferance; print('ok')"
```

The login node has no GPU (`torch.cuda.is_available()` is False there). Run real
solves through Slurm with `--account=def-reiwalt1`. Fir requires a GPU type,
e.g. `--gpus=h100:1` (an H100 MIG slice such as
`nvidia_h100_80gb_hbm3_1g.10gb:1` also works); for CPU runs pass `-g -1`. Keep login-node use to smoke checks: one `RunHH.py` solve has a
2000 s time limit.

## Getting jobs to start fast

Slurm on Fir picks a partition from the walltime you ask for. Shorter tiers
have more nodes and are scheduled first: `b1` is up to 3 h, `b2` up to 12 h,
`b3` up to 24 h, `b4` up to 3 days and `b5` up to 7 days. Each GPU node has
4 H100s, and 60 of the GPU nodes are split into MIG slices: per node,
8 x `1g.10gb`, 4 x `2g.20gb` and 4 x `3g.40gb`.

`sbatch --test-only` estimates on 2026-12-13 at 09:46 MST, a quiet Sunday
with about 5,400 GPU and 10,100 CPU jobs pending:

| Request | Partition | Estimated wait |
|---|---|---|
| `1g.10gb:1`, 2 cores, 4G, 15 min / 3 h / 6 h / 23 h | b1 / b1 / b2 / b3 | none |
| `1g.10gb:1`, 16 cores, 4G, 15 min | b1 | ~1 h |
| `2g.20gb:1`, 15 min | b1 | ~9 min |
| `3g.40gb:1` or `h100:1`, 15 min to 3 h | b1 | none |
| `h100:1`, 23 h | b3 | none |
| 4 x `h100`, whole node, 3 h | bynode b1 | none |
| CPU only, 2 cores, 15 min | cpu b1 | ~4 min |
| CPU only, 2 cores, 23 h | cpu b3 | ~70 min |

These are snapshots, so check before a big submission:
`sbatch --test-only <options> script.sbatch` and, once queued, `squeue --start -u $USER`.

Recommendations:

1. **Keep walltime under 3 h** (`--time=2:59:00` or less) whenever you can.
   That puts the job in the `b1` tier, which has the most nodes. Ask for about
   1.5-2x the measured runtime. The test solve took 32-46 s, so 15 min is plenty.
2. **Use the smallest GPU slice that fits.** A `RunHH` solve on 50 customers peaks at
   1.4 GB of RAM and fits a `nvidia_h100_80gb_hbm3_1g.10gb` slice. There are 8 of
   those per MIG node, against 4 of each larger size.
3. **Keep cores per slice low.** Asking for 2-8 cores with a `1g.10gb` slice
   started at once; 16 cores pushed the estimate to an hour. A whole `h100` took
   up to 24 cores without delay.
4. **Ask for memory from measurements.** Use `sacct -j JOBID -o MaxRSS` or `seff JOBID`
   after a pilot. For this solver, `--mem=4G` per instance is safe.
5. **Run many instances as an array,** e.g. `--array=0-99%25`, with one small slice
   per task rather than one big job. Tasks start as soon as slots free up, and a
   failed task can be resubmitted alone. Alternatively, pack a few instances into
   one job with a loop and `wait` when each solve is very short. Model loading
   then happens once per job, and fewer jobs queue.
6. **GPU fair share is good; CPU fair share is not.** `sshare -l -A def-reiwalt1_cpu,def-reiwalt1_gpu`
   gives LevelFS of ~12,000 on the GPU account (almost unused) and 0.42 on the CPU
   account (used more than its share). GPU jobs therefore currently get higher
   priority than CPU-only jobs.

Avoid:
- `--gpus=1` without a type. Fir rejects it. Name `h100` or one of the
  `nvidia_h100_80gb_hbm3_{1g.10gb,2g.20gb,3g.40gb}` slices.
- `--mem=0` on a partial node. It is rejected unless you request the whole node
  (`--exclusive`).
- Walltimes over 3 h "to be safe". They move the job to a smaller tier.
- Over-requested memory or cores. They limit which nodes can run the job, and
  they count against fair share.

## Known quirk

`RunHH.py` adds `../heuristics` and `../model`, relative to the repo's *parent*,
to `sys.path`. Imports still resolve correctly because `HyperHeuristic.py` adds
the repo's own `heuristics/` and `model/` first. On Fir, `~/heuristics` exists
but has no `.py` files. If that ever changes, those files could shadow the
repo's modules.
