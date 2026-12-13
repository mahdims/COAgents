# Running COAgents on Fir (Alliance Canada)

Set up and checked on 2026-12-13 against commit `6deb4b92`.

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

- Modules: `StdEnv/2023`, `python/3.11` (Python 3.11.5). `gcc/13.3` is only
  needed to rebuild pyvrp.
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
| pyvrp | **0.10.1** | PyPI sdist, built from source |
| vrplib | 1.5.1 | PyPI (pyvrp dependency) |

### pyvrp version

pyvrp is not in the Alliance wheelhouse, so pip builds it from the PyPI sdist.
`requirements.txt` pins `pyvrp==0.10.1`. Newer releases (0.14.1, which an
unpinned `pyvrp>=0.9` resolves to) no longer have the `Exchange10..Exchange33`
operators that `heuristics/VRPSolution.py` imports. 0.10.1 is also the version
used on the Mac. pyvrp 0.14.1 additionally fails to build with the default
gcc 12 (missing `<format>`); the setup script loads `gcc/13.3` for the build.

## Activate

```bash
cd ~/COAgents
source scripts/fir/env.sh      # module load StdEnv/2023 python/3.11 + activate venv
```

If `scripts/fir/env.sh` hasn't been pulled to Fir yet, use `source ~/COAgents/env.sh`.
It's an identical untracked copy, listed in `.git/info/exclude`. Load modules
*before* you activate the venv: loading `python/3.11` after activation puts the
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

## Known quirk

`RunHH.py` adds `../heuristics` and `../model`, relative to the repo's *parent*,
to `sys.path`. Imports still resolve correctly because `HyperHeuristic.py` adds
the repo's own `heuristics/` and `model/` first. On Fir, `~/heuristics` exists
but has no `.py` files. If that ever changes, those files could shadow the
repo's modules.
