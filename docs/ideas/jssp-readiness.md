# Job shop scheduling (JSSP) in COAgents: what exists

Checked 2026-12-13. Short answer: there is no JSSP code, data or checkpoint
anywhere in this repository. JSSP was planned for the paper at one point and
dropped before the code was published.

## Where we looked

- Every local and remote branch, all 99 commits on all refs, unreachable
  commits, stashes, all GitHub PRs (#1 to #17) and forks (none).
- File names and file contents for `jssp`, `job shop`, `jobshop`, `makespan`,
  `taillard`, `n_machines`, `disjunctive` and similar, in the repo and in the
  project's other folders (the LION 2026 paper source and the arXiv PDF).
- `model/` holds checkpoints only for `cvrp/` and `vrptw/`; `dataset/` holds
  only the CVRP and VRPTW test sets. `pRunHH.py` accepts
  `--problem_type cvrp|vrptw` and nothing else.

The first commit of code (`e53d11be`, 2025-08-14) already contains the full
VRP-only codebase. Nothing JSSP-related was ever committed and later deleted.

## Traces that JSSP was planned

- The paper's bibliography (`LION20/bibliography.bib`, kept outside the repo)
  has ten JSSP and FJSP entries that the final paper never cites: L2D, the
  JSSP improvement heuristic (two keys), ScheduleNet, DANIEL, TBGAT, a JSSP
  positional-embedding paper, the JSSP benchmark suite, and the Taillard and
  Adams–Balas–Zawack instance papers.
- `LION20/main.tex` line 502 has a commented-out sentence: "different
  approaches are used for VRP and JSSP" positional embeddings, just above the
  CVRP/VRPTW section that was kept.
- Separately, the literature index lists MIStar (memory-enhanced improvement
  heuristics for FJSP, NeurIPS 2025), added during the large-N review.

This reads as a JSSP experiment that was scoped (baselines and benchmarks
chosen) and then cut from the paper. Whether any JSSP code was written in a
codebase outside this repository is not knowable from here; the co-authors
would know.

## Readiness as the second problem for a portability check

None. A JSSP port would build everything problem-specific from scratch:

1. A solution class with makespan evaluation (the analogue of
   `heuristics/VRPSolution.py`).
2. Low-level operators (for example N5/N7 block moves on the critical path)
   and their registration in `historyHH.applyHeuristics`; `PARAM_NEDGES_TYPE`
   in `model/datastructures.py` is fixed at 19 VRP moves.
3. An instance reader for Taillard / ABZ / DMU formats.
4. New global and per-item features in `historyHH.embed_sample`, which today
   reads depot position, demand, capacity and time windows directly, and
   size constants that are VRP-shaped (`VRP_MAX_NODES`,
   `VRP_MAX_DUMMY_DEPOTS`).
5. A positional embedding for operation sequences per machine (the cyclic
   embedding assumes routes).
6. A replacement for the E2E jump layer (`model/layer_DACT.py`) and its
   heat-map, which predicts VRP edges.
7. Training data and trained checkpoints for all three agents. No training
   or data-generation code exists on any branch, for VRP either.

The search-graph core (PSG history, GGCN plus transformer, node and move
selection) does not name VRP concepts itself, but about 20 Python files touch
routes, depots or customers, so "problem-independent core" is a goal and not
yet the state of the code. That decoupling work is needed whichever second
problem is chosen.
