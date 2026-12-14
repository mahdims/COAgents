# Repository layout: a shared core and one folder per problem

Status: agreed with Mahdi on 2026-12-14. Step 1 (this document and the layering
check) is in place; the folder move (step 2) is planned below and is not done yet.

## Why

COAgents works on search trajectories, so the search loop, the history graph and the
shared networks should know nothing about any one problem. The plan in
`docs/ideas/shared-modules-plan.md` depends on it: the transfer-cost number (its
section 7) only means something if the shared trunk carries no problem knowledge.
The layout makes the boundary visible; `tests/test_layering.py` enforces it.

## Target layout

```
core/                 search loop (HyperHeuristic.py), history graph (historyHH.py),
                      later the descent and rollout-label generator
model/                shared trunk and heads, network layers, inference; shared checkpoints
problems/
  base.py             ProblemAdapter, ProblemModule (propose), later AdapterNet
  vrp/                CVRP and VRPTW: adapter and jump module, beam and destroy/repair
                      code, heuristics/ (ALNS, VRPSolution, readers), later adapter
                      network, connector and weights/
  jssp/               job shop: adapter, moves, schedule, SLIM jump, weights/
  <name>/             a new problem: same shape
training/
  core/               problem-independent training, pretraining mix, adapter-only training
  <name>/             data and label generation for one problem
autoresearch/         harness and the transfer scorecard
dataset/<name>/       instances and reference values (routing sets keep their names)
scripts/, tests/, docs/
solve.py, RunHH.py, pRunHH.py   entry points, at the root
```

Adding a problem means adding `problems/<name>/`, `training/<name>/` and
`dataset/<name>/`, and nothing else.

Frozen pretrained weights of a problem go in `problems/<name>/weights/`. The routing
`E2ENet` weights stay in `model/cvrp/` and `model/vrptw/` (protected by the autoresearch
harness) until stage S4 of the shared-modules plan replaces that model.

## Rules for new code

- New problem code goes under `problems/<name>/`, new training code for it under
  `training/<name>/`, its instances under `dataset/<name>/<set>/`.
- Code in the core (`CORE` in `tests/test_layering.py`) must not import problem code.
  The check runs with `python tests/test_layering.py` (standard library only) and belongs in CI. Imports the core still has are listed in its allow-list,
  which may only shrink: remove an entry in the change that removes the import.
- The check covers imports only. Routing helpers that still live inside core modules
  (embedding and moves in `historyHH.py`, route decoding in `model/inferance.py`) move
  out as part of the plan's "adapter as a module" work (stage S1').

## Step 2: the folder move

One PR, made by a script so it can be regenerated if `main` moves:

1. Commit 1, renames only (`git mv`): `HyperHeuristic.py` and `historyHH.py` to `core/`;
   `heuristics/`, `beamHH.py`, `distoryHH.py` to `problems/vrp/`;
   `problems/vrp.py` to `problems/vrp/__init__.py` (not split, so that scripts which set
   attributes on the module keep working).
2. Commit 2, paths only: `sys.path` lines in entry points, scripts and tests, and
   paths derived from `__file__`. Module names stay flat, so every module is loaded once
   under one name.
3. Checks before merge: seeded trajectories identical to `main` on CVRP and VRPTW
   (`scripts/profiling/compare_trajectory.py`, as for PR 23), both job shop tests, one
   harness T0 batch with `main` and the move as arms, a smoke run of training data
   generation and of `profile_run.py`.
4. Timing: merged when no open PR touches a moved file and between two autoresearch
   rounds, so the trunk and live card branches are rebased in one step. Git follows
   the renames, so a branch that edits a moved file rebases without conflicts.
