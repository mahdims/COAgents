# Autoresearch harness (Mac slice)

First implementation of the evaluation harness from `docs/autoresearch/design.md`
(sections 7.3 to 7.8). It covers the run contract, the checker, CPU-time budgets on the
Mac, paired statistics, a decision rule and the ledger. Not yet built: generated
instance sets with fresh references, Fir wall-clock tiers, the GPU regime, the class A
equivalence mode, the portability check and proxy training.

## Pieces

| File | Role |
|---|---|
| `solve.py` (repository root) | Solver entry point. No reference cost, no iteration cap, all global generators seeded; writes `out/incumbent.json` (routes and an improvement counter) at every new best and appends it to `out/trace.jsonl`. Candidate code: ideas may change it |
| `harness/checker.py` | Own parser and feasibility and cost check; shares no code with the solver |
| `harness/run.py` | One run: fresh directory with only the instance, one thread, CPU-time or wall budget enforced from outside, incumbents stamped by the harness clock, processes that leave the tree detected and killed |
| `harness/baselines/` | HGS (PyVRP) and the repository's ALNS under the same contract |
| `harness/sets.py` | Instance sets in a data folder outside any checkout; files renamed to their hash; references only in the manifest |
| `harness/stats.py` | Gap, primal integral, stratified bootstrap interval, Wilcoxon signed-rank |
| `harness/batch.py` | Runs arms over a set at a tier, compares paired, decides, appends to the ledger. Each arm runs from a read-only `git archive` export of its commit without `dataset/`; added lines with solver calls, forks or outside reads are listed as audit flags |

Everything under `autoresearch/`, `dataset/`, the model checkpoints and `problems/*/weights/` is protected: a
candidate whose diff against the baseline commit touches them is refused.

## Commands

The harness runs from a pinned checkout, never from a candidate's worktree.

```
PY=<repo>/.venv/bin/python
D=<data root>          # sets/, runs/, ledger.jsonl
cd <pinned harness checkout>
$PY -m autoresearch.harness.batch --root $D --set dev1 --tier T1 \
    --arm base=coagents:<pinned checkout> --arm cand=coagents:<candidate worktree> \
    --idea 0001 --metric gap
```

- Solver options: `coagents:<checkout>?moveInputActiveOnly=true` passes
  `--opt moveInputActiveOnly=true` to `solve.py`, which sets that existing solver
  attribute (values parsed as JSON, else as strings). A new behaviour goes behind an
  option that is off by default, so one commit can be run both ways.
- Ideas: `--idea 0004` names every candidate arm, `--idea cand:0004` one arm. The retry
  limit counts runs per idea id at a tier, whatever the arms are called.
- Memory: the keep rule rejects a candidate whose mean peak memory over the baseline's
  is above x1.05, unless `--trade cand:memory=30` was given and the idea card declares
  that trade before the run; the trade is then the whole allowance (x1.30), not added
  to the margin. T2 prints the ratio and warns. There is no time margin:
  every arm gets the same budget.
- `--diagnostic`: dev sets only; writes to `diagnostics.jsonl`, never to the ledger,
  and counts against nothing. For profiling-style questions.
- Dev output adds, per arm: iterations per CPU-second (from `progress.json`, which
  `solve.py` writes every 0.5 s; self-reported, never used in a decision), median time
  to first incumbent, and gap at T/4 and T/2. The primal integral is left out for HGS,
  which only reports its final solution.
- T0 needs the solver's `trace.jsonl`. An arm without one is rejected as not checkable.
- Simplicity (Mahdi's rule, `docs/autoresearch/research-rules.md`): every comparison
  reports the candidate's net added code lines (Python outside tests/ and docs/, blank
  and comment lines left out). On the holdout a gain under 0.5 pp that adds more than 30
  lines is held for a human call, and a change that removes code is kept if it is
  non-inferior (both metrics' upper bound at most +0.15 pp, memory within margin).
- Auditors get `docs/autoresearch/known-facts.md`, not the implementer's narrative.

Tiers (Mac, CPU-time budget per instance):

| Tier | Set | Budget N=50 / N=100 | Seeds | Decision |
|---|---|---|---|---|
| T0 | 4 dev instances (2 CVRP, 2 VRPTW, N=50) | 10 / 20 s | 1, every solver arm run twice | repeatability (full improvement trace) and sanity |
| T1 | dev (24) | 10 / 20 s | 1 | flags a clear loss, never a keep |
| T2 | dev (24) | 30 / 60 s | 2 | go on or reject |
| T3mac | holdout (`hold2`, 100) | 30 / 60 s | 1 | keep rule of design 7.6 on gap and primal integral, plus the memory margin; needs both problems; prints aggregates only; three runs per idea |

T3mac is a stand-in for the Fir validation tier and supports no claim: the holdout is
drawn from bundled instances, and 100 instances resolve about 0.3 pp. Findings from the
first run: `docs/autoresearch/first-run.md`; ledger snapshot: `docs/autoresearch/ledger.jsonl`.
