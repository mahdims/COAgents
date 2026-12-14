# Autoresearch harness (Mac slice)

First implementation of the evaluation harness from `docs/autoresearch/design.md`
(sections 7.3 to 7.8). It covers the run contract, the checker, CPU-time budgets on the
Mac, paired statistics, a decision rule and the ledger. Not yet built: generated
instance sets with fresh references, Fir wall-clock tiers, the GPU regime, the class A
equivalence mode, the portability check and proxy training.

## Pieces

| File | Role |
|---|---|
| `solve.py` (repository root) | Solver entry point. No reference cost, no iteration cap; writes `out/incumbent.json` at every new best. Candidate code: ideas may change it |
| `harness/checker.py` | Own parser and feasibility and cost check; shares no code with the solver |
| `harness/run.py` | One run: fresh directory with only the instance, one thread, CPU-time or wall budget enforced from outside, incumbents stamped by the harness clock |
| `harness/baselines/` | HGS (PyVRP) and the repository's ALNS under the same contract |
| `harness/sets.py` | Instance sets in a data folder outside any checkout; files renamed to their hash; references only in the manifest |
| `harness/stats.py` | Gap, primal integral, stratified bootstrap interval, Wilcoxon signed-rank |
| `harness/batch.py` | Runs arms over a set at a tier, compares paired, decides, appends to the ledger |

Everything under `autoresearch/`, `dataset/` and the model checkpoints is protected: a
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

Tiers (Mac, CPU-time budget per instance):

| Tier | Set | Budget N=50 / N=100 | Seeds | Decision |
|---|---|---|---|---|
| T0 | 2 dev instances | 5 / 10 s | 1 | sanity only |
| T1 | dev (24) | 10 / 20 s | 1 | flags a clear loss, never a keep |
| T2 | dev (24) | 30 / 60 s | 2 | go on or reject |
| T3mac | holdout (100) | 30 / 60 s | 1 | keep rule of design 7.6; prints aggregates only; three runs per idea |

T3mac is a stand-in for the Fir validation tier and supports no claim.
