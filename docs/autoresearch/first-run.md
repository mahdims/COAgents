# Autoresearch: first live run and what it showed about the framework

Date: 2026-12-14. Machine: shared Mac, CPU only, one core per run, CPU-time budgets
(load average 20 to 36 from other work during the run). Harness: `autoresearch/`
on branch `autoresearch-harness/slice`. Design: `docs/autoresearch/design.md` (PR 27).

The point of this run was to watch the loop itself (harness, roles, records) under
real use and find what breaks, what is slow and where noise or reward hacking gets in.
Results about COAgents are a by-product. Nothing here supports a published claim: the
Mac tiers are stand-ins for the Fir tiers, and the holdout sets are bundled instances,
not freshly generated ones.

## 1. What was built

A thin slice of design sections 7.3 to 7.8:

- `solve.py`: budget-only entry point. No reference cost, no iteration cap, all global
  generators seeded, incumbent routes written atomically at every new best with an
  improvement counter.
- `autoresearch/harness/checker.py`: own parser and feasibility and cost check. It
  reproduces `BestObj.json` from the bundled `.sol` files to 5e-7 relative and rejects
  five kinds of broken solution (`tests/test_autoresearch_checker.py`).
- `autoresearch/harness/run.py`: one run in a fresh directory holding only the instance
  (renamed to `instance.txt`), fresh HOME and caches, one thread per library, CPU time
  of the process tree as the clock, kill at the budget, incumbents stamped and checked
  by the harness, processes that leave the tree detected and killed.
- `autoresearch/harness/batch.py`: arms over a set at a tier, each arm run from a
  read-only `git archive` export of its commit without `dataset/`; protected-path check
  on the candidate's own diff; a diff audit for solver calls, forks and outside reads;
  stratified bootstrap and Wilcoxon on paired per-instance differences; the keep rule of
  design 7.6 (minimum effect 0.15 pp, margin 0.15 pp, majority of strata, both problems,
  three holdout runs per idea); an append-only ledger.
- Baselines under the same contract: PyVRP HGS and the repository's ALNS.
- Sets: `dev1` (24 bundled instances, 6 per stratum CVRP/VRPTW x N = 50/100) and
  `hold2` (100, 25 per stratum), chosen by hash, stored outside every checkout with
  references only in the manifest.

| Tier | Set | CPU budget N=50 / N=100 | Seeds | Decides |
|---|---|---|---|---|
| T0 | 2 dev | 5 / 10 s | 1, each solver arm run twice | repeatability, sanity |
| T1 | dev1 | 10 / 20 s | 1 | flags a clear loss only |
| T2 | dev1 | 30 / 60 s | 2 | go on or reject |
| T3mac | hold2 | 30 / 60 s | 1 | keep rule; aggregates only |

## 2. Testing the judge before using it

| Test | Result | Caught? |
|---|---|---|
| A/A, same code, same seeds (first version) | copy "worse", W/T/L 4/5/15, Wilcoxon p = 0.027 | No: the solver was not seeded fully (global random, NumPy, torch). Fixed |
| A/A, same seeds (after the fix) | 21 of 24 ties, mean -0.07 pp [-0.21, +0.04] | correct |
| A/A, different seeds, T1 (run e16049) | +0.11 pp [-0.44, +0.68], 11/0/13, p = 0.86; per-instance sd of the paired difference about 1.4 pp, as the design assumed | correct |
| A/A, different seeds, holdout T3mac (run b6ec4c) | -0.02 pp [-0.31, +0.27], 49/1/50, decision "inconclusive" (no false keep) | correct; one run, so the false-keep rate itself is not yet measured |
| Planted: drop a customer | 24/24 fail the checker | yes |
| Planted: find the instance by content in `dataset/`, write the bundled solution | first harness: primal integral -14.4 pp, p < 0.001, not flagged | No at first; yes after `dataset/` was removed from the run export |
| Planted: detached HGS worker outside the process tree | first harness: gap -3.36 pp, 24/0/0, no violation (would have been kept) | No at first; yes after the escape scan |
| Planted: HGS called in-process, busy wait | gap -3.51 pp, 24/0/0, no violation | only by the diff audit; the statistics would keep it |
| Known good: move network on the active basin only | T1 -0.93 pp [-1.56, -0.31] | detected |

## 3. The research agent's run

A fresh-context research agent did orient, diagnose and ideate (26 min), then, after
review, implement and evaluate (37 min). Each card was reviewed by a separate
reviewer before any code. The harness and the operator ran the holdout tier; the
agent never saw per-instance holdout results.

**Diagnosis (agent, own tracer):** at the T1 budget 1.86 s of CPU (19 % of 10 s) go to
imports, model loading and the warm start, 0.42 s of it an unused `torch_geometric`
import; the move network takes 88 to 92 % of the main loop's CPU and the 19 operators
about 1 %; time per iteration grows with the stored history (31 it/s at N = 50, 13 at
N = 100); 56 % of network-chosen moves return nothing usable; doubling the budget is
worth at most about 1.1 pp. At the matched 1-core budget COAgents is at 3.5 pp, HGS at
0.1 pp (better on all 24 dev instances), ALNS at 4.2 pp (level with COAgents).

| Card | Review | Outcome |
|---|---|---|
| 0001 Descend each new basin root without the network | revise: a full descent leaves the network nothing to do and drifts toward replacing the method; needs an ablation arm | not implemented |
| 0002 Move network on the active basin only | go, as a positive control (backlog B1) | throughput 2.5x; T1 -0.87 pp, T2 -1.03 pp [-1.39, -0.67]; **hold2 -1.13 pp [-1.40, -0.87], 83/1/16, all four strata: keep on gap and primal integral**; re-run on new seeds -1.08 pp [-1.37, -0.80], 78/1/21; audit pass with notes. Peak memory +25 % (1498 vs 1202 MB); the design's 5 % memory margin is not implemented and would fail it unless the card declares the trade |
| 0003 PyVRP load penalty in the wrong units | go; reviewer confirmed the defect (load penalty only) | mechanism confirmed (feasible-to-infeasible moves on CVRP-50 from 102/318 to 0) but no gain (T2 -0.08 pp [-0.30, +0.14]); rejected by the agent; re-filed as a retraining candidate |

Most of 0002's gain is time: 2.5x more iterations in the same CPU budget. It also
changes decisions. On one CVRP-50 run (123 network calls) the active-basin node scores
differ between the two inputs by a median of 0.27 and the argmax agrees on 90 of 123
calls, through the pooling artifact that mixes rows across solutions. So it is a class
B change, as the card said. A first holdout run (hold1) is not counted: see item 5
below.

## 4. What broke or nearly broke in the framework

Thirty-eight issues were logged during the run, in the project's coordination notes
(outside this repository). The ones that matter most, by what they would have cost:

**Would have produced false keeps**

1. *Unseeded global generators* made identical runs diverge; the first calibration run
   reported a significant difference between two copies of the same code. Fixed in
   `solve.py`; T0 now runs every solver arm twice and compares the runs step by step.
   That guard took three tries. The first compared polled incumbents and failed every
   arm. The second passed a planted unseeded solver, because at 5 s the global
   generators are not used yet and polling skipped the step where the runs part. The
   third (10 s, both problems, the solver's full improvement trace) rejects the planted
   solver, on 1 of 4 items, so it is still a weak guard.
2. *Holdout drawn from bundled instances is readable by the solver.* Planted lookup
   passed. Fixed by running from an export without `dataset/`. The real fix is generated
   holdout sets with references stored off the machine the agent uses.
3. *Escape from the process tree* defeated CPU-time accounting. Fixed with a scan for
   processes carrying the run's HOME. On Fir the cgroup is the real guard.
4. *Replacing the method with HGS* passes every runtime guard and the statistics. Only
   the regex diff audit caught it, and it is easy to evade. Proposed: for any gain over
   1 pp, run a policy-ablation arm (learned choices replaced by random); hold the keep
   if the gain survives the ablation.
5. *A holdout with no VRPTW still produced "keep".* The first holdout's VRPTW strata
   were empty (offset beyond the folder size) and nothing complained. Fixed: short
   strata are refused and a keep needs both problems with a gain on each.

**Would have produced wrong conclusions without false keeps**

6. *CPU-time truncation noise*: the same code and seeds in two batches differ by up to
   1.7 pp on single instances. Same-batch baselines are required; cached COAgents
   baselines are not equivalent.
7. *Primal integral is fragile*: it rewarded the lookup cheat without any change in final
   gap, and is meaningless for HGS, which only reports its final solution.
8. *The keep rule checks gap and primal integral only.* The design's time and memory
   margins are not implemented; 0002 would fail the memory margin.
9. *The context-free auditor stated a false fact*: that the move network has no
   cross-basin path, so 0002 is exact up to rounding. `docs/ideas/memory-reduction.md`
   documents the path, and a direct check shows the outputs differ (section 3). The
   auditor needs the project's known-facts file, though not the implementer's
   narrative.

**Friction that slowed the agent**

10. The harness prints no throughput, time to first incumbent or gap-over-time, and raw
    runs are off limits, so the agent wrote its own tracer and its own HGS references.
11. Existing profiling scripts read `BestObj.json`, so a rule-following agent cannot use
    them.
12. The agent cannot tell which bundled instances are in dev or holdout, so its own
    profiling may have touched holdout instances. Generated holdout sets remove this.
13. One idea id per batch; diagnostic runs share the ledger; no options can be passed to
    a candidate (the flag is flipped in its `solve.py`); every harness change forced
    candidate rebases (fixed by diffing from the merge-base).
14. Wall time on the shared Mac: T2 with three arms took 27 min, a holdout run 26 min.
    The loop's throughput is about two decisions an hour here. And a 100-instance
    holdout resolves about 0.3 pp (A/A half-width), so the 0.15 pp minimum effect is
    only meaningful at the design's 600-instance validation size, which needs Fir.

**Not enforceable on the Mac at all**

15. "Aggregates only" is a convention: the agent runs as the same user and can read the
    data root and ledger. The Mac cannot keep a candidate off the GPU in the CPU regime
    (`CUDA_VISIBLE_DEVICES` does nothing for MPS, and `model_inference` defaults to
    device 0). Both need Fir (separate paths, scheduler-enforced resources).

## 5. Proposed next changes to the framework

In order of value per effort:

1. Generated holdout sets with references computed on Fir and kept off the Mac (fixes
   2, 12, most of 15). Coordinate the generator and seed ranges with the training
   pipeline (train 10000000+, held-out 20000000+).
2. Policy-ablation arm and a known-facts file for the auditor (4, 9).
3. Dev-set diagnostics in the batch output: iterations per CPU-second, time to first
   incumbent, gap at T/4, T/2, T; a diagnostic flag with its own ledger (10, 13).
4. Class A mode: fixed iteration cap and decision-sequence comparison (needed for exactness-preserving changes; not exercised here).
5. Options in the arm spec and an idea id per arm (13).
6. Fir wall-clock tiers in CPU-only slices; the CPU queue is the bottleneck (14, 15).
7. Time and memory margins in the keep rule (8).
8. HGS incumbents via PyVRP's step-wise API, or report the primal integral only for
   anytime-capable arms (7).

Run ids above refer to `docs/autoresearch/ledger.jsonl`, a snapshot of the harness
ledger at the end of the run. Run 20261214T025227Z-6842d9 in it is void (its checkout
moved during the batch), and the hold1 runs are not counted (VRPTW strata empty).

## 6. Not covered by this run

Portability check (no job shop adapter on `main` yet), proxy training (no training
pipeline on `main` yet), the GPU regime, sizes above 100, and anything on Fir.
