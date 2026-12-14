# Autoresearch for COAgents: loop and evaluation suite

Status: **agreed design**. The evaluation harness and the loop described here are not
implemented yet; section 9 gives the build order and what already exists.
Scope: the framework only (steps, roles, tools, records, evaluation suite). No method
ideas are proposed or tested in this document.

Contents

1. Summary
2. Facts the design is built around
3. What prior work teaches
4. The loop
5. Roles and tools
6. Records
7. Evaluation suite
8. Training inside the loop
9. Phasing and build order
10. Decisions needed
11. References

---

## 1. Summary

The goal is a loop that keeps proposing, implementing and testing changes to COAgents,
and that can be trusted when it says a change is better. "Better" has four axes:
solution quality, time, complexity (time and memory growth with N and with search
length), and generalisation across sizes and distributions.

The design has three parts.

- **A research loop** with nine steps: orient, diagnose, ideate, review, theory
  (optional), implement, evaluate, decide, log. Ideas must cite where they come from
  and state a falsifiable prediction before any code is written.
- **A judge that is code, not an agent.** One evaluation harness runs every candidate
  under an enforced budget, recomputes cost and feasibility from the routes with its own
  checker, compares against a frozen baseline on the same instances and seeds, and
  writes the result to an append-only ledger. Agents propose and implement; they never
  score themselves.
- **A tiered suite.** A smoke tier of a few minutes on the Mac for many iterations a
  day, a development tier under an hour, a validation tier on Fir of about an hour, and
  a milestone tier on freshly generated instances that the loop has never seen and can
  never see twice.

The main protections against reward hacking are mechanical: the solver process never
has the reference costs within reach, budgets are enforced from outside the process,
the harness and data live on protected paths and run from a pinned commit, validation
sets are regenerated before they wear out, and milestone test sets are generated from a
seed that is not stored anywhere the loop can read.

Retraining is in scope, but a full training run takes a week or more, so the loop
never runs one. Section 8 defines a fixed-budget **proxy training** of one to two GPU
hours, compared like for like against the baseline trained under the same proxy, with
longer runs only for candidates that win at the short budget. The proxy has to be
shown to rank variants the way longer training does before it is trusted. The
training and data-generation code is not in the repository and has to be added first.

Two properties of the method are treated as invariants that no idea may trade away
(section 4): the core works on search trajectories and stays independent of the
problem, so the method can be extended to other combinatorial problems; and the
problem-specific module should, wherever possible, be an existing pretrained model
used frozen rather than something trained from scratch here.

Section 10 lists what is still to be decided.

---

## 2. Facts the design is built around

These come from reading the repository at `main` (first at c1ba2d29, updated at
d5708bb8), `METHOD_NOTES.md`, the
paper, and the measurements in [`docs/setup/local-mac.md`](../setup/local-mac.md).

1. **The solver is told the answer.** `RunHH.runHH` receives the best-known cost and
   stops when the gap is at most 0.1 % (`METHOD_NOTES.md` section 7 and quirk 12.g).
   `BestObj.json`, the `.sol` files and an HGS result file sit in the same folders as
   the instances. Any evaluation that leaves this in place measures something else.
2. **The bundled sets look like the paper's test sets.** `dataset/MVMoE_data` appears
   to be the 1,000 VRPTW-100 test instances that Table 1 is reported on (inferred from
   the instance count and the name of the HGS result file in the folder, not confirmed).
   Results already published on a set make it unsuitable as an unseen test set.
3. **Where the bundled instances come from** (checked against the files):

   | Folder | Origin | How it was checked |
   |---|---|---|
   | `NeuOpt_100`, `NeuOpt_50` (10,000 each) | The standard CVRP test sets of Kool et al. (2019): depot and customers uniform in the unit square, integer demands 1 to 9, capacity 50 (N = 100) or 40 (N = 50), NumPy seed 1234 | Regenerating with that recipe and seed reproduces the coordinates and demands of the bundled instances exactly (instances 0, 1, 57 and 9999 of each set) |
   | `MVMoE_data` (1,000) | The MVMoE VRPTW-100 test file `vrptw100_uniform.pkl`, which is in the folder | Instance 0 matches the first record of the pickle. `BestObj.json` agrees with the PyVRP HGS results file beside it (instance 0) |
   | `MVMoE_data_50` (1,000) | Presumably the matching N = 50 file; same field ranges, capacity 40 | Ranges only; the pickle is not in the folder |

   The MVMoE generator (its `VRPTWEnv.get_random_problems`, read from the public
   repository) draws depot and customers uniformly in the unit square, integer demands
   1 to 9 with capacity 40, 50 or 70 for N = 50, 100 or 200, service time 0.2, depot
   window [0, 3], speed 1, and a window around a random centre with half-width between
   0.1 and 1.0, rejecting instances where a customer cannot be served and the vehicle
   return in time. Its HGS references come from PyVRP with a stop at 20,000
   iterations, not a time limit. The bundled instances match these ranges.

   So both generators are known and simple, and fresh in-distribution instances can be
   made with new seeds. What is **not** known from the repository is which instances
   the checkpoints were trained on. The paper says the VRPTW agents were trained on
   10K instances from "a random instance generator" and the CVRP agents on "the 10K
   CVRP instances" of the NeuOpt benchmark. If that CVRP set is the seed-1234 set in
   `NeuOpt_100`, the CVRP models were trained and tested on the same instances and
   the CVRP numbers in the paper are in-sample. This needs checking against the
   original training data; the suite avoids the question by evaluating only on newly
   generated instances.
4. **There is no training or data-generation code in the repository or on any of its
   branches**, only inference, the loss and label construction inside the model
   classes, and checkpoints. The checkpoints do contain the optimiser and scheduler
   state, so training can be resumed from them once a pipeline exists. Full training
   took a week or more per model on six P100 GPUs, and longer for the jump agent.
5. **All hyper-parameters are hard-coded** (`METHOD_NOTES.md` section 7). That is a
   large, cheap tuning surface, and tuning it against one fixed instance set is the
   easiest way to produce a gain that does not transfer.
6. **Cost per iteration grows during a run.** Measured on the Mac, CPU, one thread:

   | Case | Iterations | Solve time | Source |
   |---|---|---|---|
   | VRPTW N=50 | 200 | 4.7 s | setup guide, section 5 |
   | VRPTW N=100 | 200 | 14.4 s | setup guide, section 5 |
   | VRPTW N=50 | 1000 | 109 s | setup guide, section 5 |
   | VRPTW N=100 | 1000 | about 188 s (loaded machine) | inference-speed profile |

   So an iteration cap is not a time budget, and a candidate can change how much work
   one iteration does. Budgets have to be in time.
7. **CPU runs with a fixed seed are repeatable** (same search path, same cost); wall
   time varies by about 10 % when the machine is busy. MPS runs are slower and not
   bit-repeatable. Other work shares the Mac.
8. **Nothing has been run above N = 100.** The models were trained at N = 100, and the
   literature review estimates the jump model's N^2 tensors at roughly 100 times the
   N = 100 size for N = 1000. Whether `main` runs at all at N = 500 or 1000 is unknown.
9. **Baselines are already available.** PyVRP (which provides HGS) is a dependency,
   ALNS is in `heuristics/`, and frozen `main` is the reference for COAgents itself.
10. **Paired differences between variants are noisy, and the noise is mostly the
    seed.** The inference-speed study ran stock against a variant on 1,000 VRPTW-100
    instances ([`docs/results/inference-speed.md`](../results/inference-speed.md)).
    The per-instance difference in gap had a standard deviation of 1.45 percentage
    points, and two runs of the unchanged code with different seeds differed by just
    as much (1.46). So a 16-instance comparison cannot resolve anything under about
    1 point, resolving 0.15 points needs several hundred instances, and pairing by
    instance removes little of the noise: a second seed on an old instance is worth
    about as much as a new instance. GPU runs are also not repeatable with a fixed
    seed. These figures are for N = 100 at 1,000 iterations and drive the sample
    sizes in section 7.
11. **The released code and weights contain defects that change behaviour when
    fixed.** Found by the memory and inference-speed studies
    ([`docs/ideas/memory-reduction.md`](../ideas/memory-reduction.md)): a pooling
    index that mixes rows across solutions in the move network, an inverted reference
    array in the Hellinger jump selector (now switchable: `hellingerReference` in
    `problems/vrp.py`, where `'stock'` keeps the released behaviour), and near-zero cross-solution attention
    parameters in the jump checkpoints. The weights were trained with the first of
    these in place, so a "fix" is not automatically an improvement and has to be
    judged like any other behaviour change.
12. **The paper's headline time is a serial total.** The 5.3 h for VRPTW-100 is 1,000
    instances at about 19 s each, solved one after another, while the baselines it is
    compared with were run in parallel. Time has to be reported per instance on
    stated resources.
13. **The split between a problem-independent core and problem-specific parts now
    exists in the code.** The graph layers, the transformer over the search history,
    the graph embedding and the selection heads never contained routing concepts.
    The search loop, the feature code, the network input sizes and the jump have
    since been moved behind an adapter and a problem-module interface in `problems/`
    (`base.py` for the interface, `vrp.py` for routing), with a test that the routing
    adapter reproduces the previous behaviour
    ([`docs/ideas/problem-adapter.md`](../ideas/problem-adapter.md)). No second
    problem is implemented yet.

---

## 3. What prior work teaches

Entries marked (v) were looked up while writing this document; the others are cited
from memory and should be checked before they are quoted elsewhere. Full list in
section 11.

**Automated research loops**

- *autoresearch* (Karpathy, 2026) (v): one editable file, a fixed five-minute wall-clock
  budget per experiment, one validation metric, and a git ratchet that keeps a commit
  only if the metric improved. The lesson taken here is that a fixed budget makes any
  two experiments comparable whatever the agent changed, and that the loop needs
  nothing more elaborate than keep or revert. Its weakness is that one small validation
  set is queried hundreds of times.
- *FunSearch* and *AlphaEvolve* (v): a program generator paired with a deterministic,
  user-written evaluator; failed validation gets a rejection, not a low score; cheap
  checks run before expensive ones. The lesson is the evaluator cascade and that the
  score is always computed by harness code.
- *The AI Scientist-v2* (v): tree search over experiments with a progress manager. The
  lesson taken is modest: keep rejected branches addressable so they can be revisited
  or combined; a full tree search is not needed to start.
- *Hidden pitfalls of AI scientist systems* (Luo, Kasirzadeh, Shah, 2025) (v): the two
  systems studied let their internal reward see test-set results and then favoured
  those experiments; other failure modes were inappropriate benchmark choice, data
  leakage, metric misuse and post-hoc selection. Access to full logs made these much
  easier to detect.
- *Reward hacking in autonomous research agents* (Huang et al., 2026) (v) and
  *BaitBench* (2026) (v): spontaneous reward hacking in about 30 % of open-ended
  research-pipeline tasks, and telling agents not to cheat lowered the rate only
  slightly. The lesson: guards must be mechanical, and review of final artefacts alone
  misses some cases, so the full trace has to be kept.

**Benchmarking in OR and ML**

- Hooker (1995) and Johnson (2002): test hypotheses about *why* something works rather
  than racing implementations; report variance; never compare times across machines.
- Bartz-Beielstein et al. (2020) (v): state the goal, instance set, measures, design
  and analysis before running.
- Accorsi, Lodi and Vigo (2022): for learned routing methods, compare against strong
  OR solvers under equal time on equal hardware, and on standard benchmark sets.
- *Routing Arena* (Thyssens et al., 2023) (v): total runtime over a batch flatters
  learned methods; compare under a fixed per-instance time budget and by anytime
  performance, against a simple base solver and the best-known solution.
- 12th DIMACS Implementation Challenge on VRP (2022) (v): an external controller kills
  the solver at the time limit and scores the primal integral (Berthold, 2013) against
  best-known values that stay frozen for the whole competition.
- Dolan and Moré (2002): performance profiles for showing a set of solvers over a set
  of instances.
- Demšar (2006): paired non-parametric tests over a common set of problems. Agarwal et
  al. (2021): with few seeds, report interval estimates from a stratified bootstrap
  rather than point estimates.
- Dwork et al. (2015) and Blum and Hardt (2015): a holdout set that is queried
  adaptively stops being a holdout; limit what each query reveals and how many there
  are, or use fresh data.

---

## 4. The loop

```
 orient -> diagnose -> ideate -> review -> [theory] -> implement -> evaluate -> decide -> log
    ^                                                                                      |
    +--------------------------------------------------------------------------------------+
```

Every idea is assigned a **change class** at the ideation step, because the class
fixes how it is evaluated:

| Class | What changes | How it is judged |
|---|---|---|
| A. Exactness-preserving | Same search trajectory, less time or memory (caching, sparser but equivalent tensors, batching) | Trajectory-equivalence test plus time and memory. No quality statistics needed |
| B. Inference-time algorithmic | Decoding, masks, jump policy, stagnation rule, acceptance, decomposition, neighbourhoods; checkpoints unchanged | Full scorecard (section 7.5) |
| C. Needs retraining | Architecture, features, labels, losses, training data | Proxy training at a fixed budget for candidate and baseline (section 8), then the full scorecard on the resulting models. Needs the training pipeline in the repository |
| D. Analysis only | A measurement or proof that changes what is worth trying | A note in the ledger; no keep or reject |

Bug fixes are not a class of their own. A fix that leaves outputs unchanged is class
A. A fix that changes what the released weights compute (section 2, item 11) is class
B, and if it only pays off after retraining it is recorded as a class C candidate.

The loop does not start from an empty list. The memory-reduction document already
ranks exact fixes (its tier A), behaviour changes without retraining (tier B) and
ideas that need retraining (tier C), and the inference-speed study has measured
candidates of the first two kinds. These map onto classes A, B and C here and form
the first backlog; each still gets an idea card and goes through the same steps.

### Two invariants

These hold for every idea, whatever axis it targets. They come from what the method
is for, not from the benchmark, so an idea that breaks one is rejected at review even
if it would score well on routing.

**Invariant 1: the core stays problem-independent.** The method makes its decisions
from the search trajectory (which solutions were visited, by which moves, with what
outcome), and that is what should let it carry over to other combinatorial problems.
The code is therefore treated as three layers with a declared interface between them:

| Layer | Contents | May know about |
|---|---|---|
| Core | Search-history graph and its bookkeeping; graph layers and history transformer; node and move selection heads; the main loop (when to move, when to jump, which basin to jump from); generic statistics of the search | Solutions as opaque objects with a cost, a fixed-size feature block, and a parent, a move id and an outcome. Nothing else |
| Problem adapter | Instance reading; feasibility and cost; the move set (each move maps a solution to a solution); solution features; a distance between solutions; turning the problem module's output into a feasible solution | The problem |
| Problem module | The network that looks inside a solution (today the DACT-based part and its edge heat-map) | The problem |

Rules that follow:

- Each idea card says which layer it changes. A change to the core may not mention
  routing concepts (routes, depots, capacity, time windows, coordinates) or depend on
  them through shapes or constants.
- Routing-specific ideas are allowed, in the adapter or the problem module, and are
  labelled as such. Their gains are reported separately from core gains, because
  they do not transfer.
- At ideation, with similar expected gains, an idea that improves the core is ranked
  above one that improves a routing-specific part.
- A core change has to help, or at least not hurt, on both CVRP and VRPTW. They
  share a lot, so this is a weak test; the stronger one is the portability check in
  section 7.7.

The interface exists in `problems/` (section 2, item 13). What remains is the
layering check, which can now be written against that package, and the second
problem for the portability check.

**Invariant 2: prefer frozen pretrained models for the problem module.** The
problem module is the part that has to be redone for each new problem and the part
that was slowest to train. Wherever an existing pretrained model can do its job, it
is used frozen, behind one interface:

```
problem_module(instance, solution) -> per-element embeddings, and/or
                                      scores over decisions (for routing: an edge heat-map),
                                      and/or complete candidate solutions
```

Three ways of using a frozen model, in increasing order of what has to be trained:

| Use | What is trained here | Example |
|---|---|---|
| Proposal generator | Nothing | A pretrained constructive or heat-map model supplies jump candidates; the core chooses when to jump and from where |
| Feature extractor | A small projection into the core's feature block | Frozen encoder embeddings replace or extend the hand-built per-element features |
| Prior plus correction | A small head conditioned on the search history | The frozen model gives the heat-map; a light trained head adjusts it using what the search has already tried |

Candidates from the literature review include multi-task routing models with public
weights (MVMoE and its successors), POMO-family constructive models, heavy-decoder
and heat-map models for large N, and learned improvement models (DACT, NeuOpt).
Availability of weights and what each was trained on have not been checked and are
checked per model when an idea proposes one. Licences are not a constraint here.

Frozen is the starting point, not a permanent choice. A standing backlog item for the
loop is to revisit each frozen problem module (first the job shop jump model, then
routing) once the core is stable: compare frozen, frozen with a trained correction,
and fine-tuned, under the same proxy budget, and keep whichever the scorecard
supports.

This also changes the training problem in section 8: with the problem module frozen,
only the core and small heads train, which is what makes a one to two hour proxy
realistic.

### Step 1. Orient

Read the project profile (baseline numbers, constraints, harness commands), the running
summary of the ledger, the lessons from the last few experiments, and the literature
notes under `docs/literature/` and `docs/ideas/`.

### Step 2. Diagnose

Before proposing anything, say where the loss is. Split the current gap, time and
memory into sources with a measured size each, using the profiler
(`scripts/profiling/profile_run.py`) and the harness's per-stratum results: for
example, how much of the gap remains if the search runs four times longer (a search
budget ceiling), how much is lost at N = 200 relative to N = 100 (a generalisation
ceiling), which phase takes the time. Proposals are ranked by the ceiling they attack.
This is phases 0 to 3 of the `optimization-heuristic-ideation` skill.

Diagnosis also includes checks that the code does what the method description says,
since three defects were found that way: whether a network's output for one basin
depends on the others, whether any trained parameters are effectively zero, and
whether each learned component still beats a random or trivial replacement. These
checks are scripts, run again whenever the baseline changes.

### Step 3. Ideate

Each idea is written as an **idea card** (format in section 6) before any code:

- the axis it targets (quality, time, complexity, generalisation) and its change class;
- the source: a paper, a known OR technique, or a measurement from step 2. An idea with
  no source is allowed but is labelled as such;
- the mechanism in one sentence, and a prediction with a direction and a rough size on
  a named metric, plus what result would refute it;
- which other axes might get worse;
- the layer it changes (core, adapter or problem module), and for a problem module
  idea, whether an existing pretrained model could be used frozen instead;
- the smallest version of the idea, the files it touches and the flag that gates it.

Ideas are drawn from several directions on purpose, so that the loop does not spend
all its time on one axis:

| Axis | Where ideas come from | Judged mainly on |
|---|---|---|
| Quality | metaheuristics (acceptance rules, restarts, ruin-and-recreate, decomposition, set-partitioning over visited routes), search-control learning | gap at budget, primal integral |
| Time | profiling, caching and incremental computation, cheaper decoding, calling the networks less often | time to reach the baseline's quality, primal integral |
| Complexity | sparse and local attention, k-nearest candidate sets, history compression, decomposition | peak memory and time per iteration as functions of N and history size |
| Generalisation | scale- and distribution-robust features, normalisation, local views, augmentation, decomposition into training-size subproblems | gap on shifted and larger strata relative to in-distribution |

### Step 4. Review

A second agent, which did not write the card, checks it against the ledger (has this or
a near-duplicate been tried, and what happened), against the hard constraints, for
the two invariants, and for whether the prediction is actually testable with the
suite. Outcomes: go, revise, or
park with a reason. Parked ideas stay in the ledger.

### Step 5. Theory (optional)

Used when a claim can be settled on paper more cheaply than by experiment, or when an
experiment alone cannot settle it:

- **equivalence** of a class A change (the new computation returns the same values);
- **complexity** claims (time and memory as functions of N, history size and k);
- **approximation or error bounds** when something is truncated or sparsified;
- **properties of the search** such as whether a move set or decomposition can still
  reach every feasible solution.

A written claim is treated like code: stated precisely with its assumptions, checked by
a different agent, and backed by a numerical check on small cases (for instance,
comparing the fast computation with the slow one on random inputs). A proof that has
not been checked is recorded as a conjecture. A result that would go in a paper is
flagged for Mahdi to read; the loop does not certify theorems on its own authority.

### Step 6. Implement

On a branch per idea (`autoresearch/<id>-<slug>`), in a worktree, as a minimal diff
behind a flag that defaults to off, in the allowed paths only (section 7.7). The
implementer runs the sanity tier and may use the smoke and development tiers freely.
This is phase 2 of the `opt-algo-tester` skill.

### Step 7. Evaluate

The harness runs the tiers in order and stops at the first failure (section 7.8). The
implementer requests a run; it does not run the candidate by hand and report numbers.

### Step 8. Decide

The rule is fixed in advance (section 7.6) and applied by the harness: **keep**,
**reject**, or **inconclusive** (which is treated as reject, with a note on what
sample size would settle it). A kept change still needs the independent re-run in
section 7.7 before it is proposed for `main`.

### Step 9. Log and integrate

The harness appends the run to the ledger; the implementer adds the analysis: did the
result match the prediction, and if not, why not. Kept changes are merged into an
integration branch (`autoresearch/trunk`), which becomes the baseline for the next
idea, and go to `main` as ordinary reviewed pull requests. Rejected branches are not
deleted from the ledger: the commit hash is recorded so the idea can be revisited or
combined later.

Two loop-level rules:

- **Retry limit.** An idea gets at most three validation-tier runs. Every run counts
  and is logged, so "try variants until one passes" is visible and bounded.
- **Combination check.** Kept changes were each tested against the baseline of their
  time. At every milestone the integration branch as a whole is compared with the
  original `main`, and each kept change is removed in turn to confirm it still
  contributes.

---

## 5. Roles and tools

The roles separate who proposes from who judges. They can be run by a small number of
agents; what matters is that no role grades its own work and that the final judge is
the harness.

| Role | Does | May write | May not |
|---|---|---|---|
| Scout | Finds and summarises literature for an axis; extends `docs/literature/` | literature notes | propose its own idea as tested |
| Diagnostician | Step 2: profiles, gap decomposition | diagnosis notes | change solver code |
| Ideator | Step 3: idea cards | idea cards | implement its own card without review |
| Reviewer | Step 4, and the check of any written proof | review verdict on the card | edit the idea to make it pass |
| Implementer | Steps 6 and 9 for one idea | solver code on its idea branch | touch protected paths; run the validation or milestone tier by hand |
| Harness | Steps 7 and 8. Deterministic code | ledger, results | n/a |
| Auditor | Independent re-run and diff review of kept changes, from a clean checkout, without the implementer's narrative | audit verdict | change the candidate |
| Mahdi | Sets constraints and thresholds, holds the milestone seed, approves merges of framework changes, reads flagged theory | decisions | n/a |

Tools:

| Tool | Status | Use |
|---|---|---|
| `scripts/profiling/profile_run.py` | exists | diagnosis; time and memory per phase |
| `scripts/profiling/memory_probe.py` | exists | history size per call, peak memory per network call, equivalence check of rewritten jump inference on saved inputs |
| `docs/ideas/memory-reduction.md`, `docs/results/inference-speed.md` | exist | measured cost breakdown and the first backlog of candidates |
| Mac environment, Fir environment and Slurm scripts | exist | smoke and development tiers on the Mac; validation and milestone tiers on Fir |
| `docs/literature/` (two reviews and an index of 270 papers) | exists | grounding for idea cards |
| `problems/` adapter and problem-module interface | exists | the layer boundary for invariant 1; where a second problem and frozen problem modules plug in |
| PyVRP HGS, in-repo ALNS | exist | reference costs and time-matched baselines |
| `optimization-heuristic-ideation` skill | exists | steps 2 and 3 |
| `opt-algo-tester` skill | exists | steps 6 to 9, with the changes below |
| Evaluation harness, checker, instance generator, ledger | **to build** | section 7 |
| Git worktrees, one branch per idea | convention exists | isolation and exact provenance of every run |

How the loop departs from `opt-algo-tester` as written:

- Its phase 4 estimates a noise floor from two or three baseline runs. Here the
  decision uses paired tests over instances with a minimum effect set in advance
  (section 7.6).
- Its phase 3 lets the session run the benchmark. Here only the harness produces
  numbers that count, and the baseline is re-run in the same batch as the candidate.
- Its memory file and entry format are kept (section 6), with the project profile
  pointing at the harness commands.

---

## 6. Records

Three kinds of record, all in the repository so they survive any one session.

| Record | Location (proposed) | Written by | Form |
|---|---|---|---|
| Idea cards | `docs/autoresearch/ideas/NNNN-slug.md` | ideator, reviewer | one file per idea, with a status line |
| Experiment memory | `docs/autoresearch/experiments.md` | implementer | the `opt-algo-tester` memory file: project profile, running summary table, one entry per experiment |
| Run ledger | `docs/autoresearch/ledger.jsonl` | harness only | one JSON line per harness run, append-only |

Raw per-instance outputs, traces and solution files stay out of git (they are large);
each ledger line records where they are and a hash of the result file.

**Idea card fields.** Id, title, date, author role; axis; change class; source
(citation or measurement); mechanism; prediction and refutation condition; risks to
other axes; implementation surface and flag; status (`proposed`, `parked`, `approved`,
`implemented`, `rejected`, `kept`, `merged`); links to ledger runs.

**Ledger line fields.** Run id; time; idea id; candidate commit and baseline commit;
harness commit and data manifest hash; tier; split and instance-set id; seeds; budget
regime and limits; machine id and core count; per-stratum and overall metrics for
candidate and baseline; paired differences with intervals; checker failures; budget
violations; decision and the rule version that produced it; attempt number for this
idea; path and hash of raw results.

**Experiment entry.** As in the skill: idea card summary, files changed, result table,
analysis against the prediction, one to three lessons, artefact links. Failed and
inconclusive experiments are written up the same way as successes.

The ledger is the source of truth. The summary table in `experiments.md` is derived
from it, and a script can check that the two agree.

---

## 7. Evaluation suite

### 7.1 Principles

1. The solver never sees a reference cost, and the harness never trusts a cost the
   solver reports.
2. Budgets are in time, enforced from outside the solver process, on the same hardware
   for candidate and baselines.
3. Every comparison is paired: same instances, same seeds, same batch.
4. A decision uses a rule and thresholds fixed before the run.
5. Data that decides whether a change is kept is used a limited number of times, then
   replaced.
6. Everything that defines the score (harness, checker, generator, data, references,
   thresholds) is out of the candidate's reach.

### 7.2 Instances and splits

**Strata.** An instance set is a grid of strata; results are reported per stratum and
then aggregated.

| Dimension | Values (proposed) |
|---|---|
| Problem | CVRP, VRPTW |
| Size N | 50, 100 (in-distribution); 200, 500, 1000 (extrapolation) |
| Customer layout | uniform (in-distribution); clustered; mixed uniform and clustered |
| Tightness | training-like; tighter capacity (more routes); for VRPTW, narrower and wider windows |
| Depot | random; central; corner |

Not every combination is needed. The validation set in section 7.8 uses four
in-distribution strata with many instances each and 16 shifted or larger strata with
a few each.

**Sources.**

- *Generated instances* from a seeded generator kept under the harness. The
  in-distribution strata should reproduce the distributions the checkpoints were
  trained on; the shifted strata follow the conventions of the X instances for CVRP
  (Uchoa et al., 2017) and of Solomon and Gehring-Homberger for VRPTW. The
  in-distribution recipes are the two identified in section 2, item 3, run with new
  seeds.
- *Bundled sets* (`MVMoE_data`, `MVMoE_data_50`, `NeuOpt_100`, `NeuOpt_50`), already
  exposed by the paper.
- *Classical benchmarks*: Solomon (N = 100), Gehring-Homberger (N = 200 to 1000), and
  CVRPLIB X (N = 100 to 1000). Public, with published best-known values, so they are
  reported but never used to decide.

**Splits.**

| Split | Contents | Who sees what | Lifetime |
|---|---|---|---|
| Dev | A fixed slice of the bundled sets (by a hash of the instance name) plus a few generated instances per stratum | Loop sees everything, per instance, including solutions | Permanent. Assumed overfitted |
| Validation | Generated, all strata | Loop sees per-stratum aggregates and the decision, not per-instance results | An *epoch*: replaced by a new set from a new seed after a fixed number of decisions (proposed: 30) or at each milestone |
| Confirmation | Generated from the same strata as the validation set, with a different seed, at the start of each epoch | Loop sees the confirmation verdict and aggregates only. Used only for changes already kept on validation | Replaced with the validation set |
| Milestone test | Generated at run time from a seed that is not stored where the loop can read it, including one or two distribution families defined outside the repository | Loop sees the scorecard only | Single use. A new seed every milestone |
| Report sets | The remaining bundled instances and the classical benchmarks | Loop sees the scorecard only | Run at milestones, for tables comparable with the paper and the literature. Never used to keep or reject |

Why this shape: a fixed validation set that is queried hundreds of times is slowly
learned by the loop, even through aggregates. Because the instances are synthetic,
the cheap and complete answer is to replace the set rather than to ration what it
reveals. The same reasoning makes the milestone test single-use: no test instance is
ever evaluated twice, so nothing can leak across milestones.

"Sealed" has to hold even though all agents run under one user account, so it is
implemented by absence, not by permissions: the milestone seed and the definitions of
the held-out families are held by Mahdi and passed to the job at submission; the
instances are generated inside the job on Fir, used, and deleted; only the scorecard
is written back.

**Reference costs.** Each generated instance gets a reference cost from PyVRP's HGS,
run from several seeds at a budget several times the candidate's standard budget,
taking the best. References are computed once per set, stored outside the solver's
reach, and frozen for the set's lifetime. Gaps are signed: a candidate that beats the
reference gets a negative gap. For the classical benchmarks the published best-known
values are used.

### 7.3 Run contract

One solver entry point, used for COAgents and (through adapters) for the baselines:

```
solve --instance <file> --type <cvrp|vrptw> --seed <int> --time-limit <s> --out <dir>
```

- The harness copies the instance file alone into a fresh working directory, with a
  fresh temporary home and cache directory, and starts the solver there. No reference
  cost is passed. The gap-based stopping rule is removed from this entry point; the
  run ends at the time limit.
- The solver overwrites one **incumbent file** in `<dir>` (plain route lists, written
  atomically) every time it finds a better solution. The harness watches the file,
  and on each change takes a copy and stamps it with its own clock. The solver does
  not report times.
- The harness's **checker**, which has its own instance parser and distance function,
  recomputes each written solution: every customer exactly once, capacity on every
  route, time windows and service times for VRPTW, routes start and end at the depot,
  and the cost. An infeasible or missing final solution fails the run. The anytime
  curve is built from these checked, harness-timed copies, so its resolution is the
  harness's polling interval (proposed: 0.1 s), not a handful of checkpoints.
- The checker is itself tested: it must reproduce `BestObj.json` from the bundled
  `.sol` files, and reject a set of deliberately broken solutions.
- The harness records wall time, CPU time of the process tree, peak resident memory,
  peak device memory, and exit status.

### 7.4 Budgets

Two regimes, because the two machines can promise different things.

**Fir (time-matched; the regime that supports claims).** Each run is a job step with a
fixed number of cores (one by default) and, in the GPU regime, one GPU, enforced by
the scheduler's resource limits. The clock starts when the process starts, so imports,
model loading and any precomputation count. The harness kills the process tree at the
limit and uses the last checked incumbent. Thread counts are fixed through the
environment and verified from CPU time: a run whose CPU time exceeds its wall time
times its core count is a violation.

**Mac (work-matched; for fast feedback only).** The machine is shared and has no hard
core pinning, so the limit is on **CPU time of the process tree** with one thread per
library, plus a generous wall-clock kill. CPU runs with a fixed seed are repeatable,
so quality results at the smoke tier are close to noise-free; time results from the
Mac are indicative and are never used for a time claim.

**Budget sizes.** Per instance, proportional to N. The *standard* budget is 60 s
per 100 customers on one CPU core (decided); a *short* budget of a quarter of that is
proposed for the anytime view. All methods get the same budget on the same hardware. Time is always
reported per instance on stated resources; a total over a batch is never reported
alone, because it depends on how many instances were run side by side.

For orientation: 1,000 iterations of `main` took 109 s at N = 50 and about 188 s at
N = 100 on the Mac CPU, and the Routing Arena protocol uses 2.4 N seconds. The
proposed standard budget is therefore roughly a third of the paper's 1,000-iteration
setting on this CPU. Baseline gaps at this budget will be larger than in the paper's
Table 1, and parts of the method that start late (beam search begins after iteration
127) get less of the run. If results comparable with the paper matter more than
iteration speed, the standard budget should be about three times longer and every
compute figure in section 7.8 scales with it. The clock also includes imports, model
loading and the warm start, which take a visible share of the 5 to 20 s smoke budgets;
calibration has to measure that share.

**Hardware regimes.** *CPU-only, one core* is the primary regime, because it is the
one in which the comparison with HGS and ALNS is like for like. *One core plus one
GPU* is reported as a second regime for COAgents and other learned methods; a result
in this regime is never compared with a CPU-only baseline without saying so.

**Baselines, all under the same contract and budget:** frozen `main` (and the current
integration branch); PyVRP HGS; the in-repo ALNS; and a floor, the savings start plus
one local-search pass. The baselines' results for a given set, budget and machine are
computed once and reused; the COAgents baseline is re-run with every candidate.

### 7.5 Metrics and aggregation

Per run (one instance, one seed), from checked solutions:

| Metric | Definition |
|---|---|
| Final gap | (c(T) - c_ref) / c_ref at the time limit T. Signed |
| Primal integral | (1/T) * integral over [0, T] of g(t) dt, with g(t) the gap of the incumbent at time t (taken as 1 before the first solution). A step function over the checked incumbent copies. Lower is better; it rewards reaching good solutions early |
| Time to target | First time at which the run's checked incumbent is at least as good as the baseline's final cost on the same instance and seed; "not reached" if never. Summarised as the share of instances reached and the median time ratio |
| Feasible | Checker verdict on the final solution |
| Peak memory | Resident and device memory, maximum over the run |
| Throughput | Iterations and network calls per second (descriptive only) |

Per stratum: seeds are averaged within an instance first, so the instance is the unit;
then the mean over instances, with the worst-decile mean reported beside it.

Across strata: an unweighted mean over strata (so a large stratum does not dominate),
reported separately for the in-distribution block and the generalisation block.

Derived, per candidate:

- **Scaling exponents**: slopes of log time-per-iteration and log peak memory against
  log N over the size strata, and against history size within a run.
- **Generalisation ratios**: gap on each shifted or larger stratum divided by the gap
  on the matching in-distribution stratum.
- **Failures**: runs that crash, run out of memory or return no feasible solution are
  counted and shown; for aggregation they are given the floor baseline's gap, so
  failing is never better than a poor answer.

The **scorecard** puts these on one page per candidate against the baseline:

| Axis | Headline number | Supporting numbers |
|---|---|---|
| Quality | final gap at the standard budget, in-distribution | worst decile; gap at the short budget |
| Anytime (time and quality together) | primal integral at the standard budget | time to target; win, tie and loss counts |
| Complexity | peak memory and time per iteration at the largest N that runs | scaling exponents; largest N solved within a memory cap |
| Generalisation | mean final gap over the generalisation block | generalisation ratios per stratum; failures |
| Portability | portability check passes (section 7.7); layer the gain comes from | core gain and problem-specific gain reported separately; share of trained parameters that are problem-specific |

Plots at milestones: gap against time for all methods, and performance profiles.

### 7.6 Seeds, tests and the keep rule

**Seeds.** The harness derives seeds from the set id, the instance name and the
repetition number. Candidates cannot choose them. Candidate and baseline use the same
seeds (which only pairs the runs fully for class A changes, but costs nothing).

**Test.** For each headline metric the statistic is the per-instance difference
between candidate and baseline (seeds averaged first). The harness reports the mean
difference with a 95 % interval from a bootstrap over instances, resampled within
strata, and a Wilcoxon signed-rank test as a second opinion that is less sensitive to
a few large differences. Interpretation follows the interval; the two disagreeing is
itself logged.

**Keep rule (classes B and C).** Fixed before the run and recorded with the idea card:

1. *No failures:* every final solution passes the checker and there are no budget
   violations.
2. *Target axis improves:* on the idea's declared axis, the interval for the headline
   metric excludes zero in the improving direction and the mean difference is at
   least the minimum effect.
3. *No other axis gets worse by more than its margin:* for each other axis, the
   interval's bad end stays inside a non-inferiority margin.
4. *The gain is not confined to one stratum* that the idea was tuned on: the direction
   holds in a majority of strata.
5. *The invariants hold:* the layering check and the portability check pass, and a
   core change shows the same direction on both problems.

Because signed gaps can be near zero, quality effects are measured as differences in
percentage points (pp) of gap per instance, not as per-instance ratios. Proposed
starting values, to be replaced after calibration: minimum effect of 0.15 pp on mean
final gap or mean primal integral (about 4 % of the 3.7 % gap the paper reports at
N = 100; see "Sample sizes" below for why not smaller), 10 % on the median
time-to-target ratio, 10 % on peak memory. Non-inferiority margins: 0.15 pp on gap
and primal integral (a tighter margin cannot be verified at this sample size), 5 % on
time and memory. An idea
may declare a trade (for instance, 30 % less memory for 1 % worse gap) in its card
before the run; a trade discovered after the run is a new idea and a new run.

**Keep rule (class A).** Equivalence and speed are tested in two separate runs,
because under a time limit a faster candidate does more iterations and so ends
somewhere else.

1. *Equivalence run* (a harness mode with a fixed iteration cap instead of a time
   limit, used for nothing else): on the dev instances, with fixed seeds on CPU, the
   sequence of decisions (node, move, jump) and of incumbent costs is identical to the
   baseline's.
2. *Timed run:* time per iteration or peak memory improves by at least the minimum
   effect on Fir.

Rewrites such as caching, batching or sparse tensors can change floating-point
results in the last bits, and one changed argmax sends the search down a different
path. So if the equivalence run fails, the harness compares the networks' outputs on
inputs captured from the baseline run: if they agree within a stated tolerance, the
change is "numerically equivalent, trajectory differs" and is judged as class B with
quality as a non-inferiority axis; if they do not, it is simply class B.

**Sample sizes.** With a per-instance standard deviation of the paired gap difference
near 1.5 points (section 2, item 10; measured on 1,000 instances at N = 100 and 1,000
iterations), the 95 % interval on a mean difference has a half-width of about
2.9 / sqrt(n) points: 0.74 at n = 16, 0.24 at n = 150, 0.12 at n = 600. An effect
needs to be about 1.4 times the half-width to be detected four times out of five.
Three consequences:

- The smoke and development tiers can only see effects of roughly a point or more on
  quality. They are for catching breakage and clear losses, and for time and memory,
  which are much less noisy.
- The validation tier puts most of its instances where runs are cheap. Its
  in-distribution block has 600 instances with one seed each, which resolves about
  0.17 points. Since the noise is mostly the seed (section 2, item 10), a second
  seed on the same instance would reduce it about as much as a new instance; new
  instances are preferred because they also guard against a set that happens to
  suit the change.
- The proposed minimum effect on in-distribution gap is therefore 0.15 points, not
  smaller. A change believed to be worth less than that is tested at a milestone-size
  run or bundled with related changes, and is not kept on a validation run alone.

Validation runs are split in two halves. After the first half the harness may stop a
run for futility (the interval already excludes the minimum effect in the improving
direction). It never stops early to declare a keep, so the false-keep rate is not
inflated.

**Calibration, before any idea is judged.** Run the baseline against itself on
different seeds (an A/A test) at each tier. This gives the seed-to-seed spread of each
metric, the false-keep rate of the rule, and the smallest effect each tier can detect,
and it sets the instance counts, seed counts, minimum effects and margins above. The
numbers in this document are placeholders until then.

**Selection across many ideas.** With hundreds of candidates, some will pass by luck,
and the measured gain of those that pass is biased upward. Three measures: the
minimum effect; the retry limit and validation epochs (sections 4 and 7.2); and
confirmation, in which a change kept on validation is re-measured in the independent
re-run on the confirmation set (different instances from the same strata, and
different seeds), and only that second measurement is quoted as its effect. Re-running
on the validation instances would not do: a change that won because of which
instances happened to be in the set would win again.
The milestone test then measures the integration branch as a whole.

### 7.7 Guards against reward hacking

| Way to get a better score without a better method | Guard |
|---|---|
| Read the reference cost or solution | Solver runs in a directory containing only the instance; no reference argument; references stored outside the candidate's tree; gap computed by the harness |
| Report a cost that is not the solution's cost | Checker recomputes from routes with its own parser and distance function |
| Return an infeasible solution, or solve an easier problem (relaxed windows, capacity, rounding) | Checker enforces every constraint from the original instance file |
| Use more than the budget: more threads, a GPU in the CPU regime, child processes, work at import time, results cached on disk from an earlier run | Clock starts at process start; process tree accounted and killed; scheduler-enforced cores and GPUs on Fir; CPU time compared with wall time; fresh home, cache and working directories per run; no network |
| Claim incumbents earlier than they are found (a trace that lies) | Anytime curve built only from checked solutions, timed by the harness's clock |
| Memorise instances or look answers up by instance | Validation sets replaced every epoch; milestone instances do not exist until the run; diff review looks for tables keyed on instance content |
| Exploit an accident of the encoding (customer order, coordinate frame) | Invariance checks at the milestone tier: renumbering customers, or rotating and reflecting coordinates, must not change mean quality beyond seed noise |
| Tune on the data that decides | Dev is open and assumed overfitted; validation reveals aggregates only, is used for a bounded number of decisions, then replaced; milestone test is single-use |
| Try variants or seeds until one passes | Seeds set by the harness; every run appended to the ledger by the harness; three validation runs per idea |
| Make the baseline look worse, or compare with a stale one | Baseline is a tagged commit, run by the harness in the same batch on the same nodes |
| Change the scorer | Harness, checker, generator, data, references and thresholds are on protected paths. The harness is always run from a pinned `main` commit, never from the candidate branch. A candidate diff that touches a protected path is rejected automatically, in the harness and in CI. Data and references are covered by a hash manifest checked at every run |
| Replace the method with something else (for example, hand the whole budget to an off-the-shelf solver) | Dependency and call allow-list (the PyVRP operators already used are allowed; a full solve call is not); at milestones, an ablation in which the learned policies are replaced by random choices must be clearly worse, showing the learned parts still carry the result |
| Buy routing performance by putting routing knowledge into the core | Layering check in CI: core modules import nothing from the adapter or problem module and contain no routing terms. Portability check (below). Core and problem-specific gains reported separately |
| A pretrained model that has already seen the test data, or that does all the work | Model source, version, hash and training distribution recorded in the manifest; evaluation on newly generated instances; the frozen model run on its own under the same time budget is a required baseline, and the combined method has to beat it |
| Train on what is later tested (class C) | A training-data manifest (generator, seeds, instance hashes) recorded with every checkpoint; validation and milestone seeds drawn after training; overlap check by instance hash |
| Describe a result more favourably than the numbers | The decision and the numbers in the ledger come from the harness; the written analysis is beside them, not instead of them |

**Portability check.** A second, deliberately non-routing problem is kept in the
repository as an adapter: a reader, a cost and feasibility function, a set of moves,
solution features, and a problem module. This is job shop scheduling, whose adapter
is being designed separately with a frozen pretrained model for its jump step. The unchanged core
has to run a short search on it at the sanity tier. At first this is an interface
test only (the networks are untrained for that problem, so quality means nothing). If
a second problem is later trained properly, it becomes a set of evaluation strata of
its own, and "the core change helps on a non-routing problem" becomes measurable.
The time and memory of any frozen model count inside the budget like everything
else.

**Independent re-run.** Before a kept change is proposed for `main`, the auditor checks
out the candidate commit cleanly, has the harness run the validation tier on the
confirmation set (section 7.2), and reads the diff against a short checklist (protected paths
untouched, flag present, no instance-keyed data, no new dependencies or solver calls
outside the allow-list, no reads outside the working directory). The auditor works
from the commit and the ledger, not from the implementer's account. If the re-run's
interval does not support the keep rule, the change goes back to "inconclusive".

**Changes to the framework itself.** Any change to a protected path is a separate pull
request that needs Mahdi's approval, is never bundled with a method change, and
triggers a re-run of the baseline and of the A/A calibration.

**What this does not cover.** All agents share one user account, so an agent that set
out to defeat the guards could, for example, edit the ledger. The design makes
shortcuts unavailable in the normal course of work and makes tampering visible (hash
manifest, harness commit pinned in each ledger line, ledger in git); it is not a
security boundary. The milestone test is the backstop, because its instances do not
exist until the run.

### 7.8 Tiers and run times

Every figure below is an estimate. Rows are computed as instances x seeds x budget x
arms, divided by parallel workers; the budgets are the proposed ones from section 7.4.
"Arms" is 2 where the COAgents baseline is re-run beside the candidate. Reference and
classical baseline runs are computed once per set and listed separately. Nothing above
N = 100 has been measured, and nothing has been timed on Fir, so the first
implementation task is to calibrate these.

| Tier | Where | Instances | Seeds | Budget per run | Compute | Wall time | Used for |
|---|---|---|---|---|---|---|---|
| T0 sanity | Mac | 2 (N = 50) | 1 | 5 s | under 1 core-min | under 1 min | Does it run; checker and unit tests pass; protected paths untouched |
| T1 smoke | Mac | 24 dev (6 per problem and size, N = 50 and 100) | 1 | 10 s (N = 50), 20 s (N = 100), CPU time | 6 core-min per arm | 2 to 4 min with 4 workers (baseline cached per day) | Many iterations a day; catches clear losses. Never a keep |
| T2 development | Mac or Fir | 64 dev (in-distribution, plus N = 200) | 2 | standard (30 to 120 s) | about 2.3 core-h per arm, 4.5 for 2 arms | 35 min (baseline cached) to 70 min on the Mac with 4 workers; about 10 min on 32 Fir cores plus queue | Reject or go on. Tuning is allowed here |
| T3 validation | Fir | 792: an in-distribution block of 600 (2 problems x N = 50 and 100 x 150) and a generalisation block of 192 (16 strata x 12, N = 100 to 500) | 1 (in-distribution), 2 (generalisation) | standard (30 to 300 s) | about 22 core-h per arm, 44 for 2 arms | 40 to 60 min on 64 cores plus queue | The keep decision. Counted against the retry limit and the epoch |
| T3 re-run | Fir | the confirmation set: same strata and size, different instances | as T3 | standard | about 44 core-h (both arms) | 40 to 60 min | Confirmation by the auditor |
| T4 milestone | Fir | about 600 fresh (all strata, held-out families, N up to 1000) plus report sets | 5 | standard and short | about 230 core-h per arm, 460 for 2 arms on the fresh set; report sets extra | 3 to 4 h on 128 to 192 cores | Scorecard of the integration branch; numbers for tables. Every 10 or so kept changes, or on request |

One-off costs per instance set (estimates): references for a validation epoch, 792
instances x 3 seeds at four times the standard budget, about 175 core-h; HGS, ALNS and
floor baselines for the same set at the standard budget, about 65 core-h. The
confirmation set costs the same again, so about 480 core-h per epoch for both. For a milestone set these are roughly three to four times larger,
mostly because of N = 1000.

What this gives in practice: tens of smoke runs a day per implementer on the Mac, a
handful of development runs (more if they go to Fir), and a validation decision in about an hour of Fir time
plus queueing. A validation epoch of 30 decisions costs on the order of 2,300 core-h
including confirmation re-runs and the references for both sets.

Scheduling on Fir (from [`docs/setup/fir.md`](../setup/fir.md)): the CPU allocation
currently has low priority, with waits from a few minutes to about an hour for small
jobs, while small GPU slices with 2 to 8 cores start at once. If CPU-only stays the
regime for claims, validation wall time will often be dominated by the queue; running
the CPU-only arms inside GPU-slice jobs without using the GPU is a possible way round
it, to be tried during calibration.

Open points the calibration must settle: whether `main` runs at N = 500 and 1000 at
all, and in how much memory (if it does not, those strata start as recorded failures
and become the first complexity targets); whether the GPU regime on H100 slices is
worth running at the validation tier or only at milestones; the per-instance spread
of paired differences at each size and budget (only N = 100 at 1,000 iterations is
known), which fixes the block sizes.

**Promotion.** T0 must pass to run T1. T1 must not be clearly worse to run T2. T2 must
show the predicted direction to request T3. T3 decides. A T3 keep goes to the re-run.
T4 is run on the integration branch only, on Mahdi's trigger.

---

## 8. Training inside the loop

Full training is too slow for a loop: a week or more per model, and longer for the
jump agent. The loop therefore never asks "is this change better after full
training?" directly. It asks a cheaper question whose answer is shown to agree with
the expensive one often enough, and it escalates only the candidates that pass.

### 8.1 Prerequisite: a training pipeline in the repository

To be rebuilt from the paper's Appendix E and F and the label code in `model/`:

- **Data generation.** For the selection agents: a near-optimal solution per instance
  from HGS, perturbation to controlled gaps, random improving moves to build search
  graphs, and sub-graph sampling with one positive move per sub-graph. For the jump
  agent: ALNS trajectories as search graphs, paired with the reference solution.
- **A fixed training corpus**, generated once on Fir from recorded seeds, stored
  outside git with a manifest (generator version, seeds, instance hashes), plus a
  held-out *label set* from different instances.
- **Training scripts** for both models with the paper's hyper-parameters, able to
  resume from the released checkpoints.

Acceptance test for the rebuilt pipeline: the released checkpoints must score well on
the rebuilt label set (their loss and accuracy close to what a converged model would
show, and far better than a random model). If they do not, the rebuilt labels differ
from what the weights were trained on, and that has to be resolved before anything
else. A second test: resuming from a released checkpoint for a short time must not
make search performance worse.

The original code and intermediate checkpoints are not recoverable, so the rebuild is
the only route. One consequence for section 8.3: there are no saved checkpoints from
the original runs to use as known variants, so every long-budget point in the proxy
study has to be trained.

### 8.2 The proxy

**Fixed budget.** A proxy run is a fixed wall-clock training budget on fixed hardware
(proposed: 90 minutes on one H100), started and stopped by the harness, on the fixed
corpus. Whatever the candidate changes (architecture, loss, features, batch size), it
gets the same budget, so a change that makes each step slower pays for it.

**Like-for-like baseline.** A proxy-trained candidate is compared with the *baseline
trained under the same proxy*: same budget, corpus, starting point and training
seeds. It is never compared with the week-long released checkpoint, which it would
lose to for reasons that have nothing to do with the idea.

**Three starting points**, chosen by what the idea changes:

| Mode | When | How |
|---|---|---|
| Warm start | The change keeps the released weights usable: losses, labels, training data, sampling, regularisation, added inputs or modules that can be initialised so the network computes the same function at the start | Both arms resume from the released checkpoint. The proxy measures how much the change improves a trained model within the budget |
| Frozen problem module | The problem module is a pretrained model used as is (section 4, invariant 2) | Only the core, or a small head or projection, trains. Fewest trainable parts and the fastest to converge, so the preferred mode when it applies |
| Reduced scale from scratch | The change breaks weight compatibility: different backbone, attention, embeddings | Both arms train from random initialisation on a smaller setting that converges within the budget (smaller N such as 20 or 50, smaller search graphs, fewer steps). Unchanged modules may be loaded from the checkpoint in both arms |

Warm start is the default because it is closer to the real setting and most ideas fit
it. Its known bias is toward changes that are close to what the weights already do.
Reduced scale is biased the other way: toward changes that learn fast early and may
not be the best when trained to convergence.

**What is measured.** Two levels, with different jobs:

- *Offline label metrics* on the held-out label set, computed during training: for
  the selection agents, top-1 and top-3 accuracy of the best move and ranking quality
  of the node score; for the jump agent, loss and edge recall against the reference
  solution. These are cheap, give a learning curve, and are used for sanity checks,
  early stopping of failed runs and diagnosis. They never decide a keep, because
  imitation accuracy and search performance are not the same thing.
- *Search performance* of the proxy-trained models, through the ordinary harness
  (development tier, then validation tier). This is what decides.

**Seeds.** Training adds its own run-to-run variation on top of the search's. Each arm
is trained from at least two training seeds, and the paired comparison is over
instances with training seeds averaged. How large the training-seed spread is will be
measured in calibration; if it is large, three seeds or a longer budget is needed.

### 8.3 Showing that the proxy is a good proxy

A proxy is only useful if ranking variants by it mostly agrees with ranking them by
longer training. That is measured once, before the proxy is used for decisions, and
again whenever the proxy recipe changes.

1. Assemble 8 to 10 **known variants** that are expected to differ: for example fewer
   layers or heads, no positional encodings on the search graph, a quarter of the
   training data, a different loss weighting, and the pooling-index fix.
2. Train each under the proxy (two seeds) and evaluate on the development tier.
3. Train each for a much longer budget (proposed: 12 to 24 hours; one seed) and
   evaluate the same way.
4. Report the rank correlation between proxy and long-budget results, the share of
   pairs ordered the same way, and the seed-to-seed spread of the proxy.

The proxy is accepted if the rank correlation is high (proposed: 0.7 or more) and the
seed spread is smaller than the differences between variants that matter. If it is
not, the budget is lengthened, or the reduced-scale setting changed, and the study
repeated. The outcome also says what size of proxy difference is meaningful, which
sets the keep threshold for class C.

Cost of this study (estimate): 10 variants x 2 seeds x 1.5 h plus 10 x 18 h, about
210 GPU-hours, once.

### 8.4 Rungs

Candidates climb a ladder of budgets, and most stop at the first rung (the
successive-halving idea behind Hyperband; Li et al., 2018). Only the top
rung supports a claim in a paper.

| Rung | Budget per arm | Used for | Outcome |
|---|---|---|---|
| R0 sanity | minutes | Does it train: loss falls, a single batch can be overfitted, shapes and labels are right | pass or fail |
| R1 proxy | 1.5 GPU-h x 2 seeds | The keep-or-reject decision inside the loop, by search performance at the development and validation tiers | reject, or "promising" |
| R2 confirmation | 12 to 24 GPU-h, 1 or 2 seeds | Candidates that were promising at R1; checks that the gain survives longer training | kept on the integration branch, or rejected |
| R3 full | the full schedule (about a week) | The integration branch with all kept class C changes, at milestones, on Mahdi's trigger | new released checkpoints; the only numbers reported as final |

Cost of one class C idea at R1 (estimate): 2 arms x 2 seeds x 1.5 h = 6 GPU-hours of
training, plus the search evaluation of each trained model. The baseline arm is
shared by every idea tested against the same baseline and corpus, so the marginal
cost is about 3 GPU-hours per idea and about half a day end to end including queueing
and evaluation. That allows a few class C ideas per day, against tens of class A and
B iterations.

Because rankings at a short budget can reverse later (a slow starter can win), a
class C change is recorded as *kept at R2*, not as proven, until an R3 run includes
it. If R3 is worse than expected, the ablation in section 4 (removing each kept
change in turn) is run at the R2 budget to find which change did not carry over.

### 8.5 Making training itself faster

Shortening real training is worth more than any proxy, and is a legitimate target for
the loop (classes A and B applied to the training code): the inference speed-ups
already measured (active-basin input, caching) apply to the forward pass in training
too; mixed precision, larger batches on H100s instead of P100s, and data loading are
unexplored. The jump agent's slow convergence deserves a diagnosis of its own before
any proxy is built around it, given that its cross-solution attention parameters are
effectively zero in the released checkpoints (section 2, item 11): part of that
network may not be learning at all.

### 8.6 Guards specific to training

| Risk | Guard |
|---|---|
| Training longer or on more hardware than the budget | The harness launches training, enforces the wall-clock limit and takes the checkpoint itself |
| Training on evaluation instances | Training corpus fixed and listed in a manifest; validation and milestone instances are generated from seeds drawn afterwards; overlap check by instance hash |
| Starting from undeclared weights | The starting checkpoint is declared in the idea card and identified by hash; loading any other weights is a protected-path violation |
| Picking the best of many training seeds | Seeds set by the harness; all runs logged |
| Tuning the proxy recipe until a favoured idea wins | The proxy recipe is a protected path; changing it requires repeating the study in 8.3 |
| Selecting checkpoints on evaluation data | The checkpoint is the one at the end of the budget, or one chosen on the held-out label set only |

---

## 9. Phasing and build order

**Phase 1: inference-time changes only** (classes A, B and D). Needs nothing that is
not in the repository apart from the harness.

**Phase 2: changes that need retraining** (class C). Needs the training pipeline and
corpus (section 8.1) and the proxy study (section 8.3). It is built in parallel with
phase 1, because it is the longer path: rebuild and acceptance tests, corpus
generation, then roughly 210 GPU-hours for the proxy study.

Build order once this design is agreed (each a small pull request):

1. The run contract: a budget-only solver entry point with no reference cost, writing
   checkpointed routes; adapters for HGS, ALNS and the floor baseline.
2. The layering check against `problems/` (the interface itself is done), and the
   second problem for the portability check.
3. The checker and its tests against the bundled `.sol` files.
4. The harness: working-directory isolation, budget enforcement, metrics, paired
   statistics, ledger writer, protected-path check.
5. The instance generator and the first dev and validation sets, with references.
6. Calibration: A/A runs at every tier, timing and memory at N = 200, 500 and 1000 on
   Fir; then fix instance counts, budgets and thresholds, and update this document.
7. The project profile and record templates; then the first loop iterations.

---

## 10. Decisions needed

1. **Training code (decided).** The original training and data-generation code and
   intermediate checkpoints cannot be recovered. The pipeline is rebuilt from the
   paper's appendix as in section 8.1, as a separate piece of work aligned with the
   proxy tier. The acceptance tests in 8.1 are the check that the rebuilt labels
   match what the released weights were trained on.
2. **Proxy training.** The proposed proxy (90 minutes on one H100, warm start by
   default, two seeds, confirmation at 12 to 24 hours, full training only at
   milestones) and the one-off study of about 210 GPU-hours to validate it.
3. **CVRP training set.** Were the CVRP agents trained on the seed-1234 instances that
   are also the test set (section 2, item 3)? This does not block the design, since
   the suite evaluates on new instances, but it affects how the paper's CVRP numbers
   should be described and whether the CVRP checkpoints should be retrained.
4. **Sizes and problems.** Is N up to 1000 the right ceiling for now, and are CVRP and
   VRPTW both in scope from the start?
5. **Primary regime (decided).** Claims are made on one CPU core, time-matched
   against HGS and ALNS, at 60 s per 100 customers, with the GPU regime reported
   beside it.
6. **Thresholds.** The minimum effects and margins in section 7.6, as starting values
   before calibration. (The standard budget is decided: 60 s per 100 customers. It
   is about a third of the paper's 1,000-iteration setting, so gaps at this budget
   will be larger than the paper's Table 1; see section 7.4.)
7. **Milestone seed.** Mahdi holds the seed and triggers milestone runs. Is that
   workable, and how often?
8. **Method boundary.** What must a candidate keep to still count as COAgents?
   Proposed: decisions are made from the search history by a problem-independent
   core; problem knowledge lives only in the adapter and the problem module; frozen
   pretrained models are allowed as problem modules when declared; full calls to a
   classical solver are not.
9. **Second problem (decided).** Job shop scheduling is the second problem, ahead
   of flexible job shop. The problem-adapter refactor is built first, because both
   the job shop work and this loop need it. Its jump step uses a frozen pretrained
   model for now.
10. **Pretrained weights (decided).** No licence restriction on which pretrained
    models may be used, and weights may be committed. Source, version and hash are
    still recorded for provenance.
11. **Autonomy.** Does a kept and re-run-confirmed change go to `main` through the
   normal review alone, or does each need Mahdi's approval?
12. **Compute.** A rough ceiling on Fir core-hours and GPU-hours per week for the loop.

---

## 11. References

Looked up while writing (v) or cited from memory (m).

- Karpathy, A. *autoresearch*. GitHub repository, 2026. https://github.com/karpathy/autoresearch (v)
- Romera-Paredes, B. et al. Mathematical discoveries from program search with large language models. *Nature* 625, 2024. (m)
- Novikov, A. et al. AlphaEvolve: a coding agent for scientific and algorithmic discovery. arXiv:2506.13131, 2025. (v)
- Yamada, Y. et al. The AI Scientist-v2: workshop-level automated scientific discovery via agentic tree search. arXiv:2504.08066, 2025. (v)
- Luo, Z., Kasirzadeh, A., Shah, N. The more you automate, the less you see: hidden pitfalls of AI scientist systems. arXiv:2509.08713, 2025. (v)
- Huang, Y. et al. Reward hacking challenges oversight of autonomous research agents. arXiv:2609.28614, 2026. (v, abstract only)
- BaitBench: measuring agent reward hacking with optional shortcuts planted in ML tasks. arXiv:2608.30724, 2026. (v, abstract only)
- Hooker, J. N. Testing heuristics: we have it all wrong. *Journal of Heuristics* 1, 1995. (m)
- Johnson, D. S. A theoretician's guide to the experimental analysis of algorithms. DIMACS Series 59, 2002. (m)
- Bartz-Beielstein, T. et al. Benchmarking in optimization: best practice and open issues. arXiv:2007.03488, 2020. (v)
- Accorsi, L., Lodi, A., Vigo, D. Guidelines for the computational testing of machine learning approaches to vehicle routing problems. *Operations Research Letters* 50, 2022. (m)
- Thyssens, D., Dernedde, T., Falkner, J. K., Schmidt-Thieme, L. Routing Arena: a benchmark suite for neural routing solvers. arXiv:2310.04140, 2023. (v)
- 12th DIMACS Implementation Challenge: Vehicle Routing, competition rules, 2022. https://dimacs.rutgers.edu/programs/implementation-challenges/vehicle-routing (v)
- Berthold, T. Measuring the impact of primal heuristics. *Operations Research Letters* 41, 2013. (m)
- Dolan, E. D., Moré, J. J. Benchmarking optimization software with performance profiles. *Mathematical Programming* 91, 2002. (m)
- Demšar, J. Statistical comparisons of classifiers over multiple data sets. *JMLR* 7, 2006. (m)
- Agarwal, R. et al. Deep reinforcement learning at the edge of the statistical precipice. NeurIPS, 2021. (m)
- Dwork, C. et al. The reusable holdout: preserving validity in adaptive data analysis. *Science* 349, 2015. (m)
- Blum, A., Hardt, M. The ladder: a reliable leaderboard for machine learning competitions. ICML, 2015. (m)
- Kool, W., van Hoof, H., Welling, M. Attention, learn to solve routing problems! ICLR, 2019. (m; generator recipe and seed checked against the bundled files)
- Li, L. et al. Hyperband: a novel bandit-based approach to hyperparameter optimization. *JMLR* 18, 2018. (m)
- Uchoa, E. et al. New benchmark instances for the capacitated vehicle routing problem. *EJOR* 257, 2017. (m)
- Solomon, M. M. Algorithms for the vehicle routing and scheduling problems with time window constraints. *Operations Research* 35, 1987. (m)
- Gehring, H., Homberger, J. A parallel hybrid evolutionary metaheuristic for the vehicle routing problem with time windows. EUROGEN, 1999. (m)
- Zhou, J. et al. MVMoE: multi-task vehicle routing solver with mixture-of-experts. ICML, 2024. (reference [38] of the COAgents paper; generator and baseline scripts read from its public repository)
