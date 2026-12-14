# State of the art for COAgents' problems, and the benchmarks the paper misses (December 2026)

This note answers three questions for the problems COAgents targets (CVRP, VRPTW, and
job shop scheduling, which is being added):

1. Which learned methods are now the strongest, in numbers that can be set beside the
   COAgents paper (Yakovenko, Mostajabdaveh et al., arXiv 2605.20618)?
2. Which benchmarks and baselines does the paper leave out that reviewers will expect?
3. Where does COAgents likely stand?

It builds on [neural-co-review.md](neural-co-review.md), which maps the field, and does
not repeat it. That review places COAgents without making recommendations. This note
makes recommendations. New papers are added to [papers.csv](papers.csv) with the
reading depth used here.

## 1. How the numbers were collected

- **Sources.** Each number in the tables was read from the results table of the paper
  that reports it, using text extracted from the arXiv PDF. Rows that come only from
  an abstract or a search summary are marked *(abstract)* and carry no number.
- **Gaps are not portable across test sets.** VRPTW-100 alone has three different
  public test sets in this note (Section 3). Their reference objectives differ (24.34,
  25.42 and 12.98), and OR-Tools scores 6.30% on one and 1.51% on another. Each table
  therefore names its test set, its gap reference, the seconds per instance and the
  hardware, and methods are ranked only within one table.
- **The comparison regime.** Mahdi's main regime (decision
  `agents/decisions/2026-12-13_autoresearch-main-comparison-regime.md`) is one CPU
  core, time-matched with HGS and ALNS, at 60 s per 100 customers (0.6 s per
  customer), with a GPU run reported beside it. Published learned-search results almost
  all use a GPU. The closest published protocol is the one in NDS and VRPAgent:
  0.12 s per customer (5 s at N=100, 60 s at N=500), a single CPU core for the CPU
  methods, plus one A100 for the GPU methods. The COAgents regime gives five times that
  budget, so at 0.6 s per customer HGS and SISRs will be closer to the best known
  solutions than in the tables below.
- **Per-instance time.** The COAgents paper reports total wall-clock time over the
  test set. Divided by the number of instances, COAgents takes about 16 s per CVRP-100
  instance (1.9 days over 10,000) and about 19 s per VRPTW-100 instance (Table 3 of
  the paper). Both are at 1,000 iterations on hardware the paper describes as
  comparable to an A100, not under the single-core regime.

## 2. Short answer

**Top learned methods to compare against.**

| Problem | Learned search (main comparison) | Constructive, with sampling or test-time search | Non-neural baselines needed besides HGS |
|---|---|---|---|
| CVRP | NDS (TMLR 2025), NeuOpt with 20k steps or a time limit (NeurIPS 2023), VRPAgent (TMLR 2026; LLM-designed operators, one CPU core) | LEHD with RRC, SGBS-EAS; ICAM and ELG for generalization to the X set | SISRs |
| VRPTW | NDS (TMLR 2025), VRPAgent (TMLR 2026, N≥500) | RouteFinder (RF-TE, its best variant in its own table) | SISRs, which beats PyVRP-HGS on VRPTW at short budgets for N≥500 |
| JSSP | TBGAT and L2S at 5,000 steps (UAI 2024, ICLR 2024) | SEVAL (2025), SI GD (TMLR 2024), SLIM (NeurIPS 2024) | CP-SAT and a tabu search (TS with N5 or i-TSAB) |

**Benchmarks missing from the paper.** The paper tests only uniform random instances at
N ≤ 100 from the MVMoE and NeuOpt test sets. Missing:

- CVRP: CVRPLib X (Uchoa et al. 2017, 100 to 1,000 customers) and XML100 (Queiroga et
  al. 2022, 10,000 instances with N=100 and proven optimal solutions, which fits the
  current models with no retraining for size).
- VRPTW: Solomon (56 instances, N=100, the same size as the trained models) and
  Gehring-Homberger (200 to 1,000 customers).
- JSSP: Taillard and DMU as the main sets, with ABZ, FT, LA, ORB, SWV and YN at small
  sizes (already planned in `docs/ideas/jssp-integration-design.md`, E5).
- Protocols: a fixed time budget normalized across machines, as in the Routing Arena
  (PassMark ratio, WRAP metric) and the 12th DIMACS challenge (time-normalized
  scoring over the run).

**Where COAgents likely stands.** The paper's CVRP table is NeuOpt's own table, on
NeuOpt's 10,000-instance test set. On that same set, NeuOpt reports 0.15% at about the
same time per instance as COAgents (16 s), against COAgents' 2.72%; the paper quotes
NeuOpt's shortest configuration (1.94%). NDS reports 0.04% in 5 s on another set of the
same distribution (Section 3.1). On VRPTW the paper's "state of the art among
learning-based methods" is measured against constructive models only. NDS, published
in TMLR in May 2025 before the COAgents preprint, reports −0.19% against PyVRP-HGS at
N=100 on its own set, while COAgents is at 3.69% against HGS on the MVMoE set. The two
sets differ, so this does not rank them, but it means the claim cannot be made without
running NDS on the MVMoE set. On the harness (one CPU core, 20 s at N=100, a third of
the main regime's budget), COAgents was 3.5 pp from the reference solutions, HGS
0.1 pp and ALNS 4.2 pp, on 24 development instances (`docs/autoresearch/first-run.md`).
The active-basin change merged since then measured about −1.1 pp (Section 6).

## 3. CVRP

### 3.1 CVRP-100

**(a) The paper's test set: NeuOpt's 10,000 instances.** The COAgents paper takes its
CVRP baselines from NeuOpt's Table 1 (its reference [25]); NeuOpt generated the
instances uniformly following Kool et al. Gap relative to HGS (15.563). Time per
instance is NeuOpt's total time divided by 10,000.

| Method | Type | Gap | Time per instance | Hardware | Source |
|---|---|---|---|---|---|
| HGS | classical | 0 | about 22 s | 1 CPU | NeuOpt Table 1 |
| LKH-3 | classical | 0.54% | about 49 s | 1 CPU | NeuOpt Table 1 |
| POMO+EAS+SGBS (long) | constructive + search | 0.10% | about 35 s | GPU | NeuOpt Table 1 |
| NeuOpt (D2A=5, 40k steps) | learned k-opt | 0.10% | about 33 s | GPU | NeuOpt Table 1 |
| **NeuOpt (D2A=5, 20k steps)** | learned k-opt | **0.15%** | **about 16 s** | GPU | NeuOpt Table 1 |
| NeuOpt (D2A=5, 6k steps) | learned k-opt | 0.30% | about 5 s | GPU | NeuOpt Table 1 |
| NeuOpt (D2A=1, 10k steps) | learned k-opt | 0.60% | about 1.7 s | GPU | NeuOpt Table 1 |
| DACT | learned 2-opt | 1.11% | about 15 s | GPU | NeuOpt Table 1 |
| NeuOpt (D2A=1, 1k steps) | learned k-opt | 1.94% | about 0.2 s | GPU | NeuOpt Table 1; the row the paper quotes |
| **COAgents (1k)** | learned search | **2.72%** | about 16 s | GPU-class | COAgents Table 2 |

**(b) Kool et al.'s 10,000-instance test set, 5 s per instance.** Same distribution,
different instances and a different HGS run (15.57). Do not rank these rows against
table (a) by gap.

| Method | Type | Gap | Time per instance | Hardware | Source |
|---|---|---|---|---|---|
| HGS | classical | 0 | 5 s | 1 CPU core | NDS Table 1 |
| SISRs | classical | 0.32% | 5 s | 1 CPU core | NDS Table 1 |
| LKH-3 | classical | 0.50% | 41 s | 1 CPU core | NDS Table 1 |
| **NDS** | learned ruin and rebuild | **0.04%** | 5 s | A100 + 1 core | NDS Table 1 |
| NeuOpt, time limit | learned k-opt | 0.15% | 5 s | A100 | NDS Table 1 |
| SGBS-EAS, time limit | constructive + search | 0.17% | 5 s | A100 | NDS Table 1 |
| LEHD, time limit | constructive + RRC | 0.30% | 5 s | A100 | NDS Table 1 |
| BQ, beam 64 | constructive | 1.13% | 1 s | A100 | NDS Table 1 |

Two points about the paper's table:

- It quotes NeuOpt's shortest configuration (1.94%, about 0.2 s per instance). On the
  same instances and at about the same time per instance as COAgents, NeuOpt reports
  0.15%. Reviewers will check this row.
- NDS does not appear in the paper. Its code is public (`github.com/ahottung/NDS`),
  and it was published 12 months before the preprint.

### 3.2 Larger CVRP (N = 500 to 2,000), 0.12 s per customer

From the VRPAgent table (Table 1), which shares its test sets and budgets with NDS. Gap
is relative to SISRs, so negative numbers beat SISRs.

| Method | Hardware | N=500 | N=1000 | N=2000 |
|---|---|---|---|---|
| SISRs | 1 CPU core | 0 | 0 | 0 |
| HGS | 1 CPU core | 0.00% | 0.84% | 2.33% |
| NDS | A100 + 1 core | −0.20% | −0.07% | −0.07% |
| VRPAgent | 1 CPU core | −0.12% | −0.19% | −0.11% |
| LEHD (RRC) | A100 | 1.06% | 3.25% | 7.25% |
| NVIDIA cuOpt | CPU + GPU | 1.98% | 3.78% | 5.66% |

VRPAgent matters for the single-core regime: it uses one CPU core, no GPU, and is level
with or ahead of NDS. It is an LLM-designed operator set inside a fixed metaheuristic,
not a neural policy. Its code is public (`github.com/ai4co/vrpagent`).

### 3.3 Generalization to CVRPLib X (Uchoa et al. 2017)

From the ICAM paper (IEEE T-ITS), Table VII, 100 X instances, gap to best known
solutions, greedy or augmented constructive decoding (under 3 s per instance):

| Method | N ≤ 200 | 200 < N ≤ 500 | 500 < N ≤ 1000 | All 100 |
|---|---|---|---|---|
| POMO, aug×8 | 6.90% | 15.04% | 40.81% | 21.49% |
| LEHD, greedy | 11.35% | 9.45% | 17.74% | 12.52% |
| ELG, aug×8 | 4.51% | 5.52% | 7.80% | 6.03% |
| ICAM, aug×8 | 4.41% | 3.92% | 4.70% | 4.28% |

These are constructive models without long search, so they are a floor rather than a
bar. A learned-search method should be compared with HGS and SISRs on X at the
regime's 0.6 s per customer. No learned-search paper read here reports a full X-set
table at a fixed budget. That is an opening for COAgents.

### 3.4 Newer CVRP work to know about

- **DyNACO** (2026, ACM conference; arXiv 2606.04039): neural guidance of an ant
  colony search that observes the pheromone state during search; reports improving
  every one of 14 large CVRPLib instances over its unguided backend. *(abstract and
  setup read; tables not checked)*
- **AILS-AHD** (arXiv 2602.23092): LLM-designed ruin heuristics inside AILS; reports
  new best known solutions on 8 of 10 large CVRPLib instances. *(abstract)*
- **PyVRP+** (arXiv 2604.07872) and **RFTHGS** (ICLR 2026): LLM-written components
  inside HGS. *(abstract)*
- **JAMPR+/L2D** (arXiv 2609.26275) claims to beat HGS on over 85% of CVRPLib
  instances. The claim is per instance, the gap is relative to the best solution seen
  across methods, and the time budgets are not matched. Treat it as unverified.
- **NICO** (arXiv 2604.06940): a learned local search aimed at size generalization;
  reports NeuOpt and DACT failing badly above their training size. *(search summary)*
- **SPO** (arXiv 2609.31179): LLM-discovered destroy and repair programs for LNS on
  TSP and CVRP. **FOVEA** (arXiv 2609.22350): a learned destroy step for LNS on MILP
  families, cast as image segmentation. Both relate to the Jump Agent's role.
  *(abstract)*

## 4. VRPTW

### 4.1 Three test sets, not one

| Test set | Used by | Reference | Reference objective, N=100 |
|---|---|---|---|
| MVMoE (Zhou et al., ICML 2024), 1,000 instances | COAgents paper, MVMoE, POMO-MTL | HGS | 24.34 |
| RouteFinder (TMLR 2025), 1,000 instances | RouteFinder; likely the later RL4CO-based multi-task papers (not checked per paper) | HGS-PyVRP | 25.42 |
| NDS (TMLR 2025): Queiroga locations, Solomon-style time windows | NDS, VRPAgent | PyVRP-HGS | 12.98 |

COAgents' gaps can be set only beside the first row's methods. To compare with the
newer multi-task models or with NDS, COAgents has to be run on their sets.

### 4.2 Best results reported on each set (N=100)

| Set | Method | Type | Gap to its HGS | Time per instance | Hardware | Source |
|---|---|---|---|---|---|---|
| MVMoE | POMO | constructive | 4.31% | batched, 11 s per 1,000 | GPU | COAgents Table 1 |
| MVMoE | ALNS (1k iterations) | classical | 4.68% | about 10 min | CPU | COAgents Table 1 |
| MVMoE | **COAgents** | learned search | **3.69%** | about 19 s | GPU-class | COAgents Tables 1 and 3 |
| RouteFinder | RF-TE | constructive | 3.18% | batched, 7 s per 1,000 | GPU | RouteFinder Table 1 |
| RouteFinder | MVMoE | constructive | 3.79% | batched | GPU | RouteFinder Table 1 |
| NDS | SISRs | classical | 0.20% | 5 s | 1 CPU core | NDS Table 1 |
| NDS | SGBS-EAS, time limit | constructive + search | 1.22% | 5 s | A100 | NDS Table 1 |
| NDS | **NDS** | learned ruin and rebuild | **−0.19%** | 5 s | A100 + 1 core | NDS Table 1 |

On the RouteFinder set, RF-TE's 3.18% is already below COAgents' 3.69%, but the sets
differ and cannot be ranked against each other. On the NDS set, a learned search
method sits within 0.2% of (and below) PyVRP-HGS in 5 s.

### 4.3 Larger VRPTW (N = 500 to 2,000), 0.12 s per customer

From VRPAgent Table 1. Gap relative to SISRs.

| Method | Hardware | N=500 | N=1000 | N=2000 |
|---|---|---|---|---|
| SISRs | 1 CPU core | 0 | 0 | 0 |
| PyVRP-HGS | 1 CPU core | 1.91% | 3.08% | 3.62% |
| NDS | A100 + 1 core | −0.30% | −0.16% | 0.00% |
| VRPAgent | 1 CPU core | −0.24% | −0.33% | −0.33% |
| NVIDIA cuOpt | CPU + GPU | 2.60% | 3.11% | 3.85% |

At short budgets PyVRP-HGS is not the strongest classical VRPTW solver: SISRs beats it
by 2% to 3.6% from N=500. A VRPTW comparison that uses HGS as the only classical
baseline will be questioned. SISRs (Christiaens and Vanden Berghe, Transportation
Science 2020) should be added.

### 4.4 Learned methods on Solomon and Gehring-Homberger

No 2025-2026 learned-search paper read here reports a full Solomon or Gehring-Homberger
table at a fixed budget. RL-AVNS (learning to search for VRP with multiple time
windows) reports on both, for a different variant *(search summary)*. This is the second
opening for COAgents: Solomon's 56 instances have N=100, so the current VRPTW model can
be tested without retraining for size.

## 5. Job shop scheduling

### 5.1 Taillard (80 instances, 15×15 to 100×20)

Gap to the best known makespan, averaged over the eight size groups (10 instances
each). Means for L2S and TBGAT are computed here from their per-size rows.

| Method | Type | Mean gap | Largest group (100×20) | Time per instance | Source |
|---|---|---|---|---|---|
| CP-SAT, 1 h | exact solver | 2.0% | 3.9% | up to 1 h | SEVAL Table 1 |
| **TBGAT, 5,000 steps** | learned improvement (N5 swaps) | **5.4%** | 1.2% | 2 to 7 min, RTX A6000 | TBGAT Table 2 |
| SEVAL | constructive with self-evaluation | 6.5% | 0.5% | about 30 s at 100×20 | SEVAL Table 1 |
| L2S, 5,000 steps | learned improvement (N5 swaps) | 7.4% | 3.0% | 1.5 to 8.4 min | L2S Table 1 |
| SI GD (Pirnay and Grimm) | constructive, self-improvement | 8.2% | 1.7% | not reported in SEVAL | SEVAL Table 1 |
| L2S, 500 steps | learned improvement | 12.2% | 7.9% | 9 to 50 s | SEVAL Table 1 |
| SLIM model, 128 samples | constructive with sampling | 8.4% | not given | short | SLIM Table 3 |
| SPN (Corsini et al., the SLIM model), greedy | constructive | 13.3% | 5.8% | short | SEVAL Table 1 |
| L2D | constructive dispatching | 27.1% | 13.6% | under 30 s | SEVAL Table 1 |

Notes:

- L2S reports that its 5,000-step policy trails a tabu search on the same N5
  neighbourhood by 1.9% relative, at equal steps. Classical tabu search (i-TSAB, TS/PR)
  remains the real bar on Taillard, as the integration design already says.
- Methods with sampling or self-evaluation (SEVAL, SI GD) and improvement methods
  (TBGAT, L2S) are given at their own times. They are not time-matched with each other.
- **Neural deconstruction search for flexible job scheduling** (Machine Learning,
  2026) reports beating constructive and improvement baselines on smaller Taillard
  instances and new bounds, including closing ta33. *(search summary; named in the
  integration design as the bar)*
- **ReSched** (ICLR 2026) reports the best results on DMU with a model trained only on
  10×10 instances. *(abstract)*
- **Offline RL for JSSP** (Echeverria et al., arXiv 2410.15714), from the SEVAL group,
  reports beating DRL methods and a neural LNS on Taillard. *(abstract)*
- The policy-based hyper-heuristic preprint (arXiv 2601.11189) reports only one
  instance per size and is not a bar.

### 5.2 Comparison regime for JSSP

The 60 s per 100 customers rule has no JSSP counterpart yet. Published improvement
methods report steps (500 to 5,000) and minutes per instance on a GPU. Section 9 lists
this as open.

## 6. Where COAgents stands

**In the paper (Tables 1 and 2):**

- CVRP-100: 2.72% above HGS, about 16 s per instance. On the same instances NeuOpt
  reports 0.15% at about the same time, and DACT 1.11%; COAgents is close to the
  constructive AM+LCP (2.81%).
- VRPTW-100: 3.69% above HGS on the MVMoE set, below every constructive model on that
  set and below the paper's ALNS (4.68%). There is no learned-search VRPTW baseline in
  the paper.

**On one CPU core (harness, `docs/autoresearch/first-run.md`):** on 24 development
instances (CVRP and VRPTW, N=50 and 100) at the T1 budget (10 s at N=50, 20 s at N=100,
a third of the main regime's), COAgents was 3.5 pp from the reference solutions, HGS
0.1 pp (better on all 24 instances) and ALNS 4.2 pp, which the harness report calls
level with COAgents. The active-basin change (PR #29, now the default) measured
−1.13 pp on the hold2 holdout at 30 / 60 s. The two numbers come from different sets
and budgets and do not add up to a current figure. No number at the full main-regime
budget against HGS is recorded yet; that is the first thing to measure.

**Reading.** In the paper COAgents beats ALNS with the same moves, which supports the
mechanism claim (learned control beats adaptive operator selection); on one core the
harness found the two level. The evidence does not support a state-of-the-art claim
against learned search. On CVRP-100 the same-set comparison puts COAgents about 2.6 pp
behind NeuOpt at equal time. On VRPTW no same-set comparison exists; NDS and SISRs sit
within 0.2% of HGS on their set, while COAgents is 3.7% from HGS on its own.

## 7. What to add to the evaluation

In priority order:

1. **Add learned-search baselines on VRPTW and CVRP:** NDS (public code and weights)
   on both, at the same per-instance budget, on the MVMoE set and on NDS's own set.
   Re-run NeuOpt with a time limit instead of 1,000 steps.
2. **Add SISRs** as a classical baseline beside HGS and ALNS, single core.
3. **Run the real benchmark libraries:** Solomon (N=100) and XML100 first, since they
   fit the trained size; then X and Gehring-Homberger once larger N works.
4. **Report on a normalized time budget**, as the Routing Arena and DIMACS 2021 do,
   with a primal integral or gap-over-time curve, not total wall time over a test set.
5. **For JSSP:** Taillard and DMU, with TBGAT and L2S at 5,000 steps and at equal wall
   time, SEVAL or SI GD with sampling, CP-SAT, and one tabu search.
6. **Optional:** the amortized efficiency threshold (arXiv 2605.14624), which counts
   training cost against a heuristic's per-instance cost, if the paper argues
   efficiency.

## 8. Benchmarks and protocols

| Benchmark or protocol | Problem | Size | Why it matters | In the paper |
|---|---|---|---|---|
| Kool et al. test sets | CVRP | 20 to 100 | the standard learned-solver set | yes |
| MVMoE test set | VRPTW | 50, 100 | COAgents' VRPTW set | yes |
| RouteFinder test set | VRPTW and 47 other variants | 50, 100 | used by the 2025-2026 multi-task models | no |
| NDS / VRPAgent test sets | CVRP, VRPTW, PCVRP | 100 to 2,000 | strongest learned-search results; 0.12 s per customer | no |
| XML100 (Queiroga et al. 2022) | CVRP | 100 | 10,000 instances with optimal solutions, X-style distributions | no |
| X (Uchoa et al. 2017) | CVRP | 100 to 1,000 | the standard CVRPLib set | no |
| Golden; XXL (Arnold et al.) | CVRP | 240 to 30,000 | large and real-world | no |
| Solomon (1987) | VRPTW | 100 | the standard VRPTW set; clustered and mixed classes | no |
| Gehring-Homberger (1999) | VRPTW | 200 to 1,000 | larger VRPTW | no |
| Taillard (1993) | JSSP | 15×15 to 100×20 | main JSSP set | planned |
| DMU (Demirkol et al. 1998) | JSSP | 20×15 to 50×20 | harder JSSP set | planned |
| Routing Arena (Thyssens et al.) | CVRP | 100 to 1,000 | PassMark-normalized budgets; WRAP metric; HGS, FILO and learned baselines | no |
| 12th DIMACS challenge (2021) | CVRP, VRPTW | various | time-normalized primal integral | no |
| FrontierCO (ICLR 2026) | 8 problems | up to 10M | independent evaluation of learned solvers | no |

## 9. Open items

- **JSSP time rule.** Decide the JSSP equivalent of 60 s per 100 customers (for
  example, seconds per operation) before any JSSP claim.
- **Same-set runs.** Every cross-paper comparison above crosses test sets or
  hardware. A claim in the paper needs NDS, SISRs and NeuOpt run by us on the same
  instances, hardware and budget.
- **Unverified numbers.** Rows marked *(abstract)* or *(search summary)* were not
  checked against tables.

## 10. Sources

- Hottung, Wong-Chung, Tierney. Neural Deconstruction Search for Vehicle Routing
  Problems. TMLR 2025. [arXiv 2501.03715](https://arxiv.org/abs/2501.03715)
- Hottung et al. VRPAgent: LLM-Driven Discovery of Heuristic Operators for Vehicle
  Routing Problems. TMLR 2026. [arXiv 2510.07073](https://arxiv.org/abs/2510.07073)
- Berto et al. RouteFinder: Towards Foundation Models for Vehicle Routing Problems.
  TMLR 2025. [arXiv 2406.15007](https://arxiv.org/abs/2406.15007)
- Ma, Cao, Chee. NeuOpt. NeurIPS 2023. [arXiv 2310.18264](https://arxiv.org/abs/2310.18264)
- Zhou et al. ICAM. IEEE T-ITS. [arXiv 2405.01906](https://arxiv.org/abs/2405.01906)
- Thyssens et al. Routing Arena. [arXiv 2310.04140](https://arxiv.org/abs/2310.04140)
- Afifi. An Amortized Efficiency Threshold. [arXiv 2605.14624](https://arxiv.org/abs/2605.14624)
- Tran, Vu, Ma. DyNACO. 2026. [arXiv 2606.04039](https://arxiv.org/abs/2606.04039)
- Xie et al. AILS-AHD. [arXiv 2602.23092](https://arxiv.org/abs/2602.23092)
- Malik et al. PyVRP+. [arXiv 2604.07872](https://arxiv.org/abs/2604.07872)
- Soroka, Meshcheryakov. JAMPR+/L2D. [arXiv 2609.26275](https://arxiv.org/abs/2609.26275)
- Ouyang, Li, Ma, Wu. Learning to Segment (L2Seg). ICLR 2026. [arXiv 2507.01037](https://arxiv.org/abs/2507.01037)
- Zhang et al. L2S. ICLR 2024. [arXiv 2211.10936](https://arxiv.org/abs/2211.10936)
- Zhang et al. TBGAT. UAI 2024. [arXiv 2402.17606](https://arxiv.org/abs/2402.17606)
- Echeverria, Murua, Santana. Self-Evaluation for Job-Shop Scheduling (SEVAL). 2025.
  [arXiv 2502.08684](https://arxiv.org/abs/2502.08684)
- Echeverria, Murua, Santana. Offline Reinforcement Learning for Job-Shop Scheduling
  Problems. [arXiv 2410.15714](https://arxiv.org/abs/2410.15714)
- Corsini et al. Self-Labeling the Job Shop Scheduling Problem. NeurIPS 2024.
  [arXiv 2401.11849](https://arxiv.org/abs/2401.11849)
- Lassoued et al. Policy-Based DRL Hyperheuristics for JSSP.
  [arXiv 2601.11189](https://arxiv.org/abs/2601.11189)
- Christiaens, Vanden Berghe. Slack Induction by String Removals (SISRs).
  Transportation Science 54(2), 2020.
- Queiroga, Sadykov, Uchoa, Vidal. 10,000 optimal CVRP solutions for testing machine
  learning based heuristics. AAAI-22 Workshop on ML for OR, 2022.
- Uchoa et al. New benchmark instances for the CVRP. EJOR 257(3), 2017.
